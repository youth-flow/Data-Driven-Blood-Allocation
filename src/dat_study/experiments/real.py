"""Standalone final real-data experiment.

Only the frozen three-table contract under ``Data/real/processed`` is read.
No validation split, legacy result directory, or legacy orchestration module is
consulted. Training ends after the configured optimizer step and is resumable.
"""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
import math
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
import torch
from torch import nn
import yaml

from ..data import RealDataset, RealSplit, load_real_dataset
from ..inference import block_inference
from ..io import (
    canonical_hash,
    load_prediction,
    save_frame,
    save_json,
    save_numpy,
    save_torch,
    valid_prediction,
)
from ..metrics import evaluate_predictions
from e2e import build_e2e_nn, build_e2e_set, fit_linear_e2e, quantile_loss
from pto import (
    FlatPTO,
    build_pto_nn,
    build_pto_set,
    fit_linear_pto,
    flat_convolution_quantile,
    flat_pto_loss,
)
from saa import higher_quantile
from wsaa import ForestSpecification, fit_predict_forest


PROTOCOL_VERSION = "real_core10_v1"
MODEL_METHODS = (
    "E2E-L",
    "E2E-NN",
    "E2E-Set",
    "PTO-L",
    "PTO-NN",
    "PTO-Set",
    "wSAA",
    "Flat-PTO",
)
REPORT_METHODS = (*MODEL_METHODS, "SAA", "Perfect")
DETERMINISTIC_METHODS = frozenset({"E2E-L", "PTO-L"})
SPLITS = {"test_2019": "test_2019", "stress_2020": "stress_2020"}
DEFAULT_CONFIG = Path(__file__).parents[3] / "configs" / "real.yaml"


def _resolve(path: str | Path, base: Path) -> Path:
    value = Path(path)
    return value.resolve() if value.is_absolute() else (base / value).resolve()


def load_config(path: str | Path = DEFAULT_CONFIG, *, smoke: bool = False) -> dict[str, Any]:
    source = Path(path).resolve()
    value = yaml.safe_load(source.read_text(encoding="utf-8"))
    if not isinstance(value, dict) or int(value.get("schema_version", -1)) != 1:
        raise ValueError("Unsupported real-experiment configuration")
    if value.get("study_name") != PROTOCOL_VERSION:
        raise ValueError("Unexpected real-experiment protocol")
    config = dict(value)
    config["data"] = dict(value["data"])
    config["data"]["root"] = str(_resolve(config["data"]["root"], source.parents[1]))
    config["output_root"] = str(_resolve(config["output_root"], source.parents[1]))
    config["_config_path"] = str(source)
    config["_smoke"] = bool(smoke)
    if smoke:
        config["training"] = dict(config["training"])
        config["training"].update({"estimator_seeds": [int(config["training"]["estimator_seeds"][0])], "steps": 2})
        config["wsaa"] = dict(config["wsaa"])
        config["wsaa"].update({"n_estimators": 2, "min_samples_leaf": 2, "min_samples_split": 4})
        config["models"] = {**config["models"], "flat": dict(config["models"]["flat"])}
        config["models"]["flat"].update({"convolution_draws": 16, "convolution_batch_size": 4})
        config["inference"] = dict(config["inference"])
        config["inference"]["bootstrap_replicates"] = 20
    public = {key: item for key, item in config.items() if not key.startswith("_")}
    config["_fingerprint"] = canonical_hash(public)
    _validate_config(config)
    return config


def _validate_config(config: Mapping[str, Any]) -> None:
    training = config["training"]
    seeds = list(map(int, training["estimator_seeds"]))
    expected_seeds = 1 if config.get("_smoke") else 5
    if len(seeds) != expected_seeds or len(set(seeds)) != len(seeds):
        raise ValueError(f"Real experiment requires {expected_seeds} distinct estimator seeds")
    if not config.get("_smoke") and (int(training["batch_size"]) != 64 or int(training["steps"]) != 800):
        raise ValueError("Formal real experiment is frozen to batch 64 and 800 steps")
    if int(config["models"]["hidden_width"]) != 32 or config["models"]["pooling"] != "mean":
        raise ValueError("Real neural models require width 32 and mean pooling")
    if str(config["models"]["pto_family"]).lower() != "normal":
        raise ValueError("Final real PTO family is Normal")
    if not math.isclose(float(config["decision"]["tau"]), 0.9):
        raise ValueError("Final real experiment is frozen at tau=.9")
    if int(config["wsaa"]["max_features"]) != 5:
        raise ValueError("Final real wSAA uses max_features=5")
    if not config.get("_smoke") and (
        int(config["wsaa"]["min_samples_leaf"]) != 24 or int(config["wsaa"]["min_samples_split"]) != 48
    ):
        raise ValueError("Final real wSAA uses leaf=24/split=48")


def _output_root(config: Mapping[str, Any]) -> Path:
    root = Path(config["output_root"])
    return root / "smoke" if config.get("_smoke") else root


def _method_seeds(config: Mapping[str, Any], method: str) -> tuple[int | None, ...]:
    if method in DETERMINISTIC_METHODS:
        return (None,)
    return tuple(map(int, config["training"]["estimator_seeds"]))


def prediction_path(config: Mapping[str, Any], split_name: str, method: str, seed: int | None) -> Path:
    name = "prediction.npy" if seed is None else f"{int(seed)}.npy"
    root = _output_root(config) / "predictions"
    if split_name != "test_2019":
        root = root / split_name
    return root / method / name


def _checkpoint_path(config: Mapping[str, Any], method: str, seed: int) -> Path:
    return _output_root(config) / "checkpoints" / method / f"{int(seed)}.pt"


def _device(config: Mapping[str, Any], override: str | None = None) -> torch.device:
    requested = str(override or config["training"]["device"])
    if requested == "cuda" and not torch.cuda.is_available():
        if override == "cuda":
            raise RuntimeError("CUDA was explicitly requested but is unavailable")
        requested = "cpu"
    return torch.device(requested)


def _slice_split(split: RealSplit, days: int) -> RealSplit:
    selected = slice(0, min(int(days), len(split.dates)))
    return RealSplit(
        dates=split.dates[selected],
        day=split.day[selected],
        summaries=split.summaries[selected],
        aggregate=split.aggregate[selected],
        patients=split.patients[selected],
        patient_mask=split.patient_mask[selected],
        patient_demand=split.patient_demand[selected],
        patient_demand_observed=split.patient_demand_observed[selected],
        demand=split.demand[selected],
        demand_existing=split.demand_existing[selected],
        demand_new=split.demand_new[selected],
        inventory=split.inventory[selected],
    )


def _dataset(config: Mapping[str, Any], supplied: RealDataset | None = None) -> RealDataset:
    data = load_real_dataset(config["data"]["root"]) if supplied is None else supplied
    if not config.get("_smoke"):
        return data
    return RealDataset(
        train=_slice_split(data.train, 96),
        test_2019=_slice_split(data.test_2019, 12),
        stress_2020=_slice_split(data.stress_2020, 12),
        identity=f"{data.identity}:smoke",
        root=data.root,
    )


def _split(data: RealDataset, name: str) -> RealSplit:
    if name not in SPLITS:
        raise ValueError(f"Unknown real-data query split: {name}")
    return getattr(data, SPLITS[name])


def _seed_everything(seed: int, deterministic: bool) -> None:
    np.random.seed(int(seed) % (2**32))
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))
    torch.use_deterministic_algorithms(bool(deterministic), warn_only=True)


def _learning_rate(step: int, settings: Mapping[str, Any], *, pto: bool) -> float:
    peak = float(settings["pto_learning_rate"] if pto else settings["e2e_learning_rate"])
    floor = float(settings["pto_minimum_lr"] if pto else settings["e2e_minimum_lr"])
    warmup = min(int(settings["warmup_steps"]), int(settings["steps"]))
    if step < warmup:
        fraction = (step + 1) / max(warmup, 1)
        start = float(settings["warmup_start_lr"])
        return start + fraction * (peak - start)
    progress = (step - warmup) / max(int(settings["steps"]) - warmup - 1, 1)
    return floor + 0.5 * (peak - floor) * (1.0 + math.cos(math.pi * progress))


def _batches(samples: int, settings: Mapping[str, Any], seed: int, device: torch.device):
    generator = torch.Generator(device="cpu").manual_seed(int(seed))
    batch = min(int(settings["batch_size"]), int(samples))
    order = torch.randperm(samples, generator=generator)
    cursor = 0
    for step in range(int(settings["steps"])):
        if cursor + batch > samples:
            order = torch.randperm(samples, generator=generator)
            cursor = 0
        index = order[cursor : cursor + batch]
        cursor += batch
        yield step, index.to(device)


def _optimizer(model: nn.Module, settings: Mapping[str, Any], peak: float):
    return torch.optim.AdamW(
        model.parameters(),
        lr=float(peak),
        betas=tuple(map(float, settings["adam_betas"])),
        eps=float(settings["adam_epsilon"]),
        weight_decay=float(settings["weight_decay"]),
    )


def _tensors(split: RealSplit, device: torch.device) -> dict[str, torch.Tensor]:
    return {
        "day": torch.as_tensor(split.day, device=device),
        "aggregate": torch.as_tensor(split.aggregate, device=device),
        "patients": torch.as_tensor(split.patients, device=device),
        "mask": torch.as_tensor(split.patient_mask, device=device),
        "patient_demand": torch.as_tensor(split.patient_demand, device=device),
        "patient_observed": torch.as_tensor(split.patient_demand_observed, device=device),
        "demand": torch.as_tensor(split.demand, device=device),
        "demand_new": torch.as_tensor(split.demand_new, device=device),
    }


def _checkpoint_valid(path: Path, config: Mapping[str, Any], method: str, seed: int) -> bool:
    if not path.is_file():
        return False
    try:
        payload = torch.load(path, map_location="cpu", weights_only=True)
    except (OSError, RuntimeError, TypeError, ValueError):
        return False
    return bool(
        payload.get("protocol_version") == PROTOCOL_VERSION
        and payload.get("config_fingerprint") == config["_fingerprint"]
        and payload.get("method") == method
        and int(payload.get("seed", -1)) == int(seed)
    )


def _model(method: str, train: RealSplit, config: Mapping[str, Any]) -> nn.Module:
    width = int(config["models"]["hidden_width"])
    floor = float(config["models"]["pto_scale_floor"])
    tau = float(config["decision"]["tau"])
    initial_quantile = higher_quantile(train.demand, tau)
    location = float(np.mean(train.demand))
    sigma = max(float(np.std(train.demand)), floor)
    if method == "E2E-NN":
        return build_e2e_nn(train.aggregate.shape[1], width=width, initial_quantile=initial_quantile)
    if method == "E2E-Set":
        architecture = config["models"].get("e2e_set", {})
        return build_e2e_set(
            train.day.shape[1],
            train.patients.shape[2],
            width=width,
            initial_quantile=initial_quantile,
            patient_width=architecture.get("patient_width"),
            day_width=architecture.get("day_width"),
            fusion_width=architecture.get("fusion_width"),
            layer_norm=bool(architecture.get("layer_norm", False)),
            dropout=float(architecture.get("dropout", 0.0)),
        )
    if method == "PTO-NN":
        return build_pto_nn(
            train.aggregate.shape[1],
            "normal",
            floor,
            width=width,
            initial_location=location,
            initial_sigma=sigma,
        )
    if method == "PTO-Set":
        return build_pto_set(
            train.day.shape[1],
            train.patients.shape[2],
            "normal",
            floor,
            width=width,
            initial_location=location,
            initial_sigma=sigma,
        )
    if method == "Flat-PTO":
        observed = train.patient_mask & train.patient_demand_observed
        positive = observed & (train.patient_demand > 1e-8)
        positive_rate = float(positive.sum() / max(observed.sum(), 1))
        positive_mean = float(train.patient_demand[positive].mean()) if positive.any() else 1.0
        raw_amount = math.log(math.expm1(max(positive_mean, 1e-6)))
        amount_fraction = 1.0 / (1.0 + math.exp(-raw_amount))
        return FlatPTO(
            train.day.shape[1],
            train.patients.shape[2],
            floor,
            width=width,
            amount_cap_index=None,
            initial_positive_rate=positive_rate,
            initial_amount_fraction=amount_fraction,
            initial_new_location=float(train.demand_new.mean()),
            initial_new_sigma=max(float(train.demand_new.std()), floor),
        )
    raise ValueError(f"Unknown neural method: {method}")


def _forward(model: nn.Module, method: str, tensors: Mapping[str, torch.Tensor], index):
    if method.endswith("-Set"):
        return model(tensors["day"][index], tensors["patients"][index], tensors["mask"][index])
    if method in {"E2E-NN", "PTO-NN"}:
        return model(tensors["aggregate"][index])
    if method == "Flat-PTO":
        return model(tensors["day"][index], tensors["patients"][index], tensors["mask"][index])
    raise ValueError(f"Unknown neural method: {method}")


def _fit_neural(
    method: str,
    seed: int,
    train_split: RealSplit,
    config: Mapping[str, Any],
    device: torch.device,
) -> tuple[nn.Module, dict[str, object]]:
    checkpoint = _checkpoint_path(config, method, seed)
    model = _model(method, train_split, config).to(device)
    if _checkpoint_valid(checkpoint, config, method, seed):
        payload = torch.load(checkpoint, map_location=device, weights_only=True)
        model.load_state_dict(payload["model_state"])
        return model, {"resumed": True, "final_loss": float(payload["final_loss"])}
    _seed_everything(seed, bool(config["training"]["deterministic"]))
    model = _model(method, train_split, config).to(device)
    tensors = _tensors(train_split, device)
    settings = config["training"]
    is_pto = method.startswith("PTO") or method == "Flat-PTO"
    peak = float(settings["pto_learning_rate"] if is_pto else settings["e2e_learning_rate"])
    optimizer = _optimizer(model, settings, peak)
    final_loss = math.nan
    started = perf_counter()
    model.train()
    for step, index in _batches(len(train_split.demand), settings, seed, device):
        for group in optimizer.param_groups:
            group["lr"] = _learning_rate(step, settings, pto=is_pto)
        optimizer.zero_grad(set_to_none=True)
        output = _forward(model, method, tensors, index)
        if method.startswith("E2E"):
            loss_settings = settings.get("e2e_loss", {"family": "pinball"})
            loss = quantile_loss(
                output,
                tensors["demand"][index],
                float(config["decision"]["tau"]),
                family=str(loss_settings.get("family", "pinball")),
                smoothing=loss_settings.get("smoothing"),
            )
        elif method.startswith("PTO"):
            loss = model.nll(output, tensors["demand"][index])
        else:
            loss = flat_pto_loss(
                model,
                *output,
                tensors["patient_demand"][index],
                tensors["mask"][index] & tensors["patient_observed"][index],
                tensors["demand_new"][index],
            )
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), float(settings["gradient_clip"]))
        optimizer.step()
        final_loss = float(loss.detach().cpu())
    save_torch(
        checkpoint,
        {
            "protocol_version": PROTOCOL_VERSION,
            "config_fingerprint": config["_fingerprint"],
            "method": method,
            "seed": int(seed),
            "model_state": model.state_dict(),
            "final_loss": final_loss,
            "steps": int(settings["steps"]),
        },
    )
    return model, {
        "resumed": False,
        "final_loss": final_loss,
        "seconds": float(perf_counter() - started),
    }


def _predict_neural(
    model: nn.Module,
    method: str,
    split: RealSplit,
    config: Mapping[str, Any],
    device: torch.device,
    seed: int,
) -> tuple[np.ndarray, dict[str, object]]:
    tensors = _tensors(split, device)
    batch = int(config["inference"]["prediction_batch_size"])
    model.eval()
    if method == "Flat-PTO":
        probabilities, amounts, locations = [], [], []
        with torch.inference_mode():
            for left in range(0, len(split.demand), batch):
                index = slice(left, min(left + batch, len(split.demand)))
                logits, amount, location = _forward(model, method, tensors, index)
                mask = tensors["mask"][index]
                probabilities.append(torch.sigmoid(logits).masked_fill(~mask, 0.0).cpu().numpy())
                amounts.append(amount.masked_fill(~mask, 0.0).cpu().numpy())
                locations.append(location.cpu().numpy())
        probability = np.concatenate(probabilities)
        amount = np.concatenate(amounts)
        location = np.concatenate(locations)
        scale = np.full(len(location), float(model.new_sigma.detach().cpu()))
        settings = config["models"]["flat"]
        prediction, diagnostics = flat_convolution_quantile(
            probability,
            amount,
            location,
            scale,
            tau=float(config["decision"]["tau"]),
            draws=int(settings["convolution_draws"]),
            seed=int(settings["convolution_seed"]) + int(seed),
            batch_size=int(settings["convolution_batch_size"]),
            device=device,
        )
        return prediction, diagnostics
    output = []
    with torch.inference_mode():
        for left in range(0, len(split.demand), batch):
            index = slice(left, min(left + batch, len(split.demand)))
            value = _forward(model, method, tensors, index)
            if method.startswith("PTO"):
                value = model.quantile(value, float(config["decision"]["tau"]))
            output.append(value.cpu().numpy())
    return np.concatenate(output), {}


def _run_linear(data: RealDataset, config: Mapping[str, Any], query_names: Sequence[str]) -> list[dict[str, object]]:
    records: list[dict[str, object]] = []
    for method in ("E2E-L", "PTO-L"):
        missing = [
            name
            for name in query_names
            if not valid_prediction(prediction_path(config, name, method, None), len(_split(data, name).demand))
        ]
        if not missing:
            records.append({"method": method, "status": "cached"})
            continue
        started = perf_counter()
        if method == "E2E-L":
            fitted = fit_linear_e2e(data.train.aggregate, data.train.demand, tau=float(config["decision"]["tau"]))

            def predictor(split):
                return fitted.predict(split.aggregate)

        else:
            fitted = fit_linear_pto(
                data.train.aggregate,
                data.train.demand,
                family="normal",
                scale_floor=float(config["models"]["pto_scale_floor"]),
            )

            def predictor(split):
                return fitted.quantile(split.aggregate, float(config["decision"]["tau"]))

        for name in missing:
            save_numpy(prediction_path(config, name, method, None), predictor(_split(data, name)))
        records.append({"method": method, "status": "completed", "seconds": perf_counter() - started})
    return records


def _run_wsaa(data: RealDataset, config: Mapping[str, Any], query_names: Sequence[str]) -> list[dict[str, object]]:
    settings = config["wsaa"]
    specification = ForestSpecification(
        n_estimators=int(settings["n_estimators"]),
        criterion=str(settings["criterion"]),
        bootstrap=bool(settings["bootstrap"]),
        max_features=int(settings["max_features"]),
        max_depth=settings.get("max_depth"),
        min_samples_leaf=int(settings["min_samples_leaf"]),
        min_samples_split=int(settings["min_samples_split"]),
        max_leaf_nodes=settings.get("max_leaf_nodes"),
        min_impurity_decrease=float(settings["min_impurity_decrease"]),
        ccp_alpha=float(settings["ccp_alpha"]),
        oob_score=bool(settings["oob_score"]),
        n_jobs=int(settings["n_jobs"]),
    )
    records: list[dict[str, object]] = []
    for seed in _method_seeds(config, "wSAA"):
        assert seed is not None
        missing = [
            name
            for name in query_names
            if not valid_prediction(
                prediction_path(config, name, "wSAA", seed),
                len(_split(data, name).demand),
            )
        ]
        if not missing:
            records.append({"method": "wSAA", "seed": int(seed), "status": "cached"})
            continue
        sizes = [len(_split(data, name).demand) for name in missing]
        query = np.concatenate([_split(data, name).aggregate for name in missing], axis=0)
        started = perf_counter()
        prediction, diagnostics = fit_predict_forest(
            data.train.aggregate,
            data.train.demand,
            query,
            tau=float(config["decision"]["tau"]),
            seed=int(seed),
            specification=specification,
            prediction_threads=int(settings["prediction_threads"]),
        )
        cursor = 0
        for name, size in zip(missing, sizes, strict=True):
            save_numpy(
                prediction_path(config, name, "wSAA", seed),
                prediction[cursor : cursor + size],
            )
            cursor += size
            records.append(
                {
                    "method": "wSAA",
                    "seed": int(seed),
                    "split": name,
                    "status": "completed",
                    "seconds": perf_counter() - started,
                    **diagnostics,
                }
            )
    return records


def _run_neural(
    data: RealDataset,
    config: Mapping[str, Any],
    query_names: Sequence[str],
    device: torch.device,
) -> list[dict[str, object]]:
    records: list[dict[str, object]] = []
    for method in ("E2E-NN", "E2E-Set", "PTO-NN", "PTO-Set", "Flat-PTO"):
        for seed_value in _method_seeds(config, method):
            assert seed_value is not None
            missing = [
                name
                for name in query_names
                if not valid_prediction(
                    prediction_path(config, name, method, seed_value), len(_split(data, name).demand)
                )
            ]
            if not missing:
                records.append({"method": method, "seed": seed_value, "status": "cached"})
                continue
            model, fitted = _fit_neural(method, seed_value, data.train, config, device)
            for name in missing:
                prediction, diagnostics = _predict_neural(model, method, _split(data, name), config, device, seed_value)
                save_numpy(prediction_path(config, name, method, seed_value), prediction)
                records.append(
                    {
                        "method": method,
                        "seed": seed_value,
                        "split": name,
                        "status": "completed",
                        **fitted,
                        **diagnostics,
                    }
                )
            del model
            if device.type == "cuda":
                torch.cuda.empty_cache()
    return records


def train(
    config: Mapping[str, Any],
    dataset: RealDataset | None = None,
    *,
    query_names: Sequence[str] = ("test_2019",),
    device_override: str | None = None,
) -> dict[str, object]:
    data = _dataset(config, dataset)
    for name in query_names:
        _split(data, name)
    records: list[dict[str, object]] = []
    records.extend(_run_linear(data, config, query_names))
    records.extend(_run_wsaa(data, config, query_names))
    records.extend(_run_neural(data, config, query_names, _device(config, device_override)))
    state = status(config, data)
    payload = {
        "complete": not state["missing"],
        "protocol_version": PROTOCOL_VERSION,
        "config_fingerprint": config["_fingerprint"],
        "records": records,
    }
    save_json(_output_root(config) / "train.json", payload)
    return payload


def _prediction_matrix(config: Mapping[str, Any], split_name: str, method: str, days: int) -> np.ndarray:
    return np.stack(
        [
            load_prediction(prediction_path(config, split_name, method, seed), days)
            for seed in _method_seeds(config, method)
        ]
    )


def evaluate(
    config: Mapping[str, Any],
    dataset: RealDataset | None = None,
    *,
    split_name: str = "test_2019",
) -> dict[str, object]:
    data = _dataset(config, dataset)
    split = _split(data, split_name)
    predictions = {
        method: _prediction_matrix(config, split_name, method, len(split.demand)) for method in MODEL_METHODS
    }
    evaluation = evaluate_predictions(
        predictions,
        split.demand,
        split.inventory,
        data.train.demand,
        tau=float(config["decision"]["tau"]),
        target=float(config["decision"]["target_inventory"]),
    )
    summary = evaluation["summary"].set_index("method").loc[list(REPORT_METHODS)].reset_index()
    result = _output_root(config) / "results"
    if split_name != "test_2019":
        result = result / split_name
    save_frame(result / "summary.csv", summary)
    save_frame(result / "seed_metrics.csv", evaluation["seed_metrics"])
    comparisons = (
        ("E2E-Set", "E2E-NN"),
        ("PTO-Set", "PTO-NN"),
        ("Flat-PTO", "PTO-NN"),
    )
    for offset, block in enumerate(config["inference"]["bootstrap_block_days"]):
        intervals, pairs = block_inference(
            evaluation,
            block_days=int(block),
            replicates=int(config["inference"]["bootstrap_replicates"]),
            seed=int(config["inference"]["bootstrap_seed"]) + offset,
            comparisons=comparisons,
        )
        save_frame(result / f"block{int(block)}_intervals.csv", intervals)
        save_frame(result / f"block{int(block)}_pairwise.csv", pairs)
    complete = {
        "complete": True,
        "protocol_version": PROTOCOL_VERSION,
        "config_fingerprint": config["_fingerprint"],
        "split": split_name,
        "rows": len(summary),
        "prediction_files": sum(len(_method_seeds(config, method)) for method in MODEL_METHODS),
    }
    save_json(result / "complete.json", complete)
    return {"summary": summary, "complete": complete}


def status(config: Mapping[str, Any], dataset: RealDataset | None = None) -> dict[str, object]:
    data = _dataset(config, dataset)
    expected: list[Path] = []
    missing: list[str] = []
    by_split: dict[str, dict[str, int]] = {}
    for split_name in ("test_2019",):
        days = len(_split(data, split_name).demand)
        paths = [
            prediction_path(config, split_name, method, seed)
            for method in MODEL_METHODS
            for seed in _method_seeds(config, method)
        ]
        expected.extend(paths)
        local_missing = [str(path) for path in paths if not valid_prediction(path, days)]
        missing.extend(local_missing)
        by_split[split_name] = {
            "expected": len(paths),
            "complete": len(paths) - len(local_missing),
            "missing": len(local_missing),
        }
    return {
        "protocol_version": PROTOCOL_VERSION,
        "output_root": str(_output_root(config)),
        "expected": len(expected),
        "complete": len(expected) - len(missing),
        "missing": missing,
        "by_split": by_split,
    }


def run(
    stage: str,
    config: Mapping[str, Any],
    dataset: RealDataset | None = None,
    *,
    device_override: str | None = None,
) -> dict[str, object]:
    if stage == "status":
        return status(config, dataset)
    if stage == "train":
        return train(config, dataset, device_override=device_override)
    if stage == "evaluate":
        return evaluate(config, dataset, split_name="test_2019")
    if stage == "stress":
        train(
            config,
            dataset,
            query_names=("stress_2020",),
            device_override=device_override,
        )
        return evaluate(config, dataset, split_name="stress_2020")
    if stage == "all":
        trained = train(config, dataset, device_override=device_override)
        primary = evaluate(config, dataset, split_name="test_2019")["complete"]
        return {"train": trained, "test_2019": primary}
    raise ValueError(f"Unknown real-experiment stage: {stage}")


def main(arguments: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("train", "evaluate", "all", "status", "stress"))
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--device", choices=("cuda", "cpu"))
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args(arguments)
    config = load_config(args.config, smoke=args.smoke)
    result = run(args.stage, config, device_override=args.device)
    if args.stage == "evaluate":
        print(result["summary"][["method", "P", "MeanCost", "Coverage", "Service"]].to_string(index=False))
    else:
        print({key: value for key, value in result.items() if key != "missing"})
        if result.get("missing"):
            print(f"missing={len(result['missing'])}")


if __name__ == "__main__":
    main()


__all__ = [
    "DETERMINISTIC_METHODS",
    "MODEL_METHODS",
    "PROTOCOL_VERSION",
    "REPORT_METHODS",
    "evaluate",
    "load_config",
    "main",
    "prediction_path",
    "run",
    "status",
    "train",
]
