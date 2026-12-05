"""Standalone final controlled-MDCEV experiment.

The runner owns one clean path from frozen synthetic arrays to the final
20-row comparison.  It never imports a legacy runner, historical output, or
model alias, and every learned prediction can be rebuilt from ``Data``.
"""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass
import math
import os
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
import torch
from torch import nn
import yaml

from ..data import SyntheticDataset, load_synthetic_dataset
from ..dgp import generate_split, save_split
from ..inference import block_inference
from ..io import (
    canonical_hash,
    load_prediction,
    save_frame,
    save_json,
    save_numpy,
    save_torch,
    sha256,
    valid_prediction,
)
from ..metrics import evaluate_predictions
from e2e import build_e2e_nn, build_e2e_set, fit_linear_e2e, pinball_loss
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


PROTOCOL_VERSION = "synthetic_mdcev_v1"
DEFAULT_CONFIG = Path(__file__).parents[3] / "configs" / "synthetic.yaml"
LEARNED_METHODS = (
    "E2E-L-day",
    "E2E-L-aggregate",
    "E2E-NN-day",
    "E2E-NN-aggregate",
    "E2E-Set-all",
    "PTO-L-day-Normal",
    "PTO-L-aggregate-Normal",
    "PTO-NN-day-Normal",
    "PTO-NN-aggregate-Normal",
    "PTO-Set-all-Normal",
    "PTO-L-day-Lognormal",
    "PTO-L-aggregate-Lognormal",
    "PTO-NN-day-Lognormal",
    "PTO-NN-aggregate-Lognormal",
    "PTO-Set-all-Lognormal",
    "wSAA-day",
    "wSAA-aggregate",
    "Flat-PTO",
)
REPORT_METHODS = (*LEARNED_METHODS, "SAA", "Perfect")
DETERMINISTIC_METHODS = frozenset(
    {
        "E2E-L-day",
        "E2E-L-aggregate",
        "PTO-L-day-Normal",
        "PTO-L-aggregate-Normal",
        "PTO-L-day-Lognormal",
        "PTO-L-aggregate-Lognormal",
    }
)
REPRESENTATION_COMPARISONS = (
    ("E2E-L-aggregate", "E2E-L-day"),
    ("E2E-NN-aggregate", "E2E-NN-day"),
    ("E2E-Set-all", "E2E-NN-aggregate"),
    ("PTO-L-aggregate-Normal", "PTO-L-day-Normal"),
    ("PTO-NN-aggregate-Normal", "PTO-NN-day-Normal"),
    ("PTO-Set-all-Normal", "PTO-NN-aggregate-Normal"),
    ("PTO-L-aggregate-Lognormal", "PTO-L-day-Lognormal"),
    ("PTO-NN-aggregate-Lognormal", "PTO-NN-day-Lognormal"),
    ("PTO-Set-all-Lognormal", "PTO-NN-aggregate-Lognormal"),
    ("wSAA-aggregate", "wSAA-day"),
)


@dataclass(frozen=True)
class ExperimentPaths:
    root: Path

    @property
    def predictions(self) -> Path:
        return self.root / "predictions"

    @property
    def checkpoints(self) -> Path:
        return self.root / "checkpoints"

    @property
    def diagnostics(self) -> Path:
        return self.root / "diagnostics"

    @property
    def results(self) -> Path:
        return self.root / "results"


def _resolve(path: str | Path, base: Path) -> Path:
    value = Path(path)
    return value.resolve() if value.is_absolute() else (base / value).resolve()


def load_config(path: str | Path = DEFAULT_CONFIG, *, smoke: bool = False) -> dict[str, Any]:
    source = Path(path).resolve()
    raw = yaml.safe_load(source.read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or int(raw.get("schema_version", -1)) != 1:
        raise ValueError("Unsupported synthetic-experiment configuration")
    if raw.get("study_name") != PROTOCOL_VERSION:
        raise ValueError("Unexpected synthetic-experiment protocol")
    config = deepcopy(raw)
    base = source.parents[1]
    config["data_root"] = str(_resolve(config["data_root"], base))
    config["output_root"] = str(_resolve(config["output_root"], base))
    config["_config_path"] = str(source)
    config["_smoke"] = bool(smoke)
    if smoke:
        smoke_root = Path(config["output_root"]) / "smoke"
        config["data_root"] = str(smoke_root / "data")
        config["output_root"] = str(smoke_root)
        config["dgp"].update({"train_days": 256, "diagnostic_days": 64, "test_days": 96, "generation_chunk_days": 128})
        config["training"].update(
            {
                "estimator_seeds": [int(config["training"]["estimator_seeds"][0])],
                "batch_size": 32,
                "steps": 2,
                "warmup_steps": 0,
                "device": "cpu",
            }
        )
        config["models"]["flat"].update({"convolution_draws": 16, "convolution_batch_size": 8})
        config["wsaa"].update(
            {
                "n_estimators": 3,
                "min_samples_leaf": 4,
                "min_samples_split": 8,
                "n_jobs": 1,
                "prediction_threads": 1,
            }
        )
        config["inference"].update({"bootstrap_replicates": 20, "bootstrap_chunk": 8})
    public = {key: value for key, value in config.items() if not key.startswith("_")}
    config["_fingerprint"] = canonical_hash(public)
    _validate_config(config)
    return config


def _validate_config(config: Mapping[str, Any]) -> None:
    training = config["training"]
    seeds = tuple(map(int, training["estimator_seeds"]))
    expected = 1 if config.get("_smoke") else 5
    if len(seeds) != expected or len(set(seeds)) != len(seeds):
        raise ValueError(f"Synthetic experiment requires {expected} distinct estimator seeds")
    if not config.get("_smoke"):
        dgp = config["dgp"]
        if tuple(int(dgp[key]) for key in ("train_days", "diagnostic_days", "test_days")) != (
            262_144,
            16_384,
            32_768,
        ):
            raise ValueError("Formal synthetic split sizes are frozen")
        if int(training["steps"]) != 4096 or int(training["batch_size"]) != 512:
            raise ValueError("Formal synthetic training is frozen to 4096 steps and batch 512")
        if int(config["models"]["flat"]["convolution_draws"]) != 16_384:
            raise ValueError("Formal Flat-PTO uses 16,384 QMC draws")
        wsaa = config["wsaa"]
        if (
            int(wsaa["n_estimators"]) != 500
            or float(wsaa["max_features"]) != 1.0
            or int(wsaa["min_samples_leaf"]) != 256
            or int(wsaa["min_samples_split"]) != 512
        ):
            raise ValueError("Formal wSAA-RF settings changed")
    families = tuple(str(value).lower() for value in config["models"]["pto_families"])
    if families != ("normal", "lognormal"):
        raise ValueError("PTO families must be exactly Normal and Lognormal")
    if int(config["models"]["hidden_width"]) != 32:
        raise ValueError("Synthetic neural width is frozen at 32")
    if not math.isclose(float(config["decision"]["tau"]), 0.9):
        raise ValueError("Synthetic decision quantile is frozen at .9")
    if tuple(map(int, config["inference"]["bootstrap_block_days"])) != (7, 14):
        raise ValueError("Inference requires both 7-day and 14-day blocks")


def paths(config: Mapping[str, Any]) -> ExperimentPaths:
    return ExperimentPaths(Path(config["output_root"]))


def _method_seeds(config: Mapping[str, Any], method: str) -> tuple[int | None, ...]:
    if method in DETERMINISTIC_METHODS:
        return (None,)
    return tuple(map(int, config["training"]["estimator_seeds"]))


def prediction_path(config: Mapping[str, Any], method: str, seed: int | None) -> Path:
    label = "deterministic" if seed is None else str(int(seed))
    return paths(config).predictions / method / f"{label}.npy"


def _checkpoint_path(config: Mapping[str, Any], method: str, seed: int) -> Path:
    return paths(config).checkpoints / method / f"{int(seed)}.pt"


def build_plan(config: Mapping[str, Any]) -> dict[str, Any]:
    seeds = tuple(map(int, config["training"]["estimator_seeds"]))
    expected = sum(1 if method in DETERMINISTIC_METHODS else len(seeds) for method in LEARNED_METHODS)
    if not config.get("_smoke") and expected != 66:
        raise RuntimeError("Formal prediction contract must contain exactly 66 files")
    return {
        "protocol_version": PROTOCOL_VERSION,
        "config_fingerprint": config["_fingerprint"],
        "data_root": str(Path(config["data_root"]).resolve()),
        "output_root": str(paths(config).root.resolve()),
        "input_views": {
            "day": ["c", "I", "N_minus"],
            "aggregate": ["c", "I", "N_minus", "sum_u", "sum_r", "sum_s"],
            "all": {"day": ["c", "I", "N_minus"], "patient": ["u", "r", "s"]},
        },
        "learned_methods": list(LEARNED_METHODS),
        "benchmarks": ["SAA", "Perfect"],
        "report_methods": list(REPORT_METHODS),
        "prediction_files": expected,
        "pooling": "mean",
    }


def _ensure_plan(config: Mapping[str, Any]) -> dict[str, Any]:
    expected = build_plan(config)
    target = paths(config).root / "plan.json"
    if target.is_file():
        current = yaml.safe_load(target.read_text(encoding="utf-8"))
        if current != expected:
            raise RuntimeError("Existing synthetic plan belongs to another protocol/configuration")
    else:
        save_json(target, expected)
    return expected


def _split_spec(config: Mapping[str, Any]) -> tuple[tuple[str, int, int], ...]:
    dgp = config["dgp"]
    return tuple((name, int(dgp[f"{name}_days"]), int(dgp[f"{name}_seed"])) for name in ("train", "diagnostic", "test"))


def run_generate(config: Mapping[str, Any]) -> dict[str, Any]:
    data_root = Path(config["data_root"])
    data_root.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, Any]] = []
    for name, days, seed in _split_spec(config):
        target = data_root / f"{name}.npz"
        if target.exists():
            from ..dgp import load_split

            arrays, metadata = load_split(target)
            if len(arrays["demand"]) != days:
                raise RuntimeError(f"Existing {name} split has the wrong length")
            if "seed" in metadata and int(metadata["seed"]) != seed:
                raise RuntimeError(f"Existing {name} split has the wrong seed")
            reused = True
        else:
            arrays = generate_split(
                days,
                seed,
                chunk_days=int(config["dgp"]["generation_chunk_days"]),
                bisection_steps=int(config["dgp"]["root_bisection_steps"]),
            )
            save_split(
                target,
                arrays,
                {"split": name, "days": days, "seed": seed},
            )
            reused = False
        records.append({"split": name, "days": days, "seed": seed, "sha256": sha256(target), "reused": reused})
    manifest = {
        "complete": True,
        "protocol_version": PROTOCOL_VERSION,
        "config_fingerprint": config["_fingerprint"],
        "splits": records,
    }
    save_json(paths(config).root / "data_manifest.json", manifest)
    _ensure_plan(config)
    return manifest


def _dataset(config: Mapping[str, Any], supplied: SyntheticDataset | None = None) -> SyntheticDataset:
    data = load_synthetic_dataset(config["data_root"]) if supplied is None else supplied
    for name, days, _ in _split_spec(config):
        if len(getattr(data, name)["demand"]) != days:
            raise ValueError(f"Synthetic {name} split does not match the configured length")
    return data


def _device(config: Mapping[str, Any], override: str | None = None) -> torch.device:
    requested = str(override or config["training"]["device"])
    if requested == "cuda" and not torch.cuda.is_available():
        if override == "cuda":
            raise RuntimeError("CUDA was explicitly requested but is unavailable")
        requested = "cpu"
    return torch.device(requested)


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


def _batches(samples: int, settings: Mapping[str, Any], seed: int):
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
        yield step, index.numpy()


def _optimizer(model: nn.Module, settings: Mapping[str, Any], *, pto: bool):
    peak = settings["pto_learning_rate"] if pto else settings["e2e_learning_rate"]
    return torch.optim.AdamW(
        model.parameters(),
        lr=float(peak),
        betas=tuple(map(float, settings["adam_betas"])),
        eps=float(settings["adam_epsilon"]),
        weight_decay=float(settings["weight_decay"]),
    )


def _day_or_aggregate(summary: np.ndarray, view: str, *, padded_day: bool = False):
    if view == "aggregate":
        return np.asarray(summary, dtype=np.float32)
    if view != "day":
        raise ValueError(f"Unknown fixed-dimensional view: {view}")
    day = np.asarray(summary[:, :3], dtype=np.float32)
    if not padded_day:
        return day
    return np.pad(day, ((0, 0), (0, 3)))


def _torch(value: np.ndarray, device: torch.device, *, dtype=None) -> torch.Tensor:
    return torch.as_tensor(value, dtype=dtype, device=device)


def _predict_neural(
    model: nn.Module,
    arrays: Mapping[str, np.ndarray],
    *,
    view: str,
    family: str | None,
    tau: float,
    batch_size: int,
    device: torch.device,
) -> np.ndarray:
    output: list[np.ndarray] = []
    model.eval()
    with torch.inference_mode():
        for left in range(0, len(arrays["demand"]), batch_size):
            selected = slice(left, min(left + batch_size, len(arrays["demand"])))
            if view == "all":
                raw = model(
                    _torch(arrays["summary"][selected, :3], device),
                    _torch(arrays["tokens"][selected], device),
                    _torch(arrays["mask"][selected], device, dtype=torch.bool),
                )
            else:
                features = _day_or_aggregate(arrays["summary"][selected], view, padded_day=True)
                raw = model(_torch(features, device))
            if family is not None:
                raw = model.quantile(raw, tau)
            output.append(raw.detach().cpu().numpy())
    return np.asarray(np.concatenate(output), dtype=np.float64)


def _train_neural_method(
    config: Mapping[str, Any],
    train: Mapping[str, np.ndarray],
    test: Mapping[str, np.ndarray],
    *,
    method: str,
    seed: int,
    device: torch.device,
) -> dict[str, Any]:
    output = prediction_path(config, method, seed)
    checkpoint = _checkpoint_path(config, method, seed)
    if valid_prediction(output, len(test["demand"])) and checkpoint.is_file():
        return {"method": method, "seed": seed, "reused": True}
    settings = config["training"]
    tau = float(config["decision"]["tau"])
    width = int(config["models"]["hidden_width"])
    family = None
    if method.startswith("PTO-"):
        family = method.rsplit("-", 1)[-1].lower()
    view = "all" if "-Set-" in method else ("day" if "-day" in method else "aggregate")
    _seed_everything(seed, bool(settings["deterministic"]))
    target = np.asarray(train["demand"], dtype=np.float32)
    if family is None:
        initial = higher_quantile(target, tau)
        model = (
            build_e2e_set(3, 3, width=width, initial_quantile=initial)
            if view == "all"
            else build_e2e_nn(6, width=width, initial_quantile=initial)
        )
    else:
        transformed = target if family == "normal" else np.log1p(target)
        kwargs = {
            "family": family,
            "scale_floor": float(config["models"]["pto_scale_floor"]),
            "width": width,
            "initial_location": float(np.mean(transformed)),
            "initial_sigma": max(float(np.std(transformed)), 1e-4),
        }
        model = build_pto_set(3, 3, **kwargs) if view == "all" else build_pto_nn(6, **kwargs)
    model.to(device)
    optimizer = _optimizer(model, settings, pto=family is not None)
    started = perf_counter()
    final_loss = math.nan
    for step, index in _batches(len(target), settings, seed):
        for group in optimizer.param_groups:
            group["lr"] = _learning_rate(step, settings, pto=family is not None)
        optimizer.zero_grad(set_to_none=True)
        y = _torch(target[index], device)
        if view == "all":
            raw = model(
                _torch(train["summary"][index, :3], device),
                _torch(train["tokens"][index], device),
                _torch(train["mask"][index], device, dtype=torch.bool),
            )
        else:
            x = _day_or_aggregate(train["summary"][index], view, padded_day=True)
            raw = model(_torch(x, device))
        loss = pinball_loss(raw, y, tau) if family is None else model.nll(raw, y)
        if not torch.isfinite(loss):
            raise RuntimeError(f"Nonfinite loss for {method}, seed {seed}, step {step}")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), float(settings["gradient_clip"]))
        optimizer.step()
        final_loss = float(loss.detach().cpu())
    save_torch(
        checkpoint,
        {
            "protocol_version": PROTOCOL_VERSION,
            "config_fingerprint": config["_fingerprint"],
            "method": method,
            "seed": seed,
            "model_state": {key: value.detach().cpu() for key, value in model.state_dict().items()},
        },
    )
    prediction = _predict_neural(
        model,
        test,
        view=view,
        family=family,
        tau=tau,
        batch_size=int(config["inference"]["prediction_batch_size"]),
        device=device,
    )
    save_numpy(output, prediction)
    return {
        "method": method,
        "seed": seed,
        "final_loss": final_loss,
        "seconds": perf_counter() - started,
        "reused": False,
    }


def _train_linear(config: Mapping[str, Any], train, test) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    tau = float(config["decision"]["tau"])
    target = np.asarray(train["demand"], dtype=np.float64)
    for view in ("day", "aggregate"):
        x_train = _day_or_aggregate(train["summary"], view)
        x_test = _day_or_aggregate(test["summary"], view)
        e2e = f"E2E-L-{view}"
        output = prediction_path(config, e2e, None)
        if not valid_prediction(output, len(test["demand"])):
            started = perf_counter()
            fitted = fit_linear_e2e(x_train, target, tau=tau)
            save_numpy(output, fitted.predict(x_test))
            records.append({"method": e2e, "seconds": perf_counter() - started})
        for family in ("normal", "lognormal"):
            method = f"PTO-L-{view}-{family.title()}"
            output = prediction_path(config, method, None)
            if valid_prediction(output, len(test["demand"])):
                continue
            started = perf_counter()
            fitted = fit_linear_pto(
                x_train,
                target,
                family=family,
                scale_floor=float(config["models"]["pto_scale_floor"]),
            )
            save_numpy(output, fitted.quantile(x_test, tau))
            records.append({"method": method, "seconds": perf_counter() - started})
    return records


def _forest_spec(config: Mapping[str, Any]) -> ForestSpecification:
    value = config["wsaa"]
    return ForestSpecification(
        n_estimators=int(value["n_estimators"]),
        criterion=str(value["criterion"]),
        bootstrap=bool(value["bootstrap"]),
        max_features=value["max_features"],
        max_depth=value["max_depth"],
        min_samples_leaf=int(value["min_samples_leaf"]),
        min_samples_split=int(value["min_samples_split"]),
        max_leaf_nodes=value["max_leaf_nodes"],
        min_impurity_decrease=float(value["min_impurity_decrease"]),
        ccp_alpha=float(value["ccp_alpha"]),
        oob_score=bool(value["oob_score"]),
        n_jobs=int(value["n_jobs"]),
    )


def _train_wsaa(config: Mapping[str, Any], train, test) -> list[dict[str, Any]]:
    records = []
    tau = float(config["decision"]["tau"])
    specification = _forest_spec(config)
    for view in ("day", "aggregate"):
        method = f"wSAA-{view}"
        x_train = _day_or_aggregate(train["summary"], view)
        x_test = _day_or_aggregate(test["summary"], view)
        for seed in map(int, config["training"]["estimator_seeds"]):
            output = prediction_path(config, method, seed)
            if valid_prediction(output, len(test["demand"])):
                records.append({"method": method, "seed": seed, "reused": True})
                continue
            prediction, diagnostic = fit_predict_forest(
                x_train,
                train["demand"],
                x_test,
                tau=tau,
                seed=seed,
                specification=specification,
                prediction_threads=int(config["wsaa"]["prediction_threads"]),
            )
            save_numpy(output, prediction)
            records.append({"method": method, **diagnostic, "reused": False})
    return records


def _replay_allocations(config: Mapping[str, Any], train: Mapping[str, np.ndarray]):
    if "visible_allocations" in train:
        return train
    replay = generate_split(
        len(train["demand"]),
        int(config["dgp"]["train_seed"]),
        chunk_days=int(config["dgp"]["generation_chunk_days"]),
        bisection_steps=int(config["dgp"]["root_bisection_steps"]),
    )
    for name in ("summary", "tokens", "mask", "inventory", "demand", "demand_plus"):
        if name in train and not np.allclose(train[name], replay[name], rtol=0.0, atol=2e-7):
            raise RuntimeError(f"DGP replay failed for {name}; Flat labels cannot be reconstructed")
    return {**train, "visible_allocations": replay["visible_allocations"]}


def _train_flat(config: Mapping[str, Any], train, test, *, seed: int, device: torch.device) -> dict[str, Any]:
    method = "Flat-PTO"
    output = prediction_path(config, method, seed)
    checkpoint = _checkpoint_path(config, method, seed)
    if valid_prediction(output, len(test["demand"])) and checkpoint.is_file():
        return {"method": method, "seed": seed, "reused": True}
    train = _replay_allocations(config, train)
    settings = config["training"]
    tau = float(config["decision"]["tau"])
    _seed_everything(seed, bool(settings["deterministic"]))
    new_target = np.asarray(train["demand_plus"], dtype=np.float32)
    model = FlatPTO(
        3,
        3,
        float(config["models"]["pto_scale_floor"]),
        width=int(config["models"]["hidden_width"]),
        amount_cap_index=int(config["models"]["flat"]["amount_cap_index"]),
        amount_cap_offset=0.5,
        amount_cap_scale=5.5,
        initial_positive_rate=float(np.mean(train["visible_allocations"][train["mask"]] > 1e-8)),
        initial_new_location=float(np.mean(new_target)),
        initial_new_sigma=max(float(np.std(new_target)), 1e-4),
    ).to(device)
    optimizer = _optimizer(model, settings, pto=True)
    started = perf_counter()
    final_loss = math.nan
    for step, index in _batches(len(new_target), settings, seed):
        for group in optimizer.param_groups:
            group["lr"] = _learning_rate(step, settings, pto=True)
        optimizer.zero_grad(set_to_none=True)
        day = _torch(train["summary"][index, :3], device)
        tokens = _torch(train["tokens"][index], device)
        mask = _torch(train["mask"][index], device, dtype=torch.bool)
        logits, amount, location = model(day, tokens, mask)
        loss = flat_pto_loss(
            model,
            logits,
            amount,
            location,
            _torch(train["visible_allocations"][index], device, dtype=torch.float32),
            mask,
            _torch(new_target[index], device),
        )
        if not torch.isfinite(loss):
            raise RuntimeError(f"Nonfinite Flat-PTO loss, seed {seed}, step {step}")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), float(settings["gradient_clip"]))
        optimizer.step()
        final_loss = float(loss.detach().cpu())
    save_torch(
        checkpoint,
        {
            "protocol_version": PROTOCOL_VERSION,
            "config_fingerprint": config["_fingerprint"],
            "method": method,
            "seed": seed,
            "model_state": {key: value.detach().cpu() for key, value in model.state_dict().items()},
        },
    )
    probabilities, amounts, locations = [], [], []
    model.eval()
    batch = int(config["inference"]["prediction_batch_size"])
    with torch.inference_mode():
        for left in range(0, len(test["demand"]), batch):
            selected = slice(left, min(left + batch, len(test["demand"])))
            logits, amount, location = model(
                _torch(test["summary"][selected, :3], device),
                _torch(test["tokens"][selected], device),
                _torch(test["mask"][selected], device, dtype=torch.bool),
            )
            probabilities.append(torch.sigmoid(logits).cpu().numpy())
            amounts.append(amount.cpu().numpy())
            locations.append(location.cpu().numpy())
    probability = np.concatenate(probabilities)
    amount = np.concatenate(amounts)
    location = np.concatenate(locations)
    flat = config["models"]["flat"]
    prediction, convolution = flat_convolution_quantile(
        probability,
        amount,
        location,
        np.full(len(location), float(model.new_sigma.detach().cpu())),
        tau=tau,
        draws=int(flat["convolution_draws"]),
        seed=int(flat["convolution_seed"]),
        batch_size=int(flat["convolution_batch_size"]),
        device=device,
    )
    save_numpy(output, prediction)
    return {
        "method": method,
        "seed": seed,
        "final_loss": final_loss,
        "seconds": perf_counter() - started,
        "convolution": convolution,
        "reused": False,
    }


def run_train(
    config: Mapping[str, Any],
    *,
    device_override: str | None = None,
    dataset: SyntheticDataset | None = None,
) -> list[dict[str, Any]]:
    _ensure_plan(config)
    data = _dataset(config, dataset)
    device = _device(config, device_override)
    records = _train_linear(config, data.train, data.test)
    for seed in map(int, config["training"]["estimator_seeds"]):
        for method in (
            "E2E-NN-day",
            "E2E-NN-aggregate",
            "E2E-Set-all",
            "PTO-NN-day-Normal",
            "PTO-NN-aggregate-Normal",
            "PTO-Set-all-Normal",
            "PTO-NN-day-Lognormal",
            "PTO-NN-aggregate-Lognormal",
            "PTO-Set-all-Lognormal",
        ):
            records.append(
                _train_neural_method(
                    config,
                    data.train,
                    data.test,
                    method=method,
                    seed=seed,
                    device=device,
                )
            )
        records.append(_train_flat(config, data.train, data.test, seed=seed, device=device))
        if device.type == "cuda":
            torch.cuda.empty_cache()
    records.extend(_train_wsaa(config, data.train, data.test))
    save_json(
        paths(config).diagnostics / "training.json",
        {
            "complete": True,
            "protocol_version": PROTOCOL_VERSION,
            "config_fingerprint": config["_fingerprint"],
            "records": records,
        },
    )
    return records


def _prediction_matrix(config: Mapping[str, Any], method: str, days: int) -> np.ndarray:
    rows = [load_prediction(prediction_path(config, method, seed), days) for seed in _method_seeds(config, method)]
    return np.stack(rows)


def _save_npz(path: Path, payload: Mapping[str, np.ndarray]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp.npz")
    np.savez_compressed(temporary, **payload)
    temporary.replace(path)


def run_evaluate(config: Mapping[str, Any], *, dataset: SyntheticDataset | None = None) -> dict[str, Any]:
    _ensure_plan(config)
    data = _dataset(config, dataset)
    predictions = {method: _prediction_matrix(config, method, len(data.test["demand"])) for method in LEARNED_METHODS}
    evaluation = evaluate_predictions(
        predictions,
        data.test["demand"],
        data.test["inventory"],
        data.train["demand"],
        tau=float(config["decision"]["tau"]),
        target=float(config["decision"]["target_inventory"]),
    )
    summary = evaluation["summary"].set_index("method").loc[list(REPORT_METHODS)].reset_index()
    seed_metrics = evaluation["seed_metrics"]
    result_root = paths(config).results
    save_frame(result_root / "summary.csv", summary)
    save_frame(result_root / "seed_metrics.csv", seed_metrics)
    _save_npz(
        result_root / "daily_metrics.npz",
        {
            f"{method}__{metric}": np.asarray(value)
            for method, metrics in evaluation["daily"].items()
            for metric, value in metrics.items()
        },
    )
    comparisons = tuple(("E2E-Set-all", method) for method in LEARNED_METHODS if method != "E2E-Set-all")
    for block_days in map(int, config["inference"]["bootstrap_block_days"]):
        intervals, pairs = block_inference(
            evaluation,
            block_days=block_days,
            replicates=int(config["inference"]["bootstrap_replicates"]),
            seed=int(config["inference"]["bootstrap_seed"]) + block_days,
            comparisons=comparisons,
        )
        representation = block_inference(
            evaluation,
            block_days=block_days,
            replicates=int(config["inference"]["bootstrap_replicates"]),
            seed=int(config["inference"]["bootstrap_seed"]) + block_days,
            comparisons=REPRESENTATION_COMPARISONS,
        )[1]
        save_frame(result_root / f"block{block_days}_intervals.csv", intervals)
        save_frame(result_root / f"block{block_days}_main_tests.csv", pairs)
        save_frame(result_root / f"block{block_days}_representation_tests.csv", representation)
    endpoints = summary.set_index("method")["P"]
    if not math.isclose(float(endpoints["SAA"]), 0.0, abs_tol=1e-12) or not math.isclose(
        float(endpoints["Perfect"]), 1.0, abs_tol=1e-12
    ):
        raise RuntimeError("SAA/Perfect P endpoints failed")
    complete = {
        "complete": True,
        "protocol_version": PROTOCOL_VERSION,
        "config_fingerprint": config["_fingerprint"],
        "data_identity": data.identity,
        "methods": list(REPORT_METHODS),
        "rows": len(summary),
        "prediction_files": sum(len(_method_seeds(config, method)) for method in LEARNED_METHODS),
        "saa_p": float(endpoints["SAA"]),
        "perfect_p": float(endpoints["Perfect"]),
        "training_source": "native",
    }
    if not config.get("_smoke") and (complete["rows"] != 20 or complete["prediction_files"] != 66):
        raise RuntimeError("Formal synthetic result contract is not 20 rows / 66 predictions")
    save_json(result_root / "complete.json", complete)
    return complete


def status(config: Mapping[str, Any]) -> dict[str, Any]:
    data_root = Path(config["data_root"])
    sizes: dict[str, int | None] = {}
    for name, expected, _ in _split_spec(config):
        path = data_root / f"{name}.npz"
        if not path.is_file():
            sizes[name] = None
            continue
        try:
            from ..dgp import load_split

            arrays, _ = load_split(path)
            sizes[name] = int(len(arrays["demand"]))
        except (OSError, ValueError):
            sizes[name] = -1
        if sizes[name] not in (None, expected):
            sizes[name] = -1
    test_days = sizes.get("test") if isinstance(sizes.get("test"), int) else None
    expected_files = sum(len(_method_seeds(config, method)) for method in LEARNED_METHODS)
    valid = 0
    if test_days and test_days > 0:
        valid = sum(
            valid_prediction(prediction_path(config, method, seed), test_days)
            for method in LEARNED_METHODS
            for seed in _method_seeds(config, method)
        )
    complete_path = paths(config).results / "complete.json"
    return {
        "protocol_version": PROTOCOL_VERSION,
        "config_fingerprint": config["_fingerprint"],
        "data_days": sizes,
        "expected_prediction_files": expected_files,
        "valid_prediction_files": int(valid),
        "predictions_complete": valid == expected_files,
        "evaluation_complete": complete_path.is_file(),
        "methods": list(REPORT_METHODS),
    }


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("generate", "train", "evaluate", "all", "status"))
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--device", choices=("cuda", "cpu"))
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args(argv)
    config = load_config(args.config, smoke=args.smoke)
    if args.stage == "generate":
        result = run_generate(config)
    elif args.stage == "train":
        result = run_train(config, device_override=args.device)
    elif args.stage == "evaluate":
        result = run_evaluate(config)
    elif args.stage == "all":
        run_generate(config)
        run_train(config, device_override=args.device)
        result = run_evaluate(config)
    else:
        result = status(config)
    if isinstance(result, list):
        result = {"completed_records": len(result), **status(config)}
    print(yaml.safe_dump(result, sort_keys=False, allow_unicode=True).strip())


__all__ = [
    "DETERMINISTIC_METHODS",
    "LEARNED_METHODS",
    "REPORT_METHODS",
    "build_plan",
    "load_config",
    "main",
    "paths",
    "prediction_path",
    "run_evaluate",
    "run_generate",
    "run_train",
    "status",
]
