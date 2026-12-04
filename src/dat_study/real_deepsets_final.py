"""Final scratch-only real-data comparison and information experiment.

The protocol mirrors the registered synthetic-study logic while operating
only on the immutable 2013--2018/2019 real fold.  Historical DAT,
pretraining, validation selection, and pooling selection are deliberately not
part of this runner.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import math
import os
from pathlib import Path
import random
from time import perf_counter
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.linear_model import QuantileRegressor as LinearQuantileRegressor
import torch
import yaml

from .real_deepsets_flat import flat_convolution_quantile
from .real_deepsets_data import RealExperimentArrays, load_real_experiment_data
from .real_deepsets_models import (
    build_pto_model,
    build_qr_model,
    parameter_count,
    pinball_loss,
    pto_nll,
    pto_quantile,
)
from .real_deepsets_metrics import DAILY_METRICS, evaluate_methods, holm_adjust_pvalues
from .real_deepsets_wsaa import (
    ForestSpecification,
    fit_predict_neighborhood_wsaa,
    fit_predict_wsaa,
)


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = ROOT / "configs" / "real_deepsets_final.yaml"
PROTOCOL_VERSION = "real_deepsets_final_v1"

P1_METHODS = (
    "E2E-L",
    "E2E-NN",
    "E2E-Set",
    "wSAA-kNN",
    "wSAA-Kernel",
    "wSAA-RF",
    "PTO-L-Normal",
    "PTO-NN-Normal",
    "PTO-Set-Normal",
    "PTO-L-Lognormal",
    "PTO-NN-Lognormal",
    "PTO-Set-Lognormal",
    "Flat-PTO",
)
P3_METHODS = ("P3-L0", "P3-L1", "P3-L2", "E2E-Set")
DETERMINISTIC_METHODS = frozenset(
    {
        "E2E-L",
        "wSAA-kNN",
        "wSAA-Kernel",
        "PTO-L-Normal",
        "PTO-L-Lognormal",
    }
)


def _resolve(path: str | Path) -> Path:
    value = Path(path)
    return value.resolve() if value.is_absolute() else (ROOT / value).resolve()


def _canonical_hash(value: Mapping[str, Any]) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def load_config(path: str | Path = DEFAULT_CONFIG) -> dict[str, Any]:
    source = _resolve(path)
    config = yaml.safe_load(source.read_text(encoding="utf-8"))
    if not isinstance(config, dict) or int(config.get("schema_version", -1)) != 1:
        raise ValueError("Unsupported real experiment configuration")
    if str(config.get("study_name")) != PROTOCOL_VERSION:
        raise ValueError("Real experiment protocol name is not frozen")
    data = config["data"]
    if (
        str(data["train_start"]) != "2013-01-18"
        or str(data["train_end"]) != "2018-12-28"
        or str(data["test_start"]) != "2019-01-01"
        or str(data["test_end"]) != "2019-12-28"
        or str(data["source_test_role"]) != "validation"
    ):
        raise ValueError("Real experiment requires the frozen 2013--2018/2019 split")
    training = config["training"]
    seeds = list(map(int, training["estimator_seeds"]))
    if len(seeds) != 5 or len(set(seeds)) != 5:
        raise ValueError("Real experiment requires five distinct estimator seeds")
    if int(training["batch_size"]) != 64 or int(training["steps"]) != 800:
        raise ValueError("Real experiment is frozen to batch 64 and 800 optimizer steps")
    if config["models"].get("pooling") != "mean" or int(config["models"]["hidden_width"]) != 32:
        raise ValueError("Real experiment requires width-32 mean-pooling models")
    if not math.isclose(float(config["decision"]["tau"]), 0.9):
        raise ValueError("Real experiment is frozen at tau=0.9")
    if not math.isclose(float(config["decision"]["target_inventory"]), 280.0):
        raise ValueError("Real experiment is frozen at target inventory 280")
    config["_config_path"] = str(source)
    payload = {key: value for key, value in config.items() if not key.startswith("_")}
    config["_fingerprint"] = _canonical_hash(payload)
    return config


def _root(config: Mapping[str, Any]) -> Path:
    return _resolve(config["output_root"])


def _atomic_json(path: Path, value: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(
        json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def _atomic_numpy(path: Path, value: np.ndarray) -> None:
    array = np.asarray(value, dtype=np.float32).reshape(-1)
    if not len(array) or not np.isfinite(array).all():
        raise ValueError(f"Prediction for {path.parent.name} is empty or non-finite")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with temporary.open("wb") as handle:
        np.save(handle, array, allow_pickle=False)
    temporary.replace(path)


def _atomic_torch(path: Path, value: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    torch.save(dict(value), temporary)
    temporary.replace(path)


def _prediction_path(config: Mapping[str, Any], method: str, seed: int | None) -> Path:
    name = "prediction.npy" if seed is None else f"{int(seed)}.npy"
    return _root(config) / "predictions" / method / name


def _checkpoint_path(config: Mapping[str, Any], method: str, seed: int) -> Path:
    return _root(config) / "checkpoints" / method / f"{int(seed)}.pt"


def _valid_prediction(path: Path, days: int) -> bool:
    if not path.exists():
        return False
    try:
        values = np.load(path, allow_pickle=False)
    except (OSError, ValueError):
        return False
    return values.shape == (int(days),) and np.isfinite(values).all()


def _load_data(config: Mapping[str, Any]) -> RealExperimentArrays:
    data = config["data"]
    return load_real_experiment_data(
        _resolve(data["processed_root"]),
        source_test_role=str(data["source_test_role"]),
        test_start=str(data["test_start"]),
        test_end=str(data["test_end"]),
    )


def run_prepare(config: Mapping[str, Any], arrays: RealExperimentArrays | None = None) -> dict[str, Any]:
    data = _load_data(config) if arrays is None else arrays
    plan = {
        "protocol_version": PROTOCOL_VERSION,
        "config_fingerprint": config["_fingerprint"],
        "data_identity": data.data_identity,
        "processed_root": data.processed_root,
        "privacy": "local read-only processed artifacts; no row export",
        "split": {
            "train": [str(config["data"]["train_start"]), str(config["data"]["train_end"])],
            "test": [str(config["data"]["test_start"]), str(config["data"]["test_end"])],
            "validation": None,
        },
        "rows": {
            "train_days": len(data.train.demand),
            "test_days": len(data.test.demand),
            "train_patients": int(data.train.patient_mask.sum()),
            "test_patients": int(data.test.patient_mask.sum()),
        },
        "features": {name: list(values) for name, values in data.feature_names.items()},
        "p1_methods": list(P1_METHODS),
        "p3_methods": list(P3_METHODS),
        "pooling": "mean (selected only in the controlled diagnostic experiment)",
        "pretraining": False,
        "hyperparameters": {
            "batch_size": int(config["training"]["batch_size"]),
            "steps": int(config["training"]["steps"]),
            "seeds": list(map(int, config["training"]["estimator_seeds"])),
            "tau": float(config["decision"]["tau"]),
            "target_inventory": float(config["decision"]["target_inventory"]),
        },
    }
    _atomic_json(_root(config) / "plan.json", plan)
    return plan


def _seed_torch(seed: int, deterministic: bool) -> None:
    random.seed(int(seed))
    np.random.seed(int(seed) % (2**32))
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    torch.use_deterministic_algorithms(bool(deterministic))
    torch.backends.cudnn.benchmark = False


def _device(config: Mapping[str, Any], override: str | None = None) -> torch.device:
    name = str(override or config["training"]["device"])
    if name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is required by the formal real experiment")
    return torch.device(name)


def _tensor_split(split, device: torch.device) -> dict[str, torch.Tensor]:
    return {
        "tabular": torch.as_tensor(split.x_tilde, dtype=torch.float32, device=device),
        "day": torch.as_tensor(split.x, dtype=torch.float32, device=device),
        "aggregate": torch.as_tensor(split.summaries, dtype=torch.float32, device=device),
        "tokens": torch.as_tensor(split.patient_tokens, dtype=torch.float32, device=device),
        "mask": torch.as_tensor(split.patient_mask, dtype=torch.bool, device=device),
        "patient_labels": torch.as_tensor(split.patient_labels, dtype=torch.float32, device=device),
        "patient_label_observed": torch.as_tensor(
            split.patient_label_observed, dtype=torch.bool, device=device
        ),
        "demand": torch.as_tensor(split.demand, dtype=torch.float32, device=device),
        "demand_new": torch.as_tensor(split.demand_new, dtype=torch.float32, device=device),
    }


def _optimizer(model: torch.nn.Module, settings: Mapping[str, Any], peak_lr: float):
    decay, no_decay = [], []
    for parameter in model.parameters():
        (decay if parameter.ndim >= 2 else no_decay).append(parameter)
    return torch.optim.AdamW(
        [
            {"params": decay, "weight_decay": float(settings["weight_decay"])},
            {"params": no_decay, "weight_decay": 0.0},
        ],
        lr=float(peak_lr),
        betas=tuple(map(float, settings["adam_betas"])),
        eps=float(settings["adam_epsilon"]),
    )


def _learning_rate(step: int, settings: Mapping[str, Any], *, pto: bool) -> float:
    peak = float(settings["pto_learning_rate"] if pto else settings["qr_learning_rate"])
    minimum = float(settings["pto_minimum_lr"] if pto else settings["qr_minimum_lr"])
    start = float(settings["warmup_start_lr"])
    warmup, total = int(settings["warmup_steps"]), int(settings["steps"])
    position = int(step) + 1
    if warmup and position <= warmup:
        return start + (peak - start) * position / warmup
    progress = (position - warmup) / max(1, total - warmup)
    progress = min(max(progress, 0.0), 1.0)
    return minimum + 0.5 * (peak - minimum) * (1.0 + math.cos(math.pi * progress))


def _batch_indices(samples: int, settings: Mapping[str, Any], seed: int, device: torch.device):
    batch_size, total = int(settings["batch_size"]), int(settings["steps"])
    generator = torch.Generator(device=device).manual_seed(int(seed) + 314159)
    emitted = 0
    while emitted < total:
        permutation = torch.randperm(samples, generator=generator, device=device)
        for left in range(0, samples, batch_size):
            index = permutation[left : left + batch_size]
            if len(index) < batch_size:
                continue
            yield emitted, index
            emitted += 1
            if emitted >= total:
                return


def _forward(model, data: Mapping[str, torch.Tensor], index, kind: str):
    if kind == "nn":
        return model(data["tabular"][index])
    return model(
        data["day"][index],
        data["tokens"][index],
        data["mask"][index],
        data["aggregate"][index],
    )


def _predict_neural(
    model,
    data: Mapping[str, torch.Tensor],
    *,
    kind: str,
    family: str | None,
    tau: float,
    batch_size: int,
) -> np.ndarray:
    model.eval()
    output = []
    with torch.inference_mode():
        for left in range(0, len(data["demand"]), int(batch_size)):
            selected = slice(left, min(left + int(batch_size), len(data["demand"])))
            raw = _forward(model, data, selected, kind)
            if family is not None:
                raw = pto_quantile(model, raw, tau).squeeze(1)
            output.append(raw.detach().cpu())
    return torch.cat(output).numpy().astype(np.float32, copy=False)


def _fit_neural_one(
    config: Mapping[str, Any],
    train: Mapping[str, torch.Tensor],
    test: Mapping[str, torch.Tensor],
    *,
    method: str,
    seed: int,
    kind: str,
    family: str | None = None,
    information: str = "L3",
) -> dict[str, Any]:
    output = _prediction_path(config, method, seed)
    checkpoint = _checkpoint_path(config, method, seed)
    if _valid_prediction(output, len(test["demand"])) and checkpoint.exists():
        return {"method": method, "seed": int(seed), "reused": True}
    settings = config["training"]
    tau = float(config["decision"]["tau"])
    _seed_torch(seed, bool(settings["deterministic"]))
    if family is None:
        initial = float(np.quantile(train["demand"].detach().cpu().numpy(), tau, method="higher"))
        model = build_qr_model(kind, information=information, initial_quantile=initial)
    else:
        transformed = train["demand"] if family == "normal" else torch.log1p(train["demand"])
        model = build_pto_model(
            kind,
            family,
            float(config["models"]["pto_scale_floor"]),
            information=information,
            initial_location=float(transformed.mean().item()),
            initial_sigma=max(
                float(transformed.std(unbiased=False).item()),
                float(config["models"]["pto_scale_floor"]),
            ),
        )
    model.to(train["demand"].device)
    optimizer = _optimizer(
        model,
        settings,
        float(settings["pto_learning_rate"] if family else settings["qr_learning_rate"]),
    )
    started, final_loss = perf_counter(), math.nan
    model.train()
    for step, index in _batch_indices(len(train["demand"]), settings, seed, train["demand"].device):
        for group in optimizer.param_groups:
            group["lr"] = _learning_rate(step, settings, pto=family is not None)
        optimizer.zero_grad(set_to_none=True)
        raw = _forward(model, train, index, kind)
        loss = (
            pinball_loss(raw, train["demand"][index], tau)
            if family is None
            else pto_nll(model, raw, train["demand"][index])
        )
        if not torch.isfinite(loss):
            raise RuntimeError(f"Non-finite loss for {method} seed {seed} at step {step}")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), float(settings["gradient_clip"]))
        optimizer.step()
        final_loss = float(loss.detach().cpu())
    prediction = _predict_neural(
        model,
        test,
        kind=kind,
        family=family,
        tau=tau,
        batch_size=int(config["inference"]["prediction_batch_size"]),
    )
    _atomic_numpy(output, prediction)
    _atomic_torch(
        checkpoint,
        {
            "protocol_version": PROTOCOL_VERSION,
            "config_fingerprint": config["_fingerprint"],
            "method": method,
            "seed": int(seed),
            "kind": kind,
            "family": family,
            "information": information,
            "parameter_count": parameter_count(model),
            "model_state": {name: value.detach().cpu() for name, value in model.state_dict().items()},
        },
    )
    return {
        "method": method,
        "seed": int(seed),
        "family": family,
        "information": information,
        "parameter_count": parameter_count(model),
        "final_loss": final_loss,
        "seconds": perf_counter() - started,
    }


def _fit_linear_quantile(x_train, target, x_test, tau):
    model = LinearQuantileRegressor(
        quantile=float(tau),
        alpha=0.0,
        fit_intercept=True,
        solver="highs-ipm",
        solver_options={
            "primal_feasibility_tolerance": 1e-8,
            "dual_feasibility_tolerance": 1e-8,
            "ipm_optimality_tolerance": 1e-8,
            "maxiter": 10_000,
        },
    )
    model.fit(np.asarray(x_train, dtype=np.float64), np.asarray(target, dtype=np.float64))
    return model.predict(np.asarray(x_test, dtype=np.float64)), model


def _linear_design(features: np.ndarray) -> np.ndarray:
    matrix = np.asarray(features, dtype=np.float64)
    return np.column_stack((np.ones(len(matrix), dtype=np.float64), matrix))


def _fit_linear_pto(x_train, target, x_test, tau, family: str):
    transformed = np.asarray(target, dtype=np.float64)
    if family == "lognormal":
        transformed = np.log1p(transformed)
    train_design, test_design = _linear_design(x_train), _linear_design(x_test)
    coefficient, *_ = np.linalg.lstsq(train_design, transformed, rcond=None)
    residual = transformed - train_design @ coefficient
    sigma = max(float(np.sqrt(np.mean(residual**2))), 1e-4)
    quantile = test_design @ coefficient + sigma * float(norm.ppf(tau))
    return (np.expm1(quantile) if family == "lognormal" else quantile), coefficient, sigma


def run_linear(config: Mapping[str, Any], arrays: RealExperimentArrays) -> list[dict[str, Any]]:
    tau = float(config["decision"]["tau"])
    records: list[dict[str, Any]] = []
    output = _prediction_path(config, "E2E-L", None)
    if not _valid_prediction(output, len(arrays.test.demand)):
        started = perf_counter()
        prediction, model = _fit_linear_quantile(
            arrays.train.x_tilde, arrays.train.demand, arrays.test.x_tilde, tau
        )
        _atomic_numpy(output, prediction)
        records.append(
            {
                "method": "E2E-L",
                "seconds": perf_counter() - started,
                "iterations": int(model.n_iter_),
                "intercept": float(model.intercept_),
                "coefficient": np.asarray(model.coef_, dtype=float).tolist(),
            }
        )
    for family in ("normal", "lognormal"):
        method = f"PTO-L-{family.title()}"
        output = _prediction_path(config, method, None)
        if _valid_prediction(output, len(arrays.test.demand)):
            continue
        started = perf_counter()
        prediction, coefficient, sigma = _fit_linear_pto(
            arrays.train.x_tilde,
            arrays.train.demand,
            arrays.test.x_tilde,
            tau,
            family,
        )
        _atomic_numpy(output, prediction)
        records.append(
            {
                "method": method,
                "seconds": perf_counter() - started,
                "coefficient": np.asarray(coefficient, dtype=float).tolist(),
                "sigma": float(sigma),
            }
        )
    _atomic_json(
        _root(config) / "diagnostics" / "linear.json",
        {"complete": True, "records": records},
    )
    return records


def run_neighborhood_wsaa(
    config: Mapping[str, Any], arrays: RealExperimentArrays
) -> list[dict[str, Any]]:
    knn_path = _prediction_path(config, "wSAA-kNN", None)
    kernel_path = _prediction_path(config, "wSAA-Kernel", None)
    if _valid_prediction(knn_path, len(arrays.test.demand)) and _valid_prediction(
        kernel_path, len(arrays.test.demand)
    ):
        return []
    settings = config["wsaa"]["neighborhood"]
    predictions, diagnostics = fit_predict_neighborhood_wsaa(
        arrays.train.x_tilde,
        arrays.train.demand,
        arrays.test.x_tilde,
        tau=float(config["decision"]["tau"]),
        k=None,
        query_batch_size=int(settings["query_batch_size"]),
        n_jobs=int(settings["n_jobs"]),
    )
    _atomic_numpy(knn_path, predictions["knn"])
    _atomic_numpy(kernel_path, predictions["kernel"])
    record = {"method": "wSAA-Neighborhood", **diagnostics}
    _atomic_json(
        _root(config) / "diagnostics" / "wsaa_neighborhood.json",
        {"complete": True, **record},
    )
    return [record]


def _forest_spec(config: Mapping[str, Any]) -> ForestSpecification:
    values = config["wsaa"]["rf"]
    return ForestSpecification(
        n_estimators=int(values["n_estimators"]),
        criterion=str(values["criterion"]),
        bootstrap=bool(values["bootstrap"]),
        max_features=int(values["max_features"]),
        max_depth=None if values["max_depth"] is None else int(values["max_depth"]),
        min_samples_leaf=int(values["min_samples_leaf"]),
        min_samples_split=int(values["min_samples_split"]),
        max_leaf_nodes=None if values["max_leaf_nodes"] is None else int(values["max_leaf_nodes"]),
        min_impurity_decrease=float(values["min_impurity_decrease"]),
        ccp_alpha=float(values["ccp_alpha"]),
        oob_score=bool(values["oob_score"]),
        n_jobs=int(values["n_jobs"]),
    )


def run_rf(config: Mapping[str, Any], arrays: RealExperimentArrays) -> list[dict[str, Any]]:
    records = []
    rf = config["wsaa"]["rf"]
    for seed in map(int, config["training"]["estimator_seeds"]):
        output = _prediction_path(config, "wSAA-RF", seed)
        if _valid_prediction(output, len(arrays.test.demand)):
            continue
        prediction, diagnostics = fit_predict_wsaa(
            arrays.train.x_tilde,
            arrays.train.demand,
            arrays.test.x_tilde,
            tau=float(config["decision"]["tau"]),
            seed=seed,
            specification=_forest_spec(config),
            prediction_threads=int(rf["prediction_threads"]),
        )
        _atomic_numpy(output, prediction)
        records.append({"method": "wSAA-RF", **diagnostics})
    _atomic_json(
        _root(config) / "diagnostics" / "wsaa_rf.json",
        {"complete": True, "records": records},
    )
    return records


def run_neural_p1(
    config: Mapping[str, Any],
    arrays: RealExperimentArrays,
    *,
    device_override: str | None = None,
) -> list[dict[str, Any]]:
    device = _device(config, device_override)
    train, test = _tensor_split(arrays.train, device), _tensor_split(arrays.test, device)
    records = []
    for seed in map(int, config["training"]["estimator_seeds"]):
        records.append(
            _fit_neural_one(
                config, train, test, method="E2E-NN", seed=seed, kind="nn"
            )
        )
        records.append(
            _fit_neural_one(
                config, train, test, method="E2E-Set", seed=seed, kind="set"
            )
        )
        for family in ("normal", "lognormal"):
            title = family.title()
            records.append(
                _fit_neural_one(
                    config,
                    train,
                    test,
                    method=f"PTO-NN-{title}",
                    seed=seed,
                    kind="nn",
                    family=family,
                )
            )
            records.append(
                _fit_neural_one(
                    config,
                    train,
                    test,
                    method=f"PTO-Set-{title}",
                    seed=seed,
                    kind="set",
                    family=family,
                )
            )
    _atomic_json(
        _root(config) / "diagnostics" / "neural_p1.json",
        {"complete": True, "records": records},
    )
    return records


def run_flat(
    config: Mapping[str, Any],
    arrays: RealExperimentArrays,
    *,
    device_override: str | None = None,
) -> list[dict[str, Any]]:
    """Fit Flat-PTO once its real-data model contract is available."""

    try:
        from .real_deepsets_models import FlatPTO, flat_pto_components, flat_pto_loss
    except ImportError as error:  # pragma: no cover - removed when model lands
        raise RuntimeError("Real Flat-PTO model implementation is unavailable") from error
    device = _device(config, device_override)
    train, test = _tensor_split(arrays.train, device), _tensor_split(arrays.test, device)
    settings, flat = config["training"], config["models"]["flat"]
    records = []
    for seed in map(int, settings["estimator_seeds"]):
        output = _prediction_path(config, "Flat-PTO", seed)
        checkpoint = _checkpoint_path(config, "Flat-PTO", seed)
        if _valid_prediction(output, len(arrays.test.demand)) and checkpoint.exists():
            records.append({"method": "Flat-PTO", "seed": seed, "reused": True})
            continue
        _seed_torch(seed, bool(settings["deterministic"]))
        model = FlatPTO(
            float(config["models"]["pto_scale_floor"]),
            initial_new_location=float(train["demand_new"].mean().item()),
            initial_new_sigma=max(
                float(train["demand_new"].std(unbiased=False).item()),
                float(config["models"]["pto_scale_floor"]),
            ),
        ).to(device)
        optimizer = _optimizer(model, settings, float(settings["pto_learning_rate"]))
        started, final_loss = perf_counter(), math.nan
        model.train()
        for step, index in _batch_indices(len(train["demand"]), settings, seed, device):
            for group in optimizer.param_groups:
                group["lr"] = _learning_rate(step, settings, pto=True)
            optimizer.zero_grad(set_to_none=True)
            outputs = model(
                train["day"][index], train["tokens"][index], train["mask"][index]
            )
            loss = flat_pto_loss(
                model,
                *outputs,
                train["patient_labels"][index],
                train["mask"][index] & train["patient_label_observed"][index],
                train["demand_new"][index],
            )
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite Flat-PTO loss at seed {seed}, step {step}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), float(settings["gradient_clip"]))
            optimizer.step()
            final_loss = float(loss.detach().cpu())
        model.eval()
        probability_parts, amount_parts, location_parts = [], [], []
        with torch.inference_mode():
            batch = int(config["inference"]["prediction_batch_size"])
            for left in range(0, len(test["demand"]), batch):
                selected = slice(left, min(left + batch, len(test["demand"])))
                logits, log_amount, location = model(
                    test["day"][selected], test["tokens"][selected], test["mask"][selected]
                )
                probability, amount, location, _ = flat_pto_components(
                    model, logits, log_amount, location, test["mask"][selected]
                )
                probability_parts.append(probability.cpu())
                amount_parts.append(amount.cpu())
                location_parts.append(location.cpu())
        probabilities = torch.cat(probability_parts).numpy()
        amounts = torch.cat(amount_parts).numpy()
        locations = torch.cat(location_parts).numpy()
        scales = np.full(len(locations), float(model.new_sigma.detach().cpu()), dtype=np.float32)
        prediction, convolution = flat_convolution_quantile(
            probabilities,
            amounts,
            locations,
            scales,
            tau=float(config["decision"]["tau"]),
            draws=int(flat["convolution_draws"]),
            seed=int(flat["convolution_seed"]),
            batch_size=int(flat["convolution_batch_size"]),
            device=device,
        )
        _atomic_numpy(output, prediction)
        _atomic_torch(
            checkpoint,
            {
                "protocol_version": PROTOCOL_VERSION,
                "config_fingerprint": config["_fingerprint"],
                "method": "Flat-PTO",
                "seed": seed,
                "parameter_count": parameter_count(model),
                "model_state": {name: value.detach().cpu() for name, value in model.state_dict().items()},
            },
        )
        records.append(
            {
                "method": "Flat-PTO",
                "seed": seed,
                "parameter_count": parameter_count(model),
                "final_loss": final_loss,
                "seconds": perf_counter() - started,
                "convolution": convolution,
            }
        )
    _atomic_json(
        _root(config) / "diagnostics" / "flat_pto.json",
        {"complete": True, "records": records},
    )
    return records


def run_p3(
    config: Mapping[str, Any],
    arrays: RealExperimentArrays,
    *,
    device_override: str | None = None,
) -> list[dict[str, Any]]:
    device = _device(config, device_override)
    train, test = _tensor_split(arrays.train, device), _tensor_split(arrays.test, device)
    records = []
    for seed in map(int, config["training"]["estimator_seeds"]):
        # L3 is the main E2E-Set.  Fitting it here as well makes the P3 stage
        # standalone; an existing P1 artifact is reused without retraining.
        records.append(
            _fit_neural_one(
                config,
                train,
                test,
                method="E2E-Set",
                seed=seed,
                kind="set",
                information="L3",
            )
        )
        for level in ("L0", "L1", "L2"):
            records.append(
                _fit_neural_one(
                    config,
                    train,
                    test,
                    method=f"P3-{level}",
                    seed=seed,
                    kind="set",
                    information=level,
                )
            )
    _atomic_json(
        _root(config) / "diagnostics" / "p3.json",
        {"complete": True, "records": records, "l3_reused_from": "E2E-Set"},
    )
    return records


def _method_seeds(config: Mapping[str, Any], method: str) -> tuple[int | None, ...]:
    if method in DETERMINISTIC_METHODS:
        return (None,)
    return tuple(map(int, config["training"]["estimator_seeds"]))


def _prediction_matrix(config: Mapping[str, Any], method: str, days: int) -> np.ndarray:
    rows = []
    for seed in _method_seeds(config, method):
        path = _prediction_path(config, method, seed)
        if not _valid_prediction(path, days):
            raise RuntimeError(f"Missing valid prediction for {method}, seed={seed}")
        rows.append(np.load(path, allow_pickle=False))
    return np.stack(rows)


def _block_indices(days: int, block: int, replicates: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(int(seed))
    blocks = math.ceil(days / block)
    starts = rng.integers(0, days, size=(replicates, blocks))
    offsets = np.arange(block)
    return ((starts[..., None] + offsets) % days).reshape(replicates, -1)[:, :days]


def _p_value(draws: np.ndarray) -> float:
    values = np.asarray(draws, dtype=float)
    below = (np.count_nonzero(values <= 0.0) + 1) / (len(values) + 1)
    above = (np.count_nonzero(values >= 0.0) + 1) / (len(values) + 1)
    return float(min(1.0, 2.0 * min(below, above)))


def _block_inference(
    evaluation: Mapping[str, Any],
    *,
    block_days: int,
    replicates: int,
    seed: int,
    comparisons: Sequence[tuple[str, str]],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    daily = evaluation["daily"]
    days = len(next(iter(daily.values()))["MeanCost"])
    indices = _block_indices(days, int(block_days), int(replicates), int(seed))
    intervals = []
    for method, metrics in daily.items():
        for metric in (*DAILY_METRICS, "P_Perfect"):
            if metric == "P_Perfect":
                saa = np.asarray(daily["SAA"]["MeanCost"])[indices].mean(axis=1)
                perfect = np.asarray(daily["PerfectForesight"]["MeanCost"])[indices].mean(axis=1)
                method_cost = np.asarray(metrics["MeanCost"])[indices].mean(axis=1)
                denominator = saa - perfect
                draws = np.divide(
                    saa - method_cost,
                    denominator,
                    out=np.full_like(denominator, np.nan),
                    where=denominator > 1e-12,
                )
                estimate = float(
                    evaluation["summary"].set_index("method").loc[method, "P_Perfect"]
                )
            else:
                draws = np.asarray(metrics[metric])[indices].mean(axis=1)
                estimate = float(np.asarray(metrics[metric]).mean())
            finite = draws[np.isfinite(draws)]
            left, right = (np.quantile(finite, [0.025, 0.975]) if len(finite) else (np.nan, np.nan))
            intervals.append(
                {
                    "method": method,
                    "metric": metric,
                    "estimate": estimate,
                    "bootstrap_se": float(finite.std(ddof=1)) if len(finite) > 1 else 0.0,
                    "ci_2.5": float(left),
                    "ci_97.5": float(right),
                    "block_days": int(block_days),
                    "replicates": int(replicates),
                }
            )
    rows = []
    for candidate, reference in comparisons:
        paired = np.asarray(daily[candidate]["MeanCost"]) - np.asarray(
            daily[reference]["MeanCost"]
        )
        draws = paired[indices].mean(axis=1)
        left, right = np.quantile(draws, [0.025, 0.975])
        rows.append(
            {
                "candidate": candidate,
                "reference": reference,
                "metric": "MeanCost",
                "difference": float(paired.mean()),
                "better_if": "negative",
                "bootstrap_se": float(draws.std(ddof=1)),
                "ci_2.5": float(left),
                "ci_97.5": float(right),
                "p_value": _p_value(draws),
                "block_days": int(block_days),
                "replicates": int(replicates),
            }
        )
    if rows:
        adjusted = holm_adjust_pvalues([row["p_value"] for row in rows])
        for row, value in zip(rows, adjusted, strict=True):
            row["p_value_holm"] = float(value)
    return pd.DataFrame(intervals), pd.DataFrame(rows)


def _evaluate_panel(
    config: Mapping[str, Any],
    arrays: RealExperimentArrays,
    *,
    panel: str,
    methods: Sequence[str],
    comparisons: Sequence[tuple[str, str]],
) -> pd.DataFrame:
    predictions = {
        method: _prediction_matrix(config, method, len(arrays.test.demand)) for method in methods
    }
    evaluation = evaluate_methods(
        predictions,
        arrays.test.demand,
        arrays.test.inventory,
        arrays.train.demand,
        tau=float(config["decision"]["tau"]),
        target=float(config["decision"]["target_inventory"]),
    )
    result_root = _root(config) / "results"
    result_root.mkdir(parents=True, exist_ok=True)
    order = [*methods, "SAA", "PerfectForesight"]
    summary = evaluation["summary"].set_index("method").loc[order].reset_index()
    summary.to_csv(result_root / f"{panel}_summary.csv", index=False)
    evaluation["seed_metrics"].to_csv(result_root / f"{panel}_seed_metrics.csv", index=False)
    for offset, block in enumerate(map(int, config["inference"]["bootstrap_block_days"])):
        intervals, pairs = _block_inference(
            evaluation,
            block_days=block,
            replicates=int(config["inference"]["bootstrap_replicates"]),
            seed=int(config["inference"]["bootstrap_seed"]) + offset,
            comparisons=comparisons,
        )
        intervals.to_csv(result_root / f"{panel}_block{block}_intervals.csv", index=False)
        pairs.to_csv(result_root / f"{panel}_block{block}_pairwise.csv", index=False)
    return summary


def run_evaluate(config: Mapping[str, Any], arrays: RealExperimentArrays) -> dict[str, Any]:
    p1_comparisons = [("E2E-Set", method) for method in P1_METHODS if method != "E2E-Set"]
    p3_comparisons = [
        ("P3-L1", "P3-L0"),
        ("P3-L2", "P3-L1"),
        ("E2E-Set", "P3-L2"),
    ]
    p1 = _evaluate_panel(
        config,
        arrays,
        panel="p1",
        methods=P1_METHODS,
        comparisons=p1_comparisons,
    )
    p3 = _evaluate_panel(
        config,
        arrays,
        panel="p3",
        methods=P3_METHODS,
        comparisons=p3_comparisons,
    )
    p1_implementable = p1[p1["method"].isin(P1_METHODS)]
    p3_implementable = p3[p3["method"].isin(P3_METHODS)]
    complete = {
        "complete": True,
        "protocol_version": PROTOCOL_VERSION,
        "config_fingerprint": config["_fingerprint"],
        "p1_winner": str(p1_implementable.sort_values("MeanCost").iloc[0].method),
        "p3_best": str(p3_implementable.sort_values("MeanCost").iloc[0].method),
        "pooling": "mean",
        "pretraining": False,
        "validation": False,
    }
    _atomic_json(_root(config) / "results" / "complete.json", complete)
    return complete


def run_cpu_p1(config: Mapping[str, Any], arrays: RealExperimentArrays) -> list[dict[str, Any]]:
    records = []
    records.extend(run_linear(config, arrays))
    records.extend(run_neighborhood_wsaa(config, arrays))
    records.extend(run_rf(config, arrays))
    return records


def run_gpu_p1(
    config: Mapping[str, Any],
    arrays: RealExperimentArrays,
    *,
    device_override: str | None = None,
) -> list[dict[str, Any]]:
    records = run_neural_p1(config, arrays, device_override=device_override)
    records.extend(run_flat(config, arrays, device_override=device_override))
    return records


def run_all(
    config: Mapping[str, Any],
    *,
    device_override: str | None = None,
) -> dict[str, Any]:
    arrays = _load_data(config)
    run_prepare(config, arrays)
    # CPU estimators and the GPU neural sequence are independent and share only
    # immutable numpy arrays.  Each branch writes disjoint artifact paths.
    with ThreadPoolExecutor(max_workers=2) as pool:
        cpu = pool.submit(run_cpu_p1, config, arrays)
        gpu = pool.submit(run_gpu_p1, config, arrays, device_override=device_override)
        cpu.result()
        gpu.result()
    run_p3(config, arrays, device_override=device_override)
    return run_evaluate(config, arrays)


def _status(config: Mapping[str, Any]) -> dict[str, Any]:
    arrays = _load_data(config)
    expected = []
    for method in {*P1_METHODS, *P3_METHODS}:
        expected.extend(
            _prediction_path(config, method, seed) for seed in _method_seeds(config, method)
        )
    return {
        "plan": (_root(config) / "plan.json").exists(),
        "predictions": {
            "valid": int(
                sum(bool(_valid_prediction(path, len(arrays.test.demand))) for path in expected)
            ),
            "expected": len(expected),
        },
        "results": {
            name: (_root(config) / "results" / name).exists()
            for name in ("p1_summary.csv", "p3_summary.csv", "complete.json")
        },
    }


def _smoke_config(config: Mapping[str, Any]) -> dict[str, Any]:
    value = json.loads(json.dumps({key: item for key, item in config.items() if not key.startswith("_")}))
    value["output_root"] = str(Path(value["output_root"]).with_name("real_deepsets_final_v1_smoke"))
    value["training"]["estimator_seeds"] = [20261130]
    value["training"]["steps"] = 2
    value["training"]["warmup_steps"] = 1
    value["training"]["device"] = "cpu"
    value["wsaa"]["rf"]["n_estimators"] = 8
    value["wsaa"]["rf"]["min_samples_leaf"] = 2
    value["wsaa"]["rf"]["min_samples_split"] = 4
    value["wsaa"]["rf"]["n_jobs"] = 2
    value["wsaa"]["rf"]["prediction_threads"] = 2
    value["models"]["flat"]["convolution_draws"] = 256
    value["inference"]["bootstrap_replicates"] = 100
    value["_config_path"] = config["_config_path"]
    value["_fingerprint"] = _canonical_hash(
        {key: item for key, item in value.items() if not key.startswith("_")}
    )
    return value


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "stage",
        choices=("prepare", "p1", "p3", "evaluate", "all", "status", "smoke"),
    )
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--device", choices=("cuda", "cpu"))
    arguments = parser.parse_args(argv)
    config = load_config(arguments.config)
    if arguments.stage == "status":
        print(json.dumps(_status(config), indent=2, ensure_ascii=False))
        return
    if arguments.stage == "smoke":
        run_all(_smoke_config(config), device_override="cpu")
        return
    arrays = _load_data(config)
    if arguments.stage == "prepare":
        run_prepare(config, arrays)
    elif arguments.stage == "p1":
        run_prepare(config, arrays)
        with ThreadPoolExecutor(max_workers=2) as pool:
            cpu = pool.submit(run_cpu_p1, config, arrays)
            gpu = pool.submit(run_gpu_p1, config, arrays, device_override=arguments.device)
            cpu.result()
            gpu.result()
    elif arguments.stage == "p3":
        run_p3(config, arrays, device_override=arguments.device)
    elif arguments.stage == "evaluate":
        run_evaluate(config, arrays)
    elif arguments.stage == "all":
        run_all(config, device_override=arguments.device)


__all__ = [
    "DEFAULT_CONFIG",
    "DETERMINISTIC_METHODS",
    "P1_METHODS",
    "P3_METHODS",
    "PROTOCOL_VERSION",
    "load_config",
    "main",
    "run_all",
    "run_evaluate",
    "run_p3",
    "run_prepare",
]

