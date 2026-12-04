"""End-to-end runner for the frozen controlled-MDCEV performance study."""

from __future__ import annotations

import argparse
from copy import deepcopy
from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import random
from time import perf_counter
from typing import Any, Mapping
import warnings

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import pandas as pd
import torch
import yaml
from scipy.stats import norm
from sklearn.linear_model import QuantileRegressor as LinearQuantileRegressor
from sklearn.exceptions import ConvergenceWarning

from .controlled_mdcev_dgp import generate_split, load_split, save_split
from .controlled_mdcev_metrics import (
    evaluate_methods,
    holm_adjust,
    paired_iid_bootstrap,
)
from .controlled_mdcev_models import (
    build_pto_model,
    build_qr_model,
    parameter_count,
    pinball_loss,
    pto_nll,
    pto_quantile,
)
from .controlled_mdcev_wsaa import ForestSpecification, fit_predict_wsaa
from .io import save_json


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = ROOT / "configs" / "controlled_mdcev_performance.yaml"
PROTOCOL_VERSION = "controlled_mdcev_performance_v1"


P1_METHODS = (
    "DAT",
    "LQR",
    "NN-QR",
    "Set-QR",
    "L-Normal-PTO",
    "NN-Normal-PTO",
    "Set-Normal-PTO",
    "L-Lognormal-PTO",
    "NN-Lognormal-PTO",
    "Set-Lognormal-PTO",
    "wSAA-RF",
)
DAT_VARIANT_METHODS = {
    "DAT": ("full", "L3"),
    "No-SA": ("no_sa", "L3"),
    "No-State-Patient": ("no_state_patient", "L3"),
    "Mean-Pool": ("mean_pool", "L3"),
    "Sum-Pool": ("sum_pool", "L3"),
    "DAT-L0": ("full", "L0"),
    "DAT-L1": ("full", "L1"),
    "DAT-L2": ("full", "L2"),
}
P2_METHODS = ("DAT", "No-SA", "No-State-Patient", "Mean-Pool", "Sum-Pool")
P3_SOURCE = {"L0": "DAT-L0", "L1": "DAT-L1", "L2": "DAT-L2", "L3": "DAT"}


@dataclass(frozen=True)
class StudyPaths:
    root: Path

    @property
    def data(self) -> Path:
        return self.root / "data"

    @property
    def predictions(self) -> Path:
        return self.root / "predictions"

    @property
    def checkpoints(self) -> Path:
        return self.root / "checkpoints"

    @property
    def results(self) -> Path:
        return self.root / "results"

    @property
    def diagnostics(self) -> Path:
        return self.root / "diagnostics"


def _canonical_hash(value: Mapping[str, Any]) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def load_config(path: str | Path = DEFAULT_CONFIG, *, smoke: bool = False) -> dict[str, Any]:
    source = Path(path)
    config = yaml.safe_load(source.read_text(encoding="utf-8"))
    if not isinstance(config, dict) or int(config.get("schema_version", -1)) != 1:
        raise ValueError("Unsupported controlled-MDCEV configuration")
    config = deepcopy(config)
    config["_config_path"] = str(source.resolve())
    if smoke:
        config["study_name"] += "_smoke"
        config["output_root"] = str(Path(config["output_root"]) / "smoke")
        config["dgp"].update(
            train_days=4096,
            diagnostic_days=512,
            test_days=1024,
            generation_chunk_days=512,
            root_bisection_steps=40,
        )
        config["training"].update(estimator_seeds=[20261130], batch_size=128, steps=16, warmup_steps=2)
        config["wsaa"].update(
            n_estimators=12,
            min_samples_leaf=16,
            min_samples_split=32,
            n_jobs=4,
            prediction_jobs=4,
        )
        config["inference"].update(bootstrap_replicates=100, bootstrap_chunk=20)
    fingerprint_payload = {key: value for key, value in config.items() if not key.startswith("_")}
    config["_fingerprint"] = _canonical_hash(fingerprint_payload)
    return config


def study_paths(config: Mapping[str, Any]) -> StudyPaths:
    root = Path(str(config["output_root"]))
    if not root.is_absolute():
        root = ROOT / root
    return StudyPaths(root.resolve())


def _ensure_plan(config: Mapping[str, Any], paths: StudyPaths) -> None:
    paths.root.mkdir(parents=True, exist_ok=True)
    plan_path = paths.root / "plan.json"
    plan = {
        "protocol_version": PROTOCOL_VERSION,
        "study_name": config["study_name"],
        "config_fingerprint": config["_fingerprint"],
        "config_path": config["_config_path"],
        "p1_methods": list(P1_METHODS),
        "p2_methods": list(P2_METHODS),
        "p3_levels": list(P3_SOURCE),
        "benchmarks": ["SAA", "PerfectForesight"],
        "oracle": False,
        "theory_experiments": False,
    }
    if plan_path.exists():
        existing = json.loads(plan_path.read_text(encoding="utf-8"))
        if existing.get("config_fingerprint") != config["_fingerprint"]:
            raise RuntimeError(f"Output directory belongs to a different frozen plan: {paths.root}")
        return
    save_json(plan_path, plan)
    save_json(paths.root / "frozen_config.json", {key: value for key, value in config.items() if key != "_fingerprint"})


def _atomic_numpy(path: Path, value: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with temporary.open("wb") as handle:
        np.save(handle, np.asarray(value))
    temporary.replace(path)


def _prediction_path(paths: StudyPaths, method: str, seed: int | None) -> Path:
    label = "deterministic" if seed is None else str(int(seed))
    return paths.predictions / method / f"{label}.npy"


def _valid_prediction(path: Path, days: int) -> bool:
    if not path.exists():
        return False
    try:
        value = np.load(path, mmap_mode="r", allow_pickle=False)
        return value.shape == (int(days),) and np.isfinite(value).all()
    except (OSError, ValueError):
        return False


def _save_prediction(paths: StudyPaths, method: str, seed: int | None, prediction: np.ndarray) -> Path:
    path = _prediction_path(paths, method, seed)
    values = np.asarray(prediction, dtype=np.float32).reshape(-1)
    if not np.isfinite(values).all():
        raise RuntimeError(f"{method} produced a nonfinite prediction")
    _atomic_numpy(path, values)
    return path


def _data_path(paths: StudyPaths, role: str) -> Path:
    return paths.data / f"{role}.npz"


def _load_data(paths: StudyPaths, roles=("train", "diagnostic", "test")) -> dict[str, dict[str, np.ndarray]]:
    result = {}
    for role in roles:
        result[role], _ = load_split(_data_path(paths, role))
    return result


def run_generate(config: Mapping[str, Any], paths: StudyPaths) -> None:
    _ensure_plan(config, paths)
    settings = config["dgp"]
    records = []
    for role in ("train", "diagnostic", "test"):
        output = _data_path(paths, role)
        days = int(settings[f"{role}_days"])
        seed = int(settings[f"{role}_seed"])
        if output.exists():
            arrays, metadata = load_split(output)
            if len(arrays["demand"]) != days or int(metadata.get("seed", -1)) != seed:
                raise RuntimeError(f"Existing {role} split does not match the frozen plan")
            print(f"[generate] reuse {role}: {days:,} days", flush=True)
        else:
            started = perf_counter()
            arrays = generate_split(
                days,
                seed,
                chunk_days=int(settings["generation_chunk_days"]),
                bisection_steps=int(settings["root_bisection_steps"]),
            )
            save_split(
                output,
                arrays,
                {
                    "role": role,
                    "days": days,
                    "seed": seed,
                    "config_fingerprint": config["_fingerprint"],
                },
            )
            print(f"[generate] wrote {role}: {days:,} days in {perf_counter() - started:.1f}s", flush=True)
        records.append(
            {
                "role": role,
                "days": days,
                "seed": seed,
                "mean_inventory": float(np.mean(arrays["inventory"])),
                "mean_demand": float(np.mean(arrays["demand"])),
                "sd_demand": float(np.std(arrays["demand"])),
                "q90_demand": float(np.quantile(arrays["demand"], 0.9)),
                "zero_demand_rate": float(np.mean(arrays["demand"] == 0.0)),
                "mean_n_minus": float(np.mean(arrays["n_minus"])),
                "mean_n_plus": float(np.mean(arrays["n_plus"])),
            }
        )
    paths.diagnostics.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(records).to_csv(paths.diagnostics / "dgp_split_audit.csv", index=False)
    save_json(paths.diagnostics / "generate_complete.json", {"complete": True, "records": records})


def _linear_design(summary: np.ndarray) -> np.ndarray:
    matrix = np.asarray(summary, dtype=np.float64)
    return np.column_stack((np.ones(len(matrix), dtype=np.float64), matrix))


def _fit_linear_gaussian(x_train, target, x_test, tau):
    design_train = _linear_design(x_train)
    design_test = _linear_design(x_test)
    coefficient, *_ = np.linalg.lstsq(design_train, np.asarray(target, dtype=np.float64), rcond=None)
    residual = np.asarray(target, dtype=np.float64) - design_train @ coefficient
    sigma = max(float(np.sqrt(np.mean(residual**2))), 1e-4)
    prediction = design_test @ coefficient + sigma * float(norm.ppf(tau))
    return prediction, coefficient, sigma


def _fit_linear_quantile_highs(x_train, target, x_test, tau, *, method="highs-ipm"):
    """Solve the exact unpenalized quantile-regression LP with HiGHS-IPM."""

    options = {
        "primal_feasibility_tolerance": 1e-8,
        "dual_feasibility_tolerance": 1e-8,
        "maxiter": 10_000,
    }
    if method == "highs-ipm":
        options["ipm_optimality_tolerance"] = 1e-8
    solver = LinearQuantileRegressor(
        quantile=float(tau),
        alpha=0.0,
        fit_intercept=True,
        solver=method,
        solver_options=options,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        solver.fit(np.asarray(x_train, dtype=np.float64), np.asarray(target, dtype=np.float64))
    return solver.predict(np.asarray(x_test, dtype=np.float64)), solver


def run_linear(config: Mapping[str, Any], paths: StudyPaths) -> None:
    _ensure_plan(config, paths)
    data = _load_data(paths, ("train", "test"))
    train, test = data["train"], data["test"]
    tau = float(config["decision"]["tau"])
    previous_diagnostics_path = paths.diagnostics / "linear_complete.json"
    previous_diagnostics = (
        json.loads(previous_diagnostics_path.read_text(encoding="utf-8"))
        if previous_diagnostics_path.exists()
        else {}
    )
    diagnostics: dict[str, Any] = dict(previous_diagnostics.get("models", {}))

    path = _prediction_path(paths, "LQR", None)
    exact_lqr_exists = (
        _valid_prediction(path, len(test["demand"]))
        and previous_diagnostics.get("models", {}).get("LQR", {}).get("solver") == "highs-ipm"
    )
    if not exact_lqr_exists:
        started = perf_counter()
        prediction, solver = _fit_linear_quantile_highs(
            train["summary"], train["demand"], test["summary"], tau
        )
        _save_prediction(paths, "LQR", None, prediction)
        residual = np.asarray(train["demand"], dtype=np.float64) - solver.predict(
            np.asarray(train["summary"], dtype=np.float64)
        )
        diagnostics["LQR"] = {
            "seconds": perf_counter() - started,
            "solver": "highs-ipm",
            "alpha": 0.0,
            "intercept": float(solver.intercept_),
            "coefficient": np.asarray(solver.coef_, dtype=float).tolist(),
            "iterations": int(solver.n_iter_),
            "training_pinball": float(np.maximum(tau * residual, (tau - 1.0) * residual).mean()),
        }
        # A fixed small audit is enough to verify that both exact HiGHS
        # algorithms solve the same LP, without paying the dual-simplex cost
        # on the full sample.
        audit_size = min(8_192, len(train["demand"]))
        audit_x = train["summary"][:audit_size]
        audit_y = train["demand"][:audit_size]
        ipm_prediction, _ = _fit_linear_quantile_highs(audit_x, audit_y, audit_x, tau, method="highs-ipm")
        ds_prediction, _ = _fit_linear_quantile_highs(audit_x, audit_y, audit_x, tau, method="highs-ds")
        ipm_residual = audit_y - ipm_prediction
        ds_residual = audit_y - ds_prediction
        ipm_objective = float(np.maximum(tau * ipm_residual, (tau - 1.0) * ipm_residual).mean())
        ds_objective = float(np.maximum(tau * ds_residual, (tau - 1.0) * ds_residual).mean())
        if not math.isclose(ipm_objective, ds_objective, rel_tol=1e-8, abs_tol=1e-8):
            raise RuntimeError("HiGHS-IPM and HiGHS-DS disagree on the registered LQR audit objective")
        diagnostics["LQR"]["audit"] = {
            "rows": audit_size,
            "highs_ipm_pinball": ipm_objective,
            "highs_ds_pinball": ds_objective,
            "max_abs_prediction_difference": float(np.max(np.abs(ipm_prediction - ds_prediction))),
        }
        print(f"[linear] LQR complete in {diagnostics['LQR']['seconds']:.1f}s", flush=True)
    else:
        print("[linear] reuse LQR", flush=True)

    for family, transformed in (
        ("Normal", np.asarray(train["demand"], dtype=np.float64)),
        ("Lognormal", np.log1p(np.asarray(train["demand"], dtype=np.float64))),
    ):
        method = f"L-{family}-PTO"
        path = _prediction_path(paths, method, None)
        if _valid_prediction(path, len(test["demand"])):
            print(f"[linear] reuse {method}", flush=True)
            continue
        started = perf_counter()
        location_quantile, coefficient, sigma = _fit_linear_gaussian(
            train["summary"], transformed, test["summary"], tau
        )
        prediction = np.expm1(location_quantile) if family == "Lognormal" else location_quantile
        _save_prediction(paths, method, None, prediction)
        diagnostics[method] = {
            "seconds": perf_counter() - started,
            "coefficient": np.asarray(coefficient, dtype=float).tolist(),
            "sigma": float(sigma),
        }
        print(f"[linear] {method} complete in {diagnostics[method]['seconds']:.1f}s", flush=True)
    paths.diagnostics.mkdir(parents=True, exist_ok=True)
    save_json(paths.diagnostics / "linear_complete.json", {"complete": True, "models": diagnostics})


def _forest_specification(config: Mapping[str, Any]) -> ForestSpecification:
    values = config["wsaa"]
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


def run_wsaa(config: Mapping[str, Any], paths: StudyPaths) -> None:
    _ensure_plan(config, paths)
    data = _load_data(paths, ("train", "test"))
    train, test = data["train"], data["test"]
    diagnostics = []
    for seed in map(int, config["training"]["estimator_seeds"]):
        output = _prediction_path(paths, "wSAA-RF", seed)
        if _valid_prediction(output, len(test["demand"])):
            print(f"[wsaa] reuse seed {seed}", flush=True)
            continue
        print(f"[wsaa] fitting seed {seed}", flush=True)
        prediction, record = fit_predict_wsaa(
            train["summary"],
            train["demand"],
            test["summary"],
            tau=float(config["decision"]["tau"]),
            seed=seed,
            specification=_forest_specification(config),
            prediction_threads=int(config["wsaa"]["prediction_jobs"]),
        )
        _save_prediction(paths, "wSAA-RF", seed, prediction)
        diagnostics.append(record)
        print(
            f"[wsaa] seed {seed} complete: fit={record['fit_seconds']:.1f}s "
            f"predict={record['prediction_seconds']:.1f}s",
            flush=True,
        )
    paths.diagnostics.mkdir(parents=True, exist_ok=True)
    save_json(paths.diagnostics / "wsaa_complete.json", {"complete": True, "forests": diagnostics})


def _seed_torch(seed: int, deterministic: bool) -> None:
    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    torch.use_deterministic_algorithms(bool(deterministic))
    torch.backends.cudnn.benchmark = False


def _tensor_split(arrays: Mapping[str, np.ndarray], device: torch.device) -> dict[str, torch.Tensor]:
    return {
        "summary": torch.as_tensor(arrays["summary"], dtype=torch.float32, device=device),
        "tokens": torch.as_tensor(arrays["tokens"], dtype=torch.float32, device=device),
        "mask": torch.as_tensor(arrays["mask"], dtype=torch.bool, device=device),
        "inventory": torch.as_tensor(arrays["inventory"], dtype=torch.float32, device=device),
        "demand": torch.as_tensor(arrays["demand"], dtype=torch.float32, device=device),
    }


def _optimizer(model: torch.nn.Module, training: Mapping[str, Any], peak_lr: float):
    decay, no_decay = [], []
    for parameter in model.parameters():
        (decay if parameter.ndim >= 2 else no_decay).append(parameter)
    return torch.optim.AdamW(
        [
            {"params": decay, "weight_decay": float(training["weight_decay"])},
            {"params": no_decay, "weight_decay": 0.0},
        ],
        lr=float(peak_lr),
        betas=tuple(map(float, training["adam_betas"])),
        eps=float(training["adam_epsilon"]),
    )


def _learning_rate(step: int, settings: Mapping[str, Any], *, pto: bool) -> float:
    peak = float(settings["pto_learning_rate"] if pto else settings["qr_learning_rate"])
    minimum = float(settings["pto_minimum_lr"] if pto else settings["qr_minimum_lr"])
    start = float(settings["warmup_start_lr"])
    warmup, total = int(settings["warmup_steps"]), int(settings["steps"])
    position = step + 1
    if warmup and position <= warmup:
        return start + (peak - start) * position / warmup
    progress = (position - warmup) / max(1, total - warmup)
    progress = min(max(progress, 0.0), 1.0)
    return minimum + 0.5 * (peak - minimum) * (1.0 + math.cos(math.pi * progress))


def _batch_indices(samples: int, batch_size: int, steps: int, seed: int, device: torch.device):
    generator = torch.Generator(device=device).manual_seed(int(seed) + 314159)
    emitted = 0
    while emitted < steps:
        permutation = torch.randperm(samples, generator=generator, device=device)
        for left in range(0, samples, batch_size):
            if emitted >= steps:
                return
            index = permutation[left : left + batch_size]
            if len(index) < batch_size:
                continue
            emitted += 1
            yield index


def _checkpoint_path(paths: StudyPaths, method: str, seed: int) -> Path:
    return paths.checkpoints / method / f"{seed}.pt"


def _save_checkpoint(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    torch.save(dict(payload), temporary)
    temporary.replace(path)


def _predict_neural(model, test, *, family: str | None, tau: float, batch_size: int = 8192):
    model.eval()
    output = []
    with torch.inference_mode():
        for left in range(0, len(test["demand"]), batch_size):
            selected = slice(left, min(left + batch_size, len(test["demand"])))
            raw = model(test["summary"][selected], test["tokens"][selected], test["mask"][selected])
            if family is not None:
                raw = pto_quantile(model, raw, tau).squeeze(1)
            output.append(raw.detach().cpu())
    return torch.cat(output).numpy().astype(np.float32, copy=False)


def _fit_neural_one(
    config,
    paths,
    train,
    test,
    *,
    method,
    kind,
    seed,
    variant="full",
    information="L3",
    family=None,
):
    prediction_path = _prediction_path(paths, method, seed)
    if _valid_prediction(prediction_path, len(test["demand"])):
        print(f"[neural] reuse {method} seed {seed}", flush=True)
        return None
    settings = config["training"]
    tau = float(config["decision"]["tau"])
    _seed_torch(seed, bool(settings["deterministic"]))
    checkpoint_path = _checkpoint_path(paths, method, seed)
    if family is None:
        initial_quantile = float(np.quantile(train["demand"].detach().cpu().numpy(), tau, method="higher"))
        model = build_qr_model(kind, variant=variant, information=information, initial_quantile=initial_quantile)
    else:
        transformed = train["demand"] if family == "normal" else torch.log1p(train["demand"])
        initial_location = float(transformed.mean().item())
        initial_sigma = max(float(transformed.std(unbiased=False).item()), float(config["models"]["pto_scale_floor"]))
        model = build_pto_model(
            kind,
            family,
            float(config["models"]["pto_scale_floor"]),
            variant=variant,
            information=information,
            initial_location=initial_location,
            initial_sigma=initial_sigma,
        )
    model = model.to(train["summary"].device)
    resumed = False
    if checkpoint_path.exists():
        saved = torch.load(checkpoint_path, map_location=train["summary"].device, weights_only=False)
        if saved.get("config_fingerprint") == config["_fingerprint"]:
            model.load_state_dict(saved["model_state"])
            resumed = True
    started = perf_counter()
    final_loss = None
    if not resumed:
        peak = float(settings["pto_learning_rate"] if family is not None else settings["qr_learning_rate"])
        optimizer = _optimizer(model, settings, peak)
        model.train()
        for step, index in enumerate(
            _batch_indices(
                len(train["demand"]),
                int(settings["batch_size"]),
                int(settings["steps"]),
                seed,
                train["summary"].device,
            )
        ):
            for group in optimizer.param_groups:
                group["lr"] = _learning_rate(step, settings, pto=family is not None)
            optimizer.zero_grad(set_to_none=True)
            raw = model(train["summary"][index], train["tokens"][index], train["mask"][index])
            loss = pto_nll(model, raw, train["demand"][index]) if family is not None else pinball_loss(
                raw, train["demand"][index], tau
            )
            if not torch.isfinite(loss):
                raise RuntimeError(f"Nonfinite loss in {method} seed {seed} step {step}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), float(settings["gradient_clip"]))
            optimizer.step()
            final_loss = float(loss.detach().cpu())
        _save_checkpoint(
            checkpoint_path,
            {
                "protocol_version": PROTOCOL_VERSION,
                "config_fingerprint": config["_fingerprint"],
                "method": method,
                "kind": kind,
                "variant": variant,
                "information": information,
                "family": family,
                "seed": int(seed),
                "parameter_count": parameter_count(model),
                "final_loss": final_loss,
                "model_state": {name: value.detach().cpu() for name, value in model.state_dict().items()},
            },
        )
    prediction = _predict_neural(model, test, family=family, tau=tau)
    _save_prediction(paths, method, seed, prediction)
    record = {
        "method": method,
        "seed": int(seed),
        "kind": kind,
        "variant": variant,
        "information": information,
        "family": family,
        "parameter_count": parameter_count(model),
        "final_loss": final_loss,
        "resumed_checkpoint": resumed,
        "seconds": perf_counter() - started,
    }
    print(
        f"[neural] {method} seed {seed}: P={record['parameter_count']:,}, "
        f"seconds={record['seconds']:.1f}",
        flush=True,
    )
    del model
    if train["summary"].device.type == "cuda":
        torch.cuda.empty_cache()
    return record


def run_neural(config: Mapping[str, Any], paths: StudyPaths, *, device_override: str | None = None) -> None:
    _ensure_plan(config, paths)
    arrays = _load_data(paths, ("train", "test"))
    device_name = device_override or str(config["training"]["device"])
    if device_name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("The frozen neural stage requires CUDA, but CUDA is unavailable")
    device = torch.device(device_name)
    torch.set_num_threads(2)
    train = _tensor_split(arrays["train"], device)
    test = _tensor_split(arrays["test"], device)
    records = []
    qr_specs = [
        ("NN-QR", "nn", "full", "L3"),
        ("Set-QR", "set", "full", "L3"),
        *[(name, "dat", variant, information) for name, (variant, information) in DAT_VARIANT_METHODS.items()],
    ]
    pto_specs = [
        (f"{prefix}-{family.title()}-PTO", kind, family)
        for family in ("normal", "lognormal")
        for prefix, kind in (("NN", "nn"), ("Set", "set"))
    ]
    for seed in map(int, config["training"]["estimator_seeds"]):
        for method, kind, variant, information in qr_specs:
            record = _fit_neural_one(
                config,
                paths,
                train,
                test,
                method=method,
                kind=kind,
                seed=seed,
                variant=variant,
                information=information,
            )
            if record:
                records.append(record)
        for method, kind, family in pto_specs:
            record = _fit_neural_one(
                config,
                paths,
                train,
                test,
                method=method,
                kind=kind,
                seed=seed,
                family=family,
            )
            if record:
                records.append(record)
    paths.diagnostics.mkdir(parents=True, exist_ok=True)
    save_json(paths.diagnostics / "neural_complete.json", {"complete": True, "fits": records})


def _load_prediction_matrix(paths: StudyPaths, method: str, seeds: list[int] | None, days: int) -> np.ndarray:
    selected = [None] if seeds is None else seeds
    values = []
    for seed in selected:
        path = _prediction_path(paths, method, seed)
        if not _valid_prediction(path, days):
            raise FileNotFoundError(f"Missing or invalid prediction: {path}")
        values.append(np.asarray(np.load(path, allow_pickle=False), dtype=np.float64))
    return np.stack(values)


def _save_evaluation(paths: StudyPaths, panel: str, evaluation: Mapping[str, Any], bootstrap: Mapping[str, Any]):
    paths.results.mkdir(parents=True, exist_ok=True)
    evaluation["summary"].to_csv(paths.results / f"{panel}_summary.csv", index=False)
    evaluation["seed_metrics"].to_csv(paths.results / f"{panel}_seed_metrics.csv", index=False)
    bootstrap["intervals"].to_csv(paths.results / f"{panel}_bootstrap_intervals.csv", index=False)
    bootstrap["comparisons"].to_csv(paths.results / f"{panel}_paired_tests.csv", index=False)
    np.savez_compressed(
        paths.results / f"{panel}_daily_metrics.npz",
        **{
            f"{method}__{metric}": values
            for method, metrics in evaluation["daily"].items()
            for metric, values in metrics.items()
        },
    )


def _adjacent_information_tests(evaluation, *, replicates, seed, chunk_size):
    pairs = (("L1", "L0"), ("L2", "L1"), ("L3", "L2"))
    daily = evaluation["daily"]
    days = len(daily["L0"]["MeanCost"])
    rng = np.random.default_rng(int(seed))
    chunks = {pair: [] for pair in pairs}
    for start in range(0, int(replicates), int(chunk_size)):
        width = min(int(chunk_size), int(replicates) - start)
        index = rng.integers(0, days, size=(width, days))
        for higher, lower in pairs:
            difference = np.asarray(daily[higher]["MeanCost"])[index].mean(1) - np.asarray(
                daily[lower]["MeanCost"]
            )[index].mean(1)
            chunks[(higher, lower)].append(difference)
    rows = []
    for higher, lower in pairs:
        draws = np.concatenate(chunks[(higher, lower)])
        observed = float(np.mean(daily[higher]["MeanCost"]) - np.mean(daily[lower]["MeanCost"]))
        below = (np.count_nonzero(draws <= 0.0) + 1) / (len(draws) + 1)
        above = (np.count_nonzero(draws >= 0.0) + 1) / (len(draws) + 1)
        left, right = np.quantile(draws, [0.025, 0.975])
        rows.append(
            {
                "candidate": higher,
                "reference": lower,
                "metric": "MeanCost",
                "difference": observed,
                "better_if": "negative",
                "bootstrap_se": float(draws.std(ddof=1)),
                "ci_2.5": float(left),
                "ci_97.5": float(right),
                "p_value": float(min(1.0, 2.0 * min(below, above))),
                "bootstrap_replicates": int(replicates),
            }
        )
    return pd.DataFrame(holm_adjust(rows))


def run_evaluate(config: Mapping[str, Any], paths: StudyPaths) -> None:
    _ensure_plan(config, paths)
    data = _load_data(paths, ("train", "test"))
    train, test = data["train"], data["test"]
    days = len(test["demand"])
    seeds = list(map(int, config["training"]["estimator_seeds"]))
    deterministic = {"LQR", "L-Normal-PTO", "L-Lognormal-PTO"}
    p1 = {
        method: _load_prediction_matrix(paths, method, None if method in deterministic else seeds, days)
        for method in P1_METHODS
    }
    common = dict(
        demand=test["demand"],
        inventory=test["inventory"],
        training_demand=train["demand"],
        tau=float(config["decision"]["tau"]),
        target=float(config["decision"]["target_inventory"]),
    )
    inference = config["inference"]
    p1_eval = evaluate_methods(p1, **common)
    p1_boot = paired_iid_bootstrap(
        p1_eval,
        reference="DAT",
        comparison_methods=[method for method in P1_METHODS if method != "DAT"],
        replicates=int(inference["bootstrap_replicates"]),
        seed=int(inference["bootstrap_seed"]),
        chunk_size=int(inference["bootstrap_chunk"]),
    )
    _save_evaluation(paths, "p1", p1_eval, p1_boot)

    p2 = {method: _load_prediction_matrix(paths, method, seeds, days) for method in P2_METHODS}
    p2_eval = evaluate_methods(p2, **common)
    p2_boot = paired_iid_bootstrap(
        p2_eval,
        reference="DAT",
        comparison_methods=[method for method in P2_METHODS if method != "DAT"],
        replicates=int(inference["bootstrap_replicates"]),
        seed=int(inference["bootstrap_seed"]),
        chunk_size=int(inference["bootstrap_chunk"]),
    )
    _save_evaluation(paths, "p2", p2_eval, p2_boot)

    p3 = {level: _load_prediction_matrix(paths, method, seeds, days) for level, method in P3_SOURCE.items()}
    p3_eval = evaluate_methods(p3, **common)
    p3_boot = paired_iid_bootstrap(
        p3_eval,
        reference="L3",
        comparison_methods=["L0", "L1", "L2"],
        replicates=int(inference["bootstrap_replicates"]),
        seed=int(inference["bootstrap_seed"]),
        chunk_size=int(inference["bootstrap_chunk"]),
    )
    p3_boot["comparisons"] = _adjacent_information_tests(
        p3_eval,
        replicates=int(inference["bootstrap_replicates"]),
        seed=int(inference["bootstrap_seed"]),
        chunk_size=int(inference["bootstrap_chunk"]),
    )
    _save_evaluation(paths, "p3", p3_eval, p3_boot)
    save_json(
        paths.results / "complete.json",
        {
            "complete": True,
            "config_fingerprint": config["_fingerprint"],
            "panels": ["p1", "p2", "p3"],
            "oracle": False,
            "bootstrap_replicates": int(inference["bootstrap_replicates"]),
        },
    )
    print("[evaluate] P1/P2/P3 results complete", flush=True)


def _status(config: Mapping[str, Any], paths: StudyPaths) -> dict[str, Any]:
    seeds = list(map(int, config["training"]["estimator_seeds"]))
    expected = {
        "data": [str(_data_path(paths, role)) for role in ("train", "diagnostic", "test")],
        "linear": [str(_prediction_path(paths, name, None)) for name in ("LQR", "L-Normal-PTO", "L-Lognormal-PTO")],
        "wsaa": [str(_prediction_path(paths, "wSAA-RF", seed)) for seed in seeds],
        "neural": [
            str(_prediction_path(paths, name, seed))
            for seed in seeds
            for name in (
                "NN-QR",
                "Set-QR",
                *DAT_VARIANT_METHODS,
                "NN-Normal-PTO",
                "Set-Normal-PTO",
                "NN-Lognormal-PTO",
                "Set-Lognormal-PTO",
            )
        ],
        "results": [str(paths.results / f"{panel}_summary.csv") for panel in ("p1", "p2", "p3")],
    }
    return {
        stage: {"complete": all(Path(path).exists() for path in paths_), "present": sum(Path(path).exists() for path in paths_), "expected": len(paths_)}
        for stage, paths_ in expected.items()
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "stage",
        choices=("plan", "generate", "linear", "wsaa", "neural", "evaluate", "all", "status"),
    )
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--device", choices=("cuda", "cpu"))
    args = parser.parse_args(argv)
    config = load_config(args.config, smoke=args.smoke)
    paths = study_paths(config)
    if args.stage == "plan":
        _ensure_plan(config, paths)
        print(json.dumps(json.loads((paths.root / "plan.json").read_text(encoding="utf-8")), indent=2))
        return
    if args.stage == "status":
        print(json.dumps(_status(config, paths), indent=2))
        return
    stages = ("generate", "linear", "wsaa", "neural", "evaluate") if args.stage == "all" else (args.stage,)
    for stage in stages:
        if stage == "generate":
            run_generate(config, paths)
        elif stage == "linear":
            run_linear(config, paths)
        elif stage == "wsaa":
            run_wsaa(config, paths)
        elif stage == "neural":
            run_neural(config, paths, device_override=args.device)
        elif stage == "evaluate":
            run_evaluate(config, paths)


__all__ = [
    "DAT_VARIANT_METHODS",
    "P1_METHODS",
    "P2_METHODS",
    "P3_SOURCE",
    "load_config",
    "main",
    "run_evaluate",
    "run_generate",
    "run_linear",
    "run_neural",
    "run_wsaa",
    "study_paths",
]
