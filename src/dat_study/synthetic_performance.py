"""EC-MoPE-H neural pretraining and optional synthetic diagnostics.

Every learning method is fitted from scratch on the same synthetic training
fold.  The one exception is the already completed first DAT seed, which is
replayed only after its checkpoint provenance has been verified.  The held-out
diagnostic fold is never used for fitting, early stopping, or model selection.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import uuid

import numpy as np
import pandas as pd
import torch

from .config import load_config
from .baseline_transfer import synthetic_pretraining_root
from .data import FoldData
from .io import save_json, sha256
from .real_study import (
    BASELINE_CONFIGS,
    ROOT,
    _atomic_torch_save,
    _common_model_config,
    _dat_config,
    _fixed_steps,
    _is_smoke_runtime,
    _path,
    _single_tau_target,
)
from .registry import backend as model_backend
from .synthetic_linear_qr import fit_predict as fit_synthetic_linear_qr


PROTOCOL_VERSION = "ec_mope_h_pretraining_v1"
EVALUATION_CONTRACT = "perfect_foresight_normalized_p_v2"
LEARNING_METHODS = (
    "L-PTO",
    "NN-PTO",
    "Set-PTO",
    "LQR",
    "NN-QR",
    "Set-QR",
    "DAT",
)
STOCHASTIC_METHODS = frozenset(("NN-PTO", "Set-PTO", "LQR", "NN-QR", "Set-QR", "DAT"))
REFERENCES = ("SAA", "Oracle", "PerfectForesight")
METHODS = ("SAA", *LEARNING_METHODS, "Oracle", "PerfectForesight")
MAIN_PRETRAIN_METHODS = ("NN-PTO", "Set-PTO", "NN-QR", "Set-QR", "DAT")


def _main_pretraining_seeds(method: str, config) -> list[int]:
    """Match the five real-study seeds even when the data budget is smoke-sized."""

    if method not in MAIN_PRETRAIN_METHODS:
        raise ValueError(f"Unknown EC-MoPE-H pretraining method: {method}")
    seeds = [int(seed) for seed in config["dat"]["seeds"]]
    if len(seeds) != 5 or len(set(seeds)) != 5:
        raise ValueError("EC-MoPE-H main pretraining requires five unique matched seeds")
    return seeds


def _fingerprint(value) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _method_seeds(method: str, config, smoke: bool) -> list[int]:
    if method not in LEARNING_METHODS:
        raise ValueError(f"Unknown synthetic-performance method: {method}")
    if method in STOCHASTIC_METHODS:
        seeds = [int(seed) for seed in config["dat"]["seeds"]]
        if len(seeds) != 5 or len(seeds) != len(set(seeds)):
            raise ValueError("Synthetic stochastic methods require the five frozen unique seeds")
        return seeds[:1] if smoke else seeds
    return [int(config["seed"])]


def _model_config_path(method: str, config) -> Path:
    if method == "DAT":
        return _path(config["dat"]["config"])
    return _path(BASELINE_CONFIGS[method])


def _selected_config(method: str, config, data, seed: int, smoke: bool):
    """Return the frozen fair-budget configuration for one learning method."""

    if method == "DAT":
        selected = _dat_config(
            config,
            data,
            seed,
            {"ablation": "full", "information": "full"},
            pretraining=True,
        )
        if smoke:
            selected["training"].update(max_steps=2, epochs=2)
        return selected

    selected = load_config(ROOT / BASELINE_CONFIGS[method])
    if method in STOCHASTIC_METHODS:
        schedule = config["dat"]["pretraining"]
        steps = 2 if smoke else int(schedule["steps"])
        selected = _fixed_steps(
            selected,
            steps,
            len(data.daily_split("train")),
            int(schedule["batch_size"]),
        )
        for key in (
            "learning_rate",
            "minimum_lr",
            "warmup_steps",
            "warmup_start_lr",
            "weight_decay",
            "gradient_clip",
            "threads",
            "num_workers",
            "prefetch_factor",
            "pin_memory",
            "persistent_workers",
            "bucket_by_length",
        ):
            if key in schedule:
                selected["training"][key] = schedule[key]
        if smoke:
            selected["training"]["warmup_steps"] = min(
                int(selected["training"].get("warmup_steps", 0)), 1
            )
        if method == "LQR":
            selected["training"]["device"] = "auto"
            selected["training"].setdefault("gradient_clip", 1.0)
            selected["lqr"] = {"solver": "adamw_minibatch", "alpha": 0.0}
    return _common_model_config(selected, config, data, seed)


def _atomic_numpy_save(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        with temporary.open("wb") as handle:
            np.save(handle, np.asarray(value))
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def _validate_fold(config, data: FoldData, smoke: bool) -> None:
    if data.schema.get("schema_version") != "synthetic_ec_mope_h_v1":
        raise ValueError("Synthetic pretraining requires an EC-MoPE-H fold")
    if config["ec_mope_pretraining"]["primary_variant"] != "EC-MoPE-H":
        raise ValueError("Main pretraining requires EC-MoPE-H as the primary variant")
    expected_train = 32 if smoke else int(config["ec_mope_pretraining"]["training_days"])
    expected_eval = 8 if smoke else int(config["ec_mope_pretraining"]["diagnostic_days"])
    train = data.daily_split("train")
    diagnostic = data.daily_split("eval")
    if len(train) != expected_train or len(diagnostic) != expected_eval:
        raise ValueError("EC-MoPE synthetic performance fold has an unexpected size")
    for frame in (train, diagnostic):
        if not np.allclose(frame.D.to_numpy(float), frame.D_mle.to_numpy(float), rtol=0.0, atol=0.0):
            raise ValueError("Synthetic performance target must be D_mle")
    oracle = diagnostic.oracle_q_mle.to_numpy(float)
    if not np.isfinite(oracle).all() or (oracle < 0).any():
        raise ValueError("MLE diagnostic Oracle is missing or invalid")


def _plan_identity(config, data: FoldData, smoke: bool) -> dict:
    schedule = config["dat"]["pretraining"]
    return {
        "protocol_version": PROTOCOL_VERSION,
        "config_hash": config.get("_meta", {}).get("config_hash"),
        "data_identity": data.identity,
        "generator_sha256": sha256(data.directory / "generation.json"),
        "target_column": "D_mle",
        "oracle_column": "oracle_q_mle",
        "evaluation_contract": EVALUATION_CONTRACT,
        "tau": float(config["decision"]["tau"]),
        "target_inventory": float(config["decision"]["target_inventory"]),
        "training_days": len(data.daily_split("train")),
        "diagnostic_days": len(data.daily_split("eval")),
        "neural_steps": 2 if smoke else int(schedule["steps"]),
        "neural_batch_size": int(schedule["batch_size"]),
        "methods": list(METHODS),
        "seeds": {
            method: _method_seeds(method, config, smoke) for method in LEARNING_METHODS
        },
        "smoke": bool(smoke),
    }


def _upgradeable_partial_plan(existing: dict, current: dict) -> bool:
    """Allow only the interrupted LQR seed plan to migrate to five minibatch fits."""

    left = dict(existing)
    right = dict(current)
    left.pop("plan_fingerprint", None)
    right.pop("plan_fingerprint", None)
    if not isinstance(left.get("seeds"), dict) or not isinstance(right.get("seeds"), dict):
        return False
    left["seeds"] = dict(left["seeds"])
    left["seeds"]["LQR"] = right["seeds"]["LQR"]
    return left == right


def _upgradeable_evaluation_plan(existing: dict, current: dict) -> bool:
    """Allow the completed Oracle-normalized output to migrate without refitting."""

    left = {key: existing.get(key) for key in current if key != "plan_fingerprint"}
    right = {key: current.get(key) for key in current if key != "plan_fingerprint"}
    left.pop("evaluation_contract", None)
    right.pop("evaluation_contract", None)
    if left.get("methods") == right.get("methods"):
        return left == right
    legacy_methods = [method for method in right["methods"] if method != "PerfectForesight"]
    if left.get("methods") != legacy_methods:
        return False
    left["methods"] = right["methods"]
    return left == right


def _fit_identity(method: str, seed: int, selected, config, data, smoke: bool) -> dict:
    path = _model_config_path(method, config)
    return {
        "protocol_version": PROTOCOL_VERSION,
        "method": method,
        "seed": int(seed),
        "data_identity": data.identity,
        "target_column": "D_mle",
        "model_config_sha256": sha256(path),
        "selected_config_fingerprint": _fingerprint(selected),
        "smoke": bool(smoke),
    }


def _active_learning_methods(skip_methods=()) -> tuple[str, ...]:
    """Return the requested method subset while preserving the frozen order."""

    skipped = {str(method) for method in skip_methods}
    unknown = skipped - set(LEARNING_METHODS)
    if unknown:
        raise ValueError(f"Unknown synthetic-performance methods to skip: {sorted(unknown)}")
    if "DAT" in skipped:
        raise ValueError("DAT is the synthetic-performance reference and cannot be skipped")
    return tuple(method for method in LEARNING_METHODS if method not in skipped)


def _saved_prediction(fit_dir: Path, expected: dict):
    record_path = fit_dir / "fit.json"
    prediction_path = fit_dir / "prediction.npy"
    if not record_path.is_file() and not prediction_path.is_file():
        return None
    if not record_path.is_file() or not prediction_path.is_file():
        raise ValueError(f"Incomplete synthetic-performance fit exists: {fit_dir}")
    record = json.loads(record_path.read_text(encoding="utf-8"))
    mismatches = [key for key, value in expected.items() if record.get(key) != value]
    if record.get("prediction_sha256") != sha256(prediction_path):
        mismatches.append("prediction_sha256")
    artifact_path = Path(record.get("artifact", ""))
    if not artifact_path.is_file() or record.get("artifact_sha256") != sha256(artifact_path):
        mismatches.append("artifact_sha256")
    if mismatches:
        raise ValueError(
            f"Incompatible synthetic-performance fit ({', '.join(sorted(set(mismatches)))}): {fit_dir}"
        )
    return np.load(prediction_path, allow_pickle=False)


def _validate_prediction(prediction, days: int, upper: float):
    values = np.asarray(prediction, dtype=float)
    if values.ndim == 2 and values.shape[1] == 1:
        values = values[:, 0]
    if values.shape != (days,) or not np.isfinite(values).all():
        raise ValueError("A synthetic-performance method returned invalid or misaligned predictions")
    clipped = np.clip(values, 0.0, upper)
    diagnostics = {
        "raw_below_lower_share": float(np.mean(values < 0.0)),
        "raw_above_upper_share": float(np.mean(values > upper)),
        "prediction_min": float(clipped.min()),
        "prediction_max": float(clipped.max()),
    }
    return clipped, diagnostics


def _replay_primary_dat(config, data, selected, seed: int):
    if seed != int(config["seed"]):
        return None
    primary = config["ec_mope_pretraining"]["primary_variant"]
    checkpoint_value = config["dat"]["pretrained_checkpoints"].get(primary, {}).get("full")
    if checkpoint_value is None:
        return None
    checkpoint = _path(checkpoint_value)
    sidecar = checkpoint.with_suffix(checkpoint.suffix + ".json")
    if not checkpoint.is_file() or not sidecar.is_file():
        return None
    provenance = json.loads(sidecar.read_text(encoding="utf-8"))
    generation = json.loads((data.directory / "generation.json").read_text(encoding="utf-8"))
    expected_steps = int(config["dat"]["pretraining"]["steps"])
    if not (
        provenance.get("complete")
        and provenance.get("pretraining_variant") == primary
        and provenance.get("structure") == "full"
        and provenance.get("target_column") == "D_mle"
        and provenance.get("data_identity") == data.identity
        and int(provenance.get("optimizer_steps", -1)) == expected_steps
        and provenance.get("checkpoint_sha256") == sha256(checkpoint)
        and provenance.get("synthetic_generation_sha256") == sha256(data.directory / "generation.json")
        and provenance.get("weights_artifact_sha256") == generation.get("weights_artifact_sha256")
        and provenance.get("feature_calibration_sha256")
        == generation.get("feature_calibration_sha256")
    ):
        raise ValueError("The reusable MLE DAT checkpoint has incompatible provenance")
    artifact = torch.load(checkpoint, map_location="cpu", weights_only=False)
    scalar_models = artifact.get("scalar_models", []) if isinstance(artifact, dict) else []
    if len(scalar_models) != 1 or float(scalar_models[0].get("tau", -1.0)) != 0.9:
        raise ValueError("The reusable MLE DAT checkpoint is not the scalar tau=0.9 model")
    fitted_config = scalar_models[0].get("config", {})
    fitted_training = fitted_config.get("training", {})
    if not (
        int(fitted_config.get("seed", -1)) == int(seed) + 9000
        and fitted_config.get("ablation") == "full"
        and fitted_config.get("information") == "full"
        and int(fitted_training.get("max_steps", -1)) == expected_steps
        and int(fitted_training.get("batch_size", -1))
        == int(config["dat"]["pretraining"]["batch_size"])
        and int(fitted_training.get("epochs", -1)) == 8
        and float(fitted_config.get("model", {}).get("head", {}).get("output_upper_bound", -1.0))
        == float(data.schema.get("demand_support_upper", 70.0))
    ):
        raise ValueError("The reusable MLE DAT checkpoint has incompatible internal training settings")
    prediction = model_backend("DAT", "inference").predict_artifact(artifact, data, selected)
    return prediction, {
        "reused_existing_pretraining": True,
        "source_checkpoint": str(checkpoint),
        "source_sidecar": str(sidecar),
        "source_checkpoint_sha256": sha256(checkpoint),
        "source_sidecar_sha256": sha256(sidecar),
    }, checkpoint


def _fit_one(
    method: str,
    seed: int,
    config,
    data,
    output: Path,
    smoke: bool,
    *,
    allow_replay: bool = True,
):
    selected = _selected_config(method, config, data, seed, smoke)
    expected = _fit_identity(method, seed, selected, config, data, smoke)
    fit_dir = output / "fits" / method / str(seed)
    saved = _saved_prediction(fit_dir, expected)
    if saved is not None:
        return saved

    fit_dir.mkdir(parents=True, exist_ok=True)
    replay = (
        _replay_primary_dat(config, data, selected, seed)
        if allow_replay and not smoke and method == "DAT"
        else None
    )
    if replay is None:
        if method == "LQR":
            prediction, training, artifact = fit_synthetic_linear_qr(data, selected)
        else:
            prediction, training, artifact = model_backend(method, "training").fit_predict(data, selected)
        if artifact is None:
            raise ValueError(f"{method} did not return a replayable artifact")
        artifact_path = fit_dir / "artifact.pt"
        _atomic_torch_save(artifact, artifact_path)
        training = {"reused_existing_pretraining": False, **training}
    else:
        prediction, training, artifact_path = replay

    upper = float(data.schema.get("demand_support_upper", 70.0))
    prediction, diagnostics = _validate_prediction(prediction, len(data.daily_split("eval")), upper)
    prediction_path = fit_dir / "prediction.npy"
    _atomic_numpy_save(prediction_path, prediction)
    save_json(fit_dir / "training.json", {**training, **diagnostics})
    record = {
        **expected,
        "complete": True,
        "runner_sha256": sha256(Path(__file__)),
        "artifact": str(Path(artifact_path).resolve()),
        "artifact_sha256": sha256(artifact_path),
        "prediction": str(prediction_path.resolve()),
        "prediction_sha256": sha256(prediction_path),
        "diagnostics": diagnostics,
    }
    save_json(fit_dir / "fit.json", record)
    return prediction


def _prediction_frame(
    data,
    predictions: dict[str, np.ndarray],
    config,
    smoke: bool,
    learning_methods=LEARNING_METHODS,
) -> pd.DataFrame:
    diagnostic = data.daily_split("eval").reset_index(drop=True)
    columns = {"decision_day": diagnostic.decision_day}
    columns["SAA"] = predictions["SAA"][0]
    for method in learning_methods:
        for seed, values in zip(_method_seeds(method, config, smoke), predictions[method], strict=True):
            columns[f"{method}__seed_{seed}"] = values
    columns["Oracle"] = predictions["Oracle"][0]
    columns["PerfectForesight"] = predictions["PerfectForesight"][0]
    return pd.DataFrame(columns)


def _main_pretraining_plan(config, data: FoldData, smoke: bool) -> dict:
    """Identity for the minimal artifact-producing pretraining run."""

    schedule = config["dat"]["pretraining"]
    plan = {
        "protocol_version": PROTOCOL_VERSION,
        "role": "ec_mope_h_main_pretraining",
        "config_hash": config.get("_meta", {}).get("config_hash"),
        "data_identity": data.identity,
        "generator_sha256": sha256(data.directory / "generation.json"),
        "target_column": "D_mle",
        "training_days": len(data.daily_split("train")),
        "diagnostic_days": len(data.daily_split("eval")),
        "neural_steps": 2 if smoke else int(schedule["steps"]),
        "neural_batch_size": int(schedule["batch_size"]),
        "methods": list(MAIN_PRETRAIN_METHODS),
        "seeds": {
            method: _main_pretraining_seeds(method, config) for method in MAIN_PRETRAIN_METHODS
        },
        "smoke": bool(smoke),
    }
    plan["plan_fingerprint"] = _fingerprint(plan)
    return plan


def run_ec_mope_h_pretraining(config, smoke: bool = False) -> Path:
    """Fit only the five neural learners needed by the real P1 comparison.

    This intentionally omits linear learners, synthetic performance metrics,
    Oracle evaluation, and bootstrap.  Per-seed fit records remain identical to
    those consumed by the real-data transfer code.
    """

    if bool(smoke) != _is_smoke_runtime(config):
        raise ValueError("Smoke EC-MoPE-H pretraining must use the isolated smoke namespace")
    data = FoldData(_path(config["ec_mope_pretraining"]["synthetic_root"]))
    _validate_fold(config, data, smoke)
    output = synthetic_pretraining_root(config)
    plan = _main_pretraining_plan(config, data, smoke)
    plan_path = output / "plan.json"
    manifest_path = output / "manifest.json"

    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if not (
            manifest.get("complete")
            and manifest.get("plan_fingerprint") == plan["plan_fingerprint"]
        ):
            raise ValueError(f"Incompatible EC-MoPE-H pretraining output exists: {output}")
        return output

    output.mkdir(parents=True, exist_ok=True)
    if plan_path.is_file():
        existing = json.loads(plan_path.read_text(encoding="utf-8"))
        if existing.get("plan_fingerprint") != plan["plan_fingerprint"]:
            raise ValueError(f"Incompatible partial EC-MoPE-H pretraining output exists: {output}")
    else:
        save_json(plan_path, plan)

    completed: dict[str, list[int]] = {}
    for method in MAIN_PRETRAIN_METHODS:
        seeds = _main_pretraining_seeds(method, config)
        for seed in seeds:
            _fit_one(
                method,
                seed,
                config,
                data,
                output,
                smoke,
                allow_replay=False,
            )
        completed[method] = seeds

    artifacts = {
        str(path.relative_to(output)): sha256(path)
        for path in output.rglob("*")
        if path.is_file() and path.name != "manifest.json"
    }
    save_json(
        manifest_path,
        {
            **plan,
            "complete": True,
            "output": str(output),
            "completed": completed,
            "omitted_as_redundant": [
                "L-PTO",
                "LQR",
                "SAA",
                "Oracle",
                "PerfectForesight",
                "synthetic_metrics",
                "bootstrap",
            ],
            "artifacts": artifacts,
        },
    )
    return output


def run_synthetic_mle_performance(config, smoke: bool = False, *, skip_methods=()) -> Path:
    """Optional full synthetic diagnostic comparison on EC-MoPE-H."""

    if bool(smoke) != _is_smoke_runtime(config):
        raise ValueError("Smoke synthetic performance must use the isolated smoke namespace")
    data = FoldData(_path(config["ec_mope_pretraining"]["synthetic_root"]))
    _validate_fold(config, data, smoke)
    learning_methods = _active_learning_methods(skip_methods)
    skipped_methods = tuple(method for method in LEARNING_METHODS if method not in learning_methods)
    output = _path(config["output"]["root"]) / "synthetic" / "ec-mope-h-performance"
    plan = _plan_identity(config, data, smoke)
    plan["plan_fingerprint"] = _fingerprint(plan)
    manifest_path = output / "manifest.json"
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        compatible = manifest.get("complete") and manifest.get("plan_fingerprint") == plan["plan_fingerprint"]
        if compatible:
            completed = tuple(manifest.get("executed_learning_methods", ()))
            if completed == learning_methods:
                return output
            if set(completed) <= set(learning_methods):
                manifest_path.unlink()
            else:
                raise ValueError(f"Incompatible synthetic-performance method subset exists: {output}")
        else:
            if manifest.get("complete") and _upgradeable_evaluation_plan(manifest, plan):
                manifest_path.unlink()
            else:
                raise ValueError(f"Incompatible synthetic-performance output exists: {output}")
    output.mkdir(parents=True, exist_ok=True)
    plan_path = output / "plan.json"
    if plan_path.is_file():
        existing = json.loads(plan_path.read_text(encoding="utf-8"))
        if existing.get("plan_fingerprint") != plan["plan_fingerprint"]:
            if _upgradeable_partial_plan(existing, plan) or _upgradeable_evaluation_plan(
                existing, plan
            ):
                save_json(plan_path, plan)
            else:
                raise ValueError(f"Incompatible partial synthetic-performance output exists: {output}")
    else:
        save_json(plan_path, plan)

    train = data.daily_split("train").reset_index(drop=True)
    diagnostic = data.daily_split("eval").reset_index(drop=True)
    tau, target = _single_tau_target(config)
    saa = float(np.quantile(train.D.to_numpy(float), tau, method="higher"))
    predictions: dict[str, np.ndarray] = {
        "SAA": np.full((1, len(diagnostic)), saa, dtype=float),
        "Oracle": diagnostic.oracle_q_mle.to_numpy(float)[None, :],
        "PerfectForesight": diagnostic.D.to_numpy(float)[None, :],
    }
    for method in learning_methods:
        predictions[method] = np.vstack(
            [
                _fit_one(method, seed, config, data, output, smoke)
                for seed in _method_seeds(method, config, smoke)
            ]
        )

    _prediction_frame(data, predictions, config, smoke, learning_methods).to_csv(
        output / "daily_quantiles.csv", index=False
    )

    # Imported lazily so training artifacts survive an interrupted metrics-only rerun.
    from .synthetic_performance_metrics import evaluate_synthetic_methods, paired_iid_bootstrap

    evaluation = evaluate_synthetic_methods(
        {method: predictions[method] for method in learning_methods},
        diagnostic.D.to_numpy(float),
        diagnostic.It.to_numpy(float),
        train.D.to_numpy(float),
        predictions["Oracle"][0],
        tau,
        target,
        require_perfect_foresight_improvement=not smoke,
    )
    evaluation["summary"].to_csv(output / "summary.csv", index=False)
    seed_metrics = evaluation["seed_metrics"].copy()
    seed_lookup = {
        method: _method_seeds(method, config, smoke) for method in learning_methods
    }
    seed_metrics["seed"] = [
        seed_lookup[row.method][int(row.seed_index)]
        if row.method in seed_lookup
        else np.nan
        for row in seed_metrics.itertuples(index=False)
    ]
    seed_metrics.to_csv(output / "seed_metrics.csv", index=False)
    bootstrap = paired_iid_bootstrap(
        evaluation,
        reference="DAT",
        comparison_methods=tuple(method for method in learning_methods if method != "DAT"),
        replicates=100 if smoke else int(config["evaluation"]["bootstrap"]["replicates"]),
        seed=int(config["seed"]) + 200,
    )
    bootstrap["intervals"].to_csv(output / "paired_iid_bootstrap_intervals.csv", index=False)
    bootstrap["dat_comparisons"].to_csv(
        output / "dat_vs_baselines_paired_iid_bootstrap.csv", index=False
    )
    save_json(
        manifest_path,
        {
            "complete": True,
            **plan,
            "output": str(output),
            "executed_learning_methods": list(learning_methods),
            "skipped_learning_methods": list(skipped_methods),
            "metrics": ["MeanCost", "Pinball", "Coverage_0.9", "SL_280", "P"],
            "performance_ratio": {
                "name": "P",
                "formula": "(C_SAA-C_method)/(C_SAA-C_PerfectForesight)",
                "lower_anchor": "SAA",
                "upper_anchor": "PerfectForesight",
                "conditional_oracle_role": "evaluated_method",
            },
            "bootstrap": {
                "type": bootstrap["bootstrap_type"],
                "replicates": 100
                if smoke
                else int(config["evaluation"]["bootstrap"]["replicates"]),
                "reference": "DAT",
                "seed": bootstrap["bootstrap_seed"],
            },
            "artifacts": {
                str(path.relative_to(output)): sha256(path)
                for path in output.rglob("*")
                if path.is_file() and path.name != "manifest.json"
            },
        },
    )
    return output


__all__ = [
    "LEARNING_METHODS",
    "MAIN_PRETRAIN_METHODS",
    "METHODS",
    "PROTOCOL_VERSION",
    "run_ec_mope_h_pretraining",
    "run_synthetic_mle_performance",
]
