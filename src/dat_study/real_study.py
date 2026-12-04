"""Fixed-final P1/P2/P3 real-study orchestration.

Models are fitted on 2013--2018 with pre-specified optimization budgets and
evaluated on 2019.  The test labels never select checkpoints or hyperparameters.
"""

from __future__ import annotations

from copy import deepcopy
from math import ceil
from pathlib import Path
import json
import tempfile

import numpy as np
import pandas as pd
import torch

from .config import load_config
from .data import FoldData, TestWindowView
from .evaluation import evaluate, higher_quantile, holm_adjust, paired_moving_block_bootstrap
from .io import save_json, sha256
from .training import fit_predict


ROOT = Path(__file__).resolve().parents[2]
GROUP_NAMES = {
    "comparison": "P1-comparison-ec-mope-h-2019test",
    "ablation": "P2-ablation-2019test",
    "information": "P3-information-2019test",
}
DAT_FULL_GROUP = "P2-dat-full-2019test"
BASELINE_CONFIGS = {
    "SAA": "SAA/SAA/configs/main.yaml",
    "wSAA": "SAA/wSAA/configs/main.yaml",
    "LQR": "QR/LQR/configs/main.yaml",
    "DeepQR": "QR/DeepQR/configs/main.yaml",
    "NN-QR": "QR/DeepQR/configs/main.yaml",
    "Set-QR": "QR/SetQR/configs/main.yaml",
    "NB": "QR/NB/configs/main.yaml",
    "PTO": "QR/NB/configs/main.yaml",
    "Deep-PTO": "QR/NB/configs/main.yaml",
    "NN-PTO": "QR/NB/configs/main.yaml",
    "Set-ETO": "ETO/Set-ETO/configs/main.yaml",
    "Set-PTO": "ETO/Set-ETO/configs/main.yaml",
    "L-PTO": "PTO/L-PTO/configs/main.yaml",
}
STOCHASTIC_BASELINES = {
    "wSAA",
    "DeepQR",
    "NN-QR",
    "Set-QR",
    "NB",
    "PTO",
    "Deep-PTO",
    "NN-PTO",
    "Set-ETO",
    "Set-PTO",
}
NEURAL_TRANSFER_BASELINES = frozenset(("NN-PTO", "Set-PTO", "NN-QR", "Set-QR"))


def _path(value):
    path = Path(value)
    return path.resolve() if path.is_absolute() else (ROOT / path).resolve()


def _is_smoke_runtime(config):
    return _path(config["output"]["root"]).name.lower() in {"smoke", "smoke-h"}


def _single_tau_target(config):
    tau = float(config["decision"]["tau"])
    target = float(config["decision"]["target_inventory"])
    if not 0 < tau < 1 or target <= 0:
        raise ValueError("The real study requires a valid fixed tau and target")
    return tau, target


def _mdcev_provenance(config):
    """Bind every downstream artifact to the identified linear MDCEV."""
    from axid_synthetic.linear_mdcev import LinearMDCEVFit

    path = _path(config["mech"]["mdcev_artifact"])
    if not path.is_file():
        raise FileNotFoundError("Run bridge --stage fit-mdcev first")
    fitted = LinearMDCEVFit.load(path)
    scale = float(fitted.gumbel_scale)
    day_scale = float(fitted.day_shock_scale)
    selected_rank = int(config["mech"]["rank"])
    anchor = float(config["mech"]["gamma_intercept_anchor"])
    selection = config["mech"]["selection"]
    if (
        config["mech"].get("gamma_intercept_mode") != "fixed_validation_selected_anchor"
        or config["mech"].get("gamma_intercept_source") != "validation_decision_cost_selection"
        or selection.get("metric") != "MeanCost"
        or selected_rank not in {int(value) for value in selection.get("rank_candidates", [])}
        or not any(
            np.isclose(anchor, float(value), rtol=0.0, atol=1e-12)
            for value in selection.get("gamma_anchor_candidates", [])
        )
        or config["mech"].get("error_scale") != "estimated_mle"
        or config["mech"].get("day_shock") != "normal_estimated_mle"
        or config["mech"].get("outside_good") != "linear"
        or config["mech"].get("inventory_enters_phi") is not False
        or int(config["mech"].get("phi_day_dim", -1)) != 22
        or config["mech"].get("hospital_target_inventory") is not None
        or config["mech"].get("patient_allocation_cap") is not None
        or int(fitted.selected_rank) != selected_rank
        or fitted.phi_day_dimension != 22
        or getattr(fitted, "inventory_enters_phi", False)
        or getattr(fitted, "outside_good", "linear") != "linear"
        or fitted.gamma_intercept_mode != "fixed_validation_selected_anchor"
        or not np.isclose(float(fitted.gamma_intercept_anchor), anchor, rtol=0.0, atol=1e-12)
        or fitted.gumbel_scale_mode != "estimated_mle"
        or fitted.day_shock_scale_mode != "normal_estimated_mle"
        or not np.isfinite(scale)
        or scale <= 0
        or not np.isfinite(day_scale)
        or day_scale <= 0
    ):
        raise ValueError(
            "The study requires the validation-selected gamma anchor and positive estimated disturbance scales"
        )
    return {
        "mdcev_artifact": str(path),
        "mdcev_artifact_sha256": sha256(path),
        "mdcev_rank": selected_rank,
        "phi_day_dimension": fitted.phi_day_dimension,
        "inventory_enters_phi": False,
        "outside_good": "linear",
        "hospital_target_inventory": None,
        "patient_allocation_cap": None,
        "gamma_intercept_mode": config["mech"]["gamma_intercept_mode"],
        "gamma_intercept_source": config["mech"]["gamma_intercept_source"],
        "gamma_intercept_anchor": anchor,
        "gamma_anchor_source": config["mech"]["gamma_intercept_source"],
        "selection_metric": selection["metric"],
        "selection_period": selection.get("period"),
        "error_scale": "estimated_mle",
        "gumbel_scale_mode": fitted.gumbel_scale_mode,
        "gumbel_scale": scale,
        "day_shock_scale_mode": fitted.day_shock_scale_mode,
        "day_shock_scale": day_scale,
        "day_shock_variance": day_scale**2,
        "gauss_hermite_nodes": int(config["mech"]["gauss_hermite_nodes"]),
        "quadrature_check_nodes": int(config["mech"]["quadrature_check_nodes"]),
        "calibration_fingerprint": fitted.calibration_fingerprint,
    }


def _validate_real_fold(config, data):
    """Validate the immutable source fold used by the semantic 2019 test view."""

    expected, split = config["data"], data.split
    checks = {
        "train_start": expected["train_start"],
        "train_end": expected["train_end"],
        f"{expected['source_test_role']}_start": expected["test_start"],
        f"{expected['source_test_role']}_end": expected["test_end"],
    }
    for key, value in checks.items():
        if str(split.get(key)) != str(value):
            raise ValueError(f"Frozen real-data boundary mismatch for {key}")
    if expected["source_test_role"] not in set(split.get("evaluation_roles", [])):
        raise ValueError("The immutable real-data fold does not contain the configured 2019 source rows")
    if int(split.get("boundary_separation_days", -1)) != 3:
        raise ValueError("The real-data fold must preserve the three-day request-overlap gap")
    if expected.get("training_protocol") != "train_2013_2018_test_2019_fixed_final":
        raise ValueError("The real study requires the fixed-final train/test protocol")
    if len(data.order_num_cols) != int(expected["patient_dim"]):
        raise ValueError("Patient feature dimension differs from the frozen study")
    if len(data.day_cols) != int(expected["operational_day_dim"]):
        raise ValueError("Operational-day dimension differs from the frozen study")
    if int(expected.get("inventory_dim", 1)) != 1:
        raise ValueError("Opening inventory must remain one separate coordinate")
    groups = data.schema.get("information_groups", {})
    required = {"day_context", "day_basic", "day_clinical", "order_basic_num", "order_basic_cat"}
    if not required <= set(groups):
        raise ValueError("The final fold has no complete L0-L3 contract")
    if set(groups["day_context"] + groups["day_basic"] + groups["day_clinical"]) != set(data.day_cols):
        raise ValueError("L0-L3 groups do not partition the 22 day features")
    declared = config["groups"]["information_columns"]
    if set(groups["day_context"]) != set(declared["calendar"] + declared["history"]):
        raise ValueError("The fold and frozen config disagree on L0")
    if set(groups["day_basic"]) != set(declared["volume_pressure"]):
        raise ValueError("The fold and frozen config disagree on the L1 increment")
    expected_clinical = set(declared["all_patient_summaries"]) - set(declared["volume_pressure"])
    if set(groups["day_clinical"]) != expected_clinical:
        raise ValueError("The fold and frozen config disagree on the L2 increment")


def _load_real_test_data(config):
    """Load the immutable fold and expose 2019 as the sole test period."""

    source = FoldData(_path(config["data"]["processed_root"]) / config["data"]["fold"])
    _validate_real_fold(config, source)
    return TestWindowView(
        source,
        config["data"]["source_test_role"],
        config["data"]["test_start"],
        config["data"]["test_end"],
    )


def _comparison_spec(label):
    canonical = {"DeepSets-ETO": "Set-ETO", "Set-Transformer-ETO": "DAT-Scratch"}.get(label, label)
    if canonical in BASELINE_CONFIGS:
        cell = {"kind": "baseline", "backend": canonical}
        if canonical in NEURAL_TRANSFER_BASELINES:
            cell["transfer_mode"] = "full_finetune"
        return cell
    if canonical == "MDCEV-PTO":
        return {"kind": "MDCEV-PTO"}
    if canonical == "DAT":
        return {"kind": "DAT", "transfer_mode": "lora", "ablation": "full", "information": "full"}
    if canonical == "DAT-Scratch":
        return {"kind": "DAT", "transfer_mode": "scratch", "ablation": "full", "information": "full"}
    raise ValueError(f"Unknown P1 method {label}")


def experiment_plan(config, group):
    """Return the executable, frozen P1/P2/P3 cells."""
    if group == "comparison":
        return [{"label": label, **_comparison_spec(label)} for label in config["groups"]["comparison"]]
    if group == "ablation":
        mapping = {
            "DAT": ("lora", "full"),
            "No-SA": ("lora", "no_self_attention"),
            "No-State-Patient": ("lora", "no_day_query"),
            "No-Cross": ("lora", "no_day_query"),
            "Mean-Pool": ("lora", "mean_pool"),
            "Sum-Pool": ("lora", "sum_pool"),
            "DAT-Scratch": ("scratch", "full"),
            "Synthetic-Only": ("synthetic_only", "full"),
            "PT-Full-FT": ("full_finetune", "full"),
        }
        cells = []
        for label in config["groups"]["ablation"]:
            if label not in mapping:
                raise ValueError(f"Unknown P2 cell {label}")
            mode, ablation = mapping[label]
            cells.append(
                {"label": label, "kind": "DAT", "transfer_mode": mode, "ablation": ablation, "information": "full"}
            )
        return cells
    if group == "information":
        levels = list(config["groups"]["information"])
        if levels != ["L0", "L1", "L2", "L3"]:
            raise ValueError("P3 must be the ordered nested sequence L0-L3")
        return [
            {"label": level, "kind": "DAT", "transfer_mode": "lora", "ablation": "full", "information": level}
            for level in levels
        ]
    raise ValueError("Real group must be comparison, ablation, or information")


def _fixed_steps(model_config, steps, train_days, batch_size=None):
    selected = deepcopy(model_config)
    training = selected["training"]
    if batch_size is not None:
        training["batch_size"] = int(batch_size)
    if int(steps) > 0 and "batch_size" in training:
        training["max_steps"] = int(steps)
        per_epoch = ceil(int(train_days) / int(training["batch_size"]))
        training["epochs"] = max(1, ceil(int(steps) / per_epoch))
        training["patience"] = training["epochs"] + 1
    return selected


def _common_model_config(selected, config, data, seed):
    tau, target = _single_tau_target(config)
    selected = deepcopy(selected)
    selected.update(seed=int(seed), taus=[tau], targets=[target], selection_metric="MeanCost")
    selected["data_root"] = str(data.directory.parent)
    selected["output_root"] = str(_path(config["output"]["root"]))
    if "loss" in selected:
        selected["loss"]["taus"] = [tau]
    return selected


def _dat_config(config, data, seed, cell, *, pretraining=False):
    selected = load_config(_path(config["dat"]["config"]))
    schedule = config["dat"]["pretraining" if pretraining else "real_training"]
    selected = _fixed_steps(
        selected,
        int(schedule["steps"]),
        len(data.daily_split("train")),
        int(schedule["batch_size"]),
    )
    training = selected["training"]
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
            training[key] = schedule[key]
    if not pretraining:
        mode = cell.get("transfer_mode", "lora")
        profile = schedule["profiles"].get(mode, schedule["profiles"]["lora"])
        training.update(profile)
    selected = _common_model_config(selected, config, data, seed)
    selected["ablation"] = cell.get("ablation", "full")
    selected["information"] = cell.get("information", "full")
    return selected


EC_MOPE_TARGETS = {
    "EC-MoPE-H": ("D_mle", "oracle_q_mle"),
}


def _pretraining_sidecar_mismatches(saved, expected):
    """Return provenance fields that make a saved pretraining fit unsafe to reuse."""

    return sorted(key for key, value in expected.items() if saved.get(key) != value)


def _ec_mope_generation_provenance(config, synthetic=None):
    spec = config["ec_mope_pretraining"]
    root = _path(spec["synthetic_root"])
    generation_path = root / "generation.json"
    if not generation_path.is_file():
        raise FileNotFoundError("Run bridge --stage generate for EC-MoPE first")
    weights_path = _path(spec["weights_artifact"])
    calibration_path = _path(spec["feature_calibration_artifact"])
    if not weights_path.is_file() or not calibration_path.is_file():
        raise FileNotFoundError("EC-MoPE weights and feature calibration artifacts are required")
    generation = json.loads(generation_path.read_text(encoding="utf-8"))
    smoke = _is_smoke_runtime(config)
    expected = {
        "protocol_version": "ec_mope_h_dgp_v1",
        "n_train": 32 if smoke else int(spec["training_days"]),
        "n_test": 8 if smoke else int(spec["diagnostic_days"]),
        "feature_seed": int(spec["feature_seed"]),
        "diagnostic_seed": int(spec["diagnostic_seed"]),
        "chunk_days": int(spec["chunk_days"]),
        "expert_batch_size": int(spec["expert_batch_size"]),
        "patient_count_upper": int(spec["patient_count_upper"]),
        "common_random_numbers": bool(spec["common_random_numbers"]),
        "variants": [spec["primary_variant"]],
        "weights_artifact_sha256": sha256(weights_path),
        "feature_calibration_sha256": sha256(calibration_path),
        "patient_dimension": int(config["data"]["patient_dim"]),
        "day_dimension": int(config["data"]["operational_day_dim"])
        + int(config["data"]["inventory_dim"]),
    }
    mismatches = [key for key, value in expected.items() if generation.get(key) != value]
    if not np.isclose(
        float(generation.get("demand_unit", np.nan)), float(spec["demand_unit"]), rtol=0.0, atol=1e-12
    ):
        mismatches.append("demand_unit")
    if mismatches:
        raise ValueError(f"EC-MoPE generation provenance mismatch: {sorted(set(mismatches))}")
    if synthetic is not None:
        required = {"D", "D_mle", "oracle_q_mle"}
        if (
            synthetic.schema.get("schema_version") != "synthetic_ec_mope_h_v1"
            or not required <= set(synthetic.daily.columns)
        ):
            raise ValueError("DAT pretraining requires the EC-MoPE-H compact fold")
    return {
        "synthetic_root": str(root),
        "synthetic_generation_sha256": sha256(generation_path),
        "weights_artifact": str(weights_path),
        "weights_artifact_sha256": sha256(weights_path),
        "feature_calibration_artifact": str(calibration_path),
        "feature_calibration_sha256": sha256(calibration_path),
        "common_random_numbers": bool(spec["common_random_numbers"]),
    }


def _select_ec_mope_target(synthetic, pretraining_variant):
    try:
        target_col, oracle_col = EC_MOPE_TARGETS[pretraining_variant]
    except KeyError as exc:
        raise ValueError(f"Unknown EC-MoPE pretraining variant: {pretraining_variant}") from exc
    if target_col not in synthetic.daily or oracle_col not in synthetic.daily:
        raise ValueError(f"EC-MoPE fold omits {target_col} or {oracle_col}")
    target = synthetic.daily[target_col].to_numpy(float)
    if not np.isfinite(target).all() or (target < 0).any() or not np.allclose(
        target / 0.5, np.rint(target / 0.5), rtol=0.0, atol=1e-6
    ):
        raise ValueError("EC-MoPE targets must be finite nonnegative half-unit quantities")
    synthetic.daily["D"] = target
    return target_col, oracle_col


def _pretraining_diagnostics(prediction, synthetic, target_col, oracle_col, tau, upper):
    values = np.asarray(prediction, dtype=float)
    if values.shape != (len(synthetic.daily_split("eval")), 1) or not np.isfinite(values).all():
        raise ValueError("DAT produced invalid EC-MoPE diagnostic predictions")
    q = values[:, 0]
    evaluation = synthetic.daily_split("eval")
    demand = evaluation[target_col].to_numpy(float)
    residual = demand - q
    pinball = np.maximum(tau * residual, (tau - 1.0) * residual)
    training_demand = synthetic.daily_split("train")[target_col].to_numpy(float)
    baseline_q = higher_quantile(training_demand, tau)
    baseline_residual = demand - baseline_q
    baseline_pinball = np.maximum(tau * baseline_residual, (tau - 1.0) * baseline_residual)
    result = {
        "diagnostic_days": int(len(demand)),
        "pinball": float(pinball.mean()),
        "coverage": float((demand <= q).mean()),
        "unconditional_quantile": float(baseline_q),
        "unconditional_pinball": float(baseline_pinball.mean()),
        "pinball_gain_over_unconditional": float(baseline_pinball.mean() - pinball.mean()),
        "prediction_mean": float(q.mean()),
        "prediction_min": float(q.min()),
        "prediction_max": float(q.max()),
        "lower_boundary_share": float(np.isclose(q, 0.0, rtol=0.0, atol=1e-6).mean()),
        "upper_boundary_share": float(np.isclose(q, upper, rtol=0.0, atol=1e-6).mean()),
        "output_upper_bound": float(upper),
    }
    oracle = evaluation[oracle_col].to_numpy(float)
    if np.isfinite(oracle).all():
        oracle_residual = demand - oracle
        oracle_pinball = np.maximum(tau * oracle_residual, (tau - 1.0) * oracle_residual)
        result.update(
            oracle_pinball=float(oracle_pinball.mean()),
            excess_pinball_over_oracle=float(pinball.mean() - oracle_pinball.mean()),
            oracle_coverage=float((demand <= oracle).mean()),
            oracle_quantile_mean=float(oracle.mean()),
            oracle_quantile_max=float(oracle.max()),
            oracle_below_output_upper=bool((oracle < upper).all()),
        )
    return result


def _atomic_torch_save(value, output):
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        dir=output.parent, prefix=f".{output.name}.", suffix=".tmp", delete=False
    ) as handle:
        temporary = Path(handle.name)
    try:
        torch.save(value, temporary)
        temporary.replace(output)
    finally:
        temporary.unlink(missing_ok=True)


def _transfer_settings(config, cell, seed):
    mode = cell["transfer_mode"]
    settings = {"mode": mode}
    if mode != "scratch":
        variant = cell.get("ablation", "full")
        primary = config["ec_mope_pretraining"]["primary_variant"]
        if primary == "EC-MoPE-H" and variant == "full":
            from .baseline_transfer import dat_synthetic_checkpoint

            checkpoint = dat_synthetic_checkpoint(config, seed)
        else:
            checkpoint = _path(config["dat"]["pretrained_checkpoints"][primary][variant])
            if not checkpoint.is_file():
                raise FileNotFoundError("Run bridge --stage pretrain first")
            sidecar = checkpoint.with_suffix(checkpoint.suffix + ".json")
            if not sidecar.is_file():
                raise ValueError(f"Pretraining checkpoint has no provenance sidecar: {checkpoint}")
            provenance = json.loads(sidecar.read_text(encoding="utf-8"))
            generation = _ec_mope_generation_provenance(config)
            expected_steps = 2 if _is_smoke_runtime(config) else int(config["dat"]["pretraining"]["steps"])
            if not (
                provenance.get("complete")
                and provenance.get("structure") == variant
                and provenance.get("pretraining_variant") == primary
                and bool(provenance.get("smoke")) == _is_smoke_runtime(config)
                and int(provenance.get("optimizer_steps", -1)) == expected_steps
                and provenance.get("checkpoint_sha256") == sha256(checkpoint)
                and provenance.get("synthetic_generation_sha256") == generation["synthetic_generation_sha256"]
                and provenance.get("weights_artifact_sha256") == generation["weights_artifact_sha256"]
                and provenance.get("feature_calibration_sha256") == generation["feature_calibration_sha256"]
            ):
                raise ValueError(f"Pretraining checkpoint provenance mismatch: {checkpoint}")
        settings.update(checkpoint=checkpoint, strict=True)
    if mode == "lora":
        lora = config["transfer"]["lora"]
        settings.update(rank=int(lora["rank"]), alpha=float(lora["alpha"]))
        if lora.get("target_modules"):
            settings["target_modules"] = list(lora["target_modules"])
        if lora.get("modules_to_save"):
            settings["modules_to_save"] = list(lora["modules_to_save"])
    return settings


def run_bridge_pretrain(config, smoke=False):
    """Pretrain configured DAT structures on EC-MoPE-H labels."""
    if bool(smoke) != _is_smoke_runtime(config):
        raise ValueError("Smoke pretraining must use the isolated smoke output namespace")
    spec = config["ec_mope_pretraining"]
    synthetic = FoldData(_path(spec["synthetic_root"]))
    expected_train = 32 if smoke else int(spec["training_days"])
    expected_eval = 8 if smoke else int(spec["diagnostic_days"])
    if len(synthetic.daily_split("train")) != expected_train or len(synthetic.daily_split("eval")) != expected_eval:
        raise ValueError("EC-MoPE pretraining fold has unexpected train/diagnostic day counts")
    generation = _ec_mope_generation_provenance(config, synthetic)
    from datransformer.trainer import fit_predict as fit_dat

    tau = _single_tau_target(config)[0]
    fits = {}
    for pretraining_variant, variant_outputs in config["dat"]["pretrained_checkpoints"].items():
        target_col, oracle_col = _select_ec_mope_target(synthetic, pretraining_variant)
        for structure, path in variant_outputs.items():
            output = _path(path)
            sidecar = output.with_suffix(output.suffix + ".json")
            fit_key = f"{pretraining_variant}/{structure}"
            if output.exists() or sidecar.exists():
                if not output.is_file() or not sidecar.is_file():
                    raise ValueError(f"Incomplete pretraining checkpoint pair: {output}")
                saved = json.loads(sidecar.read_text(encoding="utf-8"))
                expected_steps = 2 if smoke else int(config["dat"]["pretraining"]["steps"])
                expected_sidecar = {
                    "complete": True,
                    "pretraining_variant": pretraining_variant,
                    "structure": structure,
                    "target_column": target_col,
                    "oracle_column": oracle_col,
                    "config_hash": config.get("_meta", {}).get("config_hash"),
                    "data_identity": synthetic.identity,
                    "optimizer_steps": expected_steps,
                    "checkpoint_sha256": sha256(output),
                    "synthetic_generation_sha256": generation["synthetic_generation_sha256"],
                    "weights_artifact_sha256": generation["weights_artifact_sha256"],
                    "feature_calibration_sha256": generation["feature_calibration_sha256"],
                }
                mismatches = _pretraining_sidecar_mismatches(saved, expected_sidecar)
                if mismatches:
                    raise ValueError(
                        f"Existing pretraining artifact is incompatible ({', '.join(mismatches)}): {output}"
                    )
                fits[fit_key] = saved
                continue
            selected = _dat_config(
                config,
                synthetic,
                int(config["seed"]),
                {"ablation": structure, "information": "full"},
                pretraining=True,
            )
            if smoke:
                selected["training"].update(max_steps=2, epochs=2)
            prediction, result, artifact = fit_dat(synthetic, selected)
            output.parent.mkdir(parents=True, exist_ok=True)
            _atomic_torch_save(artifact, output)
            upper = float(selected["model"]["head"]["output_upper_bound"])
            diagnostics = _pretraining_diagnostics(
                prediction, synthetic, target_col, oracle_col, tau, upper
            )
            fit = {
                "complete": True,
                "pretraining_variant": pretraining_variant,
                "structure": structure,
                "target_column": target_col,
                "oracle_column": oracle_col,
                "smoke": bool(smoke),
                "config_hash": config.get("_meta", {}).get("config_hash"),
                "data_identity": synthetic.identity,
                **generation,
                "checkpoint": str(output),
                "checkpoint_sha256": sha256(output),
                "optimizer_steps": int(result["scalar_fits"][str(tau)]["optimizer_steps"]),
                "diagnostics": diagnostics,
            }
            save_json(sidecar, fit)
            fits[fit_key] = fit
    return {
        "complete": True,
        "role": "matched EC-MoPE synthetic pretraining",
        "config_hash": config.get("_meta", {}).get("config_hash"),
        "data_identity": synthetic.identity,
        **generation,
        "fits": fits,
        "smoke": bool(smoke),
    }


def _baseline_cell_config(cell, config, data, seed, smoke):
    """Recreate the exact baseline configuration for fitting or artifact replay."""

    method = cell["backend"]
    selected = load_config(ROOT / BASELINE_CONFIGS[method])
    if method in STOCHASTIC_BASELINES:
        schedule = config["dat"]["real_training"]
        selected = _fixed_steps(
            selected,
            2 if smoke else int(schedule["steps"]),
            len(data.daily_split("train")),
            int(schedule["batch_size"]),
        )
        if cell.get("transfer_mode") == "full_finetune":
            for key in (
                "warmup_steps",
                "warmup_start_lr",
                "weight_decay",
                "gradient_clip",
            ):
                if key in schedule:
                    selected["training"][key] = schedule[key]
            selected["training"].update(schedule["profiles"]["full_finetune"])
    return _common_model_config(selected, config, data, seed)


def _fit_cell(cell, config, data, seed, smoke):
    if cell["kind"] == "baseline":
        method = cell["backend"]
        selected = _baseline_cell_config(cell, config, data, seed, smoke)
        if cell.get("transfer_mode") == "full_finetune":
            from .baseline_transfer import fit_transfer_predict, synthetic_checkpoint

            checkpoint = synthetic_checkpoint(selected, method, seed)
            prediction, result, artifact = fit_transfer_predict(method, data, selected, checkpoint)
            return prediction[:, 0], result, artifact
        prediction, result, artifact = fit_predict(method, data, selected)
        return prediction[:, 0], result, artifact
    if cell["kind"] == "MDCEV-PTO":
        from .mdcev_pto import predict_mdcev_pto

        mech = config["mech"]
        provenance = _mdcev_provenance(config)
        draws = 16 if smoke else int(mech.get("conditional_draws", 2048))
        chunk_paths = int(mech.get("conditional_chunk_paths", 256))
        prediction = predict_mdcev_pto(
            data,
            _path(mech["calibration_artifact"]),
            _path(mech["mdcev_artifact"]),
            tau=_single_tau_target(config)[0],
            draws=draws,
            chunk_paths=chunk_paths,
            seed=int(mech["seed"]),
        )
        return (
            prediction[:, 0],
            {
                "mode": "fixed_conditional_monte_carlo",
                "draws": draws,
                "chunk_paths": chunk_paths,
                **provenance,
            },
            None,
        )
    selected = _dat_config(config, data, seed, cell)
    if smoke:
        selected["training"].update(max_steps=2, epochs=1)
    from datransformer.trainer import fit_transfer_predict

    prediction, result, artifact = fit_transfer_predict(
        data, selected, _transfer_settings(config, cell, seed)
    )
    return prediction[:, 0], result, artifact


def _replay_cell_artifact(cell, config, data, seed, smoke, artifact_path):
    """Recompute test predictions from one completed interrupted-run checkpoint."""

    artifact = torch.load(artifact_path, map_location="cpu", weights_only=False)
    if cell["kind"] == "baseline":
        method = cell["backend"]
        selected = _baseline_cell_config(cell, config, data, seed, smoke)
    elif cell["kind"] == "DAT":
        method = "DAT"
        selected = _dat_config(config, data, seed, cell)
        settings = _transfer_settings(config, cell, seed)
        expected_base = Path(settings["checkpoint"]).resolve()
        recorded_base = artifact.get("base_checkpoint")
        if (
            artifact.get("transfer_mode") != cell.get("transfer_mode")
            or recorded_base is None
            or Path(recorded_base).resolve() != expected_base
        ):
            raise ValueError(f"DAT replay provenance mismatch for seed {seed}")
        adapters = artifact.get("scalar_adapters")
        tau = _single_tau_target(config)[0]
        if (
            not isinstance(adapters, list)
            or len(adapters) != 1
            or not np.isclose(float(adapters[0].get("tau", np.nan)), tau, rtol=0.0, atol=1e-12)
        ):
            raise ValueError(f"DAT replay adapter mismatch for seed {seed}")
    else:
        raise ValueError(f"{cell['label']} has no replayable fitted artifact")

    from .registry import backend as model_backend

    prediction = model_backend(method, "inference").predict_artifact(artifact, data, selected)
    values = np.asarray(prediction, dtype=float)
    if values.ndim == 2 and values.shape[1] == 1:
        values = values[:, 0]
    expected = len(data.daily_split("test"))
    if values.shape != (expected,) or not np.isfinite(values).all() or (values < 0).any():
        raise ValueError(f"Invalid replayed prediction for {cell['label']} seed {seed}")
    return values


def _validate_resumed_training(cell, config, data, seed, smoke, training_path):
    """Reject stale or partially written neural training sidecars before replay."""

    training = json.loads(training_path.read_text(encoding="utf-8"))
    expected_steps = 2 if smoke else int(config["dat"]["real_training"]["steps"])
    if cell["kind"] == "DAT":
        tau = str(_single_tau_target(config)[0])
        scalar = training.get("scalar_fits", {}).get(tau, {})
        if (
            training.get("training_mode") != cell.get("transfer_mode")
            or int(scalar.get("optimizer_steps", -1)) != expected_steps
            or scalar.get("checkpoint_policy") != "fixed_final"
            or scalar.get("validation_used") is not False
        ):
            raise ValueError(f"DAT training provenance mismatch for seed {seed}")
    elif cell["kind"] == "baseline" and cell["backend"] in STOCHASTIC_BASELINES:
        if (
            int(training.get("optimizer_steps", -1)) != expected_steps
            or training.get("checkpoint_policy") != "fixed_final"
            or training.get("validation_used") is not False
        ):
            raise ValueError(f"Baseline training provenance mismatch for {cell['label']} seed {seed}")
        if cell.get("transfer_mode") == "full_finetune":
            from .baseline_transfer import synthetic_checkpoint

            expected = synthetic_checkpoint(
                _baseline_cell_config(cell, config, data, seed, smoke),
                cell["backend"],
                seed,
            )
            if (
                training.get("transfer_mode") != "full_finetune"
                or training.get("pretraining_sha256") != sha256(expected)
            ):
                raise ValueError(f"Baseline transfer provenance mismatch for {cell['label']} seed {seed}")
    return training


def _cell_cache_key(cell):
    return tuple((key, json.dumps(value, sort_keys=True)) for key, value in sorted(cell.items()) if key != "label")


def _seeds_for(cell, config):
    stochastic = cell["kind"] == "DAT" or (cell["kind"] == "baseline" and cell["backend"] in STOCHASTIC_BASELINES)
    return [int(seed) for seed in config["dat"]["seeds"]] if stochastic else [int(config["seed"])]


def run_real_group(config, group, smoke=False, _shared_cache=None):
    """Run P1, P2, P3, or all three on the fixed 2019 test period."""
    if bool(smoke) != _is_smoke_runtime(config):
        raise ValueError("Smoke real experiments must use the isolated smoke output namespace")
    if group == "all":
        shared_cache = {} if _shared_cache is None else _shared_cache
        return {name: str(run_real_group(config, name, smoke, shared_cache)) for name in GROUP_NAMES}
    if group not in GROUP_NAMES:
        raise ValueError("Real group must be comparison, ablation, information, or all")
    data = _load_real_test_data(config)
    output = _path(config["output"]["root"]) / "real" / GROUP_NAMES[group]
    plan = experiment_plan(config, group)
    plan_payload = {
        "group": group,
        "cells": plan,
        "smoke": bool(smoke),
        "config_hash": config.get("_meta", {}).get("config_hash"),
    }
    resumed = False
    if output.exists():
        manifest_path = output / "manifest.json"
        if manifest_path.is_file():
            existing = json.loads(manifest_path.read_text(encoding="utf-8"))
            if existing.get("complete") and existing.get("config_hash") == config.get("_meta", {}).get("config_hash"):
                return output
            raise ValueError(f"Incompatible completed real-study output exists: {output}")
        plan_path = output / "plan.json"
        if not plan_path.is_file() or json.loads(plan_path.read_text(encoding="utf-8")) != plan_payload:
            raise ValueError(f"Incomplete real-study output has incompatible provenance: {output}")
        resumed = True
    else:
        output.mkdir(parents=True)
        save_json(output / "plan.json", plan_payload)
    predictions, seed_records = {}, []
    cache = {} if _shared_cache is None else _shared_cache
    for cell in plan:
        key = _cell_cache_key(cell)
        if key in cache:
            predictions[cell["label"]] = cache[key]
            seed_records.append({"method": cell["label"], "reused_from": cache[key]["source"]})
            continue
        values = []
        cell_seeds = _seeds_for(cell, config)
        for seed in cell_seeds:
            cell_dir = output / "fits" / cell["label"] / str(seed)
            artifact_path = cell_dir / "artifact.pt"
            training_path = cell_dir / "training.json"
            completed_pair = artifact_path.is_file() and training_path.is_file()
            if artifact_path.is_file() != training_path.is_file():
                raise ValueError(f"Incomplete checkpoint pair cannot be resumed: {cell_dir}")
            if completed_pair:
                _validate_resumed_training(
                    cell, config, data, seed, smoke, training_path
                )
                prediction = _replay_cell_artifact(
                    cell, config, data, seed, smoke, artifact_path
                )
                seed_records.append(
                    {
                        "method": cell["label"],
                        "seed": seed,
                        "resumed_from_checkpoint": str(artifact_path),
                    }
                )
            else:
                prediction, training, artifact = _fit_cell(cell, config, data, seed, smoke)
                cell_dir.mkdir(parents=True)
                save_json(training_path, training)
                if artifact is not None:
                    torch.save(artifact, artifact_path)
                seed_records.append({"method": cell["label"], "seed": seed})
            if prediction.shape != (len(data.daily_split("test")),):
                raise ValueError("A method returned misaligned predictions")
            values.append(prediction)
        payload = {"values": np.vstack(values), "seeds": cell_seeds, "source": cell["label"]}
        predictions[cell["label"]] = payload
        cache[key] = payload
    from .real_performance_metrics import evaluate_real_methods, paired_real_block_bootstrap

    arrays = {name: value["values"] for name, value in predictions.items()}
    daily = data.daily_split("test").reset_index(drop=True)
    train_demand = data.daily_split("train").D.to_numpy()
    tau, target = _single_tau_target(config)
    evaluation = evaluate_real_methods(
        arrays,
        daily.D.to_numpy(),
        daily.It.to_numpy(),
        train_demand,
        tau,
        target,
    )
    evaluated_predictions = evaluation["predictions"]
    quantile_columns = {"decision_day": daily.decision_day}
    for method, payload in predictions.items():
        for index, seed in enumerate(payload["seeds"]):
            quantile_columns[f"{method}__seed_{seed}"] = payload["values"][index]
    quantile_columns["SAA"] = evaluated_predictions["SAA"][0]
    quantile_columns["PerfectForesight"] = evaluated_predictions["PerfectForesight"][0]
    pd.DataFrame(quantile_columns).to_csv(output / "daily_quantiles.csv", index=False)
    seed_frame = evaluation["seed_metrics"].copy()
    seed_lookup = {method: payload["seeds"] for method, payload in predictions.items()}
    seed_frame["seed"] = [
        seed_lookup[row.method][int(row.seed_index)] if row.method in seed_lookup else np.nan
        for row in seed_frame.itertuples(index=False)
    ]
    seed_frame.to_csv(output / "seed_metrics.csv", index=False)
    evaluation["summary"].to_csv(output / "summary.csv", index=False)
    reference = {"comparison": config["evaluation"]["primary_reference"], "ablation": "DAT", "information": "L3"}[group]
    if reference not in arrays:
        raise ValueError(f"Primary reference {reference} is absent from {group}")
    bootstrap = config["evaluation"]["bootstrap"]
    comparison_methods = [
        method
        for method in arrays
        if method != reference and predictions[method]["source"] == method
    ] + ["SAA", "PerfectForesight"]
    kwargs = dict(
        evaluation=evaluation,
        reference=reference,
        comparison_methods=comparison_methods,
        replicates=100 if smoke else int(bootstrap["replicates"]),
    )
    inference = paired_real_block_bootstrap(
        **kwargs, block_days=int(bootstrap["block_days"]), seed=int(config["seed"])
    )
    robust = paired_real_block_bootstrap(
        **kwargs, block_days=int(bootstrap["robustness_block_days"]), seed=int(config["seed"]) + 1
    )
    pd.DataFrame(inference).to_csv(output / "paired_block_bootstrap_7d.csv", index=False)
    pd.DataFrame(robust).to_csv(output / "paired_block_bootstrap_14d.csv", index=False)
    if group == "information":
        for block_days, suffix, block_seed in (
            (int(bootstrap["block_days"]), "7d", int(config["seed"]) + 10),
            (int(bootstrap["robustness_block_days"]), "14d", int(config["seed"]) + 11),
        ):
            increments = []
            for lower, upper in (("L0", "L1"), ("L1", "L2"), ("L2", "L3")):
                increment_evaluation = evaluate_real_methods(
                    {lower: arrays[lower], upper: arrays[upper]},
                    daily.D.to_numpy(),
                    daily.It.to_numpy(),
                    train_demand,
                    tau,
                    target,
                )
                rows = paired_real_block_bootstrap(
                    increment_evaluation,
                    lower,
                    comparison_methods=[upper],
                    replicates=100 if smoke else int(bootstrap["replicates"]),
                    block_days=block_days,
                    seed=block_seed,
                )
                for row in rows:
                    row["contrast"] = f"{upper}-{lower}"
                increments.extend(rows)
            pd.DataFrame(holm_adjust(increments)).to_csv(
                output / f"information_increment_bootstrap_{suffix}.csv", index=False
            )
    save_json(output / "seed_runs.json", seed_records)
    manifest = {
        "complete": True,
        "group": group,
        "name": GROUP_NAMES[group],
        "config_hash": config.get("_meta", {}).get("config_hash"),
        "data_identity": data.identity,
        "source_evaluation_role": data.source_role,
        "validation_used": False,
        "resumed_interrupted_run": resumed,
        "checkpoint_policy": config["dat"]["real_training"]["checkpoint_policy"],
        "evaluation_period": [str(config["data"]["test_start"]), str(config["data"]["test_end"])],
        "training_protocol": config["data"]["training_protocol"],
        "metrics": ["MeanCost", f"Coverage_{tau:g}", f"SL_{target:g}", "Pinball", "P"],
        "benchmarks": {
            "lower": "SAA",
            "upper": "PerfectForesight",
            "formula": "(C_SAA-C_method)/(C_SAA-C_PerfectForesight)",
        },
        "forbidden_metrics": ["P_Oracle", "P_vs_SAA"],
        "primary_reference": reference,
        "artifacts": {
            str(path.relative_to(output)): sha256(path)
            for path in output.rglob("*")
            if path.is_file() and path.name != "manifest.json"
        },
    }
    save_json(output / "manifest.json", manifest)
    return output


def _reuse_p1_dat_reference(config, data, daily):
    """Load the frozen P1 DAT-LoRA paths used by the focused PT-Full contrast."""

    source = _path(config["output"]["root"]) / "real" / GROUP_NAMES["comparison"]
    manifest_path = source / "manifest.json"
    quantiles_path = source / "daily_quantiles.csv"
    if not manifest_path.is_file() or not quantiles_path.is_file():
        raise FileNotFoundError("Run real --group comparison before real --group dat-full")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    expected_period = [str(config["data"]["test_start"]), str(config["data"]["test_end"])]
    if not (
        manifest.get("complete")
        and manifest.get("group") == "comparison"
        and manifest.get("config_hash") == config.get("_meta", {}).get("config_hash")
        and manifest.get("data_identity") == data.identity
        and manifest.get("evaluation_period") == expected_period
    ):
        raise ValueError("The frozen P1 DAT reference has incompatible provenance")
    quantiles_hash = sha256(quantiles_path)
    if manifest.get("artifacts", {}).get("daily_quantiles.csv") != quantiles_hash:
        raise ValueError("The frozen P1 DAT predictions fail their manifest hash")

    frame = pd.read_csv(quantiles_path, parse_dates=["decision_day"])
    seeds = [int(seed) for seed in config["dat"]["seeds"]]
    columns = [f"DAT__seed_{seed}" for seed in seeds]
    if any(column not in frame for column in columns):
        raise ValueError("The frozen P1 DAT reference does not contain every configured seed")
    expected_days = pd.to_datetime(daily.decision_day).reset_index(drop=True)
    if (
        len(frame) != len(expected_days)
        or frame.decision_day.duplicated().any()
        or not frame.decision_day.reset_index(drop=True).equals(expected_days)
    ):
        raise ValueError("The frozen P1 DAT predictions do not align exactly to the test days")
    values = frame[columns].to_numpy(float).T
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("The frozen P1 DAT predictions are invalid")
    return values, {
        "source_p1_directory": str(source),
        "source_p1_manifest_sha256": sha256(manifest_path),
        "source_p1_daily_quantiles_sha256": quantiles_hash,
    }


def run_dat_full_ablation(config, smoke=False):
    """Fit only DAT PT-Full and contrast it with the frozen P1 DAT-LoRA paths."""

    if bool(smoke) != _is_smoke_runtime(config):
        raise ValueError("Smoke DAT PT-Full runs must use the isolated smoke output namespace")
    data = _load_real_test_data(config)
    output = _path(config["output"]["root"]) / "real" / DAT_FULL_GROUP
    if output.exists():
        manifest_path = output / "manifest.json"
        if manifest_path.is_file():
            existing = json.loads(manifest_path.read_text(encoding="utf-8"))
            if existing.get("complete") and existing.get("config_hash") == config.get("_meta", {}).get(
                "config_hash"
            ):
                return output
        raise ValueError(f"Incomplete or incompatible DAT PT-Full output exists: {output}")

    daily = data.daily_split("test").sort_values("decision_day", kind="stable").reset_index(drop=True)
    dat_lora, source = _reuse_p1_dat_reference(config, data, daily)
    output.mkdir(parents=True)
    cell = {
        "label": "PT-Full-FT",
        "kind": "DAT",
        "transfer_mode": "full_finetune",
        "ablation": "full",
        "information": "full",
    }
    seeds = _seeds_for(cell, config)
    save_json(
        output / "plan.json",
        {
            "group": "dat-full",
            "cells": [cell],
            "reference": "DAT",
            "reference_source": source,
            "smoke": bool(smoke),
            "config_hash": config.get("_meta", {}).get("config_hash"),
        },
    )
    values, seed_records = [], []
    for seed in seeds:
        prediction, training, artifact = _fit_cell(cell, config, data, seed, smoke)
        if prediction.shape != (len(daily),):
            raise ValueError("DAT PT-Full returned misaligned predictions")
        values.append(prediction)
        cell_dir = output / "fits" / cell["label"] / str(seed)
        cell_dir.mkdir(parents=True)
        save_json(cell_dir / "training.json", training)
        if artifact is not None:
            torch.save(artifact, cell_dir / "artifact.pt")
        seed_records.append({"method": cell["label"], "seed": seed})

    from .real_performance_metrics import evaluate_real_methods, paired_real_block_bootstrap

    arrays = {"DAT": dat_lora, "PT-Full-FT": np.vstack(values)}
    tau, target = _single_tau_target(config)
    evaluation = evaluate_real_methods(
        arrays,
        daily.D.to_numpy(),
        daily.It.to_numpy(),
        data.daily_split("train").D.to_numpy(),
        tau,
        target,
    )
    evaluated = evaluation["predictions"]
    columns = {"decision_day": daily.decision_day}
    for method in ("DAT", "PT-Full-FT"):
        for index, seed in enumerate(seeds):
            columns[f"{method}__seed_{seed}"] = arrays[method][index]
    columns["SAA"] = evaluated["SAA"][0]
    columns["PerfectForesight"] = evaluated["PerfectForesight"][0]
    pd.DataFrame(columns).to_csv(output / "daily_quantiles.csv", index=False)

    seed_frame = evaluation["seed_metrics"].copy()
    seed_lookup = {"DAT": seeds, "PT-Full-FT": seeds}
    seed_frame["seed"] = [
        seed_lookup[row.method][int(row.seed_index)] if row.method in seed_lookup else np.nan
        for row in seed_frame.itertuples(index=False)
    ]
    seed_frame.to_csv(output / "seed_metrics.csv", index=False)
    evaluation["summary"].to_csv(output / "summary.csv", index=False)

    bootstrap = config["evaluation"]["bootstrap"]
    kwargs = dict(
        evaluation=evaluation,
        reference="DAT",
        comparison_methods=["PT-Full-FT", "SAA", "PerfectForesight"],
        replicates=100 if smoke else int(bootstrap["replicates"]),
    )
    inference = paired_real_block_bootstrap(
        **kwargs, block_days=int(bootstrap["block_days"]), seed=int(config["seed"])
    )
    robust = paired_real_block_bootstrap(
        **kwargs,
        block_days=int(bootstrap["robustness_block_days"]),
        seed=int(config["seed"]) + 1,
    )
    pd.DataFrame(inference).to_csv(output / "paired_block_bootstrap_7d.csv", index=False)
    pd.DataFrame(robust).to_csv(output / "paired_block_bootstrap_14d.csv", index=False)
    save_json(output / "seed_runs.json", seed_records)
    save_json(
        output / "manifest.json",
        {
            "complete": True,
            "group": "dat-full",
            "name": DAT_FULL_GROUP,
            "config_hash": config.get("_meta", {}).get("config_hash"),
            "data_identity": data.identity,
            "source_evaluation_role": data.source_role,
            "validation_used": False,
            "checkpoint_policy": config["dat"]["real_training"]["checkpoint_policy"],
            "evaluation_period": [str(config["data"]["test_start"]), str(config["data"]["test_end"])],
            "training_protocol": config["data"]["training_protocol"],
            "methods": ["DAT", "PT-Full-FT", "SAA", "PerfectForesight"],
            "primary_reference": "DAT",
            "benchmarks": {
                "lower": "SAA",
                "upper": "PerfectForesight",
                "formula": "(C_SAA-C_method)/(C_SAA-C_PerfectForesight)",
            },
            **source,
            "artifacts": {
                str(path.relative_to(output)): sha256(path)
                for path in output.rglob("*")
                if path.is_file() and path.name != "manifest.json"
            },
        },
    )
    return output


def run_iid_baselines(config, smoke=False):
    """Run only MDCEV-PTO and unconditional SAA on the frozen IID test fold.

    This lightweight entry point deliberately skips DAT and every trained
    comparison model.  It is used immediately after a new structural MLE to
    verify its held-out operational behavior before launching P1/P2/P3.
    """
    if bool(smoke) != _is_smoke_runtime(config):
        raise ValueError("Smoke IID baselines must use the isolated smoke output namespace")
    data = FoldData(_path(config["data"]["processed_root"]) / config["data"]["fold"])
    _validate_real_fold(config, data)
    output = _path(config["output"]["root"]) / "real" / "iid-mdcev-saa"
    if output.exists():
        manifest_path = output / "manifest.json"
        if manifest_path.is_file():
            existing = json.loads(manifest_path.read_text(encoding="utf-8"))
            if existing.get("complete") and existing.get("config_hash") == config.get("_meta", {}).get("config_hash"):
                return output
        raise ValueError(f"Incomplete or incompatible IID-baseline output exists: {output}")
    output.mkdir(parents=True)

    daily = data.daily_split("test").sort_values("decision_day", kind="stable").reset_index(drop=True)
    tau, target = _single_tau_target(config)
    train_demand = data.daily_split("train").D.to_numpy(float)
    saa_value = higher_quantile(train_demand, tau)
    saa = np.full(len(daily), saa_value, dtype=float)
    mech = config["mech"]
    provenance = _mdcev_provenance(config)
    draws = 16 if smoke else int(mech["conditional_draws"])
    from .mdcev_pto import predict_mdcev_pto

    mdcev = predict_mdcev_pto(
        data,
        _path(mech["calibration_artifact"]),
        _path(mech["mdcev_artifact"]),
        tau=tau,
        draws=draws,
        chunk_paths=int(mech["conditional_chunk_paths"]),
        seed=int(mech["seed"]),
    )[:, 0]
    predictions = {"MDCEV-PTO": mdcev, "SAA": saa}
    pd.DataFrame({"decision_day": daily.decision_day, "MDCEV-PTO": mdcev, "SAA": saa}).to_csv(
        output / "daily_quantiles.csv", index=False
    )

    rows = []
    for method, values in predictions.items():
        result = evaluate(
            values[:, None],
            daily.D.to_numpy(float),
            daily.It.to_numpy(float),
            train_demand,
            [tau],
            [target],
        )[0]
        rows.append(
            {
                "method": method,
                "MeanCost": result["MeanCost"],
                f"Coverage_{tau:g}": result["coverage"],
                f"SL_{target:g}": result["SL_G"],
                "Pinball": result["pinball"],
                "P_vs_SAA": result["P"],
                "mean_allocation": result["mean_q"],
                "zero_allocation_share": result["binding_share"],
                "test_days": result["days"],
            }
        )
    pd.DataFrame(rows).to_csv(output / "summary.csv", index=False)

    bootstrap = config["evaluation"]["bootstrap"]
    bootstrap_kwargs = dict(
        predictions=predictions,
        reference="SAA",
        demand=daily.D.to_numpy(float),
        inventory=daily.It.to_numpy(float),
        training_demand=train_demand,
        tau=tau,
        target=target,
        replicates=100 if smoke else int(bootstrap["replicates"]),
    )
    for block_days, suffix, block_seed in (
        (int(bootstrap["block_days"]), "7d", int(config["seed"])),
        (int(bootstrap["robustness_block_days"]), "14d", int(config["seed"]) + 1),
    ):
        inference = paired_moving_block_bootstrap(
            **bootstrap_kwargs,
            block_days=block_days,
            seed=block_seed,
        )
        pd.DataFrame(inference).to_csv(output / f"paired_block_bootstrap_{suffix}.csv", index=False)

    save_json(
        output / "manifest.json",
        {
            "complete": True,
            "group": "iid-mdcev-saa",
            "config_hash": config.get("_meta", {}).get("config_hash"),
            "data_identity": data.identity,
            "evaluation_period": [str(config["data"]["test_start"]), str(config["data"]["test_end"])],
            "draws": draws,
            "metrics": ["MeanCost", f"Coverage_{tau:g}", f"SL_{target:g}", "Pinball", "P_vs_SAA"],
            "saa_training_quantile": saa_value,
            **provenance,
            "artifacts": {
                str(path.relative_to(output)): sha256(path)
                for path in output.rglob("*")
                if path.is_file() and path.name != "manifest.json"
            },
        },
    )
    return output


def _reuse_frozen_iid_mdcev(config, data, daily, provenance):
    """Load the already-evaluated MDCEV path after strict provenance checks."""

    source = _path(config["output"]["root"]) / "real" / "iid-mdcev-saa"
    manifest_path = source / "manifest.json"
    quantiles_path = source / "daily_quantiles.csv"
    if not manifest_path.is_file() or not quantiles_path.is_file():
        raise FileNotFoundError("Run real --group iid-mdcev-saa before the exploratory NB comparison")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not manifest.get("complete") or manifest.get("group") != "iid-mdcev-saa":
        raise ValueError("The frozen IID MDCEV source is incomplete or has the wrong role")
    expected_period = [str(config["data"]["test_start"]), str(config["data"]["test_end"])]
    if (
        manifest.get("data_identity") != data.identity
        or manifest.get("evaluation_period") != expected_period
        or int(manifest.get("draws", -1)) != int(config["mech"]["conditional_draws"])
    ):
        raise ValueError("The frozen IID MDCEV source uses a different data period or simulation budget")
    recorded_hash = manifest.get("artifacts", {}).get("daily_quantiles.csv")
    quantiles_hash = sha256(quantiles_path)
    if recorded_hash != quantiles_hash:
        raise ValueError("The frozen IID MDCEV daily predictions fail their manifest hash")

    path_independent_fields = (
        "mdcev_artifact_sha256",
        "mdcev_rank",
        "phi_day_dimension",
        "inventory_enters_phi",
        "outside_good",
        "hospital_target_inventory",
        "patient_allocation_cap",
        "gamma_intercept_mode",
        "gamma_intercept_source",
        "gamma_intercept_anchor",
        "gamma_anchor_source",
        "selection_metric",
        "selection_period",
        "error_scale",
        "gumbel_scale_mode",
        "gumbel_scale",
        "day_shock_scale_mode",
        "day_shock_scale",
        "day_shock_variance",
        "gauss_hermite_nodes",
        "quadrature_check_nodes",
        "calibration_fingerprint",
    )
    for field in path_independent_fields:
        expected, observed = provenance.get(field), manifest.get(field)
        try:
            matches = (
                np.isclose(float(observed), expected, rtol=0.0, atol=1e-12)
                if isinstance(expected, float)
                else observed == expected
            )
        except (TypeError, ValueError):
            matches = False
        if not matches:
            raise ValueError(f"The frozen IID MDCEV source has incompatible provenance: {field}")

    frame = pd.read_csv(quantiles_path, parse_dates=["decision_day"])
    if list(frame.columns) != ["decision_day", "MDCEV-PTO", "SAA"]:
        raise ValueError("The frozen IID MDCEV prediction schema is incompatible")
    expected_days = daily.decision_day.reset_index(drop=True)
    if (
        len(frame) != len(expected_days)
        or frame.decision_day.duplicated().any()
        or not frame.decision_day.reset_index(drop=True).equals(expected_days)
    ):
        raise ValueError("The frozen IID MDCEV predictions do not align exactly to the test days")
    values = frame["MDCEV-PTO"].to_numpy(float)
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("The frozen IID MDCEV predictions are invalid")
    return values[None, :], {
        "reused_mdcev": True,
        "source_iid_mdcev_directory": str(source),
        "source_iid_mdcev_manifest_sha256": sha256(manifest_path),
        "source_iid_mdcev_daily_quantiles_sha256": quantiles_hash,
    }


def run_iid_nb(config, smoke=False):
    """Fit the fixed-input NB baseline and compare it with SAA and MDCEV-PTO.

    NB is fitted independently for the five frozen real-data seeds using only
    the 2013--2018 training split.  The 2019 validation split is not consumed.
    Since this comparator was introduced after the 2020 test was unblinded,
    its manifest explicitly labels the exercise as exploratory.
    """

    if bool(smoke) != _is_smoke_runtime(config):
        raise ValueError("Smoke NB evaluation must use the isolated smoke output namespace")
    data = FoldData(_path(config["data"]["processed_root"]) / config["data"]["fold"])
    _validate_real_fold(config, data)
    output = _path(config["output"]["root"]) / "real" / "iid-nb"
    if output.exists():
        manifest_path = output / "manifest.json"
        if manifest_path.is_file():
            existing = json.loads(manifest_path.read_text(encoding="utf-8"))
            if existing.get("complete") and existing.get("config_hash") == config.get("_meta", {}).get(
                "config_hash"
            ):
                return output
        raise ValueError(f"Incomplete or incompatible NB output exists: {output}")
    output.mkdir(parents=True)

    daily = data.daily_split("test").sort_values("decision_day", kind="stable").reset_index(drop=True)
    train_demand = data.daily_split("train").D.to_numpy(float)
    tau, target = _single_tau_target(config)
    seeds = [int(seed) for seed in config["dat"]["seeds"]]
    nb_values = []
    training_records = []
    cell = {"label": "NB", "kind": "baseline", "backend": "NB"}
    for seed in seeds:
        prediction, training, artifact = _fit_cell(cell, config, data, seed, smoke)
        prediction = np.asarray(prediction, dtype=float)
        if prediction.shape != (len(daily),) or not np.isfinite(prediction).all() or (prediction < 0).any():
            raise ValueError("NB returned invalid or misaligned test quantiles")
        nb_values.append(prediction)
        fit_dir = output / "fits" / "NB" / str(seed)
        fit_dir.mkdir(parents=True)
        save_json(fit_dir / "training.json", training)
        if artifact is not None:
            torch.save(artifact, fit_dir / "artifact.pt")
        training_records.append({"method": "NB", "seed": seed})
    nb_values = np.vstack(nb_values)

    saa_value = higher_quantile(train_demand, tau)
    saa = np.full((1, len(daily)), saa_value, dtype=float)
    mech = config["mech"]
    provenance = _mdcev_provenance(config)
    draws = 16 if smoke else int(mech["conditional_draws"])
    mdcev, reuse = _reuse_frozen_iid_mdcev(config, data, daily, provenance)
    predictions = {"NB": nb_values, "MDCEV-PTO": mdcev, "SAA": saa}

    quantile_columns = {"decision_day": daily.decision_day}
    for index, seed in enumerate(seeds):
        quantile_columns[f"NB__seed_{seed}"] = nb_values[index]
    quantile_columns["MDCEV-PTO"] = mdcev[0]
    quantile_columns["SAA"] = saa[0]
    pd.DataFrame(quantile_columns).to_csv(output / "daily_quantiles.csv", index=False)

    seed_metrics = []
    method_seeds = {"NB": seeds, "MDCEV-PTO": [int(mech["seed"])], "SAA": [int(config["seed"])]}
    for method, values in predictions.items():
        for seed, prediction in zip(method_seeds[method], values):
            result = evaluate(
                prediction[:, None],
                daily.D.to_numpy(float),
                daily.It.to_numpy(float),
                train_demand,
                [tau],
                [target],
            )[0]
            seed_metrics.append(
                {
                    "method": method,
                    "seed": seed,
                    "MeanCost": result["MeanCost"],
                    f"Coverage_{tau:g}": result["coverage"],
                    f"SL_{target:g}": result["SL_G"],
                    "Pinball": result["pinball"],
                    "P_vs_SAA": result["P"],
                    "mean_allocation": result["mean_q"],
                    "zero_allocation_share": result["binding_share"],
                    "test_days": result["days"],
                }
            )
    seed_frame = pd.DataFrame(seed_metrics)
    seed_frame.to_csv(output / "seed_metrics.csv", index=False)
    metric_columns = [
        "MeanCost",
        f"Coverage_{tau:g}",
        f"SL_{target:g}",
        "Pinball",
        "P_vs_SAA",
        "mean_allocation",
        "zero_allocation_share",
    ]
    summary = []
    for method, frame in seed_frame.groupby("method", sort=False):
        row = {"method": method, "seeds": len(frame), "test_days": int(frame["test_days"].iloc[0])}
        for metric in metric_columns:
            row[metric] = float(frame[metric].mean())
            row[f"{metric}_seed_sd"] = float(frame[metric].std(ddof=1)) if len(frame) > 1 else 0.0
        summary.append(row)
    pd.DataFrame(summary).to_csv(output / "summary.csv", index=False)

    bootstrap = config["evaluation"]["bootstrap"]
    common = dict(
        demand=daily.D.to_numpy(float),
        inventory=daily.It.to_numpy(float),
        training_demand=train_demand,
        tau=tau,
        target=target,
        replicates=100 if smoke else int(bootstrap["replicates"]),
    )
    for block_days, suffix, block_seed in (
        (int(bootstrap["block_days"]), "7d", int(config["seed"])),
        (int(bootstrap["robustness_block_days"]), "14d", int(config["seed"]) + 1),
    ):
        versus_saa = paired_moving_block_bootstrap(
            predictions,
            "SAA",
            block_days=block_days,
            seed=block_seed,
            **common,
        )
        pd.DataFrame(versus_saa).to_csv(output / f"paired_block_bootstrap_vs_saa_{suffix}.csv", index=False)
        versus_mdcev = paired_moving_block_bootstrap(
            {"NB": nb_values, "MDCEV-PTO": mdcev},
            "MDCEV-PTO",
            block_days=block_days,
            seed=block_seed + 10,
            **common,
        )
        pd.DataFrame(versus_mdcev).to_csv(
            output / f"paired_block_bootstrap_nb_vs_mdcev_{suffix}.csv", index=False
        )

    save_json(output / "seed_runs.json", training_records)
    save_json(
        output / "manifest.json",
        {
            "complete": True,
            "group": "iid-nb",
            "evaluation_status": "post_unblinding_exploratory",
            "config_hash": config.get("_meta", {}).get("config_hash"),
            "data_identity": data.identity,
            "training_period": [str(config["data"]["train_start"]), str(config["data"]["train_end"])],
            "validation_used": False,
            "evaluation_period": [str(config["data"]["test_start"]), str(config["data"]["test_end"])],
            "methods": ["NB", "MDCEV-PTO", "SAA"],
            "nb_seeds": seeds,
            "nb_config": str(_path(BASELINE_CONFIGS["NB"])),
            "nb_config_sha256": sha256(_path(BASELINE_CONFIGS["NB"])),
            "saa_training_quantile": saa_value,
            "mdcev_draws": draws,
            **reuse,
            **provenance,
            "artifacts": {
                str(path.relative_to(output)): sha256(path)
                for path in output.rglob("*")
                if path.is_file() and path.name != "manifest.json"
            },
        },
    )
    return output


def summarize_real_study(config, run):
    """Return a compact summary for one completed P1/P2/P3 directory."""
    requested = Path(run)
    candidates = [requested, _path(config["output"]["root"]) / "real" / requested]
    directory = next((path.resolve() for path in candidates if path.is_dir()), None)
    if directory is None:
        raise FileNotFoundError(f"No completed real-study run found for {run}")
    if not (directory / "manifest.json").is_file():
        children = [child for child in directory.iterdir() if (child / "manifest.json").is_file()]
        return {"run": str(directory), "groups": [summarize_real_study(config, child) for child in children]}
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    summary = pd.read_csv(directory / "summary.csv")
    result = {
        "run": str(directory),
        "group": manifest["group"],
        "methods": summary["method"].tolist(),
        "test_days": int(summary["test_days"].iloc[0]),
        "summary": str(directory / "summary.csv"),
    }
    if manifest["group"] == "iid-nb":
        result.update(
            bootstrap_vs_saa_7d=str(directory / "paired_block_bootstrap_vs_saa_7d.csv"),
            bootstrap_vs_saa_14d=str(directory / "paired_block_bootstrap_vs_saa_14d.csv"),
            bootstrap_nb_vs_mdcev_7d=str(directory / "paired_block_bootstrap_nb_vs_mdcev_7d.csv"),
            bootstrap_nb_vs_mdcev_14d=str(directory / "paired_block_bootstrap_nb_vs_mdcev_14d.csv"),
        )
    else:
        result.update(
            bootstrap_7d=str(directory / "paired_block_bootstrap_7d.csv"),
            bootstrap_14d=str(directory / "paired_block_bootstrap_14d.csv"),
        )
    if manifest["group"] == "information":
        result["information_increments_7d"] = str(directory / "information_increment_bootstrap_7d.csv")
        result["information_increments_14d"] = str(directory / "information_increment_bootstrap_14d.csv")
    return result


__all__ = [
    "experiment_plan",
    "run_bridge_pretrain",
    "run_dat_full_ablation",
    "run_iid_baselines",
    "run_iid_nb",
    "run_real_group",
    "summarize_real_study",
]
