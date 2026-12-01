"""Three-period P1/P2/P3 real-study orchestration.

Models are fitted on 2013--2018, selected on 2019 validation data, and
evaluated once on the untouched 2020 test period.
"""

from __future__ import annotations

from copy import deepcopy
from math import ceil
from pathlib import Path
import json

import numpy as np
import pandas as pd
import torch
import yaml

from .config import load_config
from .data import FoldData
from .evaluation import evaluate, higher_quantile, holm_adjust, paired_moving_block_bootstrap
from .io import save_json, sha256
from .training import fit_predict


ROOT = Path(__file__).resolve().parents[2]
GROUP_NAMES = {"comparison": "P1-comparison", "ablation": "P2-ablation", "information": "P3-information"}
BASELINE_CONFIGS = {
    "SAA": "SAA/SAA/configs/main.yaml",
    "wSAA": "SAA/wSAA/configs/main.yaml",
    "LQR": "QR/LQR/configs/main.yaml",
    "GBQR": "QR/GBQR/configs/main.yaml",
    "DeepQR": "QR/DeepQR/configs/main.yaml",
    "NB": "QR/NB/configs/main.yaml",
    "Set-ETO": "ETO/Set-ETO/configs/main.yaml",
}
STOCHASTIC_BASELINES = {"wSAA", "DeepQR", "NB", "Set-ETO"}
HPTO_CONFIG = "H-PTO/configs/main.yaml"
HPTO_ARTIFACT = "outputs/new/artifacts/hpto_train2013_2018_b0_gh11.npz"


def _path(value):
    path = Path(value)
    return path.resolve() if path.is_absolute() else (ROOT / path).resolve()


def _is_smoke_runtime(config):
    return _path(config["output"]["root"]).name.lower() == "smoke"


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
        "selection_period": [
            str(config["data"]["validation_start"]),
            str(config["data"]["validation_end"]),
        ],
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
    expected, split = config["data"], data.split
    checks = {
        "train_start": expected["train_start"],
        "train_end": expected["train_end"],
        "validation_start": expected["validation_start"],
        "validation_end": expected["validation_end"],
        "test_start": expected["test_start"],
        "test_end": expected["test_end"],
    }
    for key, value in checks.items():
        if str(split.get(key)) != str(value):
            raise ValueError(f"Frozen real-data boundary mismatch for {key}")
    if set(split.get("evaluation_roles", [])) != {"validation", "test"}:
        raise ValueError("The real-data fold must expose independent 2019 validation and 2020 test periods")
    if int(split.get("boundary_separation_days", -1)) != 3:
        raise ValueError("The real-data fold must preserve both three-day request-overlap gaps")
    if expected.get("training_protocol") != "train_2013_2018_validate_2019_test_2020":
        raise ValueError("The real study requires the strict train/validation/test protocol")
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


def _comparison_spec(label):
    canonical = {"DeepSets-ETO": "Set-ETO", "Set-Transformer-ETO": "DAT-Scratch"}.get(label, label)
    if canonical in BASELINE_CONFIGS:
        return {"kind": "baseline", "backend": canonical}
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
    selected.update(seed=int(seed), taus=[tau], targets=[target])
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
    for key in ("learning_rate", "minimum_lr", "warmup_steps", "warmup_start_lr", "weight_decay"):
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


def _transfer_settings(config, cell):
    mode = cell["transfer_mode"]
    settings = {"mode": mode}
    if mode != "scratch":
        variant = cell.get("ablation", "full")
        checkpoint = _path(config["dat"]["pretrained_checkpoints"][variant])
        if not checkpoint.is_file():
            raise FileNotFoundError("Run bridge --stage pretrain first")
        sidecar = checkpoint.with_suffix(checkpoint.suffix + ".json")
        if not sidecar.is_file():
            raise ValueError(f"Pretraining checkpoint has no provenance sidecar: {checkpoint}")
        provenance = json.loads(sidecar.read_text(encoding="utf-8"))
        mdcev = _mdcev_provenance(config)
        expected_steps = 2 if _is_smoke_runtime(config) else int(config["dat"]["pretraining"]["steps"])
        if not (
            provenance.get("complete")
            and provenance.get("variant") == variant
            and provenance.get("config_hash") == config.get("_meta", {}).get("config_hash")
            and bool(provenance.get("smoke")) == _is_smoke_runtime(config)
            and int(provenance.get("optimizer_steps", -1)) == expected_steps
            and provenance.get("checkpoint_sha256") == sha256(checkpoint)
            and provenance.get("mdcev_artifact_sha256") == mdcev["mdcev_artifact_sha256"]
            and provenance.get("gamma_intercept_mode") == mdcev["gamma_intercept_mode"]
            and provenance.get("gamma_intercept_source") == mdcev["gamma_intercept_source"]
            and np.isclose(float(provenance.get("gamma_intercept_anchor", np.nan)), mdcev["gamma_intercept_anchor"])
            and int(provenance.get("mdcev_rank", -1)) == mdcev["mdcev_rank"]
            and provenance.get("selection_metric") == mdcev["selection_metric"]
            and provenance.get("selection_period") == mdcev["selection_period"]
            and provenance.get("error_scale") == mdcev["error_scale"]
            and provenance.get("gumbel_scale_mode") == mdcev["gumbel_scale_mode"]
            and np.isclose(float(provenance.get("gumbel_scale", np.nan)), mdcev["gumbel_scale"])
            and provenance.get("day_shock_scale_mode") == mdcev["day_shock_scale_mode"]
            and np.isclose(float(provenance.get("day_shock_scale", np.nan)), mdcev["day_shock_scale"])
        ):
            raise ValueError(f"Pretraining checkpoint provenance mismatch: {checkpoint}")
        settings.update(checkpoint=checkpoint, strict=True)
    if mode == "lora":
        lora = config["transfer"]["lora"]
        settings.update(rank=int(lora["rank"]), alpha=float(lora["alpha"]))
        if lora.get("target_modules"):
            settings["target_modules"] = list(lora["target_modules"])
    return settings


def run_bridge_pretrain(config, smoke=False):
    """Pretrain each P2 structure on the same MECH-DGP optimizer budget."""
    if bool(smoke) != _is_smoke_runtime(config):
        raise ValueError("Smoke pretraining must use the isolated smoke output namespace")
    synthetic = FoldData(_path(config["mech"]["synthetic_root"]))
    if synthetic.schema.get("schema_version") != "synthetic_mech_dgp_v1":
        raise ValueError("DAT pretraining accepts only a MECH-DGP fold")
    expected_train = 32 if smoke else int(config["mech"]["synthetic_pretrain_days"])
    expected_eval = 8 if smoke else int(config["mech"]["synthetic_diagnostic_days"])
    if len(synthetic.daily_split("train")) != expected_train or len(synthetic.daily_split("eval")) != expected_eval:
        raise ValueError("MECH-DGP pretraining fold has unexpected train/diagnostic day counts")
    generation = json.loads((synthetic.directory / "generation.json").read_text(encoding="utf-8"))
    mdcev = _mdcev_provenance(config)
    if not (
        int(generation.get("n_train", -1)) == expected_train
        and int(generation.get("n_test", -1)) == expected_eval
        and int(generation.get("mdcev_rank", -1)) == mdcev["mdcev_rank"]
        and int(generation.get("phi_day_dim", -1)) == mdcev["phi_day_dimension"]
        and generation.get("inventory_enters_phi") is False
        and generation.get("outside_good") == "linear"
        and generation.get("hospital_target_inventory") is None
        and generation.get("patient_allocation_cap") is None
        and int(generation.get("patient_dimension", -1)) == int(config["data"]["patient_dim"])
        and int(generation.get("day_dimension", -1))
        == int(config["data"]["operational_day_dim"]) + int(config["data"]["inventory_dim"])
        and generation.get("gamma_intercept_mode") == mdcev["gamma_intercept_mode"]
        and np.isclose(float(generation.get("gamma_intercept_anchor", np.nan)), mdcev["gamma_intercept_anchor"])
        and np.isclose(float(generation.get("gumbel_scale", np.nan)), mdcev["gumbel_scale"])
        and generation.get("gumbel_scale_mode") == mdcev["gumbel_scale_mode"]
        and generation.get("day_shock_scale_mode") == mdcev["day_shock_scale_mode"]
        and np.isclose(float(generation.get("day_shock_scale", np.nan)), mdcev["day_shock_scale"])
        and int(generation.get("gauss_hermite_nodes", -1)) == mdcev["gauss_hermite_nodes"]
        and generation.get("calibration_fingerprint") == mdcev["calibration_fingerprint"]
    ):
        raise ValueError("MECH-DGP generation provenance differs from the frozen pretraining contract")
    from datransformer.trainer import fit_predict as fit_dat

    outputs = {variant: _path(path) for variant, path in config["dat"]["pretrained_checkpoints"].items()}
    existing = [str(path) for path in outputs.values() if path.exists()]
    if existing:
        raise ValueError(f"Pretraining checkpoints exist; refusing to overwrite: {existing}")
    tau = _single_tau_target(config)[0]
    fits = {}
    for variant, output in outputs.items():
        selected = _dat_config(
            config,
            synthetic,
            int(config["seed"]),
            {"ablation": variant, "information": "full"},
            pretraining=True,
        )
        if smoke:
            selected["training"].update(max_steps=2, epochs=1)
        prediction, result, artifact = fit_dat(synthetic, selected)
        output.parent.mkdir(parents=True, exist_ok=True)
        torch.save(artifact, output)
        fits[variant] = {
            "checkpoint": str(output),
            "checkpoint_sha256": sha256(output),
            "optimizer_steps": int(result["scalar_fits"][str(tau)]["optimizer_steps"]),
            "diagnostic_days": int(len(prediction)),
        }
        save_json(
            output.with_suffix(output.suffix + ".json"),
            {
                "complete": True,
                "variant": variant,
                "smoke": bool(smoke),
                "config_hash": config.get("_meta", {}).get("config_hash"),
                "data_identity": synthetic.identity,
                **mdcev,
                **fits[variant],
            },
        )
    return {
        "complete": True,
        "role": "matched MECH-DGP synthetic pretraining",
        "config_hash": config.get("_meta", {}).get("config_hash"),
        "data_identity": synthetic.identity,
        **mdcev,
        "fits": fits,
        "smoke": bool(smoke),
    }


def _fit_cell(cell, config, data, seed, smoke):
    if cell["kind"] == "baseline":
        method = cell["backend"]
        selected = load_config(ROOT / BASELINE_CONFIGS[method])
        if method in STOCHASTIC_BASELINES:
            selected = _fixed_steps(
                selected,
                2 if smoke else int(config["dat"]["real_training"]["steps"]),
                len(data.daily_split("train")),
            )
        selected = _common_model_config(selected, config, data, seed)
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

    prediction, result, artifact = fit_transfer_predict(data, selected, _transfer_settings(config, cell))
    return prediction[:, 0], result, artifact


def _cell_cache_key(cell):
    return tuple((key, json.dumps(value, sort_keys=True)) for key, value in sorted(cell.items()) if key != "label")


def _seeds_for(cell, config):
    stochastic = cell["kind"] == "DAT" or (cell["kind"] == "baseline" and cell["backend"] in STOCHASTIC_BASELINES)
    return [int(seed) for seed in config["dat"]["seeds"]] if stochastic else [int(config["seed"])]


def run_real_group(config, group, smoke=False, _shared_cache=None):
    """Run P1, P2, P3, or all three on the untouched final-2020 fold."""
    if bool(smoke) != _is_smoke_runtime(config):
        raise ValueError("Smoke real experiments must use the isolated smoke output namespace")
    if group == "all":
        shared_cache = {} if _shared_cache is None else _shared_cache
        return {name: str(run_real_group(config, name, smoke, shared_cache)) for name in GROUP_NAMES}
    if group not in GROUP_NAMES:
        raise ValueError("Real group must be comparison, ablation, information, or all")
    data = FoldData(_path(config["data"]["processed_root"]) / config["data"]["fold"])
    _validate_real_fold(config, data)
    output = _path(config["output"]["root"]) / "real" / GROUP_NAMES[group]
    if output.exists():
        manifest_path = output / "manifest.json"
        if manifest_path.is_file():
            existing = json.loads(manifest_path.read_text(encoding="utf-8"))
            if existing.get("complete") and existing.get("config_hash") == config.get("_meta", {}).get("config_hash"):
                return output
        raise ValueError(f"Incomplete or incompatible real-study output exists: {output}")
    output.mkdir(parents=True)
    plan = experiment_plan(config, group)
    save_json(
        output / "plan.json",
        {
            "group": group,
            "cells": plan,
            "smoke": bool(smoke),
            "config_hash": config.get("_meta", {}).get("config_hash"),
        },
    )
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
            prediction, training, artifact = _fit_cell(cell, config, data, seed, smoke)
            if prediction.shape != (len(data.daily_split("test")),):
                raise ValueError("A method returned misaligned predictions")
            values.append(prediction)
            cell_dir = output / "fits" / cell["label"] / str(seed)
            cell_dir.mkdir(parents=True)
            save_json(cell_dir / "training.json", training)
            if artifact is not None:
                torch.save(artifact, cell_dir / "artifact.pt")
            seed_records.append({"method": cell["label"], "seed": seed})
        payload = {"values": np.vstack(values), "seeds": cell_seeds, "source": cell["label"]}
        predictions[cell["label"]] = payload
        cache[key] = payload
    arrays = {name: value["values"] for name, value in predictions.items()}
    daily = data.daily_split("test").reset_index(drop=True)
    quantile_columns = {"decision_day": daily.decision_day}
    for method, payload in predictions.items():
        for index, seed in enumerate(payload["seeds"]):
            quantile_columns[f"{method}__seed_{seed}"] = payload["values"][index]
    pd.DataFrame(quantile_columns).to_csv(output / "daily_quantiles.csv", index=False)
    tau, target = _single_tau_target(config)
    seed_metrics = []
    for method, payload in predictions.items():
        for seed, values in zip(payload["seeds"], payload["values"]):
            row = evaluate(
                values[:, None],
                daily.D.to_numpy(),
                daily.It.to_numpy(),
                data.daily_split("train").D.to_numpy(),
                [tau],
                [target],
            )[0]
            seed_metrics.append(
                {
                    "method": method,
                    "seed": seed,
                    "MeanCost": row["MeanCost"],
                    f"Coverage_{tau:g}": row["coverage"],
                    f"SL_{target:g}": row["SL_G"],
                    "Pinball": row["pinball"],
                    "P_vs_SAA": row["P"],
                    "mean_allocation": row["mean_q"],
                    "zero_allocation_share": row["binding_share"],
                    "test_days": row["days"],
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
    reference = {"comparison": config["evaluation"]["primary_reference"], "ablation": "DAT", "information": "L3"}[group]
    if reference not in arrays:
        raise ValueError(f"Primary reference {reference} is absent from {group}")
    bootstrap = config["evaluation"]["bootstrap"]
    inference_arrays = {
        method: values
        for method, values in arrays.items()
        if method == reference or predictions[method]["source"] == method
    }
    kwargs = dict(
        predictions=inference_arrays,
        reference=reference,
        demand=daily.D.to_numpy(),
        inventory=daily.It.to_numpy(),
        training_demand=data.daily_split("train").D.to_numpy(),
        tau=tau,
        target=target,
        replicates=100 if smoke else int(bootstrap["replicates"]),
    )
    inference = paired_moving_block_bootstrap(
        **kwargs, block_days=int(bootstrap["block_days"]), seed=int(config["seed"])
    )
    robust = paired_moving_block_bootstrap(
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
                rows = paired_moving_block_bootstrap(
                    {lower: arrays[lower], upper: arrays[upper]},
                    lower,
                    daily.D.to_numpy(),
                    daily.It.to_numpy(),
                    data.daily_split("train").D.to_numpy(),
                    tau,
                    target,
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
        "evaluation_period": [str(config["data"]["test_start"]), str(config["data"]["test_end"])],
        "training_protocol": config["data"]["training_protocol"],
        "metrics": ["MeanCost", f"Coverage_{tau:g}", f"SL_{target:g}", "Pinball", "P_vs_SAA"],
        "forbidden_metrics": ["P_Oracle"],
        "primary_reference": reference,
        "artifacts": {
            str(path.relative_to(output)): sha256(path)
            for path in output.rglob("*")
            if path.is_file() and path.name != "manifest.json"
        },
    }
    save_json(output / "manifest.json", manifest)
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


def _hpto_protocol():
    """Load and fail closed on the frozen rank-zero H-PTO protocol."""

    path = _path(HPTO_CONFIG)
    selected = yaml.safe_load(path.read_text(encoding="utf-8"))
    expected_contract = {
        "patient_dimension": 17,
        "row_day_dimension": 22,
        "input_dimension": 39,
        "inventory_enters_model": False,
        "bilinear_hurdle_rank": 0,
        "bilinear_amount_rank": 0,
        "row_context": "calendar5_complete_set_leave_one_out9_history8",
    }
    expected_prediction = {"draws": 2048, "chunk_paths": 256, "seed": 20261202}
    if (
        selected.get("method") != "H-PTO"
        or selected.get("contract") != expected_contract
        or selected.get("prediction") != expected_prediction
        or int(selected.get("fit", {}).get("nodes", -1)) != 11
        or int(selected.get("fit", {}).get("validation_nodes", -1)) != 15
    ):
        raise ValueError("H-PTO configuration differs from the frozen 17+22 rank-zero protocol")
    return selected, path


def _completed_iid_hpto(output, config, data, hpto_config_path, hpto_artifact_path):
    """Accept an existing exploratory result only when every frozen hash still matches."""

    manifest_path = output / "manifest.json"
    if not manifest_path.is_file():
        return False
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    calibration_path = _path(config["mech"]["calibration_artifact"])
    legacy_source = _path(config["output"]["root"]) / "real" / "iid-mdcev-saa"
    legacy_manifest = legacy_source / "manifest.json"
    legacy_daily = legacy_source / "daily_quantiles.csv"
    if (
        not manifest.get("complete")
        or manifest.get("group") != "iid-hpto"
        or manifest.get("config_hash") != config.get("_meta", {}).get("config_hash")
        or manifest.get("data_identity") != data.identity
        or manifest.get("hpto_config_sha256") != sha256(hpto_config_path)
        or manifest.get("hpto_artifact_sha256") != sha256(hpto_artifact_path)
        or not calibration_path.is_file()
        or manifest.get("hpto_calibration_sha256") != sha256(calibration_path)
        or manifest.get("nb_config_sha256") != sha256(_path(BASELINE_CONFIGS["NB"]))
        or not legacy_manifest.is_file()
        or not legacy_daily.is_file()
        or manifest.get("source_iid_mdcev_manifest_sha256") != sha256(legacy_manifest)
        or manifest.get("source_iid_mdcev_daily_quantiles_sha256") != sha256(legacy_daily)
    ):
        return False
    artifacts = manifest.get("artifacts", {})
    if not artifacts:
        return False
    for name, expected in artifacts.items():
        path = output / name
        if not path.is_file() or sha256(path) != expected:
            return False
    return True


def run_iid_hpto(config, smoke=False):
    """Evaluate H-PTO against freshly fitted NB-22, SAA, and legacy MDCEV.

    H-PTO and NB obey the inventory-free demand-prediction contract.  The old
    MDCEV path is loaded only as a labeled legacy diagnostic because hospital
    inventory enters its resource constraint.  No patient-level artifact is
    written by this runner.
    """

    if bool(smoke) != _is_smoke_runtime(config):
        raise ValueError("Smoke H-PTO evaluation must use the isolated smoke output namespace")
    data = FoldData(_path(config["data"]["processed_root"]) / config["data"]["fold"])
    _validate_real_fold(config, data)
    hpto_config, hpto_config_path = _hpto_protocol()
    hpto_artifact_path = _path(HPTO_ARTIFACT)
    if not hpto_artifact_path.is_file():
        raise FileNotFoundError("Fit the frozen 2013--2018 H-PTO artifact before iid-hpto evaluation")
    output = _path(config["output"]["root"]) / "real" / "iid-hpto"
    if output.exists():
        if _completed_iid_hpto(output, config, data, hpto_config_path, hpto_artifact_path):
            return output
        raise ValueError(f"Incomplete or incompatible H-PTO output exists: {output}")
    output.mkdir(parents=True)

    from hpto import HPTOMLEFit
    from .hpto_pto import predict_hpto_pto

    fitted = HPTOMLEFit.load(hpto_artifact_path)
    if (
        not fitted.diagnostics.get("converged")
        or int(fitted.diagnostics.get("nodes", -1)) != int(hpto_config["fit"]["nodes"])
        or int(fitted.diagnostics.get("validation_nodes", -1))
        != int(hpto_config["fit"]["validation_nodes"])
    ):
        raise ValueError("H-PTO artifact is not the converged GH-11/GH-15 fit")

    daily = data.daily_split("test").sort_values("decision_day", kind="stable").reset_index(drop=True)
    train_demand = data.daily_split("train").D.to_numpy(float)
    tau, target = _single_tau_target(config)
    prediction = hpto_config["prediction"]
    hpto_draws = 16 if smoke else int(prediction["draws"])
    hpto_values = predict_hpto_pto(
        data,
        _path(config["mech"]["calibration_artifact"]),
        fitted,
        tau=tau,
        draws=hpto_draws,
        chunk_paths=int(prediction["chunk_paths"]),
        seed=int(prediction["seed"]),
    ).T

    seeds = [int(seed) for seed in config["dat"]["seeds"]]
    nb_values, training_records = [], []
    cell = {"label": "NB", "kind": "baseline", "backend": "NB"}
    for seed in seeds:
        values, training, artifact = _fit_cell(cell, config, data, seed, smoke)
        values = np.asarray(values, dtype=float)
        if values.shape != (len(daily),) or not np.isfinite(values).all() or (values < 0).any():
            raise ValueError("NB-22 returned invalid or misaligned test quantiles")
        nb_values.append(values)
        fit_dir = output / "fits" / "NB" / str(seed)
        fit_dir.mkdir(parents=True)
        save_json(fit_dir / "training.json", training)
        record = {"method": "NB", "seed": seed}
        if artifact is not None:
            artifact_path = fit_dir / "artifact.pt"
            torch.save(artifact, artifact_path)
            record["artifact_sha256"] = sha256(artifact_path)
        training_records.append(record)
    nb_values = np.vstack(nb_values)

    saa_value = higher_quantile(train_demand, tau)
    saa = np.full((1, len(daily)), saa_value, dtype=float)
    provenance = _mdcev_provenance(config)
    mdcev, reuse = _reuse_frozen_iid_mdcev(config, data, daily, provenance)
    legacy_label = "MDCEV-PTO (legacy)"
    predictions = {"H-PTO": hpto_values, "NB": nb_values, legacy_label: mdcev, "SAA": saa}

    quantile_columns = {"decision_day": daily.decision_day, "H-PTO": hpto_values[0]}
    for index, seed in enumerate(seeds):
        quantile_columns[f"NB__seed_{seed}"] = nb_values[index]
    quantile_columns[legacy_label] = mdcev[0]
    quantile_columns["SAA"] = saa[0]
    pd.DataFrame(quantile_columns).to_csv(output / "daily_quantiles.csv", index=False)

    method_seeds = {
        "H-PTO": [int(prediction["seed"])],
        "NB": seeds,
        legacy_label: [int(config["mech"]["seed"])],
        "SAA": [int(config["seed"])],
    }
    seed_metrics = []
    for method, values in predictions.items():
        for seed, values_for_seed in zip(method_seeds[method], values):
            result = evaluate(
                values_for_seed[:, None],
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
            predictions, "SAA", block_days=block_days, seed=block_seed, **common
        )
        pd.DataFrame(versus_saa).to_csv(output / f"paired_block_bootstrap_vs_saa_{suffix}.csv", index=False)
        versus_nb = paired_moving_block_bootstrap(
            {"H-PTO": hpto_values, "NB": nb_values},
            "NB",
            block_days=block_days,
            seed=block_seed + 10,
            **common,
        )
        pd.DataFrame(versus_nb).to_csv(
            output / f"paired_block_bootstrap_hpto_vs_nb_{suffix}.csv", index=False
        )
        versus_mdcev = paired_moving_block_bootstrap(
            {"H-PTO": hpto_values, legacy_label: mdcev},
            legacy_label,
            block_days=block_days,
            seed=block_seed + 20,
            **common,
        )
        pd.DataFrame(versus_mdcev).to_csv(
            output / f"paired_block_bootstrap_hpto_vs_mdcev_legacy_{suffix}.csv", index=False
        )

    save_json(output / "seed_runs.json", training_records)
    save_json(
        output / "fits" / "H-PTO" / "training.json",
        {"diagnostics": fitted.diagnostics, "provenance": fitted.provenance},
    )
    save_json(
        output / "manifest.json",
        {
            "complete": True,
            "group": "iid-hpto",
            "evaluation_status": "post_unblinding_exploratory",
            "config_hash": config.get("_meta", {}).get("config_hash"),
            "data_identity": data.identity,
            "training_period": [str(config["data"]["train_start"]), str(config["data"]["train_end"])],
            "validation_used": False,
            "evaluation_period": [str(config["data"]["test_start"]), str(config["data"]["test_end"])],
            "methods": ["H-PTO", "NB", legacy_label, "SAA"],
            "inventory_free_predictors": ["H-PTO", "NB", "SAA"],
            "legacy_methods": [legacy_label],
            "legacy_mdcev_note": "Inventory enters the hospital resource constraint; legacy context only.",
            "hpto_config": str(hpto_config_path),
            "hpto_config_sha256": sha256(hpto_config_path),
            "hpto_artifact": str(hpto_artifact_path),
            "hpto_artifact_sha256": sha256(hpto_artifact_path),
            "hpto_calibration_sha256": sha256(_path(config["mech"]["calibration_artifact"])),
            "hpto_draws": hpto_draws,
            "hpto_chunk_paths": int(prediction["chunk_paths"]),
            "hpto_prediction_seed": int(prediction["seed"]),
            "nb_seeds": seeds,
            "nb_config": str(_path(BASELINE_CONFIGS["NB"])),
            "nb_config_sha256": sha256(_path(BASELINE_CONFIGS["NB"])),
            "saa_training_quantile": saa_value,
            **reuse,
            **{f"legacy_{key}": value for key, value in provenance.items()},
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
    if manifest["group"] == "iid-hpto":
        result.update(
            bootstrap_vs_saa_7d=str(directory / "paired_block_bootstrap_vs_saa_7d.csv"),
            bootstrap_vs_saa_14d=str(directory / "paired_block_bootstrap_vs_saa_14d.csv"),
            bootstrap_hpto_vs_nb_7d=str(directory / "paired_block_bootstrap_hpto_vs_nb_7d.csv"),
            bootstrap_hpto_vs_nb_14d=str(directory / "paired_block_bootstrap_hpto_vs_nb_14d.csv"),
            bootstrap_hpto_vs_mdcev_legacy_7d=str(
                directory / "paired_block_bootstrap_hpto_vs_mdcev_legacy_7d.csv"
            ),
            bootstrap_hpto_vs_mdcev_legacy_14d=str(
                directory / "paired_block_bootstrap_hpto_vs_mdcev_legacy_14d.csv"
            ),
        )
    elif manifest["group"] == "iid-nb":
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
    "run_iid_baselines",
    "run_iid_hpto",
    "run_iid_nb",
    "run_real_group",
    "summarize_real_study",
]
