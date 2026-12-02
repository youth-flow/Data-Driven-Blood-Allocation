"""Frozen seven learning methods plus MDCEV-PTO on 2019 and 2020."""

from __future__ import annotations

import json
from pathlib import Path
import shutil

import numpy as np
import pandas as pd
import torch

from .config import load_config
from .data import FoldData
from .evaluation import evaluate, paired_moving_block_bootstrap
from .io import save_json, sha256
from .real_study import (
    BASELINE_CONFIGS,
    ROOT,
    STOCHASTIC_BASELINES,
    _common_model_config,
    _dat_config,
    _fit_cell,
    _fixed_steps,
    _is_smoke_runtime,
    _mdcev_provenance,
    _path,
    _reuse_frozen_iid_mdcev,
    _single_tau_target,
    _validate_real_fold,
)
from .registry import backend as model_backend
from .runtime import cpu_state, prepare_fit


PROTOCOL_VERSION = "iid_seven_plus_mdcev_dual_eval_v3"
EVALUATION_ROLES = ("validation", "test")
LEARNING_METHODS = (
    "L-PTO",
    "NN-PTO",
    "Set-PTO",
    "LQR",
    "NN-QR",
    "Set-QR",
    "DAT",
)
STRUCTURAL_METHODS = ("MDCEV-PTO",)
METHODS = LEARNING_METHODS + STRUCTURAL_METHODS
BACKENDS = {
    "L-PTO": "L-PTO",
    "NN-PTO": "NN-PTO",
    "Set-PTO": "Set-PTO",
    "LQR": "LQR",
    "NN-QR": "NN-QR",
    "Set-QR": "Set-QR",
}
STOCHASTIC_METHODS = frozenset(("NN-PTO", "Set-PTO", "NN-QR", "Set-QR", "DAT"))
LEGACY_LABELS = {"NN-PTO": "Deep-PTO", "NN-QR": "DeepQR"}
REFERENCE = "DAT"


class _EvaluationView:
    """Read-only view mapping every backend's legacy ``eval`` alias to one role."""

    def __init__(self, data, role: str):
        if role not in EVALUATION_ROLES:
            raise ValueError("Evaluation view must be validation or test")
        self._data = data
        self.eval_role = role
        self.evaluation_roles = (role,)

    def __getattr__(self, name):
        return getattr(self._data, name)

    def _role(self, split):
        return self.eval_role if str(split) == "eval" else split

    def daily_split(self, split):
        return self._data.daily_split(self._role(split))

    def order_split(self, split):
        return self._data.order_split(self._role(split))

    def patient_arrays(self, split):
        return self._data.patient_arrays(self._role(split))


def _method_seeds(method: str, config) -> list[int]:
    if method not in METHODS:
        raise ValueError(f"Unknown IID-seven method: {method}")
    if method == "MDCEV-PTO":
        return [int(config["mech"]["seed"])]
    if method in STOCHASTIC_METHODS:
        seeds = [int(seed) for seed in config["dat"]["seeds"]]
        if not seeds or len(seeds) != len(set(seeds)):
            raise ValueError("Stochastic method seeds must be nonempty and unique")
        return seeds
    return [int(config["seed"])]


def _plan(config) -> list[dict]:
    cells = []
    for method in METHODS:
        if method == "MDCEV-PTO":
            cell = {
                "label": method,
                "kind": "structural_baseline",
                "selection_role": "2019 validation decision-cost selection",
            }
        elif method == "DAT":
            cell = {
                "label": method,
                "kind": "DAT",
                "transfer_mode": "scratch",
                "ablation": "full",
                "information": "full",
            }
        else:
            cell = {"label": method, "kind": "baseline", "backend": BACKENDS[method]}
        cell["seeds"] = _method_seeds(method, config)
        cells.append(cell)
    return cells


def _summary(seed_frame: pd.DataFrame, tau: float, target: float) -> pd.DataFrame:
    metrics = [
        "MeanCost",
        f"Coverage_{tau:g}",
        f"SL_{target:g}",
        "Pinball",
        "P_vs_SAA",
        "mean_allocation",
        "zero_allocation_share",
    ]
    rows = []
    for method in METHODS:
        frame = seed_frame.loc[seed_frame.method.eq(method)]
        if frame.empty:
            raise ValueError(f"Missing metrics for {method}")
        row = {
            "method": method,
            "seeds": len(frame),
            "evaluation_role": str(frame.evaluation_role.iloc[0]),
            "evaluation_days": int(frame.evaluation_days.iloc[0]),
        }
        for metric in metrics:
            row[metric] = float(frame[metric].mean())
            row[f"{metric}_seed_sd"] = float(frame[metric].std(ddof=1)) if len(frame) > 1 else 0.0
        rows.append(row)
    return pd.DataFrame(rows)


def _model_configs(config) -> dict[str, Path]:
    result = {method: _path(BASELINE_CONFIGS[backend]) for method, backend in BACKENDS.items()}
    result["DAT"] = _path(config["dat"]["config"])
    return result


def _selected_config(cell, config, data, seed, smoke):
    if cell["label"] == "DAT":
        selected = _dat_config(config, data, seed, cell)
        if smoke:
            selected["training"].update(max_steps=2, epochs=1)
        return selected
    method = cell["backend"]
    selected = load_config(ROOT / BASELINE_CONFIGS[method])
    if method in STOCHASTIC_BASELINES:
        selected = _fixed_steps(
            selected,
            2 if smoke else int(config["dat"]["real_training"]["steps"]),
            len(data.daily_split("train")),
        )
    return _common_model_config(selected, config, data, seed)


def _artifact_prediction(cell, artifact, config, data, seed, smoke, role):
    if artifact is None:
        raise ValueError(f"{cell['label']} did not return a replayable artifact")
    method = "DAT" if cell["label"] == "DAT" else cell["backend"]
    selected = _selected_config(cell, config, data, seed, smoke)
    prediction = model_backend(method, "inference").predict_artifact(
        artifact, _EvaluationView(data, role), selected
    )
    values = np.asarray(prediction, float)
    if values.ndim == 2 and values.shape[1] == 1:
        values = values[:, 0]
    expected = len(data.daily_split(role))
    if values.shape != (expected,) or not np.isfinite(values).all() or (values < 0).any():
        raise ValueError(f"{cell['label']} returned invalid or misaligned {role} quantiles")
    return values


def _mdcev_predictions(config, data, smoke):
    """Return the frozen structural baseline for both reporting periods.

    The already-audited 2020 path is reused when available.  The 2019 path is
    simulated from the same deployed artifact and is explicitly reported as
    the MDCEV selection period rather than an untouched validation result.
    """

    from .mdcev_pto import predict_mdcev_pto

    tau, _target = _single_tau_target(config)
    mech = config["mech"]
    draws = 16 if smoke else int(mech["conditional_draws"])
    kwargs = {
        "data": data,
        "calibration_path": _path(mech["calibration_artifact"]),
        "mdcev_path": _path(mech["mdcev_artifact"]),
        "tau": tau,
        "draws": draws,
        "chunk_paths": int(mech["conditional_chunk_paths"]),
        "seed": int(mech["seed"]),
    }
    validation = predict_mdcev_pto(**kwargs, role="validation")[:, 0]
    reuse = {"reused_test_mdcev": False}
    if not smoke:
        try:
            test, reuse = _reuse_frozen_iid_mdcev(
                config,
                data,
                data.daily_split("test").reset_index(drop=True),
                _mdcev_provenance(config),
            )
            test = test[0]
            reuse = {"reused_test_mdcev": True, **reuse}
        except FileNotFoundError:
            test = predict_mdcev_pto(**kwargs, role="test")[:, 0]
    else:
        test = predict_mdcev_pto(**kwargs, role="test")[:, 0]
    return {
        "validation": validation[None, :],
        "test": np.asarray(test, float)[None, :],
    }, reuse


def _fit_dat_final_checkpoint(cell, config, data, seed, smoke):
    """Fit DAT for the fixed budget; 2019 evaluates but never selects weights."""

    from datransformer.experiments import experiment_config
    from datransformer.trainer import fit_daily, new_dat, predict, scalar_config

    selected = _selected_config(cell, config, data, seed, smoke)
    tau = float(selected["taus"][0])
    selected = scalar_config(selected, tau)
    outer_seed = int(selected["seed"])
    selected["seed"] = outer_seed + int(round(tau * 10000))
    training, evaluation, _validation, epochs = prepare_fit(data, selected)
    selected["model"]["head"]["initial_quantile"] = float(
        np.quantile(training.daily.D.to_numpy(float), tau, method="higher")
    )
    model = new_dat(data, selected)
    result = fit_daily(model, "DAT", training, data, selected, epochs, validation=None)
    result.update(
        {
            "training_mode": "scratch_fixed_final_checkpoint",
            "outer_seed": outer_seed,
            "effective_torch_seed": int(selected["seed"]),
            "validation_role": "evaluation_only",
        }
    )
    prediction = predict(model, "DAT", evaluation, data, selected)[:, 0]
    artifact = {
        "scalar_models": [
            {
                "tau": tau,
                "config": experiment_config(selected, data),
                "model_state": cpu_state(model),
            }
        ],
        "metadata": data.metadata(),
        "transfer_mode": "scratch",
    }
    return prediction, result, artifact


def _prediction_frame(daily, predictions, config):
    columns = {"decision_day": daily.decision_day.reset_index(drop=True)}
    for method in METHODS:
        for index, seed in enumerate(_method_seeds(method, config)):
            columns[f"{method}__seed_{seed}"] = predictions[method][index]
    return pd.DataFrame(columns)


def _predictions_from_frame(frame, config, *, legacy=False, methods=METHODS):
    result = {}
    for method in methods:
        source = LEGACY_LABELS.get(method, method) if legacy else method
        columns = [f"{source}__seed_{seed}" for seed in _method_seeds(method, config)]
        if not set(columns) <= set(frame):
            raise ValueError(f"Saved predictions are incomplete for {method}")
        result[method] = frame[columns].to_numpy(float).T
    return result


def _seed_metrics(role, daily, predictions, train_demand, config):
    tau, target = _single_tau_target(config)
    records = []
    for method in METHODS:
        for seed, values in zip(_method_seeds(method, config), predictions[method]):
            metric = evaluate(
                values[:, None],
                daily.D.to_numpy(float),
                daily.It.to_numpy(float),
                train_demand,
                [tau],
                [target],
            )[0]
            records.append(
                {
                    "evaluation_role": (
                        "validation_selection" if role == "validation" and method == "MDCEV-PTO" else role
                    ),
                    "method": method,
                    "seed": seed,
                    "MeanCost": metric["MeanCost"],
                    f"Coverage_{tau:g}": metric["coverage"],
                    f"SL_{target:g}": metric["SL_G"],
                    "Pinball": metric["pinball"],
                    "P_vs_SAA": metric["P"],
                    "mean_allocation": metric["mean_q"],
                    "zero_allocation_share": metric["binding_share"],
                    "evaluation_days": metric["days"],
                }
            )
    return pd.DataFrame(records)


def _write_role_outputs(output, role, daily, predictions, train_demand, config, smoke):
    _prediction_frame(daily, predictions, config).to_csv(output / f"{role}_daily_quantiles.csv", index=False)
    tau, target = _single_tau_target(config)
    seed_frame = _seed_metrics(role, daily, predictions, train_demand, config)
    seed_frame.to_csv(output / f"{role}_seed_metrics.csv", index=False)
    _summary(seed_frame, tau, target).to_csv(output / f"{role}_summary.csv", index=False)

    bootstrap = config["evaluation"]["bootstrap"]
    kwargs = dict(
        predictions=predictions,
        reference=REFERENCE,
        demand=daily.D.to_numpy(float),
        inventory=daily.It.to_numpy(float),
        training_demand=train_demand,
        tau=tau,
        target=target,
        replicates=100 if smoke else int(bootstrap["replicates"]),
    )
    offset = 0 if role == "validation" else 100
    inference = paired_moving_block_bootstrap(
        **kwargs,
        block_days=int(bootstrap["block_days"]),
        seed=int(config["seed"]) + offset,
    )
    robust = paired_moving_block_bootstrap(
        **kwargs,
        block_days=int(bootstrap["robustness_block_days"]),
        seed=int(config["seed"]) + offset + 1,
    )
    pd.DataFrame(inference).to_csv(output / f"{role}_paired_block_bootstrap_7d.csv", index=False)
    pd.DataFrame(robust).to_csv(output / f"{role}_paired_block_bootstrap_14d.csv", index=False)


def _write_plan(output, config, smoke):
    save_json(
        output / "plan.json",
        {
            "protocol_version": PROTOCOL_VERSION,
            "group": "iid-seven",
            "cells": _plan(config),
            "reference": REFERENCE,
            "training_window": [str(config["data"]["train_start"]), str(config["data"]["train_end"])],
            "validation_window": [
                str(config["data"]["validation_start"]),
                str(config["data"]["validation_end"]),
            ],
            "test_window": [str(config["data"]["test_start"]), str(config["data"]["test_end"])],
            "learning_method_validation_role": "full evaluation only; no tuning or checkpoint selection",
            "mdcev_validation_role": "rank/gamma selection period and reported selection-period performance",
            "learning_method_hyperparameter_search": False,
            "smoke": bool(smoke),
            "config_hash": config.get("_meta", {}).get("config_hash"),
        },
    )


def _write_manifest(output, config, data, smoke, mdcev_reuse=None):
    tau, target = _single_tau_target(config)
    bootstrap = config["evaluation"]["bootstrap"]
    model_configs = _model_configs(config)
    save_json(
        output / "manifest.json",
        {
            "complete": True,
            "protocol_version": PROTOCOL_VERSION,
            "group": "iid-seven",
            "methods": list(METHODS),
            "learning_methods": list(LEARNING_METHODS),
            "structural_baselines": list(STRUCTURAL_METHODS),
            "primary_reference": REFERENCE,
            "config_hash": config.get("_meta", {}).get("config_hash"),
            "data_identity": data.identity,
            "evaluation_roles": list(EVALUATION_ROLES),
            "evaluation_periods": {
                "validation": [str(config["data"]["validation_start"]), str(config["data"]["validation_end"])],
                "test": [str(config["data"]["test_start"]), str(config["data"]["test_end"])],
            },
            "training_protocol": config["data"]["training_protocol"],
            "learning_method_hyperparameter_search": False,
            "mdcev_validation_role": "selection_and_report",
            "structural_provenance": {"MDCEV-PTO": _mdcev_provenance(config)},
            "structural_reuse": dict(mdcev_reuse or {}),
            "metrics": ["MeanCost", f"Coverage_{tau:g}", f"SL_{target:g}", "Pinball", "P_vs_SAA"],
            "bootstrap": {
                "type": "paired_moving_block",
                "roles": list(EVALUATION_ROLES),
                "replicates": 100 if smoke else int(bootstrap["replicates"]),
                "block_days": [int(bootstrap["block_days"]), int(bootstrap["robustness_block_days"])],
            },
            "model_configs": {
                method: {"path": str(path), "sha256": sha256(path)} for method, path in model_configs.items()
            },
            "artifacts": {
                str(path.relative_to(output)): sha256(path)
                for path in output.rglob("*")
                if path.is_file() and path.name != "manifest.json"
            },
        },
    )


def _upgrade_prior_output(output, config, data, smoke):
    """Filter the prior nine-method artifacts into the renamed seven-method protocol."""

    predictions = {}
    for role in EVALUATION_ROLES:
        frame = pd.read_csv(output / f"{role}_daily_quantiles.csv", parse_dates=["decision_day"])
        daily = data.daily_split(role).reset_index(drop=True)
        if not frame.decision_day.equals(daily.decision_day.reset_index(drop=True)):
            raise ValueError(f"Prior {role} predictions do not align with the frozen fold")
        predictions[role] = _predictions_from_frame(
            frame, config, legacy=True, methods=LEARNING_METHODS
        )

    mdcev, reuse = _mdcev_predictions(config, data, smoke)
    for role in EVALUATION_ROLES:
        predictions[role]["MDCEV-PTO"] = mdcev[role]

    fits = output / "fits"
    for method, legacy in LEGACY_LABELS.items():
        source, target = fits / legacy, fits / method
        if source.is_dir() and not target.exists():
            source.rename(target)
    for path in fits.iterdir():
        if path.is_dir() and path.name not in METHODS:
            shutil.rmtree(path)
    seed_runs_path = output / "seed_runs.json"
    if seed_runs_path.is_file():
        reverse = {legacy: method for method, legacy in LEGACY_LABELS.items()}
        rows = json.loads(seed_runs_path.read_text(encoding="utf-8"))
        cleaned = []
        for row in rows:
            selected = dict(row)
            selected["method"] = reverse.get(selected["method"], selected["method"])
            if selected["method"] in METHODS:
                cleaned.append(selected)
        save_json(seed_runs_path, cleaned)
    train_demand = data.daily_split("train").D.to_numpy(float)
    for role in EVALUATION_ROLES:
        _write_role_outputs(
            output,
            role,
            data.daily_split(role).reset_index(drop=True),
            predictions[role],
            train_demand,
            config,
            smoke,
        )
    _write_plan(output, config, smoke)
    _write_manifest(output, config, data, smoke, reuse)
    return output


def _refresh_current_output(output, config, data, smoke):
    """Add MDCEV-PTO to an existing seven-learning-method result."""

    train_demand = data.daily_split("train").D.to_numpy(float)
    predictions_by_role = {}
    for role in EVALUATION_ROLES:
        frame = pd.read_csv(output / f"{role}_daily_quantiles.csv", parse_dates=["decision_day"])
        daily = data.daily_split(role).reset_index(drop=True)
        if not frame.decision_day.equals(daily.decision_day.reset_index(drop=True)):
            raise ValueError(f"Saved {role} predictions do not align with the frozen fold")
        predictions_by_role[role] = _predictions_from_frame(
            frame, config, methods=LEARNING_METHODS
        )
    mdcev, reuse = _mdcev_predictions(config, data, smoke)
    for role in EVALUATION_ROLES:
        daily = data.daily_split(role).reset_index(drop=True)
        predictions = predictions_by_role[role]
        predictions["MDCEV-PTO"] = mdcev[role]
        _write_role_outputs(output, role, daily, predictions, train_demand, config, smoke)
    _write_plan(output, config, smoke)
    _write_manifest(output, config, data, smoke, reuse)
    return output


def run_iid_seven(config, smoke: bool = False) -> Path:
    """Fit once on 2013--2018 and evaluate fully on both 2019 and 2020."""

    if bool(smoke) != _is_smoke_runtime(config):
        raise ValueError("Smoke IID-seven runs must use the isolated smoke output namespace")
    data = FoldData(_path(config["data"]["processed_root"]) / config["data"]["fold"])
    _validate_real_fold(config, data)
    output = _path(config["output"]["root"]) / "real" / "iid-seven"
    if output.exists():
        manifest_path = output / "manifest.json"
        if manifest_path.is_file():
            existing = json.loads(manifest_path.read_text(encoding="utf-8"))
            compatible = existing.get("complete") and existing.get("config_hash") == config.get("_meta", {}).get(
                "config_hash"
            )
            if compatible and existing.get("protocol_version") == PROTOCOL_VERSION:
                return output
            if compatible and existing.get("protocol_version") in {
                "iid_seven_dual_eval_v1",
                "iid_seven_dual_eval_v2",
            }:
                return _refresh_current_output(output, config, data, smoke)
            prior = (
                existing.get("complete")
                and existing.get("protocol_version") == "iid_nine_dual_eval_v2"
                and existing.get("data_identity") == data.identity
                and all((output / f"{role}_daily_quantiles.csv").is_file() for role in EVALUATION_ROLES)
            )
            if prior:
                return _upgrade_prior_output(output, config, data, smoke)
        raise ValueError(f"Incomplete or incompatible IID-seven output exists: {output}")
    output.mkdir(parents=True)
    _write_plan(output, config, smoke)

    daily = {role: data.daily_split(role).reset_index(drop=True) for role in EVALUATION_ROLES}
    predictions = {role: {} for role in EVALUATION_ROLES}
    seed_records = []
    for cell in _plan(config):
        if cell["label"] == "MDCEV-PTO":
            continue
        role_values = {role: [] for role in EVALUATION_ROLES}
        for seed in cell["seeds"]:
            if cell["label"] == "DAT":
                test_prediction, training, artifact = _fit_dat_final_checkpoint(cell, config, data, seed, smoke)
            else:
                test_prediction, training, artifact = _fit_cell(cell, config, data, seed, smoke)
            test_prediction = np.asarray(test_prediction, float)
            if (
                test_prediction.shape != (len(daily["test"]),)
                or not np.isfinite(test_prediction).all()
                or (test_prediction < 0).any()
            ):
                raise ValueError(f"{cell['label']} returned invalid or misaligned test quantiles")
            role_values["test"].append(test_prediction)
            role_values["validation"].append(
                _artifact_prediction(cell, artifact, config, data, seed, smoke, "validation")
            )
            fit_dir = output / "fits" / cell["label"] / str(seed)
            fit_dir.mkdir(parents=True)
            save_json(fit_dir / "training.json", training)
            torch.save(artifact, fit_dir / "artifact.pt")
            seed_records.append(
                {
                    "method": cell["label"],
                    "outer_seed": seed,
                    "effective_torch_seed": training.get("effective_torch_seed", seed),
                }
            )
        for role in EVALUATION_ROLES:
            predictions[role][cell["label"]] = np.vstack(role_values[role])

    mdcev, reuse = _mdcev_predictions(config, data, smoke)
    for role in EVALUATION_ROLES:
        predictions[role]["MDCEV-PTO"] = mdcev[role]

    train_demand = data.daily_split("train").D.to_numpy(float)
    for role in EVALUATION_ROLES:
        _write_role_outputs(output, role, daily[role], predictions[role], train_demand, config, smoke)
    save_json(output / "seed_runs.json", seed_records)
    _write_manifest(output, config, data, smoke, reuse)
    return output


__all__ = [
    "LEARNING_METHODS",
    "METHODS",
    "PROTOCOL_VERSION",
    "REFERENCE",
    "STRUCTURAL_METHODS",
    "run_iid_seven",
]
