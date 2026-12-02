"""Frozen 2013--2018 training and held-out 2020 evaluation for nine methods."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .data import FoldData
from .evaluation import evaluate, paired_moving_block_bootstrap
from .io import save_json, sha256
from .real_study import (
    BASELINE_CONFIGS,
    _dat_config,
    _fit_cell,
    _is_smoke_runtime,
    _path,
    _single_tau_target,
    _validate_real_fold,
)
from .runtime import cpu_state, prepare_fit


METHODS = (
    "L-PTO",
    "GB-PTO",
    "Deep-PTO",
    "Set-PTO",
    "LQR",
    "GBQR",
    "DeepQR",
    "Set-QR",
    "DAT",
)
BACKENDS = {
    "L-PTO": "L-PTO",
    "GB-PTO": "GB-PTO",
    "Deep-PTO": "Deep-PTO",
    "Set-PTO": "Set-PTO",
    "LQR": "LQR",
    "GBQR": "GBQR",
    "DeepQR": "DeepQR",
    "Set-QR": "Set-QR",
}
STOCHASTIC_METHODS = frozenset(("Deep-PTO", "Set-PTO", "DeepQR", "Set-QR", "DAT"))
REFERENCE = "DAT"


def _method_seeds(method: str, config) -> list[int]:
    if method not in METHODS:
        raise ValueError(f"Unknown IID-nine method: {method}")
    if method in STOCHASTIC_METHODS:
        seeds = [int(seed) for seed in config["dat"]["seeds"]]
        if not seeds or len(seeds) != len(set(seeds)):
            raise ValueError("Stochastic method seeds must be nonempty and unique")
        return seeds
    return [int(config["seed"])]


def _plan(config) -> list[dict]:
    cells = []
    for method in METHODS:
        if method == "DAT":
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
        row = {"method": method, "seeds": len(frame), "test_days": int(frame.test_days.iloc[0])}
        for metric in metrics:
            row[metric] = float(frame[metric].mean())
            row[f"{metric}_seed_sd"] = float(frame[metric].std(ddof=1)) if len(frame) > 1 else 0.0
        rows.append(row)
    return pd.DataFrame(rows)


def _model_configs(config) -> dict[str, Path]:
    result = {method: _path(BASELINE_CONFIGS[backend]) for method, backend in BACKENDS.items()}
    result["DAT"] = _path(config["dat"]["config"])
    return result


def _fit_dat_final_checkpoint(cell, config, data, seed, smoke):
    """Fit DAT for the fixed budget; 2019 is diagnostic and never selects weights."""

    from datransformer.experiments import experiment_config
    from datransformer.trainer import fit_daily, new_dat, predict, scalar_config

    selected = _dat_config(config, data, seed, cell)
    if smoke:
        selected["training"].update(max_steps=2, epochs=1)
    tau = float(selected["taus"][0])
    selected = scalar_config(selected, tau)
    outer_seed = int(selected["seed"])
    selected["seed"] = outer_seed + int(round(tau * 10000))
    training, evaluation, validation, epochs = prepare_fit(data, selected)
    selected["model"]["head"]["initial_quantile"] = float(
        np.quantile(training.daily.D.to_numpy(float), tau, method="higher")
    )
    model = new_dat(data, selected)
    result = fit_daily(model, "DAT", training, data, selected, epochs, validation=None)
    validation_prediction = predict(model, "DAT", validation, data, selected)[:, 0]
    validation_residual = validation.daily.D.to_numpy(float) - validation_prediction
    result.update(
        {
            "training_mode": "scratch_fixed_final_checkpoint",
            "outer_seed": outer_seed,
            "effective_torch_seed": int(selected["seed"]),
            "validation_role": "diagnostic_only",
            "validation_days": int(len(validation_prediction)),
            "validation_pinball": float(
                np.maximum(tau * validation_residual, (tau - 1.0) * validation_residual).mean()
            ),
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


def run_iid_nine(config, smoke: bool = False) -> Path:
    """Run one frozen specification per method; never tune against 2020."""

    if bool(smoke) != _is_smoke_runtime(config):
        raise ValueError("Smoke IID-nine runs must use the isolated smoke output namespace")
    data = FoldData(_path(config["data"]["processed_root"]) / config["data"]["fold"])
    _validate_real_fold(config, data)
    output = _path(config["output"]["root"]) / "real" / "iid-nine"
    if output.exists():
        manifest_path = output / "manifest.json"
        if manifest_path.is_file():
            existing = json.loads(manifest_path.read_text(encoding="utf-8"))
            if existing.get("complete") and existing.get("config_hash") == config.get("_meta", {}).get(
                "config_hash"
            ):
                return output
        raise ValueError(f"Incomplete or incompatible IID-nine output exists: {output}")
    output.mkdir(parents=True)

    plan = _plan(config)
    save_json(
        output / "plan.json",
        {
            "group": "iid-nine",
            "cells": plan,
            "reference": REFERENCE,
            "training_window": [str(config["data"]["train_start"]), str(config["data"]["train_end"])],
            "validation_role": "2019 diagnostic only; no tuning or checkpoint selection",
            "test_window": [str(config["data"]["test_start"]), str(config["data"]["test_end"])],
            "hyperparameter_search": False,
            "smoke": bool(smoke),
            "config_hash": config.get("_meta", {}).get("config_hash"),
        },
    )

    test = data.daily_split("test").reset_index(drop=True)
    train_demand = data.daily_split("train").D.to_numpy(float)
    predictions: dict[str, np.ndarray] = {}
    seed_records = []
    for cell in plan:
        values = []
        for seed in cell["seeds"]:
            if cell["label"] == "DAT":
                prediction, training, artifact = _fit_dat_final_checkpoint(cell, config, data, seed, smoke)
            else:
                prediction, training, artifact = _fit_cell(cell, config, data, seed, smoke)
            prediction = np.asarray(prediction, float)
            if prediction.shape != (len(test),) or not np.isfinite(prediction).all() or (prediction < 0).any():
                raise ValueError(f"{cell['label']} returned invalid or misaligned test quantiles")
            values.append(prediction)
            fit_dir = output / "fits" / cell["label"] / str(seed)
            fit_dir.mkdir(parents=True)
            save_json(fit_dir / "training.json", training)
            if artifact is not None:
                torch.save(artifact, fit_dir / "artifact.pt")
            seed_records.append(
                {
                    "method": cell["label"],
                    "outer_seed": seed,
                    "effective_torch_seed": training.get("effective_torch_seed", seed),
                }
            )
        predictions[cell["label"]] = np.vstack(values)

    daily_columns = {"decision_day": test.decision_day}
    for method in METHODS:
        for index, seed in enumerate(_method_seeds(method, config)):
            daily_columns[f"{method}__seed_{seed}"] = predictions[method][index]
    pd.DataFrame(daily_columns).to_csv(output / "daily_quantiles.csv", index=False)

    tau, target = _single_tau_target(config)
    seed_metrics = []
    for method in METHODS:
        for seed, values in zip(_method_seeds(method, config), predictions[method]):
            metric = evaluate(
                values[:, None],
                test.D.to_numpy(float),
                test.It.to_numpy(float),
                train_demand,
                [tau],
                [target],
            )[0]
            seed_metrics.append(
                {
                    "method": method,
                    "seed": seed,
                    "MeanCost": metric["MeanCost"],
                    f"Coverage_{tau:g}": metric["coverage"],
                    f"SL_{target:g}": metric["SL_G"],
                    "Pinball": metric["pinball"],
                    "P_vs_SAA": metric["P"],
                    "mean_allocation": metric["mean_q"],
                    "zero_allocation_share": metric["binding_share"],
                    "test_days": metric["days"],
                }
            )
    seed_frame = pd.DataFrame(seed_metrics)
    seed_frame.to_csv(output / "seed_metrics.csv", index=False)
    _summary(seed_frame, tau, target).to_csv(output / "summary.csv", index=False)

    bootstrap = config["evaluation"]["bootstrap"]
    kwargs = dict(
        predictions=predictions,
        reference=REFERENCE,
        demand=test.D.to_numpy(float),
        inventory=test.It.to_numpy(float),
        training_demand=train_demand,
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
    save_json(output / "seed_runs.json", seed_records)

    model_configs = _model_configs(config)
    manifest = {
        "complete": True,
        "group": "iid-nine",
        "methods": list(METHODS),
        "primary_reference": REFERENCE,
        "config_hash": config.get("_meta", {}).get("config_hash"),
        "data_identity": data.identity,
        "evaluation_period": [str(config["data"]["test_start"]), str(config["data"]["test_end"])],
        "training_protocol": config["data"]["training_protocol"],
        "hyperparameter_search": False,
        "metrics": ["MeanCost", f"Coverage_{tau:g}", f"SL_{target:g}", "Pinball", "P_vs_SAA"],
        "bootstrap": {
            "type": "paired_moving_block",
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
    }
    save_json(output / "manifest.json", manifest)
    return output


__all__ = ["METHODS", "REFERENCE", "run_iid_nine"]
