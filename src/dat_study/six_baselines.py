"""Frozen real-data evaluation for the six non-DAT learning baselines.

The module deliberately owns only orchestration and reporting.  Model
implementations and their hyperparameters remain in their model directories.
"""

from __future__ import annotations

from pathlib import Path
import json

import numpy as np
import pandas as pd
import torch

from .data import FoldData
from .evaluation import evaluate, paired_moving_block_bootstrap
from .io import save_json, sha256
from .real_study import (
    BASELINE_CONFIGS,
    _fit_cell,
    _is_smoke_runtime,
    _path,
    _single_tau_target,
    _validate_real_fold,
)


METHODS = ("PTO", "Set-PTO", "LQR", "GBQR", "DeepQR", "Set-QR")
STOCHASTIC_METHODS = frozenset(("PTO", "Set-PTO", "DeepQR", "Set-QR"))
REFERENCE = "Set-QR"


def _method_seeds(method: str, config) -> list[int]:
    if method not in METHODS:
        raise ValueError(f"Unknown six-baseline method: {method}")
    if method in STOCHASTIC_METHODS:
        seeds = [int(seed) for seed in config["dat"]["seeds"]]
        if not seeds or len(seeds) != len(set(seeds)):
            raise ValueError("Stochastic baseline seeds must be nonempty and unique")
        return seeds
    return [int(config["seed"])]


def _summary(seed_frame: pd.DataFrame, tau: float, target: float) -> pd.DataFrame:
    metric_columns = [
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
        for metric in metric_columns:
            row[metric] = float(frame[metric].mean())
            row[f"{metric}_seed_sd"] = float(frame[metric].std(ddof=1)) if len(frame) > 1 else 0.0
        rows.append(row)
    return pd.DataFrame(rows)


def run_six_baselines(config, smoke: bool = False) -> Path:
    """Fit the six frozen baselines and evaluate once on the 2020 test set."""

    if bool(smoke) != _is_smoke_runtime(config):
        raise ValueError("Smoke six-baseline runs must use the isolated smoke output namespace")
    data = FoldData(_path(config["data"]["processed_root"]) / config["data"]["fold"])
    _validate_real_fold(config, data)
    output = _path(config["output"]["root"]) / "real" / "iid-six"
    if output.exists():
        manifest_path = output / "manifest.json"
        if manifest_path.is_file():
            existing = json.loads(manifest_path.read_text(encoding="utf-8"))
            if existing.get("complete") and existing.get("config_hash") == config.get("_meta", {}).get(
                "config_hash"
            ):
                return output
        raise ValueError(f"Incomplete or incompatible six-baseline output exists: {output}")
    output.mkdir(parents=True)

    plan = [
        {
            "label": method,
            "kind": "baseline",
            "backend": method,
            "seeds": _method_seeds(method, config),
        }
        for method in METHODS
    ]
    save_json(
        output / "plan.json",
        {
            "group": "iid-six",
            "cells": plan,
            "reference": REFERENCE,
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
            seed_records.append({"method": cell["label"], "seed": seed})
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
    bootstrap_kwargs = dict(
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
        **bootstrap_kwargs,
        block_days=int(bootstrap["block_days"]),
        seed=int(config["seed"]),
    )
    robust = paired_moving_block_bootstrap(
        **bootstrap_kwargs,
        block_days=int(bootstrap["robustness_block_days"]),
        seed=int(config["seed"]) + 1,
    )
    pd.DataFrame(inference).to_csv(output / "paired_block_bootstrap_7d.csv", index=False)
    pd.DataFrame(robust).to_csv(output / "paired_block_bootstrap_14d.csv", index=False)
    save_json(output / "seed_runs.json", seed_records)

    manifest = {
        "complete": True,
        "group": "iid-six",
        "methods": list(METHODS),
        "primary_reference": REFERENCE,
        "config_hash": config.get("_meta", {}).get("config_hash"),
        "data_identity": data.identity,
        "evaluation_period": [str(config["data"]["test_start"]), str(config["data"]["test_end"])],
        "training_protocol": config["data"]["training_protocol"],
        "metrics": ["MeanCost", f"Coverage_{tau:g}", f"SL_{target:g}", "Pinball", "P_vs_SAA"],
        "bootstrap": {
            "type": "paired_moving_block",
            "replicates": 100 if smoke else int(bootstrap["replicates"]),
            "block_days": [int(bootstrap["block_days"]), int(bootstrap["robustness_block_days"])],
        },
        "model_configs": {
            method: {
                "path": str(_path(BASELINE_CONFIGS[method])),
                "sha256": sha256(_path(BASELINE_CONFIGS[method])),
            }
            for method in METHODS
        },
        "artifacts": {
            str(path.relative_to(output)): sha256(path)
            for path in output.rglob("*")
            if path.is_file() and path.name != "manifest.json"
        },
    }
    save_json(output / "manifest.json", manifest)
    return output


__all__ = ["METHODS", "REFERENCE", "run_six_baselines"]
