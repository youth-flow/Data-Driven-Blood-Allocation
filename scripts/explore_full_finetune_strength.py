"""Exploratory DAT full-fine-tuning strength search on the 2019 test period.

This script deliberately uses the held-out 2019 outcomes for exploratory
hyperparameter selection. Its artifacts are isolated from confirmatory runs.
"""

from __future__ import annotations

import argparse
from copy import deepcopy
import json
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
for source in (ROOT / "src", ROOT / "MECH-DGP" / "src", ROOT / "DAT" / "src"):
    sys.path.insert(0, str(source))

from dat_study.io import save_json, sha256  # noqa: E402
from dat_study.new_study_config import load_new_study_config  # noqa: E402
from dat_study.real_performance_metrics import (  # noqa: E402
    evaluate_real_methods,
    paired_real_block_bootstrap,
)
from dat_study.real_study import _fit_cell, _load_real_test_data, _single_tau_target  # noqa: E402


LEARNING_RATES = (5e-5, 1e-4, 2e-4)
STEP_COUNTS = (200, 400, 800)


def _tag(learning_rate: float, steps: int) -> str:
    return f"lr_{learning_rate:.0e}_steps_{int(steps)}".replace("+", "")


def _atomic_numpy_save(path: Path, value: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    try:
        with temporary.open("wb") as handle:
            np.save(handle, np.asarray(value))
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def _selected_config(base: dict, learning_rate: float, steps: int) -> dict:
    selected = deepcopy(base)
    schedule = selected["dat"]["real_training"]
    schedule["steps"] = int(steps)
    schedule["warmup_steps"] = max(1, int(round(0.10 * int(steps))))
    schedule["profiles"]["full_finetune"] = {
        "learning_rate": float(learning_rate),
        "minimum_lr": float(0.10 * learning_rate),
    }
    return selected


def _load_prediction(path: Path, expected_days: int) -> np.ndarray:
    value = np.asarray(np.load(path), dtype=float).reshape(-1)
    if value.shape != (int(expected_days),) or not np.isfinite(value).all() or (value < 0).any():
        raise ValueError(f"Invalid cached prediction: {path}")
    return value


def _existing_reference(base: dict, seeds: list[int], expected_days: int) -> np.ndarray | None:
    """Reuse the already completed (2e-4, 800) five-seed Full-FT predictions."""

    root = Path(base["output"]["root"]) / "real" / "P2-dat-full-2019test"
    manifest_path = root / "manifest.json"
    quantiles_path = root / "daily_quantiles.csv"
    if not manifest_path.is_file() or not quantiles_path.is_file():
        return None
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not manifest.get("complete") or manifest.get("config_hash") != base.get("_meta", {}).get("config_hash"):
        return None
    frame = pd.read_csv(quantiles_path)
    columns = [f"PT-Full-FT__seed_{seed}" for seed in seeds]
    if len(frame) != expected_days or any(column not in frame for column in columns):
        return None
    values = frame[columns].to_numpy(float).T
    if values.shape != (len(seeds), expected_days) or not np.isfinite(values).all() or (values < 0).any():
        return None
    return values


def run(
    config_path: Path,
    output: Path,
    learning_rates: tuple[float, ...],
    step_counts: tuple[int, ...],
    include_synthetic_only: bool,
) -> Path:
    base = load_new_study_config(config_path, repo_root=ROOT)
    data = _load_real_test_data(base)
    daily = data.daily_split("test").sort_values("decision_day", kind="stable").reset_index(drop=True)
    seeds = [int(seed) for seed in base["dat"]["seeds"]]
    tau, target = _single_tau_target(base)
    grid = [
        {"learning_rate": float(lr), "steps": int(steps), "tag": _tag(lr, steps)}
        for lr in learning_rates
        for steps in step_counts
    ]
    if include_synthetic_only:
        grid.insert(
            0,
            {
                "learning_rate": 0.0,
                "steps": 0,
                "tag": "synthetic_only",
                "transfer_mode": "synthetic_only",
            },
        )
    plan = {
        "role": "exploratory_test_selected_full_finetune_strength_search",
        "confirmatory": False,
        "selection_period": [str(base["data"]["test_start"]), str(base["data"]["test_end"])],
        "selection_metric": "MeanCost",
        "base_config": str(config_path.resolve()),
        "base_config_sha256": sha256(config_path.resolve()),
        "data_identity": data.identity,
        "pretraining": "frozen EC-MoPE-H seed-matched checkpoints",
        "transfer_mode": "full_finetune_with_optional_synthetic_only_anchor",
        "grid": grid,
        "seeds": seeds,
        "fixed": {
            "batch_size": int(base["dat"]["real_training"]["batch_size"]),
            "optimizer": "AdamW",
            "minimum_lr_rule": "0.10 * peak_learning_rate",
            "warmup_steps_rule": "round(0.10 * steps)",
            "warmup_start_lr": float(base["dat"]["real_training"]["warmup_start_lr"]),
            "weight_decay": float(base["dat"]["real_training"]["weight_decay"]),
            "checkpoint_policy": "fixed_final",
            "validation_used": False,
        },
    }
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    plan_path = output / "plan.json"
    if plan_path.is_file():
        existing = json.loads(plan_path.read_text(encoding="utf-8"))
        if existing != plan:
            raise ValueError(f"Incompatible exploratory plan already exists: {plan_path}")
    else:
        save_json(plan_path, plan)

    full_cell = {
        "label": "DAT-Full-FT",
        "kind": "DAT",
        "transfer_mode": "full_finetune",
        "ablation": "full",
        "information": "full",
    }
    predictions: dict[str, np.ndarray] = {}
    timing_rows: list[dict] = []
    existing_reference = _existing_reference(base, seeds, len(daily))
    for item in grid:
        tag = item["tag"]
        mode = item.get("transfer_mode", "full_finetune")
        if item["learning_rate"] == 2e-4 and item["steps"] == 800 and existing_reference is not None:
            predictions[tag] = existing_reference
            for seed in seeds:
                timing_rows.append(
                    {
                        "tag": tag,
                        "learning_rate": item["learning_rate"],
                        "steps": item["steps"],
                        "seed": seed,
                        "fit_seconds": np.nan,
                        "reused": True,
                        "source": "P2-dat-full-2019test",
                    }
                )
            print(json.dumps({"complete": tag, "reused_existing_five_seed_result": True}), flush=True)
            continue

        selected = (
            deepcopy(base)
            if mode == "synthetic_only"
            else _selected_config(base, item["learning_rate"], item["steps"])
        )
        cell = {
            **full_cell,
            "label": "DAT-Synthetic-Only" if mode == "synthetic_only" else "DAT-Full-FT",
            "transfer_mode": mode,
        }
        rows = []
        for seed in seeds:
            fit_dir = output / "fits" / tag / str(seed)
            prediction_path = fit_dir / "prediction.npy"
            training_path = fit_dir / "training.json"
            if prediction_path.is_file() and training_path.is_file():
                prediction = _load_prediction(prediction_path, len(daily))
                training = json.loads(training_path.read_text(encoding="utf-8"))
                elapsed = float(training.get("exploration_fit_seconds", np.nan))
                reused = True
            else:
                started = time.perf_counter()
                prediction, training, _ = _fit_cell(cell, selected, data, seed, False)
                elapsed = time.perf_counter() - started
                prediction = np.asarray(prediction, dtype=float).reshape(-1)
                if prediction.shape != (len(daily),):
                    raise ValueError(f"Misaligned prediction for {tag}, seed {seed}")
                training = {
                    **training,
                    "exploration_fit_seconds": float(elapsed),
                    "exploratory_test_selected": True,
                    "peak_learning_rate": float(item["learning_rate"]),
                    "minimum_learning_rate": float(0.10 * item["learning_rate"]),
                    "steps": int(item["steps"]),
                    "warmup_steps": max(1, int(round(0.10 * int(item["steps"])))),
                }
                fit_dir.mkdir(parents=True, exist_ok=True)
                _atomic_numpy_save(prediction_path, prediction)
                save_json(training_path, training)
                reused = False
            rows.append(prediction)
            timing_rows.append(
                {
                    "tag": tag,
                    "learning_rate": item["learning_rate"],
                    "steps": item["steps"],
                    "seed": seed,
                    "fit_seconds": elapsed,
                    "reused": reused,
                    "source": "exploration",
                }
            )
            print(
                json.dumps(
                    {"complete": tag, "seed": seed, "fit_seconds": elapsed, "reused": reused}
                ),
                flush=True,
            )
        predictions[tag] = np.vstack(rows)

    evaluation = evaluate_real_methods(
        predictions,
        daily.D.to_numpy(float),
        daily.It.to_numpy(float),
        data.daily_split("train").D.to_numpy(float),
        tau,
        target,
    )
    grid_lookup = {item["tag"]: item for item in grid}
    summary = evaluation["summary"].loc[evaluation["summary"].method.isin(grid_lookup)].copy()
    summary.insert(1, "learning_rate", summary.method.map(lambda value: grid_lookup[value]["learning_rate"]))
    summary.insert(2, "steps", summary.method.map(lambda value: grid_lookup[value]["steps"]))
    summary = summary.sort_values(["MeanCost", "learning_rate", "steps"], kind="stable").reset_index(drop=True)
    summary.insert(0, "test_rank", np.arange(1, len(summary) + 1))
    summary.to_csv(output / "grid_summary.csv", index=False)

    seed_metrics = evaluation["seed_metrics"].loc[evaluation["seed_metrics"].method.isin(grid_lookup)].copy()
    seed_metrics["seed"] = seed_metrics.seed_index.map(lambda index: seeds[int(index)])
    seed_metrics.insert(1, "learning_rate", seed_metrics.method.map(lambda value: grid_lookup[value]["learning_rate"]))
    seed_metrics.insert(2, "steps", seed_metrics.method.map(lambda value: grid_lookup[value]["steps"]))
    seed_metrics.to_csv(output / "seed_metrics.csv", index=False)
    pd.DataFrame(timing_rows).to_csv(output / "timings.csv", index=False)

    daily_output = {"decision_day": daily.decision_day}
    for tag, matrix in predictions.items():
        for index, seed in enumerate(seeds):
            daily_output[f"{tag}__seed_{seed}"] = matrix[index]
    pd.DataFrame(daily_output).to_csv(output / "daily_quantiles.csv", index=False)

    if "synthetic_only" in predictions:
        comparison_methods = [item["tag"] for item in grid if item["tag"] != "synthetic_only"]
        bootstrap_kwargs = {
            "evaluation": evaluation,
            "reference": "synthetic_only",
            "comparison_methods": comparison_methods,
            "replicates": 10_000,
        }
        pd.DataFrame(
            paired_real_block_bootstrap(
                **bootstrap_kwargs,
                block_days=7,
                seed=int(base["seed"]),
            )
        ).to_csv(output / "paired_block_bootstrap_7d.csv", index=False)
        pd.DataFrame(
            paired_real_block_bootstrap(
                **bootstrap_kwargs,
                block_days=14,
                seed=int(base["seed"]) + 1,
            )
        ).to_csv(output / "paired_block_bootstrap_14d.csv", index=False)

    best = summary.iloc[0].to_dict()
    save_json(
        output / "best_test_selected.json",
        {
            "warning": "Exploratory selection used 2019 test outcomes and is not confirmatory.",
            "best": best,
            "all_five_seeds_used": True,
        },
    )
    save_json(
        output / "manifest.json",
        {
            **plan,
            "complete": True,
            "best": best,
            "artifacts": {
                str(path.relative_to(output)): sha256(path)
                for path in output.rglob("*")
                if path.is_file() and path.name != "manifest.json"
            },
        },
    )
    print(summary.to_string(index=False), flush=True)
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "new_study.yaml")
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "outputs" / "new" / "exploration" / "full-ft-strength-2019test",
    )
    parser.add_argument(
        "--learning-rates",
        default=",".join(str(value) for value in LEARNING_RATES),
        help="Comma-separated peak learning rates.",
    )
    parser.add_argument(
        "--steps",
        default=",".join(str(value) for value in STEP_COUNTS),
        help="Comma-separated fixed-final optimizer step counts.",
    )
    parser.add_argument("--include-synthetic-only", action="store_true")
    args = parser.parse_args()
    learning_rates = tuple(float(value) for value in args.learning_rates.split(",") if value.strip())
    step_counts = tuple(int(value) for value in args.steps.split(",") if value.strip())
    if not learning_rates or not step_counts or any(value <= 0 for value in learning_rates + step_counts):
        raise ValueError("Learning rates and step counts must be nonempty and positive")
    print(run(args.config, args.output, learning_rates, step_counts, args.include_synthetic_only))


if __name__ == "__main__":
    main()
