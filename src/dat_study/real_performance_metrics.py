"""Real-data evaluation with SAA and realized perfect foresight anchors.

Perfect foresight observes each realized demand before ordering.  It is an
infeasible retrospective benchmark, not a trainable method.  The single
performance ratio is the fraction of the SAA-to-perfect cost gap closed.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd

from .evaluation import circular_moving_block_indices, daily_decision_metrics, higher_quantile, holm_adjust


DAILY_METRICS = ("MeanCost", "Pinball", "Coverage", "SL", "Allocation")
BENCHMARKS = ("SAA", "PerfectForesight")


def _matrix(values, days: int, name: str) -> np.ndarray:
    matrix = np.asarray(values, dtype=float)
    if matrix.ndim == 1:
        matrix = matrix[None, :]
    if matrix.ndim != 2 or matrix.shape[1] != int(days) or not matrix.shape[0]:
        raise ValueError(f"{name} predictions must be seed-by-day and aligned")
    if not np.isfinite(matrix).all() or (matrix < 0).any():
        raise ValueError(f"{name} predictions must be finite and nonnegative")
    return matrix


def _performance_ratio(method_cost, saa_cost, perfect_cost, tolerance=1e-12) -> float:
    method_cost, saa_cost, perfect_cost = map(float, (method_cost, saa_cost, perfect_cost))
    gap = saa_cost - perfect_cost
    if not np.isfinite([method_cost, saa_cost, perfect_cost]).all() or gap <= tolerance:
        raise ValueError("Perfect foresight must improve strictly on SAA")
    return (saa_cost - method_cost) / gap


def evaluate_real_methods(
    predictions: Mapping[str, np.ndarray],
    demand,
    inventory,
    training_demand,
    tau: float,
    target: float,
) -> dict[str, object]:
    """Evaluate seed-level predictions and add the two fixed benchmarks."""

    d = np.asarray(demand, dtype=float).reshape(-1)
    inv = np.asarray(inventory, dtype=float).reshape(-1)
    train = np.asarray(training_demand, dtype=float).reshape(-1)
    if not len(d) or d.shape != inv.shape or not len(train):
        raise ValueError("Real evaluation arrays must be nonempty and aligned")
    if not all(np.isfinite(value).all() for value in (d, inv, train)):
        raise ValueError("Real evaluation inputs must be finite")
    if (d < 0).any() or (inv < 0).any() or (train < 0).any():
        raise ValueError("Demand and inventory must be nonnegative")
    tau, target = float(tau), float(target)
    if not 0.0 < tau < 1.0 or target <= 0.0:
        raise ValueError("Real evaluation requires valid tau and target")
    if any(name in predictions for name in BENCHMARKS):
        raise ValueError("SAA and PerfectForesight are reserved benchmark names")

    saa_quantile = higher_quantile(train, tau)
    matrices = {name: _matrix(values, len(d), name) for name, values in predictions.items()}
    matrices.update(
        {
            "SAA": np.full((1, len(d)), saa_quantile, dtype=float),
            "PerfectForesight": d[None, :],
        }
    )
    per_seed: dict[str, list[dict[str, np.ndarray]]] = {}
    daily: dict[str, dict[str, np.ndarray]] = {}
    for name, matrix in matrices.items():
        rows = [daily_decision_metrics(row, d, inv, tau, target) for row in matrix]
        per_seed[name] = rows
        daily[name] = {
            metric: np.mean(np.stack([row[metric] for row in rows]), axis=0)
            for metric in DAILY_METRICS
        }

    perfect_daily = np.asarray(daily["PerfectForesight"]["MeanCost"])
    for name, metrics in daily.items():
        if np.any(np.asarray(metrics["MeanCost"]) < perfect_daily - 1e-10):
            raise ValueError(f"{name} beats realized perfect foresight on a test day")
    saa_cost = float(np.mean(daily["SAA"]["MeanCost"]))
    perfect_cost = float(np.mean(perfect_daily))
    _performance_ratio(perfect_cost, saa_cost, perfect_cost)

    coverage_name = f"Coverage_{tau:g}"
    service_name = f"SL_{target:g}"
    seed_rows, summary_rows = [], []
    for name, metrics in daily.items():
        method_seed_rows = []
        for seed_index, row in enumerate(per_seed[name]):
            mean_cost = float(np.mean(row["MeanCost"]))
            seed_row = {
                "method": name,
                "seed_index": int(seed_index),
                "MeanCost": mean_cost,
                coverage_name: float(np.mean(row["Coverage"])),
                service_name: float(np.mean(row["SL"])),
                "Pinball": float(np.mean(row["Pinball"])),
                "P": float(_performance_ratio(mean_cost, saa_cost, perfect_cost)),
                "mean_allocation": float(np.mean(row["Allocation"])),
                "zero_allocation_share": float(np.mean(np.asarray(row["Allocation"]) == 0.0)),
                "test_days": len(d),
            }
            method_seed_rows.append(seed_row)
            seed_rows.append(seed_row)
        summary = {"method": name, "seeds": len(method_seed_rows), "test_days": len(d)}
        for metric in (
            "MeanCost",
            coverage_name,
            service_name,
            "Pinball",
            "P",
            "mean_allocation",
            "zero_allocation_share",
        ):
            values = np.asarray([row[metric] for row in method_seed_rows], dtype=float)
            summary[metric] = float(values.mean())
            summary[f"{metric}_seed_sd"] = float(values.std(ddof=1)) if len(values) > 1 else 0.0
        summary_rows.append(summary)

    return {
        "summary": pd.DataFrame(summary_rows),
        "seed_metrics": pd.DataFrame(seed_rows),
        "daily": daily,
        "predictions": matrices,
        "tau": tau,
        "target": target,
        "saa_quantile": saa_quantile,
        "saa_cost": saa_cost,
        "perfect_foresight_cost": perfect_cost,
    }


def _bootstrap_row(candidate, reference, metric, estimate, draws, block_days):
    values = np.asarray(draws, dtype=float)
    left, right = np.quantile(values, [0.025, 0.975])
    below = (np.count_nonzero(values <= 0.0) + 1) / (len(values) + 1)
    above = (np.count_nonzero(values >= 0.0) + 1) / (len(values) + 1)
    return {
        "candidate": candidate,
        "reference": reference,
        "metric": metric,
        "difference": float(estimate),
        "better_if": "negative" if metric in {"MeanCost", "Pinball"} else "positive",
        "bootstrap_se": float(values.std(ddof=1)),
        "ci_2.5": float(left),
        "ci_97.5": float(right),
        "p_value": float(min(1.0, 2.0 * min(below, above))),
        "block_days": int(block_days),
        "replicates": int(len(values)),
    }


def paired_real_block_bootstrap(
    evaluation: Mapping[str, object],
    reference: str,
    *,
    comparison_methods: Sequence[str] | None = None,
    replicates: int = 2_000,
    block_days: int = 7,
    seed: int = 20261130,
) -> list[dict[str, object]]:
    """Paired moving-block inference with the SAA-to-perfect P denominator."""

    daily = evaluation.get("daily")
    if not isinstance(daily, Mapping) or reference not in daily or any(name not in daily for name in BENCHMARKS):
        raise ValueError("Real bootstrap references are missing")
    lengths = {len(np.asarray(metrics["MeanCost"])) for metrics in daily.values()}
    if len(lengths) != 1:
        raise ValueError("Real daily outcomes are misaligned")
    days = lengths.pop()
    if comparison_methods is None:
        comparison_methods = tuple(name for name in daily if name != reference)
    comparisons = tuple(comparison_methods)
    if len(set(comparisons)) != len(comparisons) or any(name not in daily for name in comparisons):
        raise ValueError("Invalid real comparison methods")

    indices = circular_moving_block_indices(days, block_days, replicates, seed)
    saa_cost = np.asarray(daily["SAA"]["MeanCost"])[indices].mean(axis=1)
    perfect_cost = np.asarray(daily["PerfectForesight"]["MeanCost"])[indices].mean(axis=1)
    gap = saa_cost - perfect_cost
    if np.any(gap <= 1e-12):
        raise ValueError("Every bootstrap sample requires a positive SAA-to-perfect gap")
    reference_cost = np.asarray(daily[reference]["MeanCost"])
    rows = []
    for candidate in comparisons:
        for metric in ("MeanCost", "Coverage", "SL", "Pinball"):
            difference = np.asarray(daily[candidate][metric]) - np.asarray(daily[reference][metric])
            draws = difference[indices].mean(axis=1)
            rows.append(
                _bootstrap_row(
                    candidate,
                    reference,
                    metric,
                    float(difference.mean()),
                    draws,
                    block_days,
                )
            )
        candidate_cost = np.asarray(daily[candidate]["MeanCost"])
        p_difference = (reference_cost[indices].mean(axis=1) - candidate_cost[indices].mean(axis=1)) / gap
        estimate = float(
            (reference_cost.mean() - candidate_cost.mean())
            / (np.asarray(daily["SAA"]["MeanCost"]).mean() - np.asarray(daily["PerfectForesight"]["MeanCost"]).mean())
        )
        rows.append(_bootstrap_row(candidate, reference, "P", estimate, p_difference, block_days))
    return holm_adjust(rows)


__all__ = ["BENCHMARKS", "evaluate_real_methods", "paired_real_block_bootstrap"]
