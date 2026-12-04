"""Metrics and paired inference for the controlled MDCEV experiment.

Predictions may be supplied as one vector of test days or as a seed-by-day
matrix.  Every seed is converted to a feasible decision and evaluated first;
only then are its daily outcomes averaged across seeds.  Predictions are never
averaged into an ensemble decision.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd


TAU = 0.9
TARGET = 40.0
DAILY_METRICS = ("MeanCost", "Pinball", "Coverage", "Service")
SUMMARY_METRICS = (*DAILY_METRICS, "P_Perfect")
REFERENCE_METHODS = ("SAA", "PerfectForesight")


def higher_quantile(values, tau: float = TAU) -> float:
    """Return the empirical quantile using the registered higher order statistic."""

    array = np.asarray(values, dtype=float).reshape(-1)
    tau = float(tau)
    if not len(array) or not np.isfinite(array).all() or (array < 0.0).any():
        raise ValueError("Quantile data must be finite, nonnegative, and nonempty")
    if not 0.0 < tau < 1.0:
        raise ValueError("tau must lie strictly between zero and one")
    return float(np.quantile(array, tau, method="higher"))


def feasible_prediction(prediction, inventory) -> np.ndarray:
    """Project a demand prediction onto its day-specific interval ``[0, I]``."""

    values = np.asarray(prediction, dtype=float)
    stock = np.asarray(inventory, dtype=float)
    if not np.isfinite(values).all() or not np.isfinite(stock).all() or (stock < 0.0).any():
        raise ValueError("Predictions and inventory must be finite, with nonnegative inventory")
    try:
        return np.minimum(np.maximum(values, 0.0), stock)
    except ValueError as error:
        raise ValueError("Predictions and inventory are not broadcast-compatible") from error


def daily_outcomes(
    prediction,
    demand,
    inventory,
    *,
    tau: float = TAU,
    target: float = TARGET,
) -> dict[str, np.ndarray]:
    """Evaluate one seed's prediction on every test day."""

    raw = np.asarray(prediction, dtype=float).reshape(-1)
    observed = np.asarray(demand, dtype=float).reshape(-1)
    stock = np.asarray(inventory, dtype=float).reshape(-1)
    tau, target = float(tau), float(target)
    if not len(observed) or raw.shape != observed.shape or stock.shape != observed.shape:
        raise ValueError("Prediction, demand, and inventory must be nonempty aligned vectors")
    if not all(np.isfinite(value).all() for value in (raw, observed, stock)):
        raise ValueError("Evaluation inputs must be finite")
    if (observed < 0.0).any() or (stock < 0.0).any():
        raise ValueError("Demand and inventory must be nonnegative")
    if not 0.0 < tau < 1.0 or not np.isfinite(target) or target <= 0.0:
        raise ValueError("Evaluation requires 0 < tau < 1 and a positive finite target")

    feasible = feasible_prediction(raw, stock)
    order = np.maximum(feasible + target - stock, 0.0)
    ending = stock + order - observed
    residual = observed - feasible
    service_tolerance = 64.0 * np.finfo(float).eps * np.maximum.reduce(
        (
            np.ones_like(ending),
            np.abs(stock),
            np.abs(observed),
            np.abs(feasible),
            np.full_like(ending, abs(target)),
        )
    )
    cost = tau * np.maximum(target - ending, 0.0) + (1.0 - tau) * np.maximum(
        ending - target, 0.0
    )
    return {
        "Prediction": feasible,
        "Order": order,
        "EndingInventory": ending,
        "MeanCost": cost,
        "Pinball": np.maximum(tau * residual, (tau - 1.0) * residual),
        "Coverage": (observed <= feasible).astype(float),
        # When an order is placed, the algebraic ending inventory can be
        # exactly ``target`` but evaluate a few ulps below it.  The tolerance
        # changes only numerical equality, not a substantively short day.
        "Service": (ending >= target - service_tolerance).astype(float),
    }


def perfect_improvement_ratio(
    method_cost,
    saa_cost,
    perfect_foresight_cost,
    *,
    tolerance_scale: float = 1e-8,
):
    """Compute the untrimmed SAA-to-perfect improvement ratio.

    Scalar inputs return a float.  Broadcastable array inputs return an array.
    A nonpositive or numerically negligible reference gap is reported as NaN.
    """

    method, saa, perfect = np.broadcast_arrays(
        np.asarray(method_cost, dtype=float),
        np.asarray(saa_cost, dtype=float),
        np.asarray(perfect_foresight_cost, dtype=float),
    )
    tolerance_scale = float(tolerance_scale)
    if tolerance_scale < 0.0 or not np.isfinite(tolerance_scale):
        raise ValueError("tolerance_scale must be finite and nonnegative")
    if not (np.isfinite(method).all() and np.isfinite(saa).all() and np.isfinite(perfect).all()):
        raise ValueError("Improvement-ratio costs must be finite")
    gap = saa - perfect
    scale = np.maximum.reduce((np.ones_like(gap), np.abs(saa), np.abs(perfect)))
    defined = gap > tolerance_scale * scale
    result = np.full(gap.shape, np.nan, dtype=float)
    np.divide(saa - method, gap, out=result, where=defined)
    return float(result) if result.ndim == 0 else result


def _prediction_matrix(values, days: int, name: str) -> np.ndarray:
    matrix = np.asarray(values, dtype=float)
    if matrix.ndim == 1:
        matrix = matrix[None, :]
    if matrix.ndim != 2 or matrix.shape[1] != int(days) or not matrix.shape[0]:
        raise ValueError(f"{name} predictions must be a day vector or an aligned seed-by-day matrix")
    if not np.isfinite(matrix).all():
        raise ValueError(f"{name} predictions must be finite")
    return matrix


def _seed_sd(values) -> float:
    finite = np.asarray(values, dtype=float)
    finite = finite[np.isfinite(finite)]
    if not len(finite):
        return np.nan
    return float(finite.std(ddof=1)) if len(finite) > 1 else 0.0


def evaluate_methods(
    predictions: Mapping[str, np.ndarray],
    demand,
    inventory,
    training_demand,
    tau: float = TAU,
    target: float = TARGET,
    *,
    ratio_tolerance: float = 1e-8,
) -> dict[str, object]:
    """Evaluate learned methods together with SAA and perfect foresight."""

    observed = np.asarray(demand, dtype=float).reshape(-1)
    stock = np.asarray(inventory, dtype=float).reshape(-1)
    training = np.asarray(training_demand, dtype=float).reshape(-1)
    if not len(observed) or stock.shape != observed.shape or not len(training):
        raise ValueError("Demand, inventory, and training demand must be nonempty and aligned")
    if not all(np.isfinite(value).all() for value in (observed, stock, training)):
        raise ValueError("Evaluation data must be finite")
    if (observed < 0.0).any() or (stock < 0.0).any() or (training < 0.0).any():
        raise ValueError("Demand and inventory data must be nonnegative")
    if not isinstance(predictions, Mapping) or not predictions:
        raise ValueError("At least one learned method is required")
    reserved = set(predictions).intersection(REFERENCE_METHODS)
    if reserved:
        raise ValueError(f"Reserved reference method name: {sorted(reserved)[0]}")

    tau, target = float(tau), float(target)
    saa_quantile = higher_quantile(training, tau)
    matrices = {
        name: _prediction_matrix(values, len(observed), name)
        for name, values in predictions.items()
    }
    matrices["SAA"] = np.full((1, len(observed)), saa_quantile, dtype=float)
    matrices["PerfectForesight"] = observed[None, :]

    seed_daily: dict[str, list[dict[str, np.ndarray]]] = {}
    daily: dict[str, dict[str, np.ndarray]] = {}
    for name, matrix in matrices.items():
        rows = [daily_outcomes(row, observed, stock, tau=tau, target=target) for row in matrix]
        seed_daily[name] = rows
        daily[name] = {
            metric: np.mean(np.stack([row[metric] for row in rows]), axis=0)
            for metric in rows[0]
        }

    saa_cost = float(np.mean(daily["SAA"]["MeanCost"]))
    perfect_cost = float(np.mean(daily["PerfectForesight"]["MeanCost"]))
    summary_rows: list[dict[str, object]] = []
    seed_rows: list[dict[str, object]] = []
    for name, rows in seed_daily.items():
        method_cost = float(np.mean(daily[name]["MeanCost"]))
        p_perfect = perfect_improvement_ratio(
            method_cost,
            saa_cost,
            perfect_cost,
            tolerance_scale=ratio_tolerance,
        )
        method_seed_rows = []
        for seed_index, row in enumerate(rows):
            seed_metric = {
                "method": name,
                "seed_index": int(seed_index),
                **{metric: float(np.mean(row[metric])) for metric in DAILY_METRICS},
            }
            seed_metric["P_Perfect"] = perfect_improvement_ratio(
                seed_metric["MeanCost"],
                saa_cost,
                perfect_cost,
                tolerance_scale=ratio_tolerance,
            )
            seed_metric["P_Perfect_defined"] = bool(np.isfinite(seed_metric["P_Perfect"]))
            method_seed_rows.append(seed_metric)
            seed_rows.append(seed_metric)

        summary = {
            "method": name,
            "seeds": len(rows),
            "days": len(observed),
            **{metric: float(np.mean(daily[name][metric])) for metric in DAILY_METRICS},
            "P_Perfect": p_perfect,
            "P_Perfect_defined": bool(np.isfinite(p_perfect)),
        }
        for metric in SUMMARY_METRICS:
            summary[f"{metric}_seed_sd"] = _seed_sd(
                [seed_row[metric] for seed_row in method_seed_rows]
            )
        summary_rows.append(summary)

    seed_frame = pd.DataFrame(seed_rows)
    return {
        "summary": pd.DataFrame(summary_rows),
        "seed": seed_frame,
        "seed_metrics": seed_frame,
        "daily": daily,
        "tau": tau,
        "target": target,
        "ratio_tolerance": float(ratio_tolerance),
        "saa_quantile": saa_quantile,
        "saa_cost": saa_cost,
        "perfect_foresight_cost": perfect_cost,
    }


evaluate_controlled_mdcev_methods = evaluate_methods


def holm_adjust_pvalues(p_values) -> np.ndarray:
    """Return Holm step-down adjusted p-values, preserving NaN entries."""

    values = np.asarray(p_values, dtype=float).reshape(-1)
    finite_positions = np.flatnonzero(np.isfinite(values))
    if ((values[finite_positions] < 0.0) | (values[finite_positions] > 1.0)).any():
        raise ValueError("Finite p-values must lie in [0, 1]")
    adjusted = np.full(values.shape, np.nan, dtype=float)
    if not len(finite_positions):
        return adjusted
    ordered = finite_positions[np.argsort(values[finite_positions], kind="stable")]
    running = 0.0
    count = len(ordered)
    for rank, position in enumerate(ordered):
        running = max(running, min(1.0, (count - rank) * values[position]))
        adjusted[position] = running
    return adjusted


def holm_adjust(
    rows: Sequence[Mapping[str, object]],
    *,
    family_key: str = "metric",
    p_key: str = "p_value",
    output_key: str = "p_value_holm",
) -> list[dict[str, object]]:
    """Add Holm-adjusted p-values separately within each named family."""

    result = [dict(row) for row in rows]
    families: dict[object, list[int]] = {}
    for position, row in enumerate(result):
        if p_key not in row:
            raise ValueError(f"Missing p-value key: {p_key}")
        families.setdefault(row.get(family_key), []).append(position)
    for positions in families.values():
        adjusted = holm_adjust_pvalues([result[position][p_key] for position in positions])
        for position, value in zip(positions, adjusted, strict=True):
            result[position][output_key] = float(value)
    return result


def _bootstrap_interval_row(method, metric, estimate, draws, replicates):
    values = np.asarray(draws, dtype=float)
    finite = values[np.isfinite(values)]
    if not len(finite):
        return {
            "method": method,
            "metric": metric,
            "estimate": float(estimate),
            "bootstrap_se": np.nan,
            "ci_2.5": np.nan,
            "ci_97.5": np.nan,
            "bootstrap_defined": 0,
            "bootstrap_replicates": int(replicates),
        }
    left, right = np.quantile(finite, [0.025, 0.975])
    return {
        "method": method,
        "metric": metric,
        "estimate": float(estimate),
        "bootstrap_se": float(finite.std(ddof=1)) if len(finite) > 1 else 0.0,
        "ci_2.5": float(left),
        "ci_97.5": float(right),
        "bootstrap_defined": int(len(finite)),
        "bootstrap_replicates": int(replicates),
    }


def paired_iid_bootstrap(
    evaluation: Mapping[str, object],
    *,
    reference: str = "DAT",
    comparison_methods: Sequence[str] | None = None,
    replicates: int = 10_000,
    seed: int = 2026120205,
    chunk_size: int = 100,
) -> dict[str, object]:
    """Paired IID-day bootstrap with percentile intervals and Holm correction."""

    daily = evaluation.get("daily")
    if not isinstance(daily, Mapping):
        raise ValueError("Invalid controlled-MDCEV evaluation payload")
    if reference not in daily or any(name not in daily for name in REFERENCE_METHODS):
        raise ValueError("Bootstrap references are missing")
    lengths = set()
    for name, metrics in daily.items():
        if not isinstance(metrics, Mapping):
            raise ValueError(f"Daily outcomes for {name} must be a mapping")
        for metric in DAILY_METRICS:
            if metric not in metrics:
                raise ValueError(f"Daily outcomes for {name} are missing {metric}")
            values = np.asarray(metrics[metric], dtype=float)
            if values.ndim != 1 or not np.isfinite(values).all():
                raise ValueError(f"Daily {metric} outcomes for {name} must be finite vectors")
            lengths.add(len(values))
    if len(lengths) != 1:
        raise ValueError("Daily method outcomes must be aligned")
    days = lengths.pop()
    replicates, chunk_size = int(replicates), int(chunk_size)
    if days <= 0 or replicates <= 0 or chunk_size <= 0:
        raise ValueError("Bootstrap dimensions must be positive")

    if comparison_methods is None:
        comparison_methods = tuple(
            name for name in daily if name not in {reference, *REFERENCE_METHODS}
        )
    comparisons = tuple(comparison_methods)
    if (
        len(set(comparisons)) != len(comparisons)
        or reference in comparisons
        or any(name not in daily for name in comparisons)
    ):
        raise ValueError("Invalid comparison methods")

    tolerance = float(evaluation.get("ratio_tolerance", 1e-8))
    metric_chunks = {
        name: {metric: [] for metric in SUMMARY_METRICS} for name in daily
    }
    difference_chunks = {name: [] for name in comparisons}
    rng = np.random.default_rng(int(seed))
    for start in range(0, replicates, chunk_size):
        width = min(chunk_size, replicates - start)
        indices = rng.integers(0, days, size=(width, days))
        saa_cost = np.asarray(daily["SAA"]["MeanCost"])[indices].mean(axis=1)
        perfect_cost = np.asarray(daily["PerfectForesight"]["MeanCost"])[indices].mean(
            axis=1
        )
        reference_cost = np.asarray(daily[reference]["MeanCost"])[indices].mean(axis=1)
        for name, metrics in daily.items():
            for metric in DAILY_METRICS:
                metric_chunks[name][metric].append(
                    np.asarray(metrics[metric])[indices].mean(axis=1)
                )
            method_cost = np.asarray(metrics["MeanCost"])[indices].mean(axis=1)
            metric_chunks[name]["P_Perfect"].append(
                perfect_improvement_ratio(
                    method_cost,
                    saa_cost,
                    perfect_cost,
                    tolerance_scale=tolerance,
                )
            )
        for name in comparisons:
            comparison_cost = np.asarray(daily[name]["MeanCost"])[indices].mean(axis=1)
            difference_chunks[name].append(reference_cost - comparison_cost)

    interval_rows = []
    for name, chunks in metric_chunks.items():
        for metric, pieces in chunks.items():
            draws = np.concatenate(pieces)
            if metric == "P_Perfect":
                estimate = perfect_improvement_ratio(
                    np.mean(daily[name]["MeanCost"]),
                    np.mean(daily["SAA"]["MeanCost"]),
                    np.mean(daily["PerfectForesight"]["MeanCost"]),
                    tolerance_scale=tolerance,
                )
            else:
                estimate = float(np.mean(daily[name][metric]))
            interval_rows.append(
                _bootstrap_interval_row(name, metric, estimate, draws, replicates)
            )

    comparison_rows = []
    for name, pieces in difference_chunks.items():
        draws = np.concatenate(pieces)
        daily_difference = np.asarray(daily[reference]["MeanCost"]) - np.asarray(
            daily[name]["MeanCost"]
        )
        below = (np.count_nonzero(draws <= 0.0) + 1) / (len(draws) + 1)
        above = (np.count_nonzero(draws >= 0.0) + 1) / (len(draws) + 1)
        left, right = np.quantile(draws, [0.025, 0.975])
        comparison_rows.append(
            {
                "candidate": reference,
                "reference": name,
                "metric": "MeanCost",
                "difference": float(daily_difference.mean()),
                "better_if": "negative",
                "bootstrap_se": float(draws.std(ddof=1)) if len(draws) > 1 else 0.0,
                "ci_2.5": float(left),
                "ci_97.5": float(right),
                "p_value": float(min(1.0, 2.0 * min(below, above))),
                "bootstrap_replicates": replicates,
            }
        )

    comparison_columns = (
        "candidate",
        "reference",
        "metric",
        "difference",
        "better_if",
        "bootstrap_se",
        "ci_2.5",
        "ci_97.5",
        "p_value",
        "bootstrap_replicates",
        "p_value_holm",
    )
    adjusted = holm_adjust(comparison_rows)
    comparisons_frame = pd.DataFrame(adjusted)
    if comparisons_frame.empty:
        comparisons_frame = pd.DataFrame(columns=comparison_columns)
    return {
        "intervals": pd.DataFrame(interval_rows),
        "comparisons": comparisons_frame,
        "bootstrap_seed": int(seed),
        "bootstrap_replicates": replicates,
        "bootstrap_type": "paired_iid_days",
        "confidence_interval": "percentile_95",
    }


__all__ = [
    "DAILY_METRICS",
    "REFERENCE_METHODS",
    "SUMMARY_METRICS",
    "TARGET",
    "TAU",
    "daily_outcomes",
    "evaluate_controlled_mdcev_methods",
    "evaluate_methods",
    "feasible_prediction",
    "higher_quantile",
    "holm_adjust",
    "holm_adjust_pvalues",
    "paired_iid_bootstrap",
    "perfect_improvement_ratio",
]
