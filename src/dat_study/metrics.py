"""Decision-aligned metrics shared by the final real and synthetic studies."""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import pandas as pd

from saa import higher_quantile


DAILY_METRICS = ("MeanCost", "Pinball", "Coverage", "Service")
SUMMARY_METRICS = (*DAILY_METRICS, "P")
REFERENCE_METHODS = ("SAA", "Perfect")


def feasible_prediction(prediction, inventory) -> np.ndarray:
    value, stock = np.broadcast_arrays(
        np.asarray(prediction, dtype=np.float64),
        np.asarray(inventory, dtype=np.float64),
    )
    if not np.isfinite(value).all() or not np.isfinite(stock).all() or np.any(stock < 0.0):
        raise ValueError("Prediction and inventory must be finite; inventory must be nonnegative")
    return np.minimum(np.maximum(value, 0.0), stock)


def daily_outcomes(prediction, demand, inventory, *, tau: float, target: float):
    raw = np.asarray(prediction, dtype=np.float64).reshape(-1)
    observed = np.asarray(demand, dtype=np.float64).reshape(-1)
    stock = np.asarray(inventory, dtype=np.float64).reshape(-1)
    if not len(observed) or raw.shape != observed.shape or stock.shape != observed.shape:
        raise ValueError("Prediction, demand and inventory must be aligned")
    if not all(np.isfinite(value).all() for value in (raw, observed, stock)):
        raise ValueError("Evaluation inputs must be finite")
    if np.any(observed < 0.0) or np.any(stock < 0.0):
        raise ValueError("Demand and inventory must be nonnegative")
    if not 0.0 < float(tau) < 1.0 or float(target) <= 0.0:
        raise ValueError("Invalid decision parameters")
    prediction_feasible = feasible_prediction(raw, stock)
    order = np.maximum(prediction_feasible + float(target) - stock, 0.0)
    ending = stock + order - observed
    residual = observed - prediction_feasible
    tolerance = (
        64.0
        * np.finfo(np.float64).eps
        * np.maximum.reduce(
            (
                np.ones_like(ending),
                np.abs(stock),
                np.abs(observed),
                np.full_like(ending, abs(float(target))),
            )
        )
    )
    return {
        "Prediction": prediction_feasible,
        "Order": order,
        "EndingInventory": ending,
        "MeanCost": float(tau) * np.maximum(float(target) - ending, 0.0)
        + (1.0 - float(tau)) * np.maximum(ending - float(target), 0.0),
        "Pinball": np.maximum(float(tau) * residual, (float(tau) - 1.0) * residual),
        "Coverage": (observed <= prediction_feasible).astype(np.float64),
        "Service": (ending >= float(target) - tolerance).astype(np.float64),
    }


def perfect_improvement(method_cost, saa_cost, perfect_cost, tolerance_scale: float = 1e-8):
    method, saa, perfect = np.broadcast_arrays(
        np.asarray(method_cost, dtype=np.float64),
        np.asarray(saa_cost, dtype=np.float64),
        np.asarray(perfect_cost, dtype=np.float64),
    )
    denominator = saa - perfect
    scale = np.maximum.reduce((np.ones_like(denominator), np.abs(saa), np.abs(perfect)))
    result = np.full(denominator.shape, np.nan, dtype=np.float64)
    np.divide(
        saa - method,
        denominator,
        out=result,
        where=denominator > float(tolerance_scale) * scale,
    )
    return float(result) if result.ndim == 0 else result


def _prediction_matrix(value, days: int, method: str) -> np.ndarray:
    matrix = np.asarray(value, dtype=np.float64)
    if matrix.ndim == 1:
        matrix = matrix[None, :]
    if matrix.ndim != 2 or matrix.shape[1] != int(days) or not len(matrix):
        raise ValueError(f"{method} predictions must be a seed-by-day matrix")
    if not np.isfinite(matrix).all():
        raise ValueError(f"{method} predictions must be finite")
    return matrix


def _sample_sd(values) -> float:
    finite = np.asarray(values, dtype=np.float64)
    finite = finite[np.isfinite(finite)]
    return float(finite.std(ddof=1)) if len(finite) > 1 else 0.0


def evaluate_predictions(
    predictions: Mapping[str, np.ndarray],
    demand,
    inventory,
    training_demand,
    *,
    tau: float,
    target: float,
    ratio_tolerance: float = 1e-8,
) -> dict[str, object]:
    """Evaluate seed matrices and append the fixed SAA/Perfect benchmarks."""

    observed = np.asarray(demand, dtype=np.float64).reshape(-1)
    stock = np.asarray(inventory, dtype=np.float64).reshape(-1)
    training = np.asarray(training_demand, dtype=np.float64).reshape(-1)
    if not len(observed) or stock.shape != observed.shape or not len(training):
        raise ValueError("Evaluation data must be nonempty and aligned")
    if set(predictions) & set(REFERENCE_METHODS):
        raise ValueError("SAA and Perfect are reserved benchmark names")
    matrices = {method: _prediction_matrix(value, len(observed), method) for method, value in predictions.items()}
    matrices["SAA"] = np.full((1, len(observed)), higher_quantile(training, tau))
    matrices["Perfect"] = observed[None, :]
    seed_daily: dict[str, list[dict[str, np.ndarray]]] = {}
    daily: dict[str, dict[str, np.ndarray]] = {}
    for method, matrix in matrices.items():
        rows = [daily_outcomes(row, observed, stock, tau=tau, target=target) for row in matrix]
        seed_daily[method] = rows
        daily[method] = {metric: np.mean(np.stack([row[metric] for row in rows]), axis=0) for metric in rows[0]}
    saa_cost = float(np.mean(daily["SAA"]["MeanCost"]))
    perfect_cost = float(np.mean(daily["Perfect"]["MeanCost"]))
    summaries: list[dict[str, object]] = []
    seed_records: list[dict[str, object]] = []
    for method, rows in seed_daily.items():
        method_seeds: list[dict[str, object]] = []
        for seed_index, row in enumerate(rows):
            record: dict[str, object] = {
                "method": method,
                "seed_index": int(seed_index),
                **{metric: float(np.mean(row[metric])) for metric in DAILY_METRICS},
            }
            record["P"] = perfect_improvement(record["MeanCost"], saa_cost, perfect_cost, ratio_tolerance)
            record["P_defined"] = bool(np.isfinite(record["P"]))
            seed_records.append(record)
            method_seeds.append(record)
        summary: dict[str, object] = {
            "method": method,
            "seeds": len(rows),
            "days": len(observed),
            **{metric: float(np.mean(daily[method][metric])) for metric in DAILY_METRICS},
        }
        summary["P"] = perfect_improvement(summary["MeanCost"], saa_cost, perfect_cost, ratio_tolerance)
        summary["P_defined"] = bool(np.isfinite(summary["P"]))
        for metric in SUMMARY_METRICS:
            summary[f"{metric}_seed_sd"] = _sample_sd([row[metric] for row in method_seeds])
        summaries.append(summary)
    return {
        "summary": pd.DataFrame(summaries),
        "seed_metrics": pd.DataFrame(seed_records),
        "daily": daily,
        "ratio_tolerance": float(ratio_tolerance),
        "saa_cost": saa_cost,
        "perfect_cost": perfect_cost,
    }


def holm_adjust_pvalues(p_values) -> np.ndarray:
    values = np.asarray(p_values, dtype=np.float64).reshape(-1)
    adjusted = np.full(values.shape, np.nan, dtype=np.float64)
    finite = np.flatnonzero(np.isfinite(values))
    if np.any((values[finite] < 0.0) | (values[finite] > 1.0)):
        raise ValueError("p-values must lie in [0, 1]")
    ordered = finite[np.argsort(values[finite], kind="stable")]
    running = 0.0
    for rank, position in enumerate(ordered):
        running = max(running, min(1.0, (len(ordered) - rank) * values[position]))
        adjusted[position] = running
    return adjusted


__all__ = [
    "DAILY_METRICS",
    "REFERENCE_METHODS",
    "SUMMARY_METRICS",
    "daily_outcomes",
    "evaluate_predictions",
    "feasible_prediction",
    "holm_adjust_pvalues",
    "perfect_improvement",
]
