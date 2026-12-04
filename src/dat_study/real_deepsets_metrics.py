"""Decision metrics for the final real-data DeepSets experiment."""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import pandas as pd


DAILY_METRICS = ("MeanCost", "Pinball", "Coverage", "Service")
SUMMARY_METRICS = (*DAILY_METRICS, "P_Perfect")
REFERENCE_METHODS = ("SAA", "PerfectForesight")


def higher_quantile(values, tau: float) -> float:
    array = np.asarray(values, dtype=float).reshape(-1)
    if not len(array) or not np.isfinite(array).all() or (array < 0).any():
        raise ValueError("Quantile data must be finite, nonnegative, and nonempty")
    if not 0 < float(tau) < 1:
        raise ValueError("tau must lie strictly between zero and one")
    return float(np.quantile(array, float(tau), method="higher"))


def feasible_prediction(prediction, inventory) -> np.ndarray:
    values, stock = np.broadcast_arrays(
        np.asarray(prediction, dtype=float), np.asarray(inventory, dtype=float)
    )
    if not np.isfinite(values).all() or not np.isfinite(stock).all() or (stock < 0).any():
        raise ValueError("Predictions and inventory must be finite, with nonnegative inventory")
    return np.minimum(np.maximum(values, 0.0), stock)


def daily_outcomes(prediction, demand, inventory, *, tau: float, target: float):
    raw = np.asarray(prediction, dtype=float).reshape(-1)
    observed = np.asarray(demand, dtype=float).reshape(-1)
    stock = np.asarray(inventory, dtype=float).reshape(-1)
    if not len(observed) or raw.shape != observed.shape or stock.shape != observed.shape:
        raise ValueError("Prediction, demand, and inventory must be aligned")
    if not all(np.isfinite(value).all() for value in (raw, observed, stock)):
        raise ValueError("Evaluation inputs must be finite")
    if (observed < 0).any() or (stock < 0).any() or not 0 < float(tau) < 1 or float(target) <= 0:
        raise ValueError("Invalid evaluation inputs")
    feasible = feasible_prediction(raw, stock)
    order = np.maximum(feasible + float(target) - stock, 0.0)
    ending = stock + order - observed
    residual = observed - feasible
    tolerance = 64.0 * np.finfo(float).eps * np.maximum.reduce(
        (np.ones_like(ending), np.abs(stock), np.abs(observed), np.full_like(ending, abs(target)))
    )
    cost = float(tau) * np.maximum(float(target) - ending, 0.0) + (1.0 - float(tau)) * np.maximum(
        ending - float(target), 0.0
    )
    return {
        "Prediction": feasible,
        "Order": order,
        "EndingInventory": ending,
        "MeanCost": cost,
        "Pinball": np.maximum(float(tau) * residual, (float(tau) - 1.0) * residual),
        "Coverage": (observed <= feasible).astype(float),
        "Service": (ending >= float(target) - tolerance).astype(float),
    }


def perfect_improvement_ratio(method_cost, saa_cost, perfect_cost, tolerance_scale: float = 1e-8):
    method, saa, perfect = np.broadcast_arrays(
        np.asarray(method_cost, dtype=float),
        np.asarray(saa_cost, dtype=float),
        np.asarray(perfect_cost, dtype=float),
    )
    gap = saa - perfect
    scale = np.maximum.reduce((np.ones_like(gap), np.abs(saa), np.abs(perfect)))
    result = np.full(gap.shape, np.nan, dtype=float)
    np.divide(saa - method, gap, out=result, where=gap > float(tolerance_scale) * scale)
    return float(result) if result.ndim == 0 else result


def _matrix(values, days: int, name: str) -> np.ndarray:
    result = np.asarray(values, dtype=float)
    if result.ndim == 1:
        result = result[None, :]
    if result.ndim != 2 or result.shape[1] != int(days) or not len(result):
        raise ValueError(f"{name} predictions must be a seed-by-day matrix")
    if not np.isfinite(result).all():
        raise ValueError(f"{name} predictions must be finite")
    return result


def _seed_sd(values) -> float:
    array = np.asarray(values, dtype=float)
    array = array[np.isfinite(array)]
    return float(array.std(ddof=1)) if len(array) > 1 else 0.0


def evaluate_methods(
    predictions: Mapping[str, np.ndarray],
    demand,
    inventory,
    training_demand,
    *,
    tau: float,
    target: float,
    ratio_tolerance: float = 1e-8,
) -> dict[str, object]:
    observed = np.asarray(demand, dtype=float).reshape(-1)
    stock = np.asarray(inventory, dtype=float).reshape(-1)
    training = np.asarray(training_demand, dtype=float).reshape(-1)
    if not len(observed) or stock.shape != observed.shape or not len(training):
        raise ValueError("Evaluation data must be nonempty and aligned")
    if set(predictions).intersection(REFERENCE_METHODS):
        raise ValueError("Reference method names are reserved")
    matrices = {name: _matrix(value, len(observed), name) for name, value in predictions.items()}
    matrices["SAA"] = np.full((1, len(observed)), higher_quantile(training, tau))
    matrices["PerfectForesight"] = observed[None, :]
    seed_daily, daily = {}, {}
    for name, matrix in matrices.items():
        rows = [daily_outcomes(row, observed, stock, tau=tau, target=target) for row in matrix]
        seed_daily[name] = rows
        daily[name] = {
            metric: np.mean(np.stack([row[metric] for row in rows]), axis=0)
            for metric in rows[0]
        }
    saa_cost = float(np.mean(daily["SAA"]["MeanCost"]))
    perfect_cost = float(np.mean(daily["PerfectForesight"]["MeanCost"]))
    summaries, seeds = [], []
    for name, rows in seed_daily.items():
        seed_rows = []
        for seed_index, row in enumerate(rows):
            record = {
                "method": name,
                "seed_index": int(seed_index),
                **{metric: float(np.mean(row[metric])) for metric in DAILY_METRICS},
            }
            record["P_Perfect"] = perfect_improvement_ratio(
                record["MeanCost"], saa_cost, perfect_cost, ratio_tolerance
            )
            record["P_Perfect_defined"] = bool(np.isfinite(record["P_Perfect"]))
            seeds.append(record)
            seed_rows.append(record)
        method_cost = float(np.mean(daily[name]["MeanCost"]))
        summary = {
            "method": name,
            "seeds": len(rows),
            "days": len(observed),
            **{metric: float(np.mean(daily[name][metric])) for metric in DAILY_METRICS},
            "P_Perfect": perfect_improvement_ratio(
                method_cost, saa_cost, perfect_cost, ratio_tolerance
            ),
        }
        summary["P_Perfect_defined"] = bool(np.isfinite(summary["P_Perfect"]))
        for metric in SUMMARY_METRICS:
            summary[f"{metric}_seed_sd"] = _seed_sd([row[metric] for row in seed_rows])
        summaries.append(summary)
    seed_frame = pd.DataFrame(seeds)
    return {
        "summary": pd.DataFrame(summaries),
        "seed_metrics": seed_frame,
        "daily": daily,
        "ratio_tolerance": float(ratio_tolerance),
        "saa_cost": saa_cost,
        "perfect_foresight_cost": perfect_cost,
    }


def holm_adjust_pvalues(p_values) -> np.ndarray:
    values = np.asarray(p_values, dtype=float).reshape(-1)
    adjusted = np.full(values.shape, np.nan, dtype=float)
    finite = np.flatnonzero(np.isfinite(values))
    if ((values[finite] < 0) | (values[finite] > 1)).any():
        raise ValueError("p-values must lie in [0,1]")
    ordered = finite[np.argsort(values[finite], kind="stable")]
    running = 0.0
    for rank, position in enumerate(ordered):
        running = max(running, min(1.0, (len(ordered) - rank) * values[position]))
        adjusted[position] = running
    return adjusted


__all__ = [
    "DAILY_METRICS",
    "daily_outcomes",
    "evaluate_methods",
    "feasible_prediction",
    "higher_quantile",
    "holm_adjust_pvalues",
    "perfect_improvement_ratio",
]
