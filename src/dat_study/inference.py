"""Circular moving-block inference for temporally ordered daily outcomes."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import math

import numpy as np
import pandas as pd

from .metrics import DAILY_METRICS, holm_adjust_pvalues


def circular_block_indices(days: int, block_days: int, replicates: int, seed: int) -> np.ndarray:
    if min(int(days), int(block_days), int(replicates)) <= 0:
        raise ValueError("days, block_days and replicates must be positive")
    rng = np.random.default_rng(int(seed))
    blocks = math.ceil(int(days) / int(block_days))
    starts = rng.integers(0, int(days), size=(int(replicates), blocks))
    offsets = np.arange(int(block_days))
    return ((starts[..., None] + offsets) % int(days)).reshape(int(replicates), -1)[:, : int(days)]


def two_sided_bootstrap_p(draws) -> float:
    values = np.asarray(draws, dtype=np.float64).reshape(-1)
    if not len(values) or not np.isfinite(values).all():
        raise ValueError("Bootstrap draws must be finite and nonempty")
    below = (np.count_nonzero(values <= 0.0) + 1) / (len(values) + 1)
    above = (np.count_nonzero(values >= 0.0) + 1) / (len(values) + 1)
    return float(min(1.0, 2.0 * min(below, above)))


def block_inference(
    evaluation: Mapping[str, object],
    *,
    block_days: int,
    replicates: int,
    seed: int,
    comparisons: Sequence[tuple[str, str]] = (),
) -> tuple[pd.DataFrame, pd.DataFrame]:
    daily = evaluation["daily"]
    if not isinstance(daily, Mapping) or not daily:
        raise ValueError("Evaluation does not contain daily outcomes")
    days = len(next(iter(daily.values()))["MeanCost"])
    indices = circular_block_indices(days, block_days, replicates, seed)
    intervals: list[dict[str, object]] = []
    summary = evaluation["summary"].set_index("method")
    for method, metrics in daily.items():
        for metric in (*DAILY_METRICS, "P"):
            if metric == "P":
                saa = np.asarray(daily["SAA"]["MeanCost"])[indices].mean(axis=1)
                perfect = np.asarray(daily["Perfect"]["MeanCost"])[indices].mean(axis=1)
                method_cost = np.asarray(metrics["MeanCost"])[indices].mean(axis=1)
                denominator = saa - perfect
                draws = np.divide(
                    saa - method_cost,
                    denominator,
                    out=np.full_like(denominator, np.nan),
                    where=denominator > 1e-12,
                )
                estimate = float(summary.loc[method, "P"])
            else:
                draws = np.asarray(metrics[metric])[indices].mean(axis=1)
                estimate = float(np.mean(metrics[metric]))
            finite = draws[np.isfinite(draws)]
            left, right = np.quantile(finite, [0.025, 0.975]) if len(finite) else (np.nan, np.nan)
            intervals.append(
                {
                    "method": method,
                    "metric": metric,
                    "estimate": estimate,
                    "bootstrap_se": float(finite.std(ddof=1)) if len(finite) > 1 else 0.0,
                    "ci_2.5": float(left),
                    "ci_97.5": float(right),
                    "block_days": int(block_days),
                    "replicates": int(replicates),
                }
            )
    pairs: list[dict[str, object]] = []
    for candidate, reference in comparisons:
        if candidate not in daily or reference not in daily:
            raise ValueError(f"Unknown comparison: {candidate} vs {reference}")
        paired = np.asarray(daily[candidate]["MeanCost"]) - np.asarray(daily[reference]["MeanCost"])
        draws = paired[indices].mean(axis=1)
        left, right = np.quantile(draws, [0.025, 0.975])
        pairs.append(
            {
                "candidate": candidate,
                "reference": reference,
                "metric": "MeanCost",
                "difference": float(paired.mean()),
                "better_if": "negative",
                "bootstrap_se": float(draws.std(ddof=1)),
                "ci_2.5": float(left),
                "ci_97.5": float(right),
                "p_value": two_sided_bootstrap_p(draws),
                "block_days": int(block_days),
                "replicates": int(replicates),
            }
        )
    if pairs:
        adjusted = holm_adjust_pvalues([row["p_value"] for row in pairs])
        for row, value in zip(pairs, adjusted, strict=True):
            row["p_value_holm"] = float(value)
    return pd.DataFrame(intervals), pd.DataFrame(pairs)


__all__ = ["block_inference", "circular_block_indices", "two_sided_bootstrap_p"]
