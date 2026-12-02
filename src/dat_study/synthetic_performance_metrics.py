"""Evaluation contract for the EC-MoPE synthetic performance experiment.

The synthetic experiment is IID across generated days.  Stochastic learners
are evaluated seed by seed; their *daily outcomes* are then averaged before
method-level summaries and bootstrap inference are computed.  Predictions are
never averaged into an ensemble decision.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd

from .evaluation import daily_decision_metrics, higher_quantile, holm_adjust


DAILY_METRICS = ("MeanCost", "Pinball", "Coverage", "SL")
P_METRICS = ("P_SAA", "P_Oracle")


def _prediction_matrix(values, days: int, name: str) -> np.ndarray:
    matrix = np.asarray(values, dtype=float)
    if matrix.ndim == 1:
        matrix = matrix[None, :]
    if matrix.ndim != 2 or matrix.shape[1] != int(days) or not matrix.shape[0]:
        raise ValueError(f"{name} predictions must be seed-by-day and aligned")
    if not np.isfinite(matrix).all():
        raise ValueError(f"{name} predictions must be finite")
    return matrix


def _reference_ratios(
    method_cost,
    saa_cost,
    oracle_cost,
    *,
    tolerance=1e-12,
    require_oracle_improvement=True,
):
    method_cost, saa_cost, oracle_cost = map(float, (method_cost, saa_cost, oracle_cost))
    if not np.isfinite([method_cost, saa_cost, oracle_cost]).all():
        raise ValueError("Synthetic reference costs must be finite")
    oracle_gap = saa_cost - oracle_cost
    if saa_cost <= tolerance:
        raise ValueError("Synthetic SAA cost must be positive")
    if oracle_gap <= tolerance and require_oracle_improvement:
        raise ValueError("Synthetic Oracle must improve strictly on SAA")
    numerator = saa_cost - method_cost
    return numerator / saa_cost, numerator / oracle_gap if oracle_gap > tolerance else np.nan


def evaluate_synthetic_methods(
    predictions: Mapping[str, np.ndarray],
    demand,
    inventory,
    training_demand,
    oracle_prediction,
    tau: float,
    target: float,
    *,
    prediction_bounds: tuple[float, float] = (0.0, 70.0),
    require_oracle_improvement: bool = True,
):
    """Evaluate methods against common SAA and conditional-Oracle references.

    ``predictions[name]`` may be a day vector (deterministic method) or a
    seed-by-day matrix.  For a stochastic method, each seed first produces its
    own decision and daily outcomes.  Outcomes are averaged across seeds on
    each day; predictions themselves are not ensembled.
    """

    d = np.asarray(demand, dtype=float).reshape(-1)
    inv = np.asarray(inventory, dtype=float).reshape(-1)
    train = np.asarray(training_demand, dtype=float).reshape(-1)
    if not len(d) or d.shape != inv.shape or not len(train):
        raise ValueError("Synthetic evaluation arrays must be nonempty and aligned")
    if not all(np.isfinite(value).all() for value in (d, inv, train)):
        raise ValueError("Synthetic evaluation inputs must be finite")
    if (d < 0).any() or (inv < 0).any() or (train < 0).any():
        raise ValueError("Synthetic demand and inventory must be nonnegative")
    tau, target = float(tau), float(target)
    if not 0.0 < tau < 1.0 or target <= 0.0:
        raise ValueError("Synthetic evaluation requires valid tau and target")
    lower, upper = map(float, prediction_bounds)
    if not np.isfinite([lower, upper]).all() or lower < 0.0 or upper <= lower:
        raise ValueError("Invalid common prediction bounds")

    oracle = _prediction_matrix(oracle_prediction, len(d), "Oracle")
    if oracle.shape[0] != 1:
        raise ValueError("Synthetic Oracle must provide one conditional quantile per day")
    saa_quantile = higher_quantile(train, tau)
    all_predictions = {
        **{name: _prediction_matrix(value, len(d), name) for name, value in predictions.items()},
        "SAA": np.full((1, len(d)), saa_quantile, dtype=float),
        "Oracle": oracle,
    }
    if len(all_predictions) != len(predictions) + 2:
        raise ValueError("Method names SAA and Oracle are reserved references")

    daily: dict[str, dict[str, np.ndarray]] = {}
    per_seed: dict[str, list[dict[str, float]]] = {}
    for name, matrix in all_predictions.items():
        clipped = np.clip(matrix, lower, upper)
        rows = [daily_decision_metrics(row, d, inv, tau, target) for row in clipped]
        daily[name] = {
            metric: np.mean(np.stack([row[metric] for row in rows]), axis=0)
            for metric in DAILY_METRICS
        }
        per_seed[name] = [
            {metric: float(np.mean(row[metric])) for metric in DAILY_METRICS} for row in rows
        ]

    saa_cost = float(np.mean(daily["SAA"]["MeanCost"]))
    oracle_cost = float(np.mean(daily["Oracle"]["MeanCost"]))
    _reference_ratios(
        oracle_cost,
        saa_cost,
        oracle_cost,
        require_oracle_improvement=require_oracle_improvement,
    )
    coverage_name = f"Coverage_{tau:g}"
    service_name = f"SL_{target:g}"
    summary_rows, seed_rows = [], []
    for name, metrics in daily.items():
        method_cost = float(np.mean(metrics["MeanCost"]))
        p_saa, p_oracle = _reference_ratios(
            method_cost,
            saa_cost,
            oracle_cost,
            require_oracle_improvement=require_oracle_improvement,
        )
        row = {
            "method": name,
            "seeds": len(per_seed[name]),
            "days": len(d),
            "MeanCost": method_cost,
            "Pinball": float(np.mean(metrics["Pinball"])),
            coverage_name: float(np.mean(metrics["Coverage"])),
            service_name: float(np.mean(metrics["SL"])),
            "P_SAA": float(p_saa),
            "P_Oracle": float(p_oracle),
        }
        seed_values = []
        for seed_index, seed_metric in enumerate(per_seed[name]):
            seed_p_saa, seed_p_oracle = _reference_ratios(
                seed_metric["MeanCost"],
                saa_cost,
                oracle_cost,
                require_oracle_improvement=require_oracle_improvement,
            )
            seed_row = {
                "method": name,
                "seed_index": int(seed_index),
                "MeanCost": seed_metric["MeanCost"],
                "Pinball": seed_metric["Pinball"],
                coverage_name: seed_metric["Coverage"],
                service_name: seed_metric["SL"],
                "P_SAA": float(seed_p_saa),
                "P_Oracle": float(seed_p_oracle),
            }
            seed_values.append(seed_row)
            seed_rows.append(seed_row)
        for metric in ("MeanCost", "Pinball", coverage_name, service_name, *P_METRICS):
            values = np.asarray([seed[metric] for seed in seed_values], dtype=float)
            row[f"{metric}_seed_sd"] = float(values.std(ddof=1)) if len(values) > 1 else 0.0
        summary_rows.append(row)

    return {
        "summary": pd.DataFrame(summary_rows),
        "seed_metrics": pd.DataFrame(seed_rows),
        "daily": daily,
        "tau": tau,
        "target": target,
        "prediction_bounds": (lower, upper),
        "saa_quantile": float(saa_quantile),
        "saa_cost": saa_cost,
        "oracle_cost": oracle_cost,
    }


def _bootstrap_summary_row(method, metric, estimate, draws, replicates):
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
        "bootstrap_se": float(finite.std(ddof=1)),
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
    replicates: int = 2_000,
    seed: int = 2026111406,
    chunk_size: int = 100,
):
    """Same-day IID bootstrap for method metrics and DAT cost differences."""

    daily = evaluation.get("daily")
    summary = evaluation.get("summary")
    if not isinstance(daily, Mapping) or not isinstance(summary, pd.DataFrame):
        raise ValueError("Invalid synthetic evaluation payload")
    if reference not in daily or "SAA" not in daily or "Oracle" not in daily:
        raise ValueError("Synthetic bootstrap references are missing")
    lengths = {len(np.asarray(metrics["MeanCost"])) for metrics in daily.values()}
    if len(lengths) != 1:
        raise ValueError("Synthetic daily outcomes are misaligned")
    days = lengths.pop()
    replicates, chunk_size = int(replicates), int(chunk_size)
    if days <= 0 or replicates <= 0 or chunk_size <= 0:
        raise ValueError("Invalid synthetic bootstrap dimensions")
    if comparison_methods is None:
        comparison_methods = tuple(name for name in daily if name not in {reference, "SAA", "Oracle"})
    comparisons = tuple(comparison_methods)
    if len(set(comparisons)) != len(comparisons) or any(name not in daily for name in comparisons):
        raise ValueError("Invalid synthetic comparison methods")

    metric_draws = {
        name: {metric: [] for metric in (*DAILY_METRICS, *P_METRICS)} for name in daily
    }
    difference_draws = {name: [] for name in comparisons}
    rng = np.random.default_rng(int(seed))
    for start in range(0, replicates, chunk_size):
        width = min(chunk_size, replicates - start)
        indices = rng.integers(0, days, size=(width, days))
        saa_cost = np.asarray(daily["SAA"]["MeanCost"])[indices].mean(axis=1)
        oracle_cost = np.asarray(daily["Oracle"]["MeanCost"])[indices].mean(axis=1)
        oracle_gap = saa_cost - oracle_cost
        reference_cost = np.asarray(daily[reference]["MeanCost"])[indices].mean(axis=1)
        for name, metrics in daily.items():
            cost = np.asarray(metrics["MeanCost"])[indices].mean(axis=1)
            for metric in DAILY_METRICS:
                values = np.asarray(metrics[metric])[indices].mean(axis=1)
                metric_draws[name][metric].append(values)
            p_saa = np.full(width, np.nan)
            p_oracle = np.full(width, np.nan)
            np.divide(saa_cost - cost, saa_cost, out=p_saa, where=saa_cost > 1e-12)
            np.divide(saa_cost - cost, oracle_gap, out=p_oracle, where=oracle_gap > 1e-12)
            metric_draws[name]["P_SAA"].append(p_saa)
            metric_draws[name]["P_Oracle"].append(p_oracle)
        for name in comparisons:
            candidate_cost = np.asarray(daily[name]["MeanCost"])[indices].mean(axis=1)
            difference_draws[name].append(reference_cost - candidate_cost)

    summary_index = summary.set_index("method")
    coverage_name = f"Coverage_{float(evaluation['tau']):g}"
    service_name = f"SL_{float(evaluation['target']):g}"
    point_columns = {
        "MeanCost": "MeanCost",
        "Pinball": "Pinball",
        "Coverage": coverage_name,
        "SL": service_name,
        "P_SAA": "P_SAA",
        "P_Oracle": "P_Oracle",
    }
    interval_rows = []
    for name, draws in metric_draws.items():
        for metric, chunks in draws.items():
            interval_rows.append(
                _bootstrap_summary_row(
                    name,
                    point_columns[metric],
                    summary_index.loc[name, point_columns[metric]],
                    np.concatenate(chunks),
                    replicates,
                )
            )

    comparison_rows = []
    for name, chunks in difference_draws.items():
        values = np.concatenate(chunks)
        daily_difference = np.asarray(daily[reference]["MeanCost"]) - np.asarray(
            daily[name]["MeanCost"]
        )
        below = (np.count_nonzero(values <= 0.0) + 1) / (len(values) + 1)
        above = (np.count_nonzero(values >= 0.0) + 1) / (len(values) + 1)
        left, right = np.quantile(values, [0.025, 0.975])
        comparison_rows.append(
            {
                "candidate": reference,
                "reference": name,
                "metric": "MeanCost",
                "difference": float(daily_difference.mean()),
                "better_if": "negative",
                "bootstrap_se": float(values.std(ddof=1)),
                "ci_2.5": float(left),
                "ci_97.5": float(right),
                "p_value": float(min(1.0, 2.0 * min(below, above))),
                "bootstrap_replicates": replicates,
            }
        )
    return {
        "intervals": pd.DataFrame(interval_rows),
        "dat_comparisons": pd.DataFrame(holm_adjust(comparison_rows)),
        "bootstrap_seed": int(seed),
        "bootstrap_replicates": replicates,
        "bootstrap_type": "paired_iid_days",
    }
