"""Aggregate diagnostics for the EC-MoPE-H empirical feature generator.

The diagnostics deliberately serialize only aggregate moments and errors.  No
patient row, date-level realization, identifier, or free text is returned.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd

from axid_synthetic.mech_calibration import (
    DAY_OPERATIONAL_FEATURES,
    PATIENT_FEATURES,
    SUMMARY_FEATURES,
    visible_summaries,
)

from .data import FoldData
from .io import save_json, sha256


QUANTILES = (0.05, 0.50, 0.95)


def _matrix(values: Any, *, columns: int | None = None, name: str = "values") -> np.ndarray:
    result = np.asarray(values, dtype=np.float64)
    if result.ndim != 2 or (columns is not None and result.shape[1] != columns):
        raise ValueError(f"{name} must be a finite two-dimensional matrix")
    if not np.isfinite(result).all():
        raise ValueError(f"{name} contains a missing or infinite value")
    return result


def _finite_ratio(numerator: float, denominator: float) -> float | None:
    if denominator > 1e-12:
        return float(numerator / denominator)
    return 1.0 if numerator <= 1e-12 else None


def _correlation_error(real: np.ndarray, synthetic: np.ndarray) -> dict[str, Any]:
    real_sd = real.std(axis=0, ddof=0)
    synthetic_sd = synthetic.std(axis=0, ddof=0)
    active = (real_sd > 1e-12) & (synthetic_sd > 1e-12)
    active_indices = np.flatnonzero(active)
    if len(active_indices) < 2:
        return {"active_features": int(len(active_indices)), "max_abs_error": 0.0, "mean_abs_error": 0.0}
    real_correlation = np.corrcoef(real[:, active_indices], rowvar=False)
    synthetic_correlation = np.corrcoef(synthetic[:, active_indices], rowvar=False)
    upper = np.triu_indices(len(active_indices), 1)
    error = np.abs(real_correlation[upper] - synthetic_correlation[upper])
    return {
        "active_features": int(len(active_indices)),
        "max_abs_error": float(error.max(initial=0.0)),
        "mean_abs_error": float(error.mean()) if len(error) else 0.0,
    }


def marginal_diagnostics(
    real: Any,
    synthetic: Any,
    feature_names: Sequence[str],
) -> dict[str, Any]:
    """Compare two empirical feature samples using scale-free diagnostics."""

    names = [str(value) for value in feature_names]
    real_values = _matrix(real, columns=len(names), name="real features")
    synthetic_values = _matrix(synthetic, columns=len(names), name="synthetic features")
    if len(real_values) < 2 or len(synthetic_values) < 2:
        raise ValueError("Marginal diagnostics require at least two real and synthetic rows")

    rows: dict[str, dict[str, Any]] = {}
    abs_smd: list[float] = []
    finite_variance_ratios: list[float] = []
    quantile_errors: list[float] = []
    for index, feature in enumerate(names):
        observed = real_values[:, index]
        generated = synthetic_values[:, index]
        observed_mean = float(observed.mean())
        generated_mean = float(generated.mean())
        observed_variance = float(observed.var(ddof=0))
        generated_variance = float(generated.var(ddof=0))
        pooled_sd = float(np.sqrt(0.5 * (observed_variance + generated_variance)))
        if pooled_sd > 1e-12:
            smd = float((generated_mean - observed_mean) / pooled_sd)
        else:
            smd = 0.0 if np.isclose(generated_mean, observed_mean, atol=1e-12, rtol=0.0) else None
        variance_ratio = _finite_ratio(generated_variance, observed_variance)
        observed_quantiles = np.quantile(observed, QUANTILES)
        generated_quantiles = np.quantile(generated, QUANTILES)
        iqr = float(np.quantile(observed, 0.75) - np.quantile(observed, 0.25))
        scale = iqr if iqr > 1e-12 else max(float(observed.std(ddof=0)), 1.0)
        scaled_quantile_error = np.abs(generated_quantiles - observed_quantiles) / scale
        rows[feature] = {
            "real_mean": observed_mean,
            "synthetic_mean": generated_mean,
            "real_sd": float(np.sqrt(observed_variance)),
            "synthetic_sd": float(np.sqrt(generated_variance)),
            "standardized_mean_difference": smd,
            "abs_standardized_mean_difference": None if smd is None else abs(smd),
            "variance_ratio": variance_ratio,
            "quantile_error_over_real_iqr": {
                f"q{int(round(quantile * 100)):02d}": float(error)
                for quantile, error in zip(QUANTILES, scaled_quantile_error, strict=True)
            },
        }
        if smd is not None:
            abs_smd.append(abs(smd))
        if variance_ratio is not None:
            finite_variance_ratios.append(variance_ratio)
        quantile_errors.extend(float(value) for value in scaled_quantile_error)

    return {
        "real_rows": int(len(real_values)),
        "synthetic_rows": int(len(synthetic_values)),
        "features": rows,
        "summary": {
            "mean_abs_smd": float(np.mean(abs_smd)) if abs_smd else 0.0,
            "max_abs_smd": float(np.max(abs_smd)) if abs_smd else 0.0,
            "min_variance_ratio": float(np.min(finite_variance_ratios)) if finite_variance_ratios else None,
            "max_variance_ratio": float(np.max(finite_variance_ratios)) if finite_variance_ratios else None,
            "max_quantile_error_over_real_iqr": float(np.max(quantile_errors)) if quantile_errors else 0.0,
            "correlation": _correlation_error(real_values, synthetic_values),
        },
    }


def counts_by_delta(patients: Any, offsets: Any) -> np.ndarray:
    """Return per-day counts for delta 1, 2, 3 and their total."""

    values = _matrix(patients, columns=len(PATIENT_FEATURES), name="patient features")
    boundaries = np.asarray(offsets, dtype=np.int64).reshape(-1)
    if (
        len(boundaries) < 2
        or boundaries[0] != 0
        or boundaries[-1] != len(values)
        or np.any(np.diff(boundaries) < 0)
    ):
        raise ValueError("Patient offsets are not a valid day-level CSR index")
    delta = values[:, 0]
    rounded = np.rint(delta).astype(np.int64)
    if not np.allclose(delta, rounded, atol=1e-7, rtol=0.0) or not np.isin(rounded, [1, 2, 3]).all():
        raise ValueError("EC-MoPE-H visible patients must have delta in {1,2,3}")
    day_index = np.repeat(np.arange(len(boundaries) - 1, dtype=np.int64), np.diff(boundaries))
    result = np.zeros((len(boundaries) - 1, 4), dtype=np.int64)
    for column, level in enumerate((1, 2, 3)):
        result[:, column] = np.bincount(day_index[rounded == level], minlength=len(result))
    result[:, 3] = result[:, :3].sum(axis=1)
    return result


def hierarchy_consistency(
    patients: Any,
    offsets: Any,
    daily: pd.DataFrame,
    *,
    tolerance: float = 1e-4,
) -> dict[str, Any]:
    """Check exact set size and deterministic summary reconstruction."""

    values = _matrix(patients, columns=len(PATIENT_FEATURES), name="patient features")
    boundaries = np.asarray(offsets, dtype=np.int64).reshape(-1)
    counts = counts_by_delta(values, boundaries)
    if len(daily) != len(counts):
        raise ValueError("Synthetic daily rows and patient offsets are not aligned")
    required = {"n_orders", *SUMMARY_FEATURES}
    if not required <= set(daily.columns):
        raise ValueError("Synthetic daily rows omit deterministic patient summaries")
    declared_counts = daily["n_orders"].to_numpy(dtype=np.float64)
    count_error = np.abs(declared_counts - counts[:, 3])
    reconstructed = np.vstack(
        [visible_summaries(values[boundaries[index] : boundaries[index + 1]]) for index in range(len(daily))]
    )
    declared = daily[SUMMARY_FEATURES].to_numpy(dtype=np.float64)
    summary_error = np.abs(declared - reconstructed)
    max_count_error = float(count_error.max(initial=0.0))
    max_summary_error = float(summary_error.max(initial=0.0))
    return {
        "days": int(len(daily)),
        "patients": int(len(values)),
        "delta_support": [1, 2, 3],
        "max_abs_count_error": max_count_error,
        "max_abs_summary_error": max_summary_error,
        "count_exact": bool(max_count_error == 0.0),
        "summaries_reconstructed": bool(max_summary_error <= float(tolerance)),
    }


def training_boundary_diagnostics(data: FoldData, train_end: str | pd.Timestamp) -> dict[str, Any]:
    """Prove that every row admitted to marginal fitting is at or before train_end."""

    cutoff = pd.Timestamp(train_end).normalize()
    training_days = data.daily_split("train")
    if not len(training_days):
        raise ValueError("EC-MoPE-H marginal fitting has no training days")
    selected_days = pd.to_datetime(training_days["decision_day"])
    selected_max = selected_days.max().normalize()
    split_end = pd.Timestamp(data.split["train_end"]).normalize()
    feature_fit_end = pd.Timestamp(data.state["feature_fit_end"]).normalize()
    passed = split_end == cutoff and feature_fit_end == cutoff and selected_max <= cutoff
    if not passed:
        raise ValueError("EC-MoPE-H marginal fitting crosses the frozen training boundary")
    return {
        "requested_train_end": cutoff.date().isoformat(),
        "split_train_end": split_end.date().isoformat(),
        "scaler_fit_end": feature_fit_end.date().isoformat(),
        "selected_day_max": selected_max.date().isoformat(),
        "selected_training_days": int(len(training_days)),
        "post_train_rows_used": 0,
        "passed": True,
    }


def diagnose_ec_mope_h(
    real_data: FoldData,
    synthetic_data: FoldData,
    *,
    train_end: str | pd.Timestamp,
) -> dict[str, Any]:
    """Build the aggregate EC-MoPE-H marginal diagnostic payload."""

    boundary = training_boundary_diagnostics(real_data, train_end)
    real_daily = real_data.daily_split("train").sort_values("decision_day").reset_index(drop=True)
    synthetic_daily = synthetic_data.daily_split("eval").sort_values("decision_day").reset_index(drop=True)
    real_orders = real_data.order_split("train")
    real_patients = real_orders[PATIENT_FEATURES].to_numpy(dtype=np.float64)
    synthetic_patients, _labels, synthetic_offsets, _days = synthetic_data.patient_arrays("eval")
    synthetic_patients = np.asarray(synthetic_patients, dtype=np.float64)

    real_counts_frame = real_orders[["decision_day", "delta"]].copy()
    real_counts_frame["delta"] = np.rint(real_counts_frame["delta"]).astype(np.int64)
    real_counts = (
        real_counts_frame.groupby(["decision_day", "delta"]).size().unstack(fill_value=0).reindex(
            index=real_daily["decision_day"], columns=[1, 2, 3], fill_value=0
        )
    ).to_numpy(dtype=np.int64)
    real_counts = np.column_stack([real_counts, real_counts.sum(axis=1)])
    synthetic_counts = counts_by_delta(synthetic_patients, synthetic_offsets)

    daily_names = [*DAY_OPERATIONAL_FEATURES, "It"]
    count_names = ["N_delta1", "N_delta2", "N_delta3", "N_total"]
    hierarchy = hierarchy_consistency(synthetic_patients, synthetic_offsets, synthetic_daily)
    daily = marginal_diagnostics(
        real_daily[daily_names].to_numpy(dtype=np.float64),
        synthetic_daily[daily_names].to_numpy(dtype=np.float64),
        daily_names,
    )
    patient = marginal_diagnostics(real_patients, synthetic_patients, PATIENT_FEATURES)
    counts = marginal_diagnostics(real_counts, synthetic_counts, count_names)

    summaries = [daily["summary"], patient["summary"], counts["summary"]]
    checks = {
        "mean_abs_smd_le_0_10": bool(all(value["mean_abs_smd"] <= 0.10 for value in summaries)),
        "max_abs_smd_le_0_20": bool(all(value["max_abs_smd"] <= 0.20 for value in summaries)),
        "variance_ratio_0_80_to_1_25": bool(
            all(
                value["min_variance_ratio"] is not None
                and value["max_variance_ratio"] is not None
                and value["min_variance_ratio"] >= 0.80
                and value["max_variance_ratio"] <= 1.25
                for value in summaries
            )
        ),
        "quantile_error_le_0_10_iqr": bool(
            all(value["max_quantile_error_over_real_iqr"] <= 0.10 for value in summaries)
        ),
        "correlation_error_le_0_10": bool(
            all(value["correlation"]["max_abs_error"] <= 0.10 for value in summaries)
        ),
        "hierarchy_exact": bool(hierarchy["count_exact"] and hierarchy["summaries_reconstructed"]),
        "training_only": bool(boundary["passed"]),
    }
    return {
        "protocol_version": "ec_mope_h_marginal_diagnostics_v1",
        "training_boundary": boundary,
        "daily_features": daily,
        "patient_features": patient,
        "delta_counts": counts,
        "hierarchy_consistency": hierarchy,
        "acceptance_checks": checks,
        "all_acceptance_checks_pass": bool(all(checks.values())),
        "provenance": {
            "real_manifest_sha256": sha256(real_data.directory / "manifest.json"),
            "synthetic_manifest_sha256": sha256(synthetic_data.directory / "manifest.json"),
        },
    }


def write_ec_mope_h_diagnostics(
    real_root: str | Path,
    synthetic_root: str | Path,
    output: str | Path,
    *,
    train_end: str | pd.Timestamp,
) -> Path:
    """Run and save aggregate H diagnostics without serializing source rows."""

    destination = Path(output)
    if destination.exists():
        raise FileExistsError(f"EC-MoPE-H diagnostics already exist: {destination}")
    real_data = FoldData(real_root)
    synthetic_data = FoldData(synthetic_root)
    try:
        payload = diagnose_ec_mope_h(real_data, synthetic_data, train_end=train_end)
        save_json(destination, payload)
    finally:
        synthetic_data.close()
        real_data.close()
    return destination


__all__ = [
    "QUANTILES",
    "counts_by_delta",
    "diagnose_ec_mope_h",
    "hierarchy_consistency",
    "marginal_diagnostics",
    "training_boundary_diagnostics",
    "write_ec_mope_h_diagnostics",
]
