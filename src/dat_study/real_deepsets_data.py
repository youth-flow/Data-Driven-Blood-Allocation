"""Read-only feature views for the final real-data DeepSets experiment.

The immutable processed fold stores one 22-dimensional day vector.  This
module exposes the two views used by the final experiment without rewriting
that fold:

``x``
    15 dimensions: five calendar variables, eight strictly lagged variables,
    opening inventory, and the visible-patient count.

``x_tilde``
    ``x`` plus eight contemporaneous patient summaries, for non-set methods.

Set methods receive ``x`` and the standardized 17-dimensional patient tokens.
Every scaler is the training-only scaler already frozen in the processed fold.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .data import FoldData, TestWindowView


CALENDAR_COLUMNS = (
    "dow_sin",
    "dow_cos",
    "doy_sin",
    "doy_cos",
    "is_weekend",
)

HISTORY_COLUMNS = (
    "past_D_lag1",
    "past_D_roll7_mean",
    "past_D_roll7_std",
    "past_D_lag7",
    "past_D_new_lag1",
    "past_D_new_roll7_mean",
    "past_new_applications_count_lag1",
    "past_new_applications_count_roll7_mean",
)

PATIENT_COLUMNS = (
    "delta",
    "request_use",
    "request_reserve",
    "hb",
    "hct",
    "age",
    "alt",
    "diagnosis_bleeding_trauma",
    "diagnosis_hematologic",
    "diagnosis_tumor",
    "prior_transfusion_exposure",
    "surgery_tumor_organ_resection",
    "surgery_other",
    "purpose_surgery_reserve",
    "purpose_emergency",
    "department_hematology",
    "department_high_acuity",
)

SUMMARY_COLUMNS = (
    "hb_mean",
    "hb_p10",
    "hct_mean",
    "hct_p10",
    "request_use_sum",
    "request_use_p90",
    "request_reserve_sum",
    "request_reserve_p90",
)

# Conceptual order requested by the final study: x=(calendar, history, I, N).
X_COLUMNS = (*CALENDAR_COLUMNS, *HISTORY_COLUMNS, "It", "n_orders")
X_TILDE_COLUMNS = (*X_COLUMNS, *SUMMARY_COLUMNS)


@dataclass(frozen=True)
class RealSplitArrays:
    """One temporal split, copied into model-ready local arrays."""

    dates: np.ndarray
    x: np.ndarray
    summaries: np.ndarray
    x_tilde: np.ndarray
    patient_tokens: np.ndarray
    patient_mask: np.ndarray
    patient_labels: np.ndarray
    patient_label_observed: np.ndarray
    demand: np.ndarray
    demand_existing: np.ndarray
    demand_new: np.ndarray
    inventory: np.ndarray

    def __post_init__(self) -> None:
        days = len(self.dates)
        expected = {
            "x": (days, len(X_COLUMNS)),
            "summaries": (days, len(SUMMARY_COLUMNS)),
            "x_tilde": (days, len(X_TILDE_COLUMNS)),
            "patient_tokens": (days, self.patient_tokens.shape[1], len(PATIENT_COLUMNS)),
            "patient_mask": self.patient_tokens.shape[:2],
            "patient_labels": self.patient_tokens.shape[:2],
            "patient_label_observed": self.patient_tokens.shape[:2],
            "demand": (days,),
            "demand_existing": (days,),
            "demand_new": (days,),
            "inventory": (days,),
        }
        for name, shape in expected.items():
            value = getattr(self, name)
            if value.shape != shape:
                raise ValueError(f"{name} has shape {value.shape}; expected {shape}")
        if self.patient_mask.dtype != np.bool_ or self.patient_label_observed.dtype != np.bool_:
            raise TypeError("Patient masks must be boolean")
        numeric = (
            self.x,
            self.summaries,
            self.x_tilde,
            self.patient_tokens,
            self.patient_labels,
            self.demand,
            self.demand_existing,
            self.demand_new,
            self.inventory,
        )
        if not all(np.isfinite(value).all() for value in numeric):
            raise ValueError("Real experiment arrays contain non-finite values")

    @property
    def patient_counts(self) -> np.ndarray:
        return self.patient_mask.sum(axis=1, dtype=np.int64)


@dataclass(frozen=True)
class RealExperimentArrays:
    """Frozen 2013--2018 train and 2019 test views."""

    train: RealSplitArrays
    test: RealSplitArrays
    data_identity: str
    processed_root: str
    source_test_role: str
    feature_fit_end: str

    @property
    def feature_names(self) -> dict[str, tuple[str, ...]]:
        return {
            "patient": PATIENT_COLUMNS,
            "x": X_COLUMNS,
            "summary": SUMMARY_COLUMNS,
            "x_tilde": X_TILDE_COLUMNS,
        }


def _validate_contract(data: Any) -> None:
    if tuple(data.order_num_cols) != PATIENT_COLUMNS:
        raise ValueError("Real experiment requires the frozen 17-dimensional patient contract")
    required_day = set(CALENDAR_COLUMNS + HISTORY_COLUMNS + SUMMARY_COLUMNS + ("n_orders",))
    missing = sorted(required_day - set(data.day_cols))
    if missing:
        raise ValueError(f"Processed fold omits required real-experiment day columns: {missing}")
    if data.order_cat_cols:
        raise ValueError("Real experiment expects all patient categories to be expanded into the 17 numeric tokens")


def _standardized_day_columns(data: Any, daily) -> dict[str, np.ndarray]:
    transformed = data.day_scaler.transform(daily)
    return {name: transformed[:, index] for index, name in enumerate(data.day_cols)}


def build_real_split(data: Any, split: str) -> RealSplitArrays:
    """Build one read-only model view from a ``FoldData``-compatible object."""

    _validate_contract(data)
    daily = data.daily_split(split).sort_values("decision_day").reset_index(drop=True)
    orders = data.order_split(split).reset_index(drop=True)
    day_values = _standardized_day_columns(data, daily)
    inventory_scaled = data.inventory_scaler.transform(daily)[:, 0]

    x_parts = [day_values[name] for name in (*CALENDAR_COLUMNS, *HISTORY_COLUMNS)]
    x_parts.extend((inventory_scaled, day_values["n_orders"]))
    x = np.column_stack(x_parts).astype(np.float32, copy=False)
    summaries = np.column_stack([day_values[name] for name in SUMMARY_COLUMNS]).astype(np.float32, copy=False)
    x_tilde = np.column_stack((x, summaries)).astype(np.float32, copy=False)

    standardized_orders = data.order_scaler.transform(orders)
    raw_labels = orders["real_demand"].to_numpy(np.float32, copy=True)
    observed = orders["order_label_observed"].to_numpy(bool, copy=True)
    groups = orders.groupby("decision_day", sort=False).indices
    counts = np.array([len(groups.get(day, ())) for day in daily.decision_day], dtype=np.int64)
    declared = daily["n_orders"].to_numpy(np.int64, copy=True)
    if not np.array_equal(counts, declared):
        raise ValueError("Visible-patient count disagrees with n_orders in the processed fold")

    maximum = max(1, int(counts.max(initial=0)))
    tokens = np.zeros((len(daily), maximum, len(PATIENT_COLUMNS)), dtype=np.float32)
    mask = np.zeros((len(daily), maximum), dtype=bool)
    labels = np.zeros((len(daily), maximum), dtype=np.float32)
    label_observed = np.zeros((len(daily), maximum), dtype=bool)
    for row, day in enumerate(daily.decision_day):
        positions = np.asarray(groups.get(day, ()), dtype=np.int64)
        count = len(positions)
        if count:
            tokens[row, :count] = standardized_orders[positions]
            mask[row, :count] = True
            labels[row, :count] = raw_labels[positions]
            label_observed[row, :count] = observed[positions]

    demand = daily["D"].to_numpy(np.float32, copy=True)
    demand_existing = (labels * mask).sum(axis=1, dtype=np.float32)
    demand_new = demand - demand_existing
    tolerance = 1e-5 * np.maximum(1.0, np.abs(demand))
    if np.any(demand_new < -tolerance):
        raise ValueError("Visible patient labels exceed the observed daily demand")
    demand_new = np.maximum(demand_new, 0.0).astype(np.float32, copy=False)

    return RealSplitArrays(
        dates=daily.decision_day.to_numpy(dtype="datetime64[ns]", copy=True),
        x=x,
        summaries=summaries,
        x_tilde=x_tilde,
        patient_tokens=tokens,
        patient_mask=mask,
        patient_labels=labels,
        patient_label_observed=label_observed,
        demand=demand,
        demand_existing=demand_existing,
        demand_new=demand_new,
        inventory=daily["It"].to_numpy(np.float32, copy=True),
    )


def load_real_experiment_data(
    processed_root: str | Path,
    *,
    source_test_role: str = "validation",
    test_start: str = "2019-01-01",
    test_end: str = "2019-12-28",
) -> RealExperimentArrays:
    """Load the immutable fold and expose 2019 as the sole semantic test set."""

    source = FoldData(processed_root)
    view = TestWindowView(source, source_test_role, test_start, test_end)
    feature_fit_end = str(source.state["feature_fit_end"])
    if feature_fit_end != str(source.split["train_end"]):
        raise ValueError("Real experiment scalers must be fitted only through the training boundary")
    result = RealExperimentArrays(
        train=build_real_split(view, "train"),
        test=build_real_split(view, "test"),
        data_identity=str(source.identity),
        processed_root=str(Path(processed_root).resolve()),
        source_test_role=str(source_test_role),
        feature_fit_end=feature_fit_end,
    )
    source.close()
    return result


__all__ = [
    "CALENDAR_COLUMNS",
    "HISTORY_COLUMNS",
    "PATIENT_COLUMNS",
    "SUMMARY_COLUMNS",
    "X_COLUMNS",
    "X_TILDE_COLUMNS",
    "RealExperimentArrays",
    "RealSplitArrays",
    "build_real_split",
    "load_real_experiment_data",
]
