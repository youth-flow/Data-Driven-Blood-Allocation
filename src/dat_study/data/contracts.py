"""Stable array contracts shared by the final real and synthetic studies."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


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

DAY_COLUMNS = (*CALENDAR_COLUMNS, *HISTORY_COLUMNS, "It", "n_orders")
AGGREGATE_COLUMNS = (*DAY_COLUMNS, *SUMMARY_COLUMNS)


@dataclass(frozen=True)
class RealSplit:
    """One model-ready temporal split under the morning information boundary."""

    dates: np.ndarray
    day: np.ndarray
    summaries: np.ndarray
    aggregate: np.ndarray
    patients: np.ndarray
    patient_mask: np.ndarray
    patient_demand: np.ndarray
    patient_demand_observed: np.ndarray
    demand: np.ndarray
    demand_existing: np.ndarray
    demand_new: np.ndarray
    inventory: np.ndarray

    def __post_init__(self) -> None:
        days = len(self.dates)
        if self.day.shape != (days, len(DAY_COLUMNS)):
            raise ValueError("day has an invalid shape")
        if self.summaries.shape != (days, len(SUMMARY_COLUMNS)):
            raise ValueError("summaries has an invalid shape")
        if self.aggregate.shape != (days, len(AGGREGATE_COLUMNS)):
            raise ValueError("aggregate has an invalid shape")
        if self.patients.ndim != 3 or self.patients.shape[:2] != self.patient_mask.shape:
            raise ValueError("patients and patient_mask are misaligned")
        if self.patients.shape[2] != len(PATIENT_COLUMNS):
            raise ValueError("patients must use the frozen 17-dimensional contract")
        if self.patient_demand.shape != self.patient_mask.shape:
            raise ValueError("patient_demand is misaligned")
        if self.patient_demand_observed.shape != self.patient_mask.shape:
            raise ValueError("patient_demand_observed is misaligned")
        if self.patient_mask.dtype != np.bool_ or self.patient_demand_observed.dtype != np.bool_:
            raise TypeError("Patient masks must be boolean")
        for name in ("demand", "demand_existing", "demand_new", "inventory"):
            if np.asarray(getattr(self, name)).shape != (days,):
                raise ValueError(f"{name} must contain one value per day")
        numeric = (
            self.day,
            self.summaries,
            self.aggregate,
            self.patients,
            self.patient_demand,
            self.demand,
            self.demand_existing,
            self.demand_new,
            self.inventory,
        )
        if not all(np.isfinite(value).all() for value in numeric):
            raise ValueError("Real split contains a nonfinite value")

    @property
    def patient_counts(self) -> np.ndarray:
        return self.patient_mask.sum(axis=1, dtype=np.int64)


@dataclass(frozen=True)
class RealDataset:
    """Final real-data train, 2019 test, and 2020 stress-test views."""

    train: RealSplit
    test_2019: RealSplit
    stress_2020: RealSplit
    identity: str
    root: str

    @property
    def test(self) -> RealSplit:
        """Primary real-study test alias (2019)."""

        return self.test_2019

    @property
    def feature_names(self) -> dict[str, tuple[str, ...]]:
        return {
            "day": DAY_COLUMNS,
            "summary": SUMMARY_COLUMNS,
            "aggregate": AGGREGATE_COLUMNS,
            "patient": PATIENT_COLUMNS,
        }


__all__ = [
    "AGGREGATE_COLUMNS",
    "CALENDAR_COLUMNS",
    "DAY_COLUMNS",
    "HISTORY_COLUMNS",
    "PATIENT_COLUMNS",
    "RealDataset",
    "RealSplit",
    "SUMMARY_COLUMNS",
]
