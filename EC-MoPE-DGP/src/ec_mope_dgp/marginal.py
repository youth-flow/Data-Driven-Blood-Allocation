"""Training-only hierarchical empirical feature marginal."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from sklearn.neighbors import NearestNeighbors


@dataclass(frozen=True)
class FeatureBatch:
    day: np.ndarray
    summaries: np.ndarray
    aggregate: np.ndarray
    patients: np.ndarray
    mask: np.ndarray

    def __post_init__(self) -> None:
        days = len(self.day)
        if self.day.ndim != 2 or self.summaries.ndim != 2 or self.aggregate.ndim != 2:
            raise ValueError("day, summaries and aggregate must be matrices")
        if self.patients.ndim != 3 or self.mask.shape != self.patients.shape[:2]:
            raise ValueError("patients and mask are misaligned")
        if not (len(self.summaries) == len(self.aggregate) == len(self.patients) == days):
            raise ValueError("feature arrays must share the day dimension")
        if self.mask.dtype != np.bool_:
            raise TypeError("mask must be boolean")
        if self.aggregate.shape[1] != self.day.shape[1] + self.summaries.shape[1]:
            raise ValueError("aggregate must concatenate day and summaries")
        numeric = (self.day, self.summaries, self.aggregate, self.patients)
        if not all(np.isfinite(value).all() for value in numeric):
            raise ValueError("feature batch contains nonfinite values")

    def take(self, index) -> "FeatureBatch":
        selected = np.asarray(index)
        return FeatureBatch(
            day=self.day[selected],
            summaries=self.summaries[selected],
            aggregate=self.aggregate[selected],
            patients=self.patients[selected],
            mask=self.mask[selected],
        )

    @classmethod
    def from_real_split(cls, split: Any) -> "FeatureBatch":
        return cls(
            day=np.asarray(split.day),
            summaries=np.asarray(split.summaries),
            aggregate=np.asarray(split.aggregate),
            patients=np.asarray(split.patients),
            mask=np.asarray(split.patient_mask),
        )


@dataclass(frozen=True)
class HierarchicalEmpiricalCalibration:
    data_identity: str
    training_days: int
    neighbor_k: int
    day_dim: int
    summary_dim: int
    patient_dim: int
    maximum_patients: int
    count_feature_index: int

    def to_dict(self) -> dict:
        return {
            "protocol": "ec_mope_h_empirical_marginal_v1",
            "marginal": "hierarchical_empirical_recombination",
            "data_identity": self.data_identity,
            "training_days": self.training_days,
            "neighbor_k": self.neighbor_k,
            "day_dim": self.day_dim,
            "summary_dim": self.summary_dim,
            "patient_dim": self.patient_dim,
            "maximum_patients": self.maximum_patients,
            "count_feature_index": self.count_feature_index,
            "copy_complete_patient_blocks": True,
            "raw_rows_serialized": False,
        }


class HierarchicalEmpiricalMarginal:
    """Local empirical recombination fitted only on the frozen train split."""

    def __init__(
        self,
        training: FeatureBatch,
        *,
        data_identity: str,
        neighbor_k: int = 3,
        count_feature_index: int = -1,
    ) -> None:
        if len(training.day) < 2:
            raise ValueError("At least two training days are required")
        k = int(neighbor_k)
        if not 2 <= k <= len(training.day):
            raise ValueError("neighbor_k must lie between two and the training-day count")
        count_index = int(count_feature_index) % training.day.shape[1]
        context = np.delete(np.asarray(training.day, dtype=np.float64), count_index, axis=1)
        self.training = training
        self.calibration = HierarchicalEmpiricalCalibration(
            data_identity=str(data_identity),
            training_days=len(training.day),
            neighbor_k=k,
            day_dim=training.day.shape[1],
            summary_dim=training.summaries.shape[1],
            patient_dim=training.patients.shape[2],
            maximum_patients=training.patients.shape[1],
            count_feature_index=count_index,
        )
        self._neighbors = NearestNeighbors(n_neighbors=k, algorithm="auto").fit(context)
        self._context = context

    def sample(self, days: int, rng: np.random.Generator) -> FeatureBatch:
        number = int(days)
        if number <= 0:
            raise ValueError("days must be positive")
        anchor = rng.integers(0, len(self.training.day), size=number)
        candidates = self._neighbors.kneighbors(self._context[anchor], return_distance=False)
        local = rng.integers(0, self.calibration.neighbor_k, size=number)
        donor = candidates[np.arange(number), local]

        day = np.asarray(self.training.day[anchor]).copy()
        count_index = self.calibration.count_feature_index
        day[:, count_index] = self.training.day[donor, count_index]
        summaries = np.asarray(self.training.summaries[donor]).copy()
        patients = np.asarray(self.training.patients[donor]).copy()
        mask = np.asarray(self.training.mask[donor]).copy()
        aggregate = np.concatenate((day, summaries), axis=1)
        return FeatureBatch(day, summaries, aggregate, patients, mask)


__all__ = ["FeatureBatch", "HierarchicalEmpiricalCalibration", "HierarchicalEmpiricalMarginal"]
