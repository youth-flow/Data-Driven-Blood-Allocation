"""Validated array contract for the hierarchical hurdle model."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class HPTOPackedData:
    """Patient rows grouped by a contiguous zero-based day index."""

    features: np.ndarray
    day_index: np.ndarray
    positive: np.ndarray
    shifted_counts: np.ndarray
    feature_names: tuple[str, ...] = ()
    demand_unit: float = 0.5
    feature_center: np.ndarray | None = None
    feature_scale: np.ndarray | None = None
    provenance: dict | None = None

    def __post_init__(self):
        x = np.ascontiguousarray(np.asarray(self.features, dtype=np.float64))
        day = np.ascontiguousarray(np.asarray(self.day_index, dtype=np.int64).reshape(-1))
        positive = np.ascontiguousarray(np.asarray(self.positive, dtype=bool).reshape(-1))
        counts = np.ascontiguousarray(np.asarray(self.shifted_counts, dtype=np.float64).reshape(-1))
        if x.ndim != 2 or not len(x) or x.shape[0] != len(day):
            raise ValueError("H-PTO features must be a nonempty patient-by-feature matrix")
        if len(positive) != len(day) or len(counts) != len(day):
            raise ValueError("H-PTO outcomes and day indices are misaligned")
        if not np.isfinite(x).all() or not np.isfinite(counts).all():
            raise ValueError("H-PTO arrays contain missing or infinite values")
        if (day < 0).any() or (counts < 0).any():
            raise ValueError("H-PTO day indices and shifted counts must be nonnegative")
        unique = np.unique(day)
        if not np.array_equal(unique, np.arange(int(day.max()) + 1)):
            raise ValueError("H-PTO day indices must be contiguous from zero")
        if not np.allclose(counts, np.rint(counts), rtol=0.0, atol=1e-8):
            raise ValueError("Shifted positive amounts must be integer counts")
        if (counts[~positive] != 0).any() or not positive.any():
            raise ValueError("Only positive hurdle rows may carry shifted counts")
        names = tuple(str(name) for name in self.feature_names)
        if names and (len(names) != x.shape[1] or len(names) != len(set(names))):
            raise ValueError("H-PTO feature names must be unique and match the matrix width")
        unit = float(self.demand_unit)
        if not np.isfinite(unit) or unit <= 0:
            raise ValueError("H-PTO demand unit must be positive")
        center, scale = self.feature_center, self.feature_scale
        if (center is None) != (scale is None):
            raise ValueError("H-PTO feature center and scale must be supplied together")
        if center is not None:
            center = np.asarray(center, dtype=np.float64).reshape(-1)
            scale = np.asarray(scale, dtype=np.float64).reshape(-1)
            if center.shape != (x.shape[1],) or scale.shape != center.shape:
                raise ValueError("H-PTO feature scaler does not match the matrix width")
            if (
                not np.isfinite(center).all()
                or not np.isfinite(scale).all()
                or (scale <= 0).any()
            ):
                raise ValueError("H-PTO feature scaler must be finite with positive scales")
            center = np.ascontiguousarray(center)
            scale = np.ascontiguousarray(scale)
        provenance = {} if self.provenance is None else dict(self.provenance)
        object.__setattr__(self, "features", x)
        object.__setattr__(self, "day_index", day)
        object.__setattr__(self, "positive", positive)
        object.__setattr__(self, "shifted_counts", np.rint(counts).astype(np.float64))
        object.__setattr__(self, "feature_names", names)
        object.__setattr__(self, "demand_unit", unit)
        object.__setattr__(self, "feature_center", center)
        object.__setattr__(self, "feature_scale", scale)
        object.__setattr__(self, "provenance", provenance)

    @classmethod
    def from_outcomes(
        cls,
        features,
        day_index,
        demand,
        *,
        feature_names=(),
        demand_unit=0.5,
        feature_center=None,
        feature_scale=None,
        provenance=None,
    ):
        """Create the hurdle outcome and ``2Y-1`` count without rounding data."""

        y = np.asarray(demand, dtype=np.float64).reshape(-1)
        unit = float(demand_unit)
        if not np.isfinite(y).all() or (y < 0).any() or unit <= 0:
            raise ValueError("Patient demand must be finite and nonnegative")
        scaled = y / unit
        if not np.allclose(scaled, np.rint(scaled), rtol=0.0, atol=1e-8):
            raise ValueError("Patient demand does not lie on the configured unit grid")
        positive = y > 0
        shifted = np.zeros(len(y), dtype=np.float64)
        shifted[positive] = np.rint(scaled[positive]).astype(np.float64) - 1.0
        return cls(
            features,
            day_index,
            positive,
            shifted,
            tuple(feature_names),
            unit,
            feature_center,
            feature_scale,
            provenance,
        )

    @property
    def n_observations(self) -> int:
        return int(len(self.day_index))

    @property
    def n_days(self) -> int:
        return int(self.day_index.max()) + 1

    @property
    def input_dim(self) -> int:
        return int(self.features.shape[1])

    @property
    def n_positive(self) -> int:
        return int(self.positive.sum())
