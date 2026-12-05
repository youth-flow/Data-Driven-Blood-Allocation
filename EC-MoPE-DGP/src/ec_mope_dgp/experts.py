"""Frozen conditional-distribution expert contract."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Protocol, runtime_checkable

import numpy as np
from scipy.stats import norm

from .marginal import FeatureBatch


@runtime_checkable
class PredictiveExpert(Protocol):
    name: str
    fingerprint: str

    def log_density(self, features: FeatureBatch, demand: np.ndarray) -> np.ndarray: ...

    def sample(self, features: FeatureBatch, rng: np.random.Generator) -> np.ndarray: ...


@dataclass(frozen=True)
class FrozenLocationScaleExpert:
    """Adapter around an already-fitted L, NN or Set PTO parameter function."""

    name: str
    fingerprint: str
    family: str
    parameter_function: Callable[[FeatureBatch], tuple[np.ndarray, np.ndarray]]

    def _parameters(self, features: FeatureBatch) -> tuple[np.ndarray, np.ndarray]:
        location, scale = self.parameter_function(features)
        location = np.asarray(location, dtype=np.float64).reshape(-1)
        scale = np.asarray(scale, dtype=np.float64).reshape(-1)
        if len(location) != len(features.day) or len(scale) != len(features.day):
            raise ValueError("Expert parameters must contain one value per day")
        if not np.isfinite(location).all() or not np.isfinite(scale).all() or (scale <= 0).any():
            raise ValueError("Expert parameters must be finite with positive scale")
        if self.family not in {"normal", "lognormal"}:
            raise ValueError("family must be normal or lognormal")
        return location, scale

    def log_density(self, features: FeatureBatch, demand: np.ndarray) -> np.ndarray:
        target = np.asarray(demand, dtype=np.float64).reshape(-1)
        location, scale = self._parameters(features)
        if len(target) != len(location) or not np.isfinite(target).all() or (target < 0).any():
            raise ValueError("Demand must be finite, nonnegative and aligned")
        transformed = target if self.family == "normal" else np.log1p(target)
        value = norm.logpdf(transformed, loc=location, scale=scale)
        if self.family == "lognormal":
            value -= np.log1p(target)
        return value

    def sample(self, features: FeatureBatch, rng: np.random.Generator) -> np.ndarray:
        location, scale = self._parameters(features)
        value = rng.normal(location, scale)
        if self.family == "lognormal":
            value = np.expm1(value)
        return np.maximum(value, 0.0)


__all__ = ["FrozenLocationScaleExpert", "PredictiveExpert"]
