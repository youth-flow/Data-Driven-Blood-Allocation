"""Exact weighted empirical quantiles shared by every wSAA estimator."""

from __future__ import annotations

import numpy as np


def weighted_quantile(values, weights, tau: float) -> np.ndarray:
    observations = np.asarray(values, dtype=np.float64)
    mass = np.asarray(weights, dtype=np.float64)
    if observations.shape != mass.shape or observations.ndim not in {1, 2}:
        raise ValueError("values and weights must be aligned one- or two-dimensional arrays")
    squeeze = observations.ndim == 1
    if squeeze:
        observations, mass = observations[None, :], mass[None, :]
    if observations.shape[1] == 0 or not 0.0 < float(tau) < 1.0:
        raise ValueError("weighted quantiles require observations and tau in (0, 1)")
    if not np.isfinite(observations).all() or not np.isfinite(mass).all() or np.any(mass < 0.0):
        raise ValueError("values must be finite and weights finite and nonnegative")
    totals = mass.sum(axis=1, dtype=np.float64)
    if np.any(totals <= 0.0):
        raise ValueError("each empirical distribution must have positive mass")
    order = np.argsort(observations, axis=1, kind="stable")
    sorted_values = np.take_along_axis(observations, order, axis=1)
    sorted_weights = np.take_along_axis(mass, order, axis=1)
    cumulative = np.cumsum(sorted_weights, axis=1, dtype=np.float64)
    tolerance = 2.0 * observations.shape[1] * np.finfo(np.float64).eps * np.maximum(1.0, totals)
    reached = cumulative + tolerance[:, None] >= float(tau) * totals[:, None]
    positions = np.argmax(reached, axis=1)
    result = sorted_values[np.arange(len(sorted_values)), positions]
    return result[0] if squeeze else result


__all__ = ["weighted_quantile"]
