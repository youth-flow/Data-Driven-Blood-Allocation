"""Unconditional sample-average approximation benchmark."""

from __future__ import annotations

import numpy as np


def higher_quantile(values, tau: float) -> float:
    array = np.asarray(values, dtype=np.float64).reshape(-1)
    if not len(array) or not np.isfinite(array).all():
        raise ValueError("values must be finite and nonempty")
    if not 0.0 < float(tau) < 1.0:
        raise ValueError("tau must lie strictly between zero and one")
    return float(np.quantile(array, float(tau), method="higher"))


def predict_saa(training_demand, rows: int, *, tau: float) -> np.ndarray:
    if int(rows) < 0:
        raise ValueError("rows must be nonnegative")
    return np.full(int(rows), higher_quantile(training_demand, tau), dtype=np.float64)


__all__ = ["higher_quantile", "predict_saa"]
