"""k-nearest-neighbor and adaptive-kernel wSAA estimators."""

from __future__ import annotations

import math

import numpy as np
from sklearn.neighbors import NearestNeighbors

from .quantile import weighted_quantile


def adaptive_tricubic_weights(distances: np.ndarray) -> np.ndarray:
    distance = np.asarray(distances, dtype=np.float64)
    if distance.ndim != 2 or distance.shape[1] == 0:
        raise ValueError("distances must be a nonempty matrix")
    bandwidth = distance[:, -1]
    weights = np.zeros_like(distance)
    positive = bandwidth > 0.0
    if np.any(positive):
        ratio = distance[positive] / bandwidth[positive, None]
        inside = ratio < 1.0
        local = np.zeros_like(ratio)
        residual = 1.0 - np.power(ratio[inside], 3.0)
        local[inside] = np.power(residual, 3.0)
        weights[positive] = local
    weights[weights.sum(axis=1) <= 0.0] = 1.0
    return weights


def fit_predict_neighbors(
    x_train,
    demand,
    x_query,
    *,
    tau: float,
    k: int | None = None,
    n_jobs: int = 1,
) -> dict[str, np.ndarray]:
    """Return exact equal-weight kNN and adaptive-tricubic quantiles."""

    train = np.asarray(x_train, dtype=np.float64)
    query = np.asarray(x_query, dtype=np.float64)
    response = np.asarray(demand, dtype=np.float64).reshape(-1)
    if (
        train.ndim != 2
        or query.ndim != 2
        or train.shape[1] != query.shape[1]
        or train.shape[0] != len(response)
        or not len(response)
    ):
        raise ValueError("neighbor wSAA inputs must be aligned nonempty matrices")
    if not all(np.isfinite(value).all() for value in (train, query, response)):
        raise ValueError("neighbor wSAA inputs must be finite")
    neighbors = int(math.ceil(math.sqrt(len(train)))) if k is None else int(k)
    if not 0 < neighbors <= len(train):
        raise ValueError("k must lie between one and the training size")
    index = NearestNeighbors(n_neighbors=neighbors, algorithm="brute", metric="euclidean", n_jobs=int(n_jobs)).fit(
        train
    )
    distances, indices = index.kneighbors(query, return_distance=True)
    values = response[indices]
    return {
        "knn": weighted_quantile(values, np.ones_like(values), tau),
        "kernel": weighted_quantile(values, adaptive_tricubic_weights(distances), tau),
    }


__all__ = ["adaptive_tricubic_weights", "fit_predict_neighbors"]
