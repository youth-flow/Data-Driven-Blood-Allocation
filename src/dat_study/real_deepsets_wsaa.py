"""Exact weighted-SAA baselines for the final real-data experiment.

The neighborhood methods use the common 23-dimensional, training-standardized
``x_tilde`` view.  One exact neighbor lookup is shared by equal-weight kNN and
adaptive-tricubic weighted empirical quantiles.  The random-forest method has
its own one-sort exact same-leaf empirical-quantile implementation so the real
experiment remains physically independent of every synthetic-study module.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from time import perf_counter

import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.neighbors import NearestNeighbors

from .real_deepsets_data import X_TILDE_COLUMNS

try:  # Available in the frozen attention environment; retain a portable fallback.
    from numba import njit, prange, set_num_threads
except ImportError:  # pragma: no cover
    njit = None
    prange = range
    set_num_threads = None


REAL_WSAA_DIM = len(X_TILDE_COLUMNS)


@dataclass(frozen=True)
class ForestSpecification:
    """Frozen real-study random-forest partition specification."""

    n_estimators: int = 500
    criterion: str = "squared_error"
    bootstrap: bool = True
    max_features: int = 5
    max_depth: int | None = None
    min_samples_leaf: int = 24
    min_samples_split: int = 48
    max_leaf_nodes: int | None = None
    min_impurity_decrease: float = 0.0
    ccp_alpha: float = 0.0
    oob_score: bool = False
    n_jobs: int = 10


def _validate_inputs(
    x_train: np.ndarray,
    demand: np.ndarray,
    x_query: np.ndarray,
    tau: float,
    k: int | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    train = np.asarray(x_train, dtype=np.float64)
    query = np.asarray(x_query, dtype=np.float64)
    response = np.asarray(demand, dtype=np.float64)
    if (
        train.ndim != 2
        or query.ndim != 2
        or train.shape[1] != REAL_WSAA_DIM
        or query.shape[1] != REAL_WSAA_DIM
    ):
        raise ValueError(f"Real wSAA requires aligned {REAL_WSAA_DIM}-dimensional x_tilde matrices")
    if len(train) == 0 or response.shape != (len(train),):
        raise ValueError("Real wSAA requires one finite demand per training day")
    if not all(np.isfinite(value).all() for value in (train, query, response)):
        raise ValueError("Real wSAA inputs must be finite")
    if not 0.0 < float(tau) < 1.0:
        raise ValueError("Real wSAA quantile level must lie strictly between zero and one")
    neighbors = int(math.ceil(math.sqrt(len(train)))) if k is None else int(k)
    if neighbors <= 0 or neighbors > len(train):
        raise ValueError("Real wSAA k must lie between one and the training sample size")
    return train, response, query, neighbors


def _tricubic_weights(distances: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    distance = np.asarray(distances, dtype=np.float64)
    if distance.ndim != 2 or distance.shape[1] == 0:
        raise ValueError("distances must be a nonempty matrix")
    bandwidth = distance[:, -1]
    weights = np.zeros_like(distance, dtype=np.float64)
    positive = bandwidth > 0.0
    if np.any(positive):
        ratio = distance[positive] / bandwidth[positive, None]
        inside = ratio < 1.0
        local = np.zeros_like(ratio)
        residual = 1.0 - np.power(ratio[inside], 3.0)
        local[inside] = np.power(residual, 3.0)
        weights[positive] = local
    fallback = weights.sum(axis=1, dtype=np.float64) <= 0.0
    weights[fallback] = 1.0
    return weights, fallback


def _weighted_quantile(values: np.ndarray, weights: np.ndarray, tau: float) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    weights = np.asarray(weights, dtype=np.float64)
    if values.shape != weights.shape or values.ndim != 2 or values.shape[1] == 0:
        raise ValueError("values and weights must be aligned nonempty matrices")
    if np.any(weights < 0.0) or not np.isfinite(weights).all():
        raise ValueError("weights must be finite and nonnegative")
    order = np.argsort(values, axis=1, kind="stable")
    sorted_values = np.take_along_axis(values, order, axis=1)
    sorted_weights = np.take_along_axis(weights, order, axis=1)
    totals = sorted_weights.sum(axis=1, dtype=np.float64)
    if np.any(totals <= 0.0):
        raise ValueError("Every weighted empirical distribution must have positive mass")
    cumulative = np.cumsum(sorted_weights, axis=1, dtype=np.float64)
    tolerance = 2.0 * values.shape[1] * np.finfo(np.float64).eps * np.maximum(1.0, totals)
    reached = cumulative + tolerance[:, None] >= float(tau) * totals[:, None]
    positions = np.argmax(reached, axis=1)
    return sorted_values[np.arange(len(values)), positions]


def fit_predict_neighborhood_wsaa(
    x_train: np.ndarray,
    demand: np.ndarray,
    x_query: np.ndarray,
    *,
    tau: float,
    k: int | None = None,
    query_batch_size: int = 2048,
    n_jobs: int = 8,
) -> tuple[dict[str, np.ndarray], dict[str, float | int | str | bool]]:
    """Return exact kNN and adaptive-tricubic empirical quantiles.

    ``k=None`` implements the frozen rule ``ceil(sqrt(n_train))``.  Euclidean
    distance is appropriate here because all 23 inputs use training-only
    z-score standardization.  Brute-force search is deliberately frozen for
    the small-sample, 23-dimensional real design and forms no full query-by-
    train matrix outside scikit-learn's query batches.
    """

    train, response, query, neighbors = _validate_inputs(x_train, demand, x_query, tau, k)
    batch_size = int(query_batch_size)
    workers = int(n_jobs)
    if batch_size <= 0:
        raise ValueError("query_batch_size must be positive")
    if workers == 0 or workers < -1:
        raise ValueError("n_jobs must be -1 or a positive integer")

    total_started = perf_counter()
    started = perf_counter()
    index = NearestNeighbors(
        n_neighbors=neighbors,
        algorithm="brute",
        metric="euclidean",
        n_jobs=workers,
    ).fit(train)
    fit_seconds = perf_counter() - started

    knn = np.empty(len(query), dtype=np.float64)
    kernel = np.empty(len(query), dtype=np.float64)
    ess = np.empty(len(query), dtype=np.float64)
    bandwidth = np.empty(len(query), dtype=np.float64)
    query_seconds = quantile_seconds = 0.0
    fallback_rows = batches = 0
    for left in range(0, len(query), batch_size):
        right = min(left + batch_size, len(query))
        started = perf_counter()
        distances, indices = index.kneighbors(query[left:right], return_distance=True)
        query_seconds += perf_counter() - started
        bandwidth[left:right] = distances[:, -1]

        started = perf_counter()
        neighbor_values = response[indices]
        equal_weights = np.ones_like(neighbor_values, dtype=np.float64)
        knn[left:right] = _weighted_quantile(neighbor_values, equal_weights, float(tau))
        kernel_weights, fallback = _tricubic_weights(distances)
        kernel[left:right] = _weighted_quantile(neighbor_values, kernel_weights, float(tau))
        mass = kernel_weights.sum(axis=1, dtype=np.float64)
        squared = np.square(kernel_weights).sum(axis=1, dtype=np.float64)
        ess[left:right] = np.square(mass) / squared
        fallback_rows += int(fallback.sum())
        quantile_seconds += perf_counter() - started
        batches += 1

    diagnostics: dict[str, float | int | str | bool] = {
        "train_rows": int(len(train)),
        "query_rows": int(len(query)),
        "dimensions": int(REAL_WSAA_DIM),
        "k": int(neighbors),
        "neighbor_rule": "ceil_sqrt_train_n" if k is None else "explicit",
        "algorithm": "brute",
        "metric": "euclidean_on_training_z_scores",
        "kernel": "adaptive_tricubic",
        "kernel_bandwidth": "kth_neighbor_distance",
        "shared_neighbor_search": True,
        "query_batch_size": int(batch_size),
        "query_batches": int(batches),
        "fit_seconds": float(fit_seconds),
        "neighbor_query_seconds": float(query_seconds),
        "quantile_seconds": float(quantile_seconds),
        "total_seconds": float(perf_counter() - total_started),
        "knn_effective_sample_size": float(neighbors),
        "kernel_equal_weight_fallback_rows": int(fallback_rows),
    }
    if len(query):
        diagnostics.update(
            kernel_ess_mean=float(ess.mean()),
            kernel_ess_min=float(ess.min()),
            kernel_ess_median=float(np.median(ess)),
            kernel_ess_max=float(ess.max()),
            kernel_bandwidth_mean=float(bandwidth.mean()),
            kernel_bandwidth_min=float(bandwidth.min()),
            kernel_bandwidth_median=float(np.median(bandwidth)),
            kernel_bandwidth_max=float(bandwidth.max()),
            kernel_zero_bandwidth_rows=int(np.count_nonzero(bandwidth == 0.0)),
        )
    return {"knn": knn, "kernel": kernel}, diagnostics


def _upper_bound(values: np.ndarray, start: int, end: int, target: int) -> int:
    left, right = start, end
    while left < right:
        center = (left + right) // 2
        if values[center] <= target:
            left = center + 1
        else:
            right = center
    return left


def _python_forest_quantiles(global_values, leaf_ranks, query_starts, query_ends, tau):
    output = np.empty(len(query_starts), dtype=np.float64)
    trees = query_starts.shape[1]
    threshold = float(tau) * trees
    tolerance = 2.0 * trees * trees * np.finfo(np.float64).eps
    for row in range(len(query_starts)):
        lower, upper = len(global_values) - 1, 0
        for tree in range(trees):
            start, end = int(query_starts[row, tree]), int(query_ends[row, tree])
            position = start + int(math.ceil(float(tau) * (end - start))) - 1
            rank = int(leaf_ranks[tree, position])
            lower, upper = min(lower, rank), max(upper, rank)
        while lower < upper:
            middle = (lower + upper) // 2
            cdf = 0.0
            for tree in range(trees):
                start, end = int(query_starts[row, tree]), int(query_ends[row, tree])
                cdf += (_upper_bound(leaf_ranks[tree], start, end, middle) - start) / (end - start)
            if cdf + tolerance >= threshold:
                upper = middle
            else:
                lower = middle + 1
        output[row] = global_values[lower]
    return output


if njit is not None:

    @njit(cache=True, parallel=True)
    def _numba_forest_quantiles(global_values, leaf_ranks, query_starts, query_ends, tau):
        rows, trees = query_starts.shape
        output = np.empty(rows, dtype=np.float64)
        threshold = tau * trees
        tolerance = 2.0 * trees * trees * np.finfo(np.float64).eps
        for row in prange(rows):
            lower, upper = global_values.size - 1, 0
            for tree in range(trees):
                start, end = query_starts[row, tree], query_ends[row, tree]
                position = start + int(math.ceil(tau * (end - start))) - 1
                rank = leaf_ranks[tree, position]
                if rank < lower:
                    lower = rank
                if rank > upper:
                    upper = rank
            while lower < upper:
                middle = (lower + upper) // 2
                cdf = 0.0
                for tree in range(trees):
                    start, end = query_starts[row, tree], query_ends[row, tree]
                    left, right = start, end
                    while left < right:
                        center = (left + right) // 2
                        if leaf_ranks[tree, center] <= middle:
                            left = center + 1
                        else:
                            right = center
                    cdf += (left - start) / (end - start)
                if cdf + tolerance >= threshold:
                    upper = middle
                else:
                    lower = middle + 1
            output[row] = global_values[lower]
        return output


def _leaf_tables(forest: RandomForestRegressor, x_train: np.ndarray, demand: np.ndarray):
    """Build exact same-leaf CDF tables with one global demand sort."""

    estimators = forest.estimators_
    samples = len(demand)
    maximum_nodes = max(estimator.tree_.node_count for estimator in estimators)
    ranks = np.empty((len(estimators), samples), dtype=np.int32)
    starts = np.full((len(estimators), maximum_nodes), -1, dtype=np.int32)
    ends = np.full_like(starts, -1)
    demand64 = np.asarray(demand, dtype=np.float64)
    demand_order = np.argsort(demand64, kind="stable")
    ordered_demand = demand64[demand_order]
    new_value = np.r_[True, ordered_demand[1:] != ordered_demand[:-1]]
    global_values = ordered_demand[new_value]
    ordered_ranks = (np.cumsum(new_value, dtype=np.int64) - 1).astype(np.int32, copy=False)
    for tree, estimator in enumerate(estimators):
        leaves = estimator.apply(x_train).astype(np.int32, copy=False)
        leaves_in_demand_order = leaves[demand_order]
        order = np.argsort(leaves_in_demand_order, kind="stable").astype(np.int32, copy=False)
        ordered_leaves = leaves_in_demand_order[order]
        ranks[tree] = ordered_ranks[order]
        first = np.flatnonzero(np.r_[True, ordered_leaves[1:] != ordered_leaves[:-1]])
        unique = ordered_leaves[first]
        last = np.r_[first[1:], samples]
        starts[tree, unique] = first.astype(np.int32, copy=False)
        ends[tree, unique] = last.astype(np.int32, copy=False)
    return global_values, ranks, starts, ends


def fit_predict_wsaa(
    x_train: np.ndarray,
    demand: np.ndarray,
    x_query: np.ndarray,
    *,
    tau: float,
    seed: int,
    specification: ForestSpecification,
    prediction_threads: int | None = None,
) -> tuple[np.ndarray, dict[str, float | int]]:
    """Fit the exact 500-tree same-leaf RF wSAA implementation.

    The caller's frozen real-study specification must use 500 trees.  Tests
    may use fewer trees through a private-sized specification to audit the
    exact empirical quantile calculation quickly.
    """

    train, response, query, _ = _validate_inputs(x_train, demand, x_query, tau, k=1)
    started = perf_counter()
    forest = RandomForestRegressor(
        n_estimators=int(specification.n_estimators),
        criterion=str(specification.criterion),
        bootstrap=bool(specification.bootstrap),
        max_features=int(specification.max_features),
        max_depth=specification.max_depth,
        min_samples_leaf=int(specification.min_samples_leaf),
        min_samples_split=int(specification.min_samples_split),
        max_leaf_nodes=specification.max_leaf_nodes,
        min_impurity_decrease=float(specification.min_impurity_decrease),
        ccp_alpha=float(specification.ccp_alpha),
        oob_score=bool(specification.oob_score),
        random_state=int(seed),
        n_jobs=int(specification.n_jobs),
    ).fit(train.astype(np.float32, copy=False), response)
    fit_seconds = perf_counter() - started

    started = perf_counter()
    global_values, leaf_ranks, starts, ends = _leaf_tables(forest, train, response)
    query_leaves = forest.apply(query).astype(np.int32, copy=False)
    query_starts = np.empty_like(query_leaves)
    query_ends = np.empty_like(query_leaves)
    for tree in range(query_leaves.shape[1]):
        query_starts[:, tree] = starts[tree, query_leaves[:, tree]]
        query_ends[:, tree] = ends[tree, query_leaves[:, tree]]
    preparation_seconds = perf_counter() - started

    started = perf_counter()
    if njit is not None:
        if prediction_threads is not None:
            set_num_threads(int(prediction_threads))
        prediction = _numba_forest_quantiles(
            global_values, leaf_ranks, query_starts, query_ends, float(tau)
        )
    else:  # pragma: no cover
        prediction = _python_forest_quantiles(
            global_values, leaf_ranks, query_starts, query_ends, float(tau)
        )
    prediction_seconds = perf_counter() - started
    diagnostics: dict[str, float | int] = {
        "seed": int(seed),
        "trees": int(len(forest.estimators_)),
        "total_nodes": int(sum(estimator.tree_.node_count for estimator in forest.estimators_)),
        "total_leaves": int(sum(estimator.tree_.n_leaves for estimator in forest.estimators_)),
        "fit_seconds": float(fit_seconds),
        "leaf_preparation_seconds": float(preparation_seconds),
        "prediction_seconds": float(prediction_seconds),
    }
    return np.asarray(prediction, dtype=np.float64), diagnostics


__all__ = [
    "ForestSpecification",
    "REAL_WSAA_DIM",
    "fit_predict_neighborhood_wsaa",
    "fit_predict_wsaa",
]
