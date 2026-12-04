"""Fast weighted-SAA quantiles for the controlled study.

The random-forest implementation retains its exact same-leaf weights.  The
neighborhood implementation performs one batched KD-tree lookup and reuses the
neighbors for both equal-weight kNN and adaptive tricubic-kernel decisions.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from time import perf_counter

import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.neighbors import NearestNeighbors

try:  # The attention environment provides numba; retain a small-data fallback.
    from numba import njit, prange, set_num_threads
except ImportError:  # pragma: no cover - exercised only outside the study environment
    njit = None
    prange = range
    set_num_threads = None


def _upper_bound(values: np.ndarray, start: int, end: int, target: int) -> int:
    lo, hi = start, end
    while lo < hi:
        middle = (lo + hi) // 2
        if values[middle] <= target:
            lo = middle + 1
        else:
            hi = middle
    return lo


def _python_quantiles(global_values, leaf_ranks, query_starts, query_ends, tau):
    output = np.empty(len(query_starts), dtype=np.float64)
    trees = query_starts.shape[1]
    threshold = tau * trees
    tolerance = 2.0 * trees * trees * np.finfo(np.float64).eps
    for row in range(len(query_starts)):
        lo, hi = len(global_values) - 1, 0
        for tree in range(trees):
            start, end = int(query_starts[row, tree]), int(query_ends[row, tree])
            position = start + int(np.ceil(tau * (end - start))) - 1
            rank = int(leaf_ranks[tree, position])
            lo, hi = min(lo, rank), max(hi, rank)
        while lo < hi:
            middle = (lo + hi) // 2
            cdf = 0.0
            for tree in range(trees):
                start, end = int(query_starts[row, tree]), int(query_ends[row, tree])
                cdf += (_upper_bound(leaf_ranks[tree], start, end, middle) - start) / (end - start)
            if cdf + tolerance >= threshold:
                hi = middle
            else:
                lo = middle + 1
        output[row] = global_values[lo]
    return output


if njit is not None:

    @njit(cache=True, parallel=True)
    def _numba_quantiles(global_values, leaf_ranks, query_starts, query_ends, tau):
        rows, trees = query_starts.shape
        output = np.empty(rows, dtype=np.float64)
        threshold = tau * trees
        tolerance = 2.0 * trees * trees * np.finfo(np.float64).eps
        for row in prange(rows):
            lo, hi = global_values.size - 1, 0
            for tree in range(trees):
                start, end = query_starts[row, tree], query_ends[row, tree]
                position = start + int(math.ceil(tau * (end - start))) - 1
                rank = leaf_ranks[tree, position]
                if rank < lo:
                    lo = rank
                if rank > hi:
                    hi = rank
            while lo < hi:
                middle = (lo + hi) // 2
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
                    hi = middle
                else:
                    lo = middle + 1
            output[row] = global_values[lo]
        return output


@dataclass(frozen=True)
class ForestSpecification:
    n_estimators: int = 500
    criterion: str = "squared_error"
    bootstrap: bool = True
    max_features: int = 2
    max_depth: int | None = None
    min_samples_leaf: int = 256
    min_samples_split: int = 512
    max_leaf_nodes: int | None = None
    min_impurity_decrease: float = 0.0
    ccp_alpha: float = 0.0
    oob_score: bool = False
    n_jobs: int = 10


def _validate_neighborhood_inputs(
    x_train: np.ndarray,
    demand: np.ndarray,
    x_query: np.ndarray,
    tau: float,
    k: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Validate the frozen six-dimensional neighborhood-wSAA contract."""

    train = np.asarray(x_train, dtype=np.float64)
    query = np.asarray(x_query, dtype=np.float64)
    response = np.asarray(demand, dtype=np.float64)
    neighbors = int(k)
    if train.ndim != 2 or query.ndim != 2 or train.shape[1] != 6 or query.shape[1] != 6:
        raise ValueError("Neighborhood wSAA requires aligned six-dimensional feature matrices")
    if len(train) == 0 or response.shape != (len(train),):
        raise ValueError("Neighborhood wSAA demand must contain one value per training row")
    if not np.isfinite(train).all() or not np.isfinite(query).all() or not np.isfinite(response).all():
        raise ValueError("Neighborhood wSAA inputs must be finite")
    if np.any((train < 0.0) | (train > 1.0)) or np.any((query < 0.0) | (query > 1.0)):
        raise ValueError("Neighborhood wSAA features must use the frozen [0, 1] normalization")
    if not 0.0 < float(tau) < 1.0:
        raise ValueError("Neighborhood wSAA quantile level must lie strictly between zero and one")
    if neighbors <= 0 or neighbors > len(train):
        raise ValueError("Neighborhood wSAA k must lie between one and the training sample size")
    return train, response, query, neighbors


def _tricubic_weights(distances: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return adaptive tricubic weights and equal-weight fallback rows.

    Each row uses its k-th-neighbor distance as bandwidth.  The tricubic
    kernel is ``(1 - (d/h)^3)^3`` on ``d < h``.  A row with zero bandwidth or
    zero total kernel mass receives equal weights over its returned neighbors;
    this covers exact duplicates and the otherwise degenerate ``k=1`` case.
    """

    distance = np.asarray(distances, dtype=np.float64)
    if distance.ndim != 2 or distance.shape[1] == 0:
        raise ValueError("distances must be a nonempty matrix")
    bandwidth = distance[:, -1]
    weights = np.zeros_like(distance, dtype=np.float64)
    positive_bandwidth = bandwidth > 0.0
    if np.any(positive_bandwidth):
        ratio = distance[positive_bandwidth] / bandwidth[positive_bandwidth, None]
        inside = ratio < 1.0
        local = np.zeros_like(ratio, dtype=np.float64)
        residual = 1.0 - np.power(ratio[inside], 3.0)
        local[inside] = np.power(residual, 3.0)
        weights[positive_bandwidth] = local
    fallback = np.sum(weights, axis=1, dtype=np.float64) <= 0.0
    weights[fallback] = 1.0
    return weights, fallback


def _weighted_quantile_from_sorted(
    sorted_values: np.ndarray,
    sorted_weights: np.ndarray,
    tau: float,
) -> np.ndarray:
    """Row-wise left empirical quantiles with float64 CDF accumulation.

    Stable sorting followed by a left-CDF threshold makes the result invariant
    to the order of observations tied at the selected demand value: all such
    observations map to the same returned support point.
    """

    values = np.asarray(sorted_values, dtype=np.float64)
    weights = np.asarray(sorted_weights, dtype=np.float64)
    if values.shape != weights.shape or values.ndim != 2 or values.shape[1] == 0:
        raise ValueError("sorted values and weights must be aligned nonempty matrices")
    if np.any(weights < 0.0) or not np.isfinite(weights).all():
        raise ValueError("quantile weights must be finite and nonnegative")
    totals = np.sum(weights, axis=1, dtype=np.float64)
    if np.any(totals <= 0.0):
        raise ValueError("every weighted quantile row must have positive mass")
    cumulative = np.cumsum(weights, axis=1, dtype=np.float64)
    thresholds = float(tau) * totals
    tolerance = 2.0 * values.shape[1] * np.finfo(np.float64).eps * np.maximum(1.0, totals)
    reached = cumulative + tolerance[:, None] >= thresholds[:, None]
    positions = np.argmax(reached, axis=1)
    return values[np.arange(len(values)), positions]


def fit_predict_neighborhood_wsaa(
    x_train: np.ndarray,
    demand: np.ndarray,
    x_query: np.ndarray,
    *,
    tau: float,
    k: int,
    query_batch_size: int = 2048,
    n_jobs: int = 8,
) -> tuple[dict[str, np.ndarray], dict[str, float | int | str | bool]]:
    """Return kNN and adaptive-kernel wSAA quantiles from one neighbor lookup.

    No ``n_query x n_train`` distance or weight matrix is formed.  Within each
    query batch, the demand values are sorted once and reused for both methods.
    The formal study passes ``k=ceil(sqrt(n_train))`` (512 at n=262,144).
    """

    train, response, query, neighbors = _validate_neighborhood_inputs(
        x_train, demand, x_query, tau, k
    )
    batch_size = int(query_batch_size)
    if batch_size <= 0:
        raise ValueError("query_batch_size must be positive")
    worker_count = int(n_jobs)
    if worker_count == 0 or worker_count < -1:
        raise ValueError("n_jobs must be -1 or a positive integer")

    total_started = perf_counter()
    fitted = perf_counter()
    index = NearestNeighbors(
        n_neighbors=neighbors,
        algorithm="kd_tree",
        metric="euclidean",
        n_jobs=worker_count,
    ).fit(train)
    fit_seconds = perf_counter() - fitted

    knn_prediction = np.empty(len(query), dtype=np.float64)
    kernel_prediction = np.empty(len(query), dtype=np.float64)
    effective_sample_size = np.empty(len(query), dtype=np.float64)
    positive_kernel_neighbors = np.empty(len(query), dtype=np.int32)
    adaptive_bandwidth = np.empty(len(query), dtype=np.float64)
    query_seconds = 0.0
    quantile_seconds = 0.0
    fallback_rows = 0
    batches = 0
    for left in range(0, len(query), batch_size):
        right = min(left + batch_size, len(query))
        queried = perf_counter()
        distances, indices = index.kneighbors(query[left:right], return_distance=True)
        query_seconds += perf_counter() - queried
        adaptive_bandwidth[left:right] = distances[:, -1]

        reduced = perf_counter()
        neighbor_values = response[indices]
        order = np.argsort(neighbor_values, axis=1, kind="stable")
        sorted_values = np.take_along_axis(neighbor_values, order, axis=1)

        rank = int(math.ceil(float(tau) * neighbors)) - 1
        knn_prediction[left:right] = sorted_values[:, rank]

        kernel_weights, fallback = _tricubic_weights(distances)
        sorted_kernel_weights = np.take_along_axis(kernel_weights, order, axis=1)
        kernel_prediction[left:right] = _weighted_quantile_from_sorted(
            sorted_values, sorted_kernel_weights, float(tau)
        )
        weight_sum = np.sum(kernel_weights, axis=1, dtype=np.float64)
        weight_square_sum = np.sum(np.square(kernel_weights), axis=1, dtype=np.float64)
        effective_sample_size[left:right] = np.square(weight_sum) / weight_square_sum
        positive_kernel_neighbors[left:right] = np.count_nonzero(kernel_weights > 0.0, axis=1)
        fallback_rows += int(np.count_nonzero(fallback))
        quantile_seconds += perf_counter() - reduced
        batches += 1

    if len(query):
        ess_quantiles = np.quantile(effective_sample_size, (0.05, 0.5, 0.95))
        bandwidth_quantiles = np.quantile(adaptive_bandwidth, (0.05, 0.5, 0.95))
        diagnostics: dict[str, float | int | str | bool] = {
            "train_rows": int(len(train)),
            "query_rows": int(len(query)),
            "dimensions": 6,
            "k": int(neighbors),
            "algorithm": "kd_tree",
            "metric": "euclidean",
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
            "kernel_ess_mean": float(np.mean(effective_sample_size)),
            "kernel_ess_min": float(np.min(effective_sample_size)),
            "kernel_ess_p05": float(ess_quantiles[0]),
            "kernel_ess_median": float(ess_quantiles[1]),
            "kernel_ess_p95": float(ess_quantiles[2]),
            "kernel_ess_max": float(np.max(effective_sample_size)),
            "kernel_bandwidth_mean": float(np.mean(adaptive_bandwidth)),
            "kernel_bandwidth_min": float(np.min(adaptive_bandwidth)),
            "kernel_bandwidth_p05": float(bandwidth_quantiles[0]),
            "kernel_bandwidth_median": float(bandwidth_quantiles[1]),
            "kernel_bandwidth_p95": float(bandwidth_quantiles[2]),
            "kernel_bandwidth_max": float(np.max(adaptive_bandwidth)),
            "kernel_zero_bandwidth_rows": int(np.count_nonzero(adaptive_bandwidth == 0.0)),
            "kernel_positive_neighbors_mean": float(np.mean(positive_kernel_neighbors)),
            "kernel_positive_neighbors_min": int(np.min(positive_kernel_neighbors)),
            "kernel_positive_neighbors_max": int(np.max(positive_kernel_neighbors)),
            "kernel_equal_weight_fallback_rows": int(fallback_rows),
        }
    else:
        diagnostics = {
            "train_rows": int(len(train)),
            "query_rows": 0,
            "dimensions": 6,
            "k": int(neighbors),
            "algorithm": "kd_tree",
            "metric": "euclidean",
            "kernel": "adaptive_tricubic",
            "kernel_bandwidth": "kth_neighbor_distance",
            "shared_neighbor_search": True,
            "query_batch_size": int(batch_size),
            "query_batches": 0,
            "fit_seconds": float(fit_seconds),
            "neighbor_query_seconds": 0.0,
            "quantile_seconds": 0.0,
            "total_seconds": float(perf_counter() - total_started),
            "knn_effective_sample_size": float(neighbors),
            "kernel_equal_weight_fallback_rows": 0,
        }
    predictions = {
        "knn": knn_prediction,
        "kernel": kernel_prediction,
    }
    return predictions, diagnostics


def _leaf_tables(forest: RandomForestRegressor, x_train: np.ndarray, demand: np.ndarray):
    estimators = forest.estimators_
    samples = len(demand)
    maximum_nodes = max(estimator.tree_.node_count for estimator in estimators)
    ranks = np.empty((len(estimators), samples), dtype=np.int32)
    starts = np.full((len(estimators), maximum_nodes), -1, dtype=np.int32)
    ends = np.full_like(starts, -1)
    demand64 = np.asarray(demand, dtype=np.float64)
    # Sort demand exactly once.  A run scan then creates the unique-value
    # ranks, so equal observations share one rank without a second argsort.
    demand_order = np.argsort(demand64, kind="stable")
    ordered_demand = demand64[demand_order]
    new_value = np.r_[True, ordered_demand[1:] != ordered_demand[:-1]]
    global_values = ordered_demand[new_value]
    ordered_ranks = (np.cumsum(new_value, dtype=np.int64) - 1).astype(
        np.int32, copy=False
    )
    for tree, estimator in enumerate(estimators):
        leaves = estimator.apply(x_train).astype(np.int32, copy=False)
        leaves_in_demand_order = leaves[demand_order]
        order = np.argsort(leaves_in_demand_order, kind="stable").astype(np.int32, copy=False)
        ordered_leaves = leaves_in_demand_order[order]
        # Stable grouping preserves the already sorted unique-demand ranks
        # within every leaf.  Tied demands share one rank and therefore enter
        # each empirical CDF simultaneously.
        ranks[tree] = ordered_ranks[order]
        # ``ordered_leaves`` is already sorted.  Detect its run boundaries
        # directly instead of asking ``np.unique(..., return_index=True)`` to
        # allocate and sort a second permutation for every tree.
        first = np.flatnonzero(
            np.r_[True, ordered_leaves[1:] != ordered_leaves[:-1]]
        )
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
):
    """Fit one RF partition and return its exact same-leaf weighted quantile."""

    x_train = np.asarray(x_train, dtype=np.float32)
    x_query = np.asarray(x_query, dtype=np.float32)
    demand = np.asarray(demand, dtype=np.float64)
    if x_train.ndim != 2 or x_query.ndim != 2 or x_train.shape[1] != x_query.shape[1]:
        raise ValueError("wSAA train and query features must be aligned matrices")
    if demand.shape != (len(x_train),) or not 0.0 < float(tau) < 1.0:
        raise ValueError("wSAA demand or quantile level is invalid")

    started = perf_counter()
    forest = RandomForestRegressor(
        n_estimators=int(specification.n_estimators),
        criterion=specification.criterion,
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
    ).fit(x_train, demand)
    fit_seconds = perf_counter() - started

    prepared = perf_counter()
    global_values, leaf_ranks, starts, ends = _leaf_tables(forest, x_train, demand)
    query_leaves = forest.apply(x_query).astype(np.int32, copy=False)
    query_starts = np.empty_like(query_leaves)
    query_ends = np.empty_like(query_leaves)
    for tree in range(query_leaves.shape[1]):
        query_starts[:, tree] = starts[tree, query_leaves[:, tree]]
        query_ends[:, tree] = ends[tree, query_leaves[:, tree]]
    preparation_seconds = perf_counter() - prepared

    predicted = perf_counter()
    if njit is not None:
        if prediction_threads is not None:
            set_num_threads(int(prediction_threads))
        predictions = _numba_quantiles(
            global_values,
            leaf_ranks,
            query_starts,
            query_ends,
            float(tau),
        )
    else:  # pragma: no cover
        predictions = _python_quantiles(
            global_values,
            leaf_ranks,
            query_starts,
            query_ends,
            float(tau),
        )
    prediction_seconds = perf_counter() - predicted
    diagnostics = {
        "seed": int(seed),
        "trees": len(forest.estimators_),
        "total_nodes": int(sum(estimator.tree_.node_count for estimator in forest.estimators_)),
        "total_leaves": int(sum(estimator.tree_.n_leaves for estimator in forest.estimators_)),
        "fit_seconds": float(fit_seconds),
        "leaf_preparation_seconds": float(preparation_seconds),
        "prediction_seconds": float(prediction_seconds),
    }
    return np.asarray(predictions, dtype=np.float64), diagnostics


__all__ = [
    "ForestSpecification",
    "fit_predict_neighborhood_wsaa",
    "fit_predict_wsaa",
]
