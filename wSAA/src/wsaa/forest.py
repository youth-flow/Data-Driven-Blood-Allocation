"""Exact random-forest same-leaf wSAA estimator."""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
from sklearn.ensemble import RandomForestRegressor

try:
    from numba import njit, prange, set_num_threads
except ImportError:  # pragma: no cover
    njit = None
    prange = range
    set_num_threads = None


@dataclass(frozen=True)
class ForestSpecification:
    n_estimators: int = 500
    criterion: str = "squared_error"
    bootstrap: bool = True
    max_features: int | float | str | None = 1.0
    max_depth: int | None = None
    min_samples_leaf: int = 1
    min_samples_split: int = 2
    max_leaf_nodes: int | None = None
    min_impurity_decrease: float = 0.0
    ccp_alpha: float = 0.0
    oob_score: bool = False
    n_jobs: int = 1


def _upper_bound(values: np.ndarray, start: int, end: int, target: int) -> int:
    left, right = start, end
    while left < right:
        center = (left + right) // 2
        if values[center] <= target:
            left = center + 1
        else:
            right = center
    return left


def _python_quantiles(global_values, leaf_ranks, query_starts, query_ends, tau):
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
    def _numba_quantiles(global_values, leaf_ranks, query_starts, query_ends, tau):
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
    estimators = forest.estimators_
    samples = len(demand)
    maximum_nodes = max(estimator.tree_.node_count for estimator in estimators)
    ranks = np.empty((len(estimators), samples), dtype=np.int32)
    starts = np.full((len(estimators), maximum_nodes), -1, dtype=np.int32)
    ends = np.full_like(starts, -1)
    demand_order = np.argsort(demand, kind="stable")
    ordered_demand = demand[demand_order]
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


def _validated_max_features(value):
    if value is None or isinstance(value, str):
        return value
    if isinstance(value, (float, np.floating)):
        if not 0.0 < float(value) <= 1.0:
            raise ValueError("float max_features must lie in (0, 1]")
        return float(value)
    if int(value) <= 0:
        raise ValueError("integer max_features must be positive")
    return int(value)


def fit_predict_forest(
    x_train,
    demand,
    x_query,
    *,
    tau: float,
    seed: int,
    specification: ForestSpecification,
    prediction_threads: int | None = None,
) -> tuple[np.ndarray, dict[str, int | float]]:
    """Fit a forest partition and return its exact same-leaf weighted quantile."""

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
        raise ValueError("forest wSAA inputs must be aligned nonempty matrices")
    if not all(np.isfinite(value).all() for value in (train, query, response)):
        raise ValueError("forest wSAA inputs must be finite")
    if not 0.0 < float(tau) < 1.0:
        raise ValueError("tau must lie strictly between zero and one")
    forest = RandomForestRegressor(
        n_estimators=int(specification.n_estimators),
        criterion=str(specification.criterion),
        bootstrap=bool(specification.bootstrap),
        max_features=_validated_max_features(specification.max_features),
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
    global_values, leaf_ranks, starts, ends = _leaf_tables(forest, train, response)
    query_leaves = forest.apply(query).astype(np.int32, copy=False)
    query_starts = np.empty_like(query_leaves)
    query_ends = np.empty_like(query_leaves)
    for tree in range(query_leaves.shape[1]):
        query_starts[:, tree] = starts[tree, query_leaves[:, tree]]
        query_ends[:, tree] = ends[tree, query_leaves[:, tree]]
    if njit is not None:
        if prediction_threads is not None:
            set_num_threads(int(prediction_threads))
        prediction = _numba_quantiles(global_values, leaf_ranks, query_starts, query_ends, float(tau))
    else:  # pragma: no cover
        prediction = _python_quantiles(global_values, leaf_ranks, query_starts, query_ends, float(tau))
    diagnostics: dict[str, int | float] = {
        "seed": int(seed),
        "dimensions": int(train.shape[1]),
        "trees": int(len(forest.estimators_)),
        "total_nodes": int(sum(tree.tree_.node_count for tree in forest.estimators_)),
        "total_leaves": int(sum(tree.tree_.n_leaves for tree in forest.estimators_)),
    }
    return np.asarray(prediction, dtype=np.float64), diagnostics


__all__ = ["ForestSpecification", "fit_predict_forest"]
