import numpy as np

from dat_study.controlled_mdcev_wsaa import (
    ForestSpecification,
    _python_quantiles,
    _weighted_quantile_from_sorted,
    fit_predict_neighborhood_wsaa,
    fit_predict_wsaa,
)


def _dense_prediction(forest, x_train, demand, x_query, tau):
    train_leaves = forest.apply(x_train)
    query_leaves = forest.apply(x_query)
    result = []
    for query in query_leaves:
        weights = np.zeros(len(x_train), dtype=float)
        for tree, leaf in enumerate(query):
            members = train_leaves[:, tree] == leaf
            weights[members] += 1.0 / (len(query) * members.sum())
        order = np.argsort(demand, kind="stable")
        result.append(demand[order[np.searchsorted(np.cumsum(weights[order]), tau, side="left")]])
    return np.asarray(result)


def test_fast_wsaa_matches_dense_same_leaf_weights(monkeypatch):
    rng = np.random.default_rng(11)
    x_train = rng.normal(size=(120, 3)).astype(np.float32)
    demand = np.round(2 + x_train[:, 0] - 0.5 * x_train[:, 1] + rng.normal(scale=0.2, size=120), 1)
    x_query = rng.normal(size=(9, 3)).astype(np.float32)
    spec = ForestSpecification(n_estimators=7, max_features=2, min_samples_leaf=5, min_samples_split=10, n_jobs=1)

    # Capture the fitted forest without introducing a second random fit.
    import dat_study.controlled_mdcev_wsaa as module

    original = module._leaf_tables
    captured = {}

    def recording(forest, x, y):
        captured["forest"] = forest
        return original(forest, x, y)

    monkeypatch.setattr(module, "_leaf_tables", recording)
    actual, diagnostics = fit_predict_wsaa(
        x_train,
        demand,
        x_query,
        tau=0.9,
        seed=19,
        specification=spec,
        prediction_threads=1,
    )
    expected = _dense_prediction(captured["forest"], x_train, demand, x_query, 0.9)

    np.testing.assert_allclose(actual, expected, rtol=0.0, atol=0.0)
    assert diagnostics["trees"] == 7
    assert diagnostics["total_leaves"] > 7


def test_cdf_boundary_uses_float64_roundoff_guard():
    global_values = np.array([1.0, 2.0])
    leaf_ranks = np.tile(np.array([0] + [1] * 9, dtype=np.int32), (9, 1))
    starts = np.zeros((1, 9), dtype=np.int32)
    ends = np.full((1, 9), 10, dtype=np.int32)

    prediction = _python_quantiles(global_values, leaf_ranks, starts, ends, 0.1)

    assert prediction.tolist() == [1.0]


def _dense_neighborhood_predictions(x_train, demand, x_query, tau, k):
    knn = []
    kernel = []
    for query in x_query:
        distance = np.linalg.norm(x_train - query, axis=1)
        nearest = np.argsort(distance, kind="stable")[:k]
        values = demand[nearest]
        order = np.argsort(values, kind="stable")
        sorted_values = values[order]
        knn.append(sorted_values[int(np.ceil(tau * k)) - 1])

        bandwidth = distance[nearest[-1]]
        if bandwidth > 0.0:
            ratio = distance[nearest] / bandwidth
            weights = np.where(ratio < 1.0, (1.0 - ratio**3) ** 3, 0.0)
        else:
            weights = np.zeros(k, dtype=np.float64)
        if weights.sum() <= 0.0:
            weights[:] = 1.0
        sorted_weights = weights[order]
        cumulative = np.cumsum(sorted_weights, dtype=np.float64)
        position = np.searchsorted(cumulative, tau * sorted_weights.sum(), side="left")
        kernel.append(sorted_values[position])
    return np.asarray(knn), np.asarray(kernel)


def test_neighborhood_wsaa_reuses_one_batched_search_for_both_methods(monkeypatch):
    rng = np.random.default_rng(73)
    x_train = rng.uniform(size=(96, 6))
    demand = np.round(1.0 + 3.0 * x_train[:, 0] + rng.normal(scale=0.15, size=96), 1)
    x_query = rng.uniform(size=(11, 6))
    tau = 0.9
    k = 12

    import dat_study.controlled_mdcev_wsaa as module

    original = module.NearestNeighbors.kneighbors
    calls = []

    def recording(self, *args, **kwargs):
        calls.append(len(args[0]))
        return original(self, *args, **kwargs)

    monkeypatch.setattr(module.NearestNeighbors, "kneighbors", recording)
    actual, diagnostics = fit_predict_neighborhood_wsaa(
        x_train,
        demand,
        x_query,
        tau=tau,
        k=k,
        query_batch_size=4,
        n_jobs=1,
    )
    expected_knn, expected_kernel = _dense_neighborhood_predictions(
        x_train, demand, x_query, tau, k
    )

    np.testing.assert_array_equal(actual["knn"], expected_knn)
    np.testing.assert_array_equal(actual["kernel"], expected_kernel)
    assert calls == [4, 4, 3]
    assert diagnostics["shared_neighbor_search"] is True
    assert diagnostics["query_batches"] == 3
    assert diagnostics["k"] == k
    assert 1.0 <= diagnostics["kernel_ess_min"] <= diagnostics["kernel_ess_max"] <= k
    assert 0.0 < diagnostics["kernel_bandwidth_min"] <= diagnostics["kernel_bandwidth_max"]


def test_weighted_quantile_is_invariant_to_order_within_demand_ties():
    values = np.array([[1.0, 1.0, 2.0, 3.0], [1.0, 1.0, 2.0, 3.0]])
    weights = np.array([[0.2, 0.3, 0.4, 0.1], [0.3, 0.2, 0.4, 0.1]])

    prediction = _weighted_quantile_from_sorted(values, weights, 0.5)

    np.testing.assert_array_equal(prediction, np.array([1.0, 1.0]))


def test_neighborhood_wsaa_validates_frozen_six_dimensional_unit_cube():
    x_train = np.zeros((8, 6))
    demand = np.arange(8.0)
    x_query = np.zeros((2, 6))
    prediction, diagnostics = fit_predict_neighborhood_wsaa(
        x_train,
        demand,
        x_query,
        tau=0.9,
        k=4,
        query_batch_size=2,
        n_jobs=1,
    )
    assert prediction["knn"].tolist() == [3.0, 3.0]
    assert prediction["kernel"].tolist() == [3.0, 3.0]
    assert diagnostics["kernel_equal_weight_fallback_rows"] == 2
    assert diagnostics["kernel_zero_bandwidth_rows"] == 2

    with np.testing.assert_raises_regex(ValueError, "six-dimensional"):
        fit_predict_neighborhood_wsaa(
            x_train[:, :5], demand, x_query[:, :5], tau=0.9, k=4
        )
    with np.testing.assert_raises_regex(ValueError, "\\[0, 1\\]"):
        fit_predict_neighborhood_wsaa(
            x_train, demand, np.full((1, 6), 1.1), tau=0.9, k=4
        )
