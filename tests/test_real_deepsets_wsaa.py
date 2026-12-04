from __future__ import annotations

import math

import numpy as np
import pytest

from dat_study.real_deepsets_wsaa import (
    REAL_WSAA_DIM,
    ForestSpecification,
    fit_predict_neighborhood_wsaa,
    fit_predict_wsaa,
)


def _features(rows: int) -> np.ndarray:
    values = np.linspace(-2.0, 2.0, rows, dtype=np.float64)
    return np.column_stack([values + 0.01 * column for column in range(REAL_WSAA_DIM)])


def test_neighborhood_wsaa_uses_shared_ceil_sqrt_neighbors_in_23_dimensions():
    train = _features(25)
    demand = np.arange(1.0, 26.0)
    query = train[[0, 12, 24]]

    predictions, diagnostics = fit_predict_neighborhood_wsaa(
        train, demand, query, tau=0.9, k=None, query_batch_size=2, n_jobs=1
    )

    assert diagnostics["dimensions"] == 23
    assert diagnostics["k"] == math.ceil(math.sqrt(len(train))) == 5
    assert diagnostics["shared_neighbor_search"] is True
    assert diagnostics["neighbor_rule"] == "ceil_sqrt_train_n"
    assert predictions["knn"].shape == (3,)
    assert predictions["kernel"].shape == (3,)
    assert np.isin(predictions["knn"], demand).all()
    assert np.isin(predictions["kernel"], demand).all()


def test_neighborhood_kernel_falls_back_to_equal_weights_for_exact_duplicates():
    train = np.zeros((4, REAL_WSAA_DIM), dtype=float)
    demand = np.array([1.0, 2.0, 3.0, 4.0])
    query = np.zeros((1, REAL_WSAA_DIM), dtype=float)

    predictions, diagnostics = fit_predict_neighborhood_wsaa(
        train, demand, query, tau=0.75, k=4, n_jobs=1
    )

    assert predictions["knn"].tolist() == [3.0]
    assert predictions["kernel"].tolist() == [3.0]
    assert diagnostics["kernel_equal_weight_fallback_rows"] == 1


def test_exact_rf_same_leaf_quantile_equals_empirical_quantile_for_constant_features():
    train = np.zeros((12, REAL_WSAA_DIM), dtype=float)
    query = np.ones((3, REAL_WSAA_DIM), dtype=float)
    demand = np.arange(1.0, 13.0)
    specification = ForestSpecification(
        n_estimators=7,
        max_features=5,
        min_samples_leaf=1,
        min_samples_split=2,
        n_jobs=1,
    )

    prediction, diagnostics = fit_predict_wsaa(
        train,
        demand,
        query,
        tau=0.75,
        seed=17,
        specification=specification,
        prediction_threads=1,
    )

    # Every tree has one leaf, hence every query receives the full empirical
    # distribution.  The left 0.75-quantile of 1,...,12 is 9.
    assert prediction.tolist() == [9.0, 9.0, 9.0]
    assert diagnostics["trees"] == 7


def test_real_wsaa_rejects_non_23_dimensional_or_nonfinite_inputs():
    with pytest.raises(ValueError, match="23-dimensional"):
        fit_predict_neighborhood_wsaa(
            np.zeros((5, 22)), np.ones(5), np.zeros((1, 22)), tau=0.9
        )
    train = np.zeros((5, REAL_WSAA_DIM))
    train[0, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        fit_predict_neighborhood_wsaa(
            train, np.ones(5), np.zeros((1, REAL_WSAA_DIM)), tau=0.9
        )
