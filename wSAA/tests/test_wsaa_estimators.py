import numpy as np

from wsaa import (
    ForestSpecification,
    fit_predict_forest,
    fit_predict_kernel,
    fit_predict_knn,
    weighted_quantile,
)


def test_exact_weighted_quantile_and_estimators_use_training_support():
    values = np.array([[1.0, 2.0, 3.0, 4.0]])
    np.testing.assert_array_equal(weighted_quantile(values, np.ones_like(values), 0.75), np.array([3.0]))

    rng = np.random.default_rng(13)
    x = rng.normal(size=(64, 6))
    y = rng.integers(0, 30, size=64).astype(float)
    query = rng.normal(size=(8, 6))
    assert np.isin(fit_predict_knn(x, y, query, tau=0.9, k=8), y).all()
    assert np.isin(fit_predict_kernel(x, y, query, tau=0.9, k=8), y).all()
    forest, diagnostics = fit_predict_forest(
        x,
        y,
        query,
        tau=0.9,
        seed=13,
        specification=ForestSpecification(
            n_estimators=7,
            max_features=1.0,
            min_samples_leaf=4,
            min_samples_split=8,
            n_jobs=1,
        ),
        prediction_threads=1,
    )
    assert np.isin(forest, y).all()
    assert diagnostics["dimensions"] == 6
    assert diagnostics["trees"] == 7
