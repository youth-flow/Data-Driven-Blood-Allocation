import numpy as np
import pytest
import torch  # noqa: F401 -- load PyTorch before exercising NumPy inference paths

from axid_synthetic.mech_calibration import (
    NegativeBinomialRegression,
    _small_correlated_standard_normals,
)


def _empirical_covariance(values):
    """Small test-only covariance calculation without BLAS matrix products."""

    centered = values - values.mean(axis=0)
    dimension = values.shape[1]
    result = np.empty((dimension, dimension), dtype=float)
    for row in range(dimension):
        for column in range(dimension):
            result[row, column] = np.mean(centered[:, row] * centered[:, column])
    return result


@pytest.mark.parametrize(
    "correlation",
    [
        np.array([[1.0, 0.67], [0.67, 1.0]]),
        np.array(
            [
                [1.0, 0.20, -0.10, 0.15, 0.05],
                [0.20, 1.0, 0.12, -0.08, 0.10],
                [-0.10, 0.12, 1.0, 0.18, -0.06],
                [0.15, -0.08, 0.18, 1.0, 0.14],
                [0.05, 0.10, -0.06, 0.14, 1.0],
            ]
        ),
    ],
)
def test_small_correlated_normal_is_reproducible_and_matches_covariance(correlation):
    first = _small_correlated_standard_normals(np.random.default_rng(1234), correlation, 120_000)
    second = _small_correlated_standard_normals(np.random.default_rng(1234), correlation, 120_000)
    np.testing.assert_array_equal(first, second)
    empirical = _empirical_covariance(first)
    np.testing.assert_allclose(empirical, correlation, rtol=0.0, atol=0.018)


def test_small_correlated_normal_preserves_empty_shape_and_rejects_invalid_matrix():
    empty = _small_correlated_standard_normals(np.random.default_rng(3), np.eye(2), 0)
    assert empty.shape == (0, 2)
    with pytest.raises(ValueError, match="positive definite"):
        _small_correlated_standard_normals(
            np.random.default_rng(3),
            np.array([[1.0, 1.1], [1.1, 1.0]]),
            4,
        )


def test_negative_binomial_inference_mean_uses_elementwise_linear_predictor():
    model = NegativeBinomialRegression(np.array([0.3, -0.4, 0.2]), 1.7)
    design = np.array([[1.0, 2.0, -1.0], [1.0, -0.5, 3.0]])
    expected = np.exp(np.array([0.3 - 0.8 - 0.2, 0.3 + 0.2 + 0.6]))
    np.testing.assert_allclose(model.mean(design), expected, rtol=0.0, atol=1e-14)
    first = model.sample(np.random.default_rng(9), design)
    second = model.sample(np.random.default_rng(9), design)
    np.testing.assert_array_equal(first, second)
