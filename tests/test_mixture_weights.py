from __future__ import annotations

import numpy as np
import pytest

from dat_study.mixture_weights import (
    _direct_objective_gradient,
    _softmax_objective_gradient,
    fit_three_component_mixture,
    validate_log_densities,
)


def _finite_difference(function, point, step=1e-6):
    point = np.asarray(point, dtype=float)
    result = np.empty_like(point)
    for index in range(len(point)):
        left, right = point.copy(), point.copy()
        left[index] -= step
        right[index] += step
        result[index] = (function(right) - function(left)) / (2 * step)
    return result


def test_parameterizations_agree_at_interior_solution():
    probabilities = np.array(
        [
            [0.8, 0.1, 0.1],
            [0.1, 0.8, 0.1],
            [0.1, 0.1, 0.8],
        ]
        * 20
    )
    result = fit_three_component_mixture(np.log(probabilities))
    np.testing.assert_allclose(result["direct"]["weights"], np.full(3, 1 / 3), atol=1e-7)
    np.testing.assert_allclose(result["softmax"]["weights"], np.full(3, 1 / 3), atol=1e-7)
    assert result["equivalence"]["likelihood_equivalent"]
    assert result["equivalence"]["weights_equivalent"]


def test_direct_solution_can_reach_boundary_and_softmax_approximates_it():
    probabilities = np.tile([0.9, 0.05, 0.05], (80, 1))
    result = fit_three_component_mixture(np.log(probabilities))
    np.testing.assert_array_equal(result["direct"]["weights"], [1.0, 0.0, 0.0])
    assert result["softmax"]["weights"][0] > 1 - 1e-8
    assert result["equivalence"]["likelihood_equivalent"]
    assert result["equivalence"]["weights_equivalent"]


def test_analytic_gradients_match_finite_differences():
    rng = np.random.default_rng(44)
    log_densities = rng.normal(size=(31, 3))
    direct_point = np.array([0.25, 0.35])
    direct_value, direct_gradient = _direct_objective_gradient(direct_point, log_densities)
    numerical_direct = _finite_difference(
        lambda value: _direct_objective_gradient(value, log_densities)[0], direct_point
    )
    assert np.isfinite(direct_value)
    np.testing.assert_allclose(direct_gradient, numerical_direct, atol=2e-7, rtol=2e-7)

    logits = np.array([0.3, -0.4])
    softmax_value, softmax_gradient = _softmax_objective_gradient(logits, log_densities)
    numerical_softmax = _finite_difference(
        lambda value: _softmax_objective_gradient(value, log_densities)[0], logits
    )
    assert np.isfinite(softmax_value)
    np.testing.assert_allclose(softmax_gradient, numerical_softmax, atol=2e-7, rtol=2e-7)


def test_column_permutation_only_permutates_direct_weights():
    probabilities = np.array(
        [
            [0.7, 0.2, 0.1],
            [0.6, 0.3, 0.1],
            [0.1, 0.7, 0.2],
            [0.2, 0.1, 0.7],
        ]
        * 15
    )
    original = fit_three_component_mixture(np.log(probabilities))["direct"]
    permutation = np.array([2, 0, 1])
    permuted = fit_three_component_mixture(np.log(probabilities[:, permutation]))["direct"]
    np.testing.assert_allclose(
        np.asarray(permuted["weights"])[np.argsort(permutation)],
        original["weights"],
        atol=5e-7,
    )
    assert permuted["mean_negative_log_likelihood"] == pytest.approx(
        original["mean_negative_log_likelihood"], abs=1e-12
    )


def test_identical_components_require_only_likelihood_equivalence():
    values = np.linspace(-3.0, -1.0, 25)
    log_densities = np.column_stack([values, values, values])
    result = fit_three_component_mixture(log_densities)
    assert result["equivalence"]["likelihood_equivalent"]
    assert result["direct"]["mean_log_likelihood"] == pytest.approx(values.mean())


@pytest.mark.parametrize(
    "invalid",
    [
        np.empty((0, 3)),
        np.zeros((2, 2)),
        np.array([[0.0, np.nan, -1.0]]),
        np.array([[-np.inf, -np.inf, -np.inf]]),
    ],
)
def test_log_density_validation_rejects_invalid_inputs(invalid):
    with pytest.raises(ValueError):
        validate_log_densities(invalid)
