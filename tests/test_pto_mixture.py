import numpy as np
from scipy.special import logsumexp
from scipy.stats import nbinom

from dat_study.pto_mixture import equal_seed_log_density, nb2_logpmf


def test_nb2_logpmf_matches_scipy_parameterization():
    counts = np.array([0.0, 3.0, 17.0, 42.0])
    mean = np.array([2.0, 4.0, 12.0, 30.0])
    dispersion = np.array([1.5, 3.0, 6.0, 9.0])
    probability = dispersion / (dispersion + mean)
    expected = nbinom.logpmf(counts, dispersion, probability)
    np.testing.assert_allclose(nb2_logpmf(counts, mean, dispersion), expected, rtol=1e-12, atol=1e-12)


def test_seed_family_aggregation_averages_densities_not_log_densities():
    values = np.log(np.array([[0.20, 0.70], [0.50, 0.10], [0.30, 0.20]]))
    expected = logsumexp(values, axis=0) - np.log(3.0)
    np.testing.assert_allclose(equal_seed_log_density(values), expected, rtol=0.0, atol=1e-14)
