from pathlib import Path
import sys

import numpy as np
import pytest
import yaml


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "PTO" / "GB-PTO" / "src"))

from gb_pto.model import (  # noqa: E402
    demand_counts,
    distribution_quantiles,
    nb2_negative_log_likelihood,
    profile_dispersion,
)
from gb_pto.training import _check_features, _parameters  # noqa: E402


def test_profile_dispersion_returns_finite_nb2_optimum():
    rng = np.random.default_rng(17)
    mean = np.linspace(8.0, 70.0, 400)
    truth = 5.0
    probability = truth / (truth + mean)
    counts = rng.negative_binomial(truth, probability)
    fitted, nll = profile_dispersion(counts, mean)
    assert 2.0 < fitted < 10.0
    assert np.isfinite(nll)
    assert nll <= nb2_negative_log_likelihood(counts, mean, 1.0)
    assert nll <= nb2_negative_log_likelihood(counts, mean, 50.0)


def test_gb_pto_half_unit_grid_and_quantiles():
    counts = demand_counts([0.0, 0.5, 2.0, 3.5], 0.5)
    assert counts.tolist() == [0.0, 1.0, 4.0, 7.0]
    quantiles = distribution_quantiles([10.0, 20.0], 4.0, [0.5, 0.9], 0.5)
    assert quantiles.shape == (2, 2)
    assert np.isfinite(quantiles).all() and (quantiles >= 0).all()
    assert np.all(np.diff(quantiles, axis=1) >= 0)
    with pytest.raises(ValueError, match="unit grid"):
        demand_counts([0.2], 0.5)
    assert _check_features(np.zeros((3, 23))).shape == (3, 23)
    with pytest.raises(ValueError, match="23-dimensional"):
        _check_features(np.zeros((3, 22)))


def test_gb_pto_config_is_frozen():
    config = yaml.safe_load((ROOT / "PTO" / "GB-PTO" / "configs" / "main.yaml").read_text(encoding="utf-8"))
    assert config["method"] == "GB-PTO"
    assert config["taus"] == [0.9]
    assert config["targets"] == [280]
    assert _parameters(config) == {
        "learning_rate": 0.05,
        "max_leaf_nodes": 15,
        "min_samples_leaf": 20,
        "max_iter": 200,
        "l2_regularization": 0.001,
    }
