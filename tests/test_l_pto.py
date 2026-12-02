from pathlib import Path
import sys

import numpy as np
import pytest
from scipy.optimize import check_grad
import yaml


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "PTO" / "L-PTO" / "src"))

from l_pto.model import LinearNB2, _objective, demand_counts  # noqa: E402


def _settings():
    return {
        "demand_unit": 0.5,
        "l2": 0.001,
        "max_iter": 500,
        "gradient_tolerance": 1e-7,
        "function_tolerance": 1e-10,
    }


def test_l_pto_joint_nb2_fit_and_round_trip():
    rng = np.random.default_rng(17)
    x = rng.normal(size=(500, 23))
    log_mean = 3.2 + 0.25 * x[:, 0] - 0.15 * x[:, 1]
    mean = np.exp(log_mean)
    dispersion = 6.0
    counts = rng.negative_binomial(dispersion, dispersion / (dispersion + mean))
    model, diagnostics = LinearNB2.fit(x, counts * 0.5, _settings())
    quantiles = model.quantiles(x[:19], [0.5, 0.9])
    restored = LinearNB2.from_state(model.state())

    assert diagnostics["converged"] is True
    assert model.coefficient.shape == (24,)
    assert model.dispersion > 0
    assert quantiles.shape == (19, 2)
    assert np.all(quantiles[:, 1] >= quantiles[:, 0])
    assert np.array_equal(quantiles, restored.quantiles(x[:19], [0.5, 0.9]))


def test_l_pto_rejects_off_grid_demand_and_freezes_config():
    with pytest.raises(ValueError, match="unit grid"):
        demand_counts([0.2, 0.5], 0.5)
    config = yaml.safe_load((ROOT / "PTO" / "L-PTO" / "configs" / "main.yaml").read_text(encoding="utf-8"))
    assert config["method"] == "L-PTO"
    assert config["l_pto"] == _settings()


def test_l_pto_exact_likelihood_gradient():
    rng = np.random.default_rng(8)
    x = rng.normal(size=(31, 23))
    counts = rng.negative_binomial(4.0, 0.2, size=31).astype(float)
    theta = np.r_[2.0, rng.normal(0.0, 0.05, 23), np.log(4.0)]
    error = check_grad(
        lambda value: _objective(value, x, counts, 0.001)[0],
        lambda value: _objective(value, x, counts, 0.001)[1],
        theta,
    )
    assert error < 1e-5
