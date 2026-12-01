from pathlib import Path
import sys

import numpy as np
import pytest
import torch
import yaml


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "QR" / "NB" / "src"))

from nb_experiment.model import (  # noqa: E402
    NegativeBinomialMLP,
    demand_counts,
    distribution_quantiles,
    moment_initialization,
    negative_log_likelihood,
)


def _config():
    return {
        "nb": {
            "input_dimension": 22,
            "inventory_enters_model": False,
            "hidden_dims": [64, 32],
            "dropout": 0.0,
            "demand_unit": 0.5,
            "minimum_parameter": 1e-6,
        }
    }


def test_half_unit_counts_and_moment_initialization():
    counts = demand_counts([0.0, 0.5, 2.0, 3.5], 0.5)
    assert counts.tolist() == [0.0, 1.0, 4.0, 7.0]
    mean, dispersion = moment_initialization(counts)
    assert mean > 0 and dispersion > 0
    with pytest.raises(ValueError, match="unit grid"):
        demand_counts([0.2], 0.5)


def test_nb_model_likelihood_and_quantiles_are_valid():
    model = NegativeBinomialMLP(22, _config(), initial_mean=40.0, initial_dispersion=5.0)
    mean, dispersion = model(torch.zeros(6, 22))
    loss = negative_log_likelihood(mean, dispersion, torch.tensor([20.0, 30.0, 40.0, 50.0, 60.0, 70.0]))
    assert torch.isfinite(loss)
    quantiles = distribution_quantiles(mean.detach().numpy(), float(dispersion.detach()), [0.5, 0.9], 0.5)
    assert quantiles.shape == (6, 2)
    assert np.isfinite(quantiles).all()
    assert (quantiles[:, 1] >= quantiles[:, 0]).all()


def test_nb_architecture_is_frozen():
    wrong = _config()
    wrong["nb"]["hidden_dims"] = [32, 32]
    with pytest.raises(ValueError, match="22-64-32"):
        NegativeBinomialMLP(22, wrong, 40.0, 5.0)


def test_nb_config_freezes_exact_optimizer_budget():
    config = yaml.safe_load((ROOT / "QR" / "NB" / "configs" / "main.yaml").read_text(encoding="utf-8"))
    assert config["method"] == "NB"
    assert config["nb"]["input_dimension"] == 22
    assert config["nb"]["inventory_enters_model"] is False
    assert config["training"]["max_steps"] == 800
