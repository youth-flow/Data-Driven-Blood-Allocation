from pathlib import Path
import sys

import numpy as np
import pytest
import torch
import yaml


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ETO" / "Set-ETO" / "src"))

from set_eto.distributions import distribution_quantiles  # noqa: E402
from set_eto.model import DeepSetsDistribution, distribution_nll  # noqa: E402


def _settings():
    return {
        "patient_hidden_dims": [64, 32],
        "day_hidden_dims": [64, 32],
        "head_hidden_dims": [64],
        "embedding_dim_cap": 32,
        "dropout": 0.0,
        "parameter_floor": 1e-6,
        "demand_unit": 0.5,
    }


def _batch(rows=5, patients=7):
    mask = torch.ones(rows, patients, dtype=torch.bool)
    mask[0, -2:] = False
    return {
        "order_num": torch.zeros(rows, patients, 17),
        "order_cat": torch.empty(rows, patients, 0, dtype=torch.long),
        "order_mask": mask,
        "day_features": torch.zeros(rows, 23),
    }


def test_set_pto_has_one_global_dispersion_and_valid_nb_quantile():
    model = DeepSetsDistribution(
        17,
        23,
        [],
        _settings(),
        "NegativeBinomial",
        initial_mean=40.0,
        initial_dispersion=5.0,
    )
    parameters = model(_batch())
    assert model.raw_dispersion.shape == torch.Size([])
    assert torch.allclose(parameters["dispersion"], parameters["dispersion"][0].expand(5))
    demand = torch.tensor([10.0, 15.5, 20.0, 25.5, 30.0])
    loss = distribution_nll("NegativeBinomial", parameters, demand)
    assert torch.isfinite(loss)
    numpy_parameters = {key: value.detach().numpy() for key, value in parameters.items()}
    quantile = distribution_quantiles("NegativeBinomial", numpy_parameters, [0.9])
    assert quantile.shape == (5, 1)
    assert np.isfinite(quantile).all() and (quantile >= 0).all()


def test_set_pto_architecture_and_config_are_frozen():
    settings = _settings()
    settings["patient_hidden_dims"] = [32, 32]
    with pytest.raises(ValueError, match="frozen"):
        DeepSetsDistribution(
            17,
            23,
            [],
            settings,
            "NegativeBinomial",
            initial_mean=40.0,
            initial_dispersion=5.0,
        )
    config = yaml.safe_load((ROOT / "ETO" / "Set-ETO" / "configs" / "main.yaml").read_text(encoding="utf-8"))
    assert config["method"] == "Set-PTO"
    assert config["set_eto"]["distribution"] == "NegativeBinomial"
    assert config["training"]["max_steps"] == 800
