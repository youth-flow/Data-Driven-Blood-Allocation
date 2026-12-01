from pathlib import Path
import sys

import numpy as np
import pytest
import torch
import yaml


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "QR" / "DeepQR" / "src"))
sys.path.insert(0, str(ROOT / "QR" / "SetQR" / "src"))

from deep_qr.model import FixedQuantileMLP, quantile_loss as fixed_loss  # noqa: E402
from set_qr.model import SetQuantileNet, quantile_loss as set_loss  # noqa: E402


def _deep_config():
    return {
        "taus": [0.9],
        "deep_qr": {"hidden_dims": [64, 32], "dropout": 0.0, "minimum_parameter": 1e-6},
    }


def _set_config():
    return {
        "taus": [0.9],
        "set_qr": {
            "patient_hidden_dims": [64, 32],
            "day_hidden_dims": [64, 32],
            "head_hidden_dims": [64],
            "embedding_dim_cap": 32,
            "dropout": 0.0,
            "minimum_parameter": 1e-6,
        },
    }


def test_deepqr_is_fixed_23_dimensional_mlp():
    model = FixedQuantileMLP(23, _deep_config(), [32.5])
    prediction = model(torch.randn(7, 23))
    loss = fixed_loss(prediction, torch.linspace(10, 40, 7), _deep_config())
    assert prediction.shape == (7, 1)
    assert torch.isfinite(loss)
    assert (prediction > 0).all()
    with pytest.raises(ValueError, match="23-64-32"):
        FixedQuantileMLP(22, _deep_config(), [32.5])


def test_setqr_is_permutation_invariant():
    metadata = {
        "order_num_dim": 17,
        "order_cat_cardinalities": [],
        "day_feature_dim": 23,
    }
    model = SetQuantileNet(metadata, _set_config(), [32.5]).eval()
    batch = {
        "order_num": torch.randn(3, 5, 17),
        "order_cat": torch.empty(3, 5, 0, dtype=torch.long),
        "order_mask": torch.ones(3, 5, dtype=torch.bool),
        "day_features": torch.randn(3, 23),
    }
    order = torch.tensor([3, 0, 4, 1, 2])
    permuted = dict(batch)
    permuted["order_num"] = batch["order_num"][:, order]
    permuted["order_mask"] = batch["order_mask"][:, order]
    prediction = model(batch)
    assert torch.allclose(prediction, model(permuted), atol=1e-6, rtol=1e-6)
    assert torch.isfinite(set_loss(prediction, torch.tensor([10.0, 20.0, 30.0]), _set_config()))


def test_qr_configs_freeze_single_09_quantile_and_budget():
    deep = yaml.safe_load((ROOT / "QR" / "DeepQR" / "configs" / "main.yaml").read_text(encoding="utf-8"))
    set_qr = yaml.safe_load((ROOT / "QR" / "SetQR" / "configs" / "main.yaml").read_text(encoding="utf-8"))
    assert deep["method"] == "DeepQR"
    assert set_qr["method"] == "Set-QR"
    assert deep["taus"] == set_qr["taus"] == [0.9]
    assert deep["training"]["max_steps"] == set_qr["training"]["max_steps"] == 800
    assert np.prod(deep["deep_qr"]["hidden_dims"]) > 0
