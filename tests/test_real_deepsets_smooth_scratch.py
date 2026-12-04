from __future__ import annotations

import json
import numpy as np
import pytest
import torch

import dat_study.real_deepsets_smooth_scratch as smooth
from dat_study.real_deepsets_models import pinball_loss


def test_smooth_losses_are_finite_differentiable_and_converge_to_pinball():
    target = torch.tensor([-4.0, -0.75, 0.0, 0.5, 7.0])
    for kind in smooth.SMOOTH_METHODS:
        prediction = torch.zeros_like(target, requires_grad=True)
        loss = smooth.smooth_pinball_loss(prediction, target, 0.9, 0.7, kind)
        assert torch.isfinite(loss)
        assert loss >= 0
        loss.backward()
        assert torch.isfinite(prediction.grad).all()
        tiny = smooth.smooth_pinball_loss(
            torch.zeros_like(target), target, 0.9, 1e-5, kind
        )
        exact = pinball_loss(torch.zeros_like(target), target, 0.9)
        assert torch.isclose(tiny, exact, atol=2e-5)


def test_smooth_loss_rejects_invalid_contracts():
    prediction = torch.zeros(3)
    target = torch.ones(3)
    with pytest.raises(ValueError):
        smooth.smooth_pinball_loss(prediction, target, 0.0, 1.0, "qhuber")
    with pytest.raises(ValueError):
        smooth.smooth_pinball_loss(prediction, target, 0.9, 0.0, "softplus")
    with pytest.raises(ValueError):
        smooth.smooth_pinball_loss(prediction, target[:2], 0.9, 1.0, "gaussian")
    with pytest.raises(ValueError):
        smooth.smooth_pinball_loss(prediction, target, 0.9, 1.0, "unknown")


def test_bandwidth_is_training_only_and_scale_equivariant():
    demand = np.arange(1.0, 101.0)
    first = smooth.smooth_bandwidth(demand)
    doubled = smooth.smooth_bandwidth(2.0 * demand)
    assert first["n_train"] == 100
    assert first["q25"] == pytest.approx(25.75)
    assert first["q75"] == pytest.approx(75.25)
    assert doubled["bandwidth"] == pytest.approx(2.0 * first["bandwidth"])


def test_config_inherits_frozen_real_protocol_but_has_isolated_output():
    config = smooth.load_config()
    assert config["output_root"].endswith("real_deepsets_smooth_scratch_v1")
    assert config["exact_baseline_root"].endswith("real_deepsets_final_v1")
    assert config["training"]["estimator_seeds"] == [
        20261130,
        20261131,
        20261132,
        20261133,
        20261134,
    ]
    assert config["training"]["steps"] == 800
    assert config["models"]["pooling"] == "mean"
    assert config["decision"]["tau"] == pytest.approx(0.9)


def test_status_is_json_serializable_after_predictions_exist():
    config = smooth.load_config()
    result = smooth.status(config)
    assert result["predictions"] == {"valid": 20, "expected": 20}
    json.dumps(result, allow_nan=False)

