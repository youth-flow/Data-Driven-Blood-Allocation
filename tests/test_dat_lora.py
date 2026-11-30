from copy import deepcopy

import pytest
import torch

from datransformer.model import DecisionAwareTransformer
from datransformer.transfer import (
    DEFAULT_LORA_TARGETS,
    adapter_state_dict,
    inject_lora,
    load_adapter,
    load_pretrained_checkpoint,
    save_adapter,
    trainable_parameter_summary,
)


def _config():
    return {
        "loss": {"type": "pinball", "tau": 0.9, "taus": [0.9]},
        "ablation": "full",
        "model": {
            "d_model": 8,
            "layer_norm_eps": 1e-5,
            "patient_encoder": {"hidden_dims": [8], "dropout": 0.0},
            "self_attention": {"num_layers": 1, "num_heads": 2, "dropout": 0.0},
            "day_encoder": {"hidden_dims": [], "dropout": 0.0},
            "cross_attention": {"num_layers": 1, "num_heads": 2, "ff_dim": 12, "dropout": 0.0},
            "head": {
                "hidden_dims": [],
                "dropout": 0.0,
                "initial_quantile": 10.0,
                "output_lower_bound": 0.0,
                "output_upper_bound": 100.0,
            },
        },
    }


def _model():
    torch.manual_seed(7)
    return DecisionAwareTransformer(2, (), 3, _config())


def _batch():
    torch.manual_seed(11)
    return {
        "order_num": torch.randn(4, 3, 2),
        "order_cat": torch.empty(4, 3, 0, dtype=torch.long),
        "order_mask": torch.tensor([[1, 1, 0], [1, 1, 1], [1, 0, 0], [1, 1, 1]], dtype=torch.bool),
        "day_features": torch.randn(4, 4),
    }


def test_lora_freezes_base_and_starts_as_exact_noop():
    model, batch = _model(), _batch()
    before = model(batch)["raw_quantile"].detach().clone()
    base_head = model.head.weight.detach().clone()

    spec = inject_lora(model, DEFAULT_LORA_TARGETS, rank=2, alpha=4.0)
    after = model(batch)["raw_quantile"].detach()

    assert torch.equal(before, after)
    assert "self_attention.in_proj_weight" in spec.injected_parameters
    assert "cross_attention.out_proj.weight" in spec.injected_parameters
    assert torch.equal(model.head.parametrizations.weight.original, base_head)
    assert all(
        parameter.requires_grad == (name.endswith("lora_A") or name.endswith("lora_B"))
        for name, parameter in model.named_parameters()
    )
    counts = trainable_parameter_summary(model)
    assert 0 < counts["trainable_parameters"] == counts["lora_parameters"] < counts["allocated_parameters"]


def test_adapter_round_trip_reproduces_finetuned_model(tmp_path):
    model, batch = _model(), _batch()
    pristine = deepcopy(model.state_dict())
    inject_lora(model, ["head", "self_attention.in_proj_weight"], rank=2, alpha=2.0)
    frozen_head = model.head.parametrizations.weight.original.detach().clone()
    optimizer = torch.optim.Adam(
        list(parameter for parameter in model.parameters() if parameter.requires_grad), lr=0.05
    )

    optimizer.zero_grad()
    model(batch)["raw_quantile"].sum().backward()
    optimizer.step()
    fitted = model(batch)["raw_quantile"].detach()

    assert torch.equal(model.head.parametrizations.weight.original, frozen_head)
    assert adapter_state_dict(model)
    destination = tmp_path / "nested" / "adapter.pt"
    save_adapter(destination, model, {"study": "real"})

    restored = _model()
    restored.load_state_dict(pristine)
    metadata = load_adapter(destination, restored)
    assert metadata == {"study": "real"}
    assert torch.allclose(restored(batch)["raw_quantile"], fitted, atol=1e-6, rtol=1e-6)


def test_loads_current_scalar_pretraining_artifact_by_tau():
    source, restored = _model(), _model()
    with torch.no_grad():
        source.head.bias.fill_(23.0)
        restored.head.bias.zero_()
    artifact = {
        "scalar_models": [
            {"tau": 0.5, "model_state": deepcopy(restored.state_dict())},
            {"tau": 0.9, "model_state": deepcopy(source.state_dict())},
        ]
    }

    load_pretrained_checkpoint(restored, artifact, tau=0.9)
    assert torch.equal(restored.head.bias, source.head.bias)
    with pytest.raises(ValueError, match="exactly one"):
        load_pretrained_checkpoint(restored, artifact)
