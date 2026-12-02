from copy import deepcopy
from types import SimpleNamespace

import pandas as pd
import pytest
import torch

import datransformer.trainer as dat_trainer
from datransformer.model import DecisionAwareTransformer
from datransformer.transfer import (
    DEFAULT_LORA_MODULES_TO_SAVE,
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

    spec = inject_lora(
        model,
        DEFAULT_LORA_TARGETS,
        rank=2,
        alpha=4.0,
        modules_to_save=DEFAULT_LORA_MODULES_TO_SAVE,
    )
    after = model(batch)["raw_quantile"].detach()

    assert torch.equal(before, after)
    assert "self_attention.in_proj_weight" in spec.injected_parameters
    assert "cross_attention.out_proj.weight" in spec.injected_parameters
    assert torch.equal(model.head.weight, base_head)
    assert "head.weight" not in spec.injected_parameters
    assert set(spec.modules_to_save) == set(DEFAULT_LORA_MODULES_TO_SAVE)
    assert set(spec.saved_parameters) == {
        "head.weight",
        "head.bias",
        "sa_norm.weight",
        "sa_norm.bias",
        "query_norm.weight",
        "query_norm.bias",
        "memory_norm.weight",
        "memory_norm.bias",
    }
    trainable = {name for name, parameter in model.named_parameters() if parameter.requires_grad}
    assert trainable == {
        name
        for name, _parameter in model.named_parameters()
        if name.endswith("lora_A") or name.endswith("lora_B") or name in spec.saved_parameters
    }
    counts = trainable_parameter_summary(model)
    assert counts["trainable_parameters"] == (
        counts["lora_parameters"] + counts["modules_to_save_parameters"]
    )
    assert 0 < counts["trainable_parameters"] < counts["allocated_parameters"]


def test_adapter_round_trip_reproduces_finetuned_model(tmp_path):
    model, batch = _model(), _batch()
    pristine = deepcopy(model.state_dict())
    inject_lora(
        model,
        ["self_attention.in_proj_weight"],
        rank=2,
        alpha=2.0,
        modules_to_save=DEFAULT_LORA_MODULES_TO_SAVE,
    )
    frozen_attention = model.self_attention.parametrizations.in_proj_weight.original.detach().clone()
    optimizer = torch.optim.Adam(
        list(parameter for parameter in model.parameters() if parameter.requires_grad), lr=0.05
    )

    optimizer.zero_grad()
    model(batch)["raw_quantile"].sum().backward()
    optimizer.step()
    fitted = model(batch)["raw_quantile"].detach()

    assert torch.equal(model.self_attention.parametrizations.in_proj_weight.original, frozen_attention)
    adapter_state = adapter_state_dict(model)
    assert "head.weight" in adapter_state
    assert "head.bias" in adapter_state
    assert "sa_norm.weight" in adapter_state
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


def test_transfer_validation_can_select_untouched_epoch_zero(monkeypatch):
    class ScalarModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.value = torch.nn.Parameter(torch.zeros(()))
            self.ablation = "full"

        def forward(self, batch):
            quantile = self.value.expand(len(batch["demand"]))
            return {"quantile": quantile, "quantiles": quantile[:, None]}

    sample = {
        "order_num": torch.zeros((1, 1)),
        "order_cat": torch.empty((1, 0), dtype=torch.long),
        "day_features": torch.zeros(1),
        "inventory": torch.tensor(1.0),
        "demand": torch.tensor(1.0),
    }
    dataset = SimpleNamespace(samples=[sample], daily=pd.DataFrame({"D": [1.0], "It": [1.0]}))
    config = {
        "seed": 3,
        "taus": [0.9],
        "selection_metric": "MeanCost",
        "constraints": {"enabled": False},
        "training": {
            "device": "cpu",
            "batch_size": 1,
            "max_steps": 1,
            "warmup_steps": 0,
            "learning_rate": 0.1,
            "minimum_lr": 0.1,
            "gradient_clip": 1.0,
            "patience": 2,
            "weight_decay": 0.0,
        },
    }
    monkeypatch.setattr(
        dat_trainer,
        "score_prediction",
        lambda prediction, *_args: -float(abs(prediction).mean()),
    )
    model = ScalarModel()

    result = dat_trainer.fit_daily(
        model,
        "DAT-LoRA",
        dataset,
        None,
        config,
        epochs=1,
        validation=dataset,
        include_initial_validation=True,
    )

    assert result["epochs"] == 0
    assert result["optimizer_steps"] == 1
    assert result["history"][0] == {
        "epoch": 0,
        "optimizer_steps": 0,
        "learning_rate": 0.1,
        "validation_score": 0.0,
        "validation_MeanCost": 0.0,
    }
    assert model.value.item() == 0.0
