import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch

import dat_study.baseline_transfer as baseline_transfer
from dat_study.baseline_transfer import SUPPORTED_METHODS, synthetic_checkpoint
from dat_study.io import sha256
from dat_study.real_study import _comparison_spec


def test_only_neural_baselines_receive_full_finetune_transfer():
    for method in SUPPORTED_METHODS:
        assert _comparison_spec(method)["transfer_mode"] == "full_finetune"
    assert "transfer_mode" not in _comparison_spec("L-PTO")
    assert "transfer_mode" not in _comparison_spec("LQR")


def test_synthetic_checkpoint_requires_seed_matched_provenance(tmp_path):
    fit_dir = tmp_path / "synthetic" / "mle-performance" / "fits" / "NN-QR" / "17"
    fit_dir.mkdir(parents=True)
    artifact = fit_dir / "artifact.pt"
    torch.save({"model_state": {"weight": torch.ones(1)}}, artifact)
    record = {
        "complete": True,
        "method": "NN-QR",
        "seed": 17,
        "target_column": "D_mle",
        "artifact_sha256": sha256(artifact),
    }
    (fit_dir / "fit.json").write_text(json.dumps(record), encoding="utf-8")
    config = {"output_root": str(tmp_path)}

    assert synthetic_checkpoint(config, "NN-QR", 17) == artifact
    record["seed"] = 18
    (fit_dir / "fit.json").write_text(json.dumps(record), encoding="utf-8")
    with pytest.raises(ValueError, match="provenance mismatch"):
        synthetic_checkpoint(config, "NN-QR", 17)


def test_synthetic_checkpoint_rejects_nontransfer_method(tmp_path):
    with pytest.raises(ValueError, match="Unsupported"):
        synthetic_checkpoint({"output_root": str(tmp_path)}, "LQR", 1)


def test_full_finetune_can_retain_untouched_epoch_zero(monkeypatch):
    class Features:
        def fit(self, _data):
            return self

        def transform(self, _data, daily):
            return np.ones((len(daily), 1), dtype=np.float32)

    class QuantileModule:
        @staticmethod
        def new_model(_data, _config):
            return torch.nn.Linear(1, 1, bias=False)

        @staticmethod
        def quantile_loss(prediction, target, _config):
            return (prediction[:, 0] - target).square().mean()

        @staticmethod
        @torch.no_grad()
        def predict(model, features, _config):
            model.eval()
            return model(torch.as_tensor(features)).numpy()

    training = SimpleNamespace(daily=pd.DataFrame({"D": [1.0, 1.0]}))
    validation = SimpleNamespace(daily=pd.DataFrame({"D": [0.0]}))
    evaluation = SimpleNamespace(daily=pd.DataFrame({"D": [0.0]}))
    config = {
        "seed": 7,
        "selection_metric": "MeanCost",
        "training": {
            "batch_size": 2,
            "max_steps": 1,
            "learning_rate": 0.1,
            "minimum_lr": 0.1,
            "warmup_steps": 0,
            "weight_decay": 0.0,
            "gradient_clip": 1.0,
        },
    }
    initial = QuantileModule.new_model(None, None)
    with torch.no_grad():
        initial.weight.zero_()

    monkeypatch.setattr(baseline_transfer, "backend", lambda *_args: QuantileModule)
    monkeypatch.setattr(
        baseline_transfer,
        "prepare_fit",
        lambda *_args: (training, evaluation, validation, 1),
    )
    monkeypatch.setattr(baseline_transfer, "PsiFeatures", Features)
    monkeypatch.setattr(baseline_transfer, "device_for", lambda _config: torch.device("cpu"))
    monkeypatch.setattr(
        baseline_transfer,
        "score_prediction",
        lambda prediction, *_args: -float(np.abs(prediction).mean()),
    )

    prediction, model, result = baseline_transfer._fixed_tabular_transfer(
        "NN-QR", None, config, initial.state_dict()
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
    assert torch.equal(model.weight, torch.zeros_like(model.weight))
    np.testing.assert_array_equal(prediction, np.zeros((1, 1)))
