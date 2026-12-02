import numpy as np
import pandas as pd
import torch

from dat_study.synthetic_linear_qr import (
    LinearQuantile,
    fit_predict,
    pinball_loss,
    predict_artifact,
)


class _ToyFold:
    schema = {"schema_version": "synthetic_ec_mope_v1"}
    order_num_cols = [f"a{index}" for index in range(17)]
    day_cols = [f"x{index}" for index in range(22)]

    def __init__(self):
        rng = np.random.default_rng(7)
        columns = [*self.day_cols, "It"]
        values = rng.normal(size=(40, 23))
        demand = np.round(np.maximum(8.0 + 2.5 * values[:, 0] - values[:, 1], 0.0) * 2.0) / 2.0
        frame = pd.DataFrame(values, columns=columns)
        frame.insert(0, "decision_day", np.arange(40))
        frame["D"] = demand
        self.train = frame.iloc[:32].reset_index(drop=True)
        self.evaluation = frame.iloc[32:].reset_index(drop=True)

    def daily_split(self, split):
        return self.train if split == "train" else self.evaluation

    def context(self, daily):
        return daily[[*self.day_cols, "It"]].to_numpy(np.float32)


def _config(seed=19):
    return {
        "seed": seed,
        "taus": [0.9],
        "training": {
            "epochs": 1,
            "max_steps": 4,
            "batch_size": 8,
            "learning_rate": 0.01,
            "minimum_lr": 0.001,
            "warmup_steps": 1,
            "warmup_start_lr": 0.0001,
            "weight_decay": 0.0001,
            "gradient_clip": 1.0,
            "device": "cpu",
            "threads": 1,
        },
    }


def test_linear_quantile_has_no_hidden_parameters_and_finite_loss():
    model = LinearQuantile(23, 9.0)
    assert sum(parameter.numel() for parameter in model.parameters()) == 24
    prediction = model(torch.randn(6, 23))
    loss = pinball_loss(prediction, torch.linspace(4.0, 14.0, 6), 0.9)
    assert prediction.shape == (6, 1)
    assert torch.isfinite(loss)


def test_synthetic_lqr_fixed_budget_is_replayable_and_deterministic():
    data, config = _ToyFold(), _config()
    prediction, result, artifact = fit_predict(data, config)
    replay = predict_artifact(artifact, data, config)
    second, second_result, _second_artifact = fit_predict(data, config)

    assert prediction.shape == (8, 1)
    assert np.isfinite(prediction).all()
    np.testing.assert_allclose(replay, prediction, rtol=0.0, atol=0.0)
    np.testing.assert_allclose(second, prediction, rtol=0.0, atol=0.0)
    assert result["training_mode"] == "mini_batch_adamw"
    assert result["optimizer_steps"] == second_result["optimizer_steps"] == 4
    assert result["epochs"] == 1
