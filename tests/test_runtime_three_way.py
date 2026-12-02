from types import SimpleNamespace

import numpy as np
import pandas as pd

import dat_study.runtime as runtime


class _RecordedSet:
    def __init__(self, data, split):
        self.data = data
        self.split = split


def _config():
    return {"seed": 11, "training": {"threads": 1, "epochs": 7}}


def test_prepare_fit_keeps_validation_and_test_separate(monkeypatch):
    monkeypatch.setattr(runtime, "DailySets", _RecordedSet)
    data = SimpleNamespace(eval_role="test", evaluation_roles=("validation", "test"))

    training, evaluation, validation, epochs = runtime.prepare_fit(data, _config())

    assert training.split == "train"
    assert validation.split == "validation"
    assert evaluation.split == "test"
    assert validation is not evaluation
    assert epochs == 7


def test_prepare_fit_preserves_legacy_single_evaluation_fold(monkeypatch):
    monkeypatch.setattr(runtime, "DailySets", _RecordedSet)

    legacy_test = SimpleNamespace(eval_role="test")
    _, evaluation, validation, _ = runtime.prepare_fit(legacy_test, _config())
    assert evaluation.split == "test"
    assert validation is None

    legacy_validation = SimpleNamespace(eval_role="validation")
    _, evaluation, validation, _ = runtime.prepare_fit(legacy_validation, _config())
    assert evaluation.split == "eval"
    assert validation is evaluation


def test_score_prediction_can_select_exact_mean_operational_cost():
    validation = SimpleNamespace(
        daily=pd.DataFrame({"D": [10.0, 20.0], "It": [275.0, 285.0]})
    )
    training = pd.DataFrame({"D": [8.0, 12.0, 16.0, 20.0]})
    data = SimpleNamespace(daily_split=lambda split: training if split == "train" else None)
    config = {
        "selection_metric": "MeanCost",
        "taus": [0.9],
        "targets": [280.0],
    }

    exact = runtime.score_prediction(np.array([[10.0], [20.0]]), validation, data, config)
    biased = runtime.score_prediction(np.array([[5.0], [15.0]]), validation, data, config)

    assert exact == 0.0
    assert biased < exact
