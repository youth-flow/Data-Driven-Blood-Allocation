from types import SimpleNamespace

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
