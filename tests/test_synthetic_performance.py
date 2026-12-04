import json

import pytest
import pandas as pd

import dat_study.synthetic_performance as synthetic_performance
from dat_study.synthetic_performance import (
    LEARNING_METHODS,
    MAIN_PRETRAIN_METHODS,
    _active_learning_methods,
    _upgradeable_evaluation_plan,
    _upgradeable_partial_plan,
)


def test_optional_skip_preserves_order_and_dat_reference():
    active = _active_learning_methods(("LQR",))

    assert active == tuple(method for method in LEARNING_METHODS if method != "LQR")
    assert "DAT" in active
    with pytest.raises(ValueError, match="cannot be skipped"):
        _active_learning_methods(("DAT",))


def test_interrupted_plan_can_upgrade_linear_qr_to_five_seeds():
    current = {
        "protocol_version": "v1",
        "seeds": {"L-PTO": [1], "LQR": [1, 2, 3, 4, 5], "DAT": [1, 2, 3, 4, 5]},
        "plan_fingerprint": "new",
    }
    previous = {
        "protocol_version": "v1",
        "seeds": {"L-PTO": [1], "LQR": [1], "DAT": [1, 2, 3, 4, 5]},
        "plan_fingerprint": "old",
    }

    assert _upgradeable_partial_plan(previous, current)
    previous["seeds"]["L-PTO"] = [2]
    assert not _upgradeable_partial_plan(previous, current)
    previous["seeds"]["L-PTO"] = [1]
    previous["protocol_version"] = "other"
    assert not _upgradeable_partial_plan(previous, current)


def test_completed_plan_can_upgrade_only_the_perfect_foresight_evaluation_contract():
    current = {
        "protocol_version": "v1",
        "evaluation_contract": "perfect_foresight_normalized_p_v1",
        "methods": ["SAA", "DAT", "Oracle", "PerfectForesight"],
        "seeds": {"DAT": [1, 2]},
        "plan_fingerprint": "new",
    }
    previous = {
        "protocol_version": "v1",
        "methods": ["SAA", "DAT", "Oracle"],
        "seeds": {"DAT": [1, 2]},
        "plan_fingerprint": "old",
    }

    assert _upgradeable_evaluation_plan(previous, current)
    previous["seeds"] = {"DAT": [2, 3]}
    assert not _upgradeable_evaluation_plan(previous, current)


def test_h_main_pretraining_runs_only_five_neural_methods_and_resumes(monkeypatch, tmp_path):
    synthetic = tmp_path / "synthetic-fold"
    synthetic.mkdir()
    (synthetic / "generation.json").write_text("{}", encoding="utf-8")

    class FakeData:
        identity = "h-fold"
        directory = synthetic

        @staticmethod
        def daily_split(_role):
            return pd.DataFrame({"D": [1.0]})

    config = {
        "_meta": {"config_hash": "h-config"},
        "output": {"root": str(tmp_path / "smoke")},
        "ec_mope_pretraining": {
            "primary_variant": "EC-MoPE-H",
            "synthetic_root": str(synthetic),
        },
        "dat": {
            "pretraining": {"steps": 4096, "batch_size": 512},
            "seeds": [11, 12, 13, 14, 15],
        },
    }
    fitted = []
    monkeypatch.setattr(synthetic_performance, "FoldData", lambda _path: FakeData())
    monkeypatch.setattr(synthetic_performance, "_validate_fold", lambda *_args: None)
    monkeypatch.setattr(
        synthetic_performance,
        "_fit_one",
        lambda method, seed, *_args, **_kwargs: fitted.append((method, seed)),
    )

    output = synthetic_performance.run_ec_mope_h_pretraining(config, smoke=True)
    assert [method for method, _seed in fitted] == [
        method for method in MAIN_PRETRAIN_METHODS for _seed in range(5)
    ]
    assert {seed for _method, seed in fitted} == {11, 12, 13, 14, 15}
    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["complete"] is True
    assert manifest["methods"] == list(MAIN_PRETRAIN_METHODS)
    assert "synthetic_metrics" in manifest["omitted_as_redundant"]

    synthetic_performance.run_ec_mope_h_pretraining(config, smoke=True)
    assert len(fitted) == len(MAIN_PRETRAIN_METHODS) * 5
