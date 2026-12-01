from __future__ import annotations

import json

import numpy as np
import pandas as pd

from dat_study import six_baselines


class _FakeData:
    identity = "fake-private-fold"

    def __init__(self):
        train_days = pd.date_range("2013-01-01", periods=30)
        test_days = pd.date_range("2020-01-01", periods=20)
        self._frames = {
            "train": pd.DataFrame(
                {"decision_day": train_days, "D": np.linspace(5.0, 19.5, 30), "It": np.full(30, 280.0)}
            ),
            "test": pd.DataFrame(
                {"decision_day": test_days, "D": np.linspace(6.0, 15.5, 20), "It": np.full(20, 280.0)}
            ),
        }

    def daily_split(self, split):
        return self._frames[split].copy()


def _config(tmp_path):
    return {
        "seed": 101,
        "_meta": {"config_hash": "six-hash"},
        "data": {
            "processed_root": str(tmp_path / "private"),
            "fold": "fold",
            "test_start": "2020-01-01",
            "test_end": "2020-01-20",
            "training_protocol": "train_2013_2018_validate_2019_test_2020",
        },
        "decision": {"tau": 0.9, "target_inventory": 280.0},
        "dat": {"seeds": [101, 102]},
        "evaluation": {
            "bootstrap": {"replicates": 20, "block_days": 7, "robustness_block_days": 14}
        },
        "output": {"root": str(tmp_path / "output")},
    }


def test_six_baseline_seed_contract():
    config = {"seed": 7, "dat": {"seeds": [11, 12, 13, 14, 15]}}
    assert six_baselines._method_seeds("LQR", config) == [7]
    assert six_baselines._method_seeds("GBQR", config) == [7]
    assert six_baselines._method_seeds("PTO", config) == [11, 12, 13, 14, 15]
    assert six_baselines._method_seeds("Set-QR", config) == [11, 12, 13, 14, 15]


def test_run_six_baselines_writes_frozen_test_outputs(tmp_path, monkeypatch):
    data = _FakeData()
    config = _config(tmp_path)
    method_offsets = {method: index / 10 for index, method in enumerate(six_baselines.METHODS)}

    monkeypatch.setattr(six_baselines, "FoldData", lambda _path: data)
    monkeypatch.setattr(six_baselines, "_validate_real_fold", lambda _config, _data: None)

    def fake_fit(cell, _config, _data, seed, _smoke):
        base = np.linspace(13.0, 18.0, len(data.daily_split("test")))
        prediction = base + method_offsets[cell["label"]] + (seed % 10) / 100
        return prediction, {"optimizer_steps": 2, "method": cell["label"]}, None

    monkeypatch.setattr(six_baselines, "_fit_cell", fake_fit)
    output = six_baselines.run_six_baselines(config)

    summary = pd.read_csv(output / "summary.csv")
    assert summary.method.tolist() == list(six_baselines.METHODS)
    seeds = summary.set_index("method").seeds.to_dict()
    assert seeds["LQR"] == seeds["GBQR"] == 1
    assert seeds["PTO"] == seeds["Set-PTO"] == seeds["DeepQR"] == seeds["Set-QR"] == 2
    assert (output / "paired_block_bootstrap_7d.csv").is_file()
    assert (output / "paired_block_bootstrap_14d.csv").is_file()
    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["complete"] is True
    assert manifest["primary_reference"] == "Set-QR"
    assert manifest["methods"] == list(six_baselines.METHODS)
    assert manifest["bootstrap"]["block_days"] == [7, 14]
