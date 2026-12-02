from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from dat_study import iid_nine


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
    configs = {}
    for method in iid_nine.METHODS:
        path = tmp_path / f"{method}.yaml"
        path.write_text(f"method: {method}\n", encoding="utf-8")
        configs[method] = str(path)
    return {
        "seed": 101,
        "_meta": {"config_hash": "nine-hash"},
        "data": {
            "processed_root": str(tmp_path / "private"),
            "fold": "fold",
            "train_start": "2013-01-01",
            "train_end": "2018-12-31",
            "test_start": "2020-01-01",
            "test_end": "2020-01-20",
            "training_protocol": "train_2013_2018_validate_2019_test_2020",
        },
        "decision": {"tau": 0.9, "target_inventory": 280.0},
        "dat": {"seeds": [101, 102], "config": configs["DAT"]},
        "evaluation": {"bootstrap": {"replicates": 20, "block_days": 7, "robustness_block_days": 14}},
        "output": {"root": str(tmp_path / "output")},
    }, configs


def test_iid_nine_seed_and_plan_contract():
    config = {"seed": 7, "dat": {"seeds": [11, 12, 13, 14, 15]}}
    for method in ("L-PTO", "GB-PTO", "LQR", "GBQR"):
        assert iid_nine._method_seeds(method, config) == [7]
    for method in ("Deep-PTO", "Set-PTO", "DeepQR", "Set-QR", "DAT"):
        assert iid_nine._method_seeds(method, config) == [11, 12, 13, 14, 15]
    plan = iid_nine._plan(config)
    assert [cell["label"] for cell in plan] == list(iid_nine.METHODS)
    dat = plan[-1]
    assert dat["kind"] == "DAT" and dat["transfer_mode"] == "scratch"


def test_run_iid_nine_writes_frozen_test_outputs(tmp_path, monkeypatch):
    data = _FakeData()
    config, configs = _config(tmp_path)
    method_offsets = {method: index / 10 for index, method in enumerate(iid_nine.METHODS)}

    monkeypatch.setattr(iid_nine, "FoldData", lambda _path: data)
    monkeypatch.setattr(iid_nine, "_validate_real_fold", lambda _config, _data: None)
    monkeypatch.setattr(
        iid_nine,
        "_model_configs",
        lambda _config: {method: Path(path) for method, path in configs.items()},
    )

    def fake_fit(cell, _config, _data, seed, _smoke):
        base = np.linspace(13.0, 18.0, len(data.daily_split("test")))
        prediction = base + method_offsets[cell["label"]] + (seed % 10) / 100
        return prediction, {"optimizer_steps": 2, "method": cell["label"]}, None

    monkeypatch.setattr(iid_nine, "_fit_cell", fake_fit)
    monkeypatch.setattr(iid_nine, "_fit_dat_final_checkpoint", fake_fit)
    output = iid_nine.run_iid_nine(config)

    summary = pd.read_csv(output / "summary.csv")
    assert summary.method.tolist() == list(iid_nine.METHODS)
    seeds = summary.set_index("method").seeds.to_dict()
    assert seeds["L-PTO"] == seeds["GB-PTO"] == seeds["LQR"] == seeds["GBQR"] == 1
    assert seeds["Deep-PTO"] == seeds["Set-PTO"] == seeds["DeepQR"] == seeds["Set-QR"] == seeds["DAT"] == 2
    assert (output / "paired_block_bootstrap_7d.csv").is_file()
    assert (output / "paired_block_bootstrap_14d.csv").is_file()
    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["complete"] is True
    assert manifest["primary_reference"] == "DAT"
    assert manifest["methods"] == list(iid_nine.METHODS)
    assert manifest["hyperparameter_search"] is False
