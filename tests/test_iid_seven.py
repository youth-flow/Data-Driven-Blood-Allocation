from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from dat_study import iid_seven


class _FakeData:
    identity = "fake-private-fold"

    def __init__(self):
        train_days = pd.date_range("2013-01-01", periods=30)
        validation_days = pd.date_range("2019-01-01", periods=18)
        test_days = pd.date_range("2020-01-01", periods=20)
        self._frames = {
            "train": pd.DataFrame(
                {"decision_day": train_days, "D": np.linspace(5.0, 19.5, 30), "It": np.full(30, 280.0)}
            ),
            "validation": pd.DataFrame(
                {
                    "decision_day": validation_days,
                    "D": np.linspace(6.0, 14.5, 18),
                    "It": np.full(18, 280.0),
                }
            ),
            "test": pd.DataFrame(
                {"decision_day": test_days, "D": np.linspace(6.0, 15.5, 20), "It": np.full(20, 280.0)}
            ),
        }

    def daily_split(self, split):
        return self._frames[split].copy()


def _config(tmp_path):
    configs = {}
    for method in iid_seven.METHODS:
        path = tmp_path / f"{method}.yaml"
        path.write_text(f"method: {method}\n", encoding="utf-8")
        configs[method] = str(path)
    return {
        "seed": 101,
        "_meta": {"config_hash": "seven-hash"},
        "data": {
            "processed_root": str(tmp_path / "private"),
            "fold": "fold",
            "train_start": "2013-01-01",
            "train_end": "2018-12-31",
            "validation_start": "2019-01-01",
            "validation_end": "2019-01-18",
            "test_start": "2020-01-01",
            "test_end": "2020-01-20",
            "training_protocol": "train_2013_2018_validate_2019_test_2020",
        },
        "decision": {"tau": 0.9, "target_inventory": 280.0},
        "dat": {"seeds": [101, 102], "config": configs["DAT"]},
        "mech": {
            "seed": 303,
            "conditional_draws": 2048,
            "conditional_chunk_paths": 256,
            "calibration_artifact": str(tmp_path / "calibration.json"),
            "mdcev_artifact": str(tmp_path / "mdcev.npz"),
        },
        "evaluation": {"bootstrap": {"replicates": 20, "block_days": 7, "robustness_block_days": 14}},
        "output": {"root": str(tmp_path / "output")},
    }, configs


def test_iid_seven_seed_and_plan_contract():
    config = {"seed": 7, "dat": {"seeds": [11, 12, 13, 14, 15]}, "mech": {"seed": 23}}
    for method in ("L-PTO", "LQR"):
        assert iid_seven._method_seeds(method, config) == [7]
    for method in ("NN-PTO", "Set-PTO", "NN-QR", "Set-QR", "DAT"):
        assert iid_seven._method_seeds(method, config) == [11, 12, 13, 14, 15]
    assert iid_seven._method_seeds("MDCEV-PTO", config) == [23]
    plan = iid_seven._plan(config)
    assert [cell["label"] for cell in plan] == list(iid_seven.METHODS)
    dat = next(cell for cell in plan if cell["label"] == "DAT")
    assert dat["kind"] == "DAT" and dat["transfer_mode"] == "scratch"
    assert plan[-1]["kind"] == "structural_baseline"


def test_run_iid_seven_writes_validation_and_test_outputs(tmp_path, monkeypatch):
    data = _FakeData()
    config, configs = _config(tmp_path)
    method_offsets = {method: index / 10 for index, method in enumerate(iid_seven.METHODS)}

    monkeypatch.setattr(iid_seven, "FoldData", lambda _path: data)
    monkeypatch.setattr(iid_seven, "_validate_real_fold", lambda _config, _data: None)
    monkeypatch.setattr(
        iid_seven,
        "_model_configs",
        lambda _config: {method: Path(path) for method, path in configs.items()},
    )

    def fake_fit(cell, _config, _data, seed, _smoke):
        base = np.linspace(13.0, 18.0, len(data.daily_split("test")))
        prediction = base + method_offsets[cell["label"]] + (seed % 10) / 100
        artifact = {"method": cell["label"], "seed": seed}
        return prediction, {"optimizer_steps": 2, "method": cell["label"]}, artifact

    def fake_replay(cell, _artifact, _config, _data, seed, _smoke, role):
        base = np.linspace(12.0, 16.0, len(data.daily_split(role)))
        return base + method_offsets[cell["label"]] + (seed % 10) / 100

    monkeypatch.setattr(iid_seven, "_fit_cell", fake_fit)
    monkeypatch.setattr(iid_seven, "_fit_dat_final_checkpoint", fake_fit)
    monkeypatch.setattr(iid_seven, "_artifact_prediction", fake_replay)
    monkeypatch.setattr(
        iid_seven,
        "_mdcev_predictions",
        lambda _config, _data, _smoke: (
            {
                "validation": np.full((1, 18), 14.0),
                "test": np.full((1, 20), 15.0),
            },
            {"reused_test_mdcev": True},
        ),
    )
    monkeypatch.setattr(iid_seven, "_mdcev_provenance", lambda _config: {"mdcev_rank": 0})
    output = iid_seven.run_iid_seven(config)

    for role, days in (("validation", 18), ("test", 20)):
        summary = pd.read_csv(output / f"{role}_summary.csv")
        assert summary.method.tolist() == list(iid_seven.METHODS)
        expected_roles = {role, "validation_selection"} if role == "validation" else {role}
        assert set(summary.evaluation_role) == expected_roles
        assert summary.evaluation_days.eq(days).all()
        seeds = summary.set_index("method").seeds.to_dict()
        assert seeds["L-PTO"] == seeds["LQR"] == 1
        assert seeds["NN-PTO"] == seeds["Set-PTO"] == seeds["NN-QR"] == seeds["Set-QR"] == seeds["DAT"] == 2
        assert seeds["MDCEV-PTO"] == 1
        daily_path = output / f"{role}_daily_quantiles.csv"
        assert "MDCEV-PTO__seed_303" in pd.read_csv(daily_path, nrows=1).columns
        bootstrap_path = output / f"{role}_paired_block_bootstrap_7d.csv"
        assert len(pd.read_csv(bootstrap_path)) == (len(iid_seven.METHODS) - 1) * 5
        assert (output / f"{role}_paired_block_bootstrap_14d.csv").is_file()
    assert not (output / "summary.csv").exists()
    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["complete"] is True
    assert manifest["protocol_version"] == iid_seven.PROTOCOL_VERSION
    assert manifest["primary_reference"] == "DAT"
    assert manifest["methods"] == list(iid_seven.METHODS)
    assert manifest["evaluation_roles"] == ["validation", "test"]
    assert manifest["learning_method_hyperparameter_search"] is False
    assert manifest["learning_methods"] == list(iid_seven.LEARNING_METHODS)
    assert manifest["structural_baselines"] == ["MDCEV-PTO"]
