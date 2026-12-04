import json

import pandas as pd
import pytest

from dat_study.data import DailySets, FoldData, TestWindowView as _TestWindowView
from dat_study.io import sha256


def _write_json(path, value):
    path.write_text(json.dumps(value), encoding="utf-8")


def _three_way_fold(path):
    path.mkdir()
    schema = {
        "schema_version": "morning_t_v1",
        "order_num_cols": ["patient_feature"],
        "order_cat_cols": [],
        "day_feature_cols": ["day_feature"],
        "excluded_from_model_inputs": [],
        "information_groups": {
            "day_context": ["day_feature"],
            "day_basic": [],
            "day_clinical": [],
            "order_basic_num": ["patient_feature"],
            "order_basic_cat": [],
        },
    }
    split = {
        "train_start": "2013-01-18",
        "train_end": "2018-12-28",
        "validation_start": "2019-01-01",
        "validation_end": "2019-12-28",
        "test_start": "2020-01-01",
        "test_end": "2020-11-30",
        "evaluation_roles": ["validation", "test"],
        "boundary_separation_days": 3,
        "split_key": "target_day",
    }
    state = {
        "feature_fit_end": "2018-12-28",
        "numeric_scalers": {
            "order": {"patient_feature": {"mean": 0.0, "std": 1.0}},
            "day": {"day_feature": {"mean": 0.0, "std": 1.0}},
            "inventory": {"It": {"mean": 100.0, "std": 10.0}},
        },
    }
    decision_days = pd.to_datetime(["2018-12-28", "2019-01-01", "2019-12-29", "2020-01-01"])
    daily = pd.DataFrame(
        {
            "decision_day": decision_days,
            "target_day": decision_days,
            "snapshot_day": decision_days - pd.Timedelta(days=1),
            "information_cutoff": decision_days,
            "D": [1.0, 2.0, 0.0, 3.0],
            "It": [100.0, 101.0, 102.0, 103.0],
            "n_orders": [1, 1, 0, 1],
            "day_feature": [0.0, 1.0, 2.0, 3.0],
            "split": ["train", "validation", "gap", "test"],
            "supervised_eligible": [True, True, False, True],
            "demand_observed": [True, True, True, True],
            "inventory_observed": [True, True, True, True],
        }
    )
    orders = pd.DataFrame(
        {
            "decision_day": decision_days[[0, 1, 3]],
            "order_key": ["train", "validation", "test"],
            "real_demand": [1.0, 2.0, 3.0],
            "order_label_observed": [True, True, True],
            "patient_feature": [0.0, 1.0, 2.0],
        }
    )
    _write_json(path / "data_feature_schema.json", schema)
    _write_json(path / "split_manifest.json", split)
    _write_json(path / "preprocessing_state.json", state)
    daily.to_csv(path / "daily_features.csv", index=False)
    orders.to_csv(path / "data.csv", index=False)
    artifacts = {
        file.name: sha256(file)
        for file in path.iterdir()
        if file.is_file() and file.name != "manifest.json"
    }
    _write_json(path / "manifest.json", {"complete": True, "artifacts": artifacts})
    return path


def test_three_way_fold_exposes_validation_and_test_without_changing_eval_alias(tmp_path):
    data = FoldData(_three_way_fold(tmp_path / "fold"))

    assert data.evaluation_roles == ("validation", "test")
    assert data.eval_role == "test"
    assert data.daily_split("train").decision_day.dt.strftime("%Y-%m-%d").tolist() == ["2018-12-28"]
    assert data.daily_split("validation").decision_day.dt.strftime("%Y-%m-%d").tolist() == ["2019-01-01"]
    assert data.daily_split("val").decision_day.equals(data.daily_split("validation").decision_day)
    assert data.daily_split("test").decision_day.dt.strftime("%Y-%m-%d").tolist() == ["2020-01-01"]
    assert data.daily_split("eval").decision_day.equals(data.daily_split("test").decision_day)
    assert data.order_split("validation").order_key.tolist() == ["validation"]
    assert DailySets(data, "validation")[0]["demand"].item() == 2.0
    with pytest.raises(ValueError, match="Split must be one of"):
        data.daily_split("future")

    audit = data.audit_summary()
    assert audit["train_days"] == 1
    assert audit["validation_days"] == 1
    assert audit["test_days"] == 1
    assert audit["evaluation_days"] == 1


def test_three_way_fold_rejects_overlapping_temporal_boundaries(tmp_path):
    folder = _three_way_fold(tmp_path / "fold")
    split_path = folder / "split_manifest.json"
    split = json.loads(split_path.read_text(encoding="utf-8"))
    split["test_start"] = "2019-12-01"
    _write_json(split_path, split)
    manifest_path = folder / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["artifacts"]["split_manifest.json"] = sha256(split_path)
    _write_json(manifest_path, manifest)

    with pytest.raises(ValueError, match="strictly time ordered"):
        FoldData(folder)


def test_test_window_view_exposes_2019_only_and_hides_2020(tmp_path):
    source = FoldData(_three_way_fold(tmp_path / "fold"))
    data = _TestWindowView(source, "validation", "2019-01-01", "2019-01-01")

    assert data.evaluation_roles == ("test",)
    assert data.eval_role == "test"
    assert data.daily_split("test").decision_day.dt.strftime("%Y-%m-%d").tolist() == ["2019-01-01"]
    assert data.daily_split("eval").decision_day.equals(data.daily_split("test").decision_day)
    assert data.order_split("test").order_key.tolist() == ["validation"]
    assert not data.daily.decision_day.dt.year.eq(2020).any()
    with pytest.raises(ValueError, match="only train and test"):
        data.daily_split("validation")
