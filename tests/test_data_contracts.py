from __future__ import annotations

import json

import pandas as pd

from dat_study.data.contracts import (
    AGGREGATE_COLUMNS,
    DAY_COLUMNS,
    PATIENT_COLUMNS,
    SUMMARY_COLUMNS,
)
from dat_study.data.real import export_real_tables, load_real_dataset, sha256


def _write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def _tiny_source(root):
    root.mkdir()
    day_features = [name for name in (*DAY_COLUMNS, *SUMMARY_COLUMNS) if name != "It"]
    rows = []
    for role, date in (
        ("train", "2018-12-28"),
        ("validation", "2019-01-01"),
        ("test", "2020-01-01"),
    ):
        row = {
            "decision_day": date,
            "order_key": f"opaque-{role}",
            "real_demand": 0.5,
            "order_label_observed": True,
            "D": 1.0,
            "It": 20.0,
            "split": role,
            **{name: 0.0 for name in PATIENT_COLUMNS},
            **{name: 0.0 for name in day_features},
        }
        row["n_orders"] = 1.0
        rows.append(row)
    pd.DataFrame(rows).to_csv(root / "data.csv", index=False)
    schema = {
        "schema_version": "morning_t_v1",
        "order_num_cols": list(PATIENT_COLUMNS),
        "order_cat_cols": [],
        "day_feature_cols": day_features,
        "excluded_from_model_inputs": [],
        "private_identifiers_exported": False,
    }
    state = {
        "feature_fit_end": "2018-12-28",
        "numeric_scalers": {
            "order": {name: {"mean": 0.0, "std": 1.0} for name in PATIENT_COLUMNS},
            "day": {name: {"mean": 0.0, "std": 1.0} for name in day_features},
            "inventory": {"It": {"mean": 0.0, "std": 1.0}},
        },
    }
    _write_json(root / "data_feature_schema.json", schema)
    _write_json(root / "preprocessing_state.json", state)
    _write_json(root / "split_manifest.json", {"train_end": "2018-12-28"})
    _write_json(root / "data_summary.json", {"private_identifiers_exported": False})
    artifacts = {path.name: sha256(path) for path in root.iterdir() if path.is_file() and path.name != "manifest.json"}
    _write_json(
        root / "manifest.json",
        {"complete": True, "identity": {"fixture": True}, "artifacts": artifacts},
    )


def test_final_feature_dimensions_are_frozen():
    assert len(PATIENT_COLUMNS) == 17
    assert len(DAY_COLUMNS) == 15
    assert len(SUMMARY_COLUMNS) == 8
    assert len(AGGREGATE_COLUMNS) == 23


def test_export_and_load_three_table_contract(tmp_path):
    source = tmp_path / "source"
    output = tmp_path / "real"
    _tiny_source(source)
    export_real_tables(source, output, chunk_rows=2)
    data = load_real_dataset(output)
    assert data.train.day.shape == (1, 15)
    assert data.test_2019.aggregate.shape == (1, 23)
    assert data.stress_2020.patients.shape == (1, 1, 17)
    assert data.test is data.test_2019
    assert data.train.demand_new.tolist() == [0.5]
    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["private_identifiers_exported"] is False
    assert {entry["rows"] for entry in manifest["tables"].values()} == {1}
