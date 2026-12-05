from __future__ import annotations

from pathlib import Path

import numpy as np
import yaml

from dat_study.data import load_synthetic_dataset
from dat_study.experiments.synthetic import (
    LEARNED_METHODS,
    REPORT_METHODS,
    build_plan,
    load_config,
    prediction_path,
    run_evaluate,
    run_generate,
    status,
)
from dat_study.io import save_numpy


ROOT = Path(__file__).parents[1]


def _temporary_config(tmp_path: Path) -> Path:
    value = yaml.safe_load((ROOT / "configs" / "synthetic.yaml").read_text(encoding="utf-8"))
    value["data_root"] = str(tmp_path / "data")
    value["output_root"] = str(tmp_path / "output")
    target = tmp_path / "synthetic.yaml"
    target.write_text(yaml.safe_dump(value, sort_keys=False), encoding="utf-8")
    return target


def test_formal_plan_is_exactly_twenty_rows_and_sixty_six_predictions():
    config = load_config(ROOT / "configs" / "synthetic.yaml")
    plan = build_plan(config)
    assert tuple(plan["report_methods"]) == REPORT_METHODS
    assert len(plan["learned_methods"]) == 18
    assert len(plan["report_methods"]) == 20
    assert plan["prediction_files"] == 66


def test_smoke_generate_evaluate_and_status_are_self_contained(tmp_path):
    config = load_config(_temporary_config(tmp_path), smoke=True)
    manifest = run_generate(config)
    assert manifest["complete"] is True
    assert [row["days"] for row in manifest["splits"]] == [256, 64, 96]

    data = load_synthetic_dataset(config["data_root"])
    base = np.asarray(data.test["demand"], dtype=np.float64)
    for method_index, method in enumerate(LEARNED_METHODS):
        for seed in (None,) if method.startswith(("E2E-L-", "PTO-L-")) else config["training"]["estimator_seeds"]:
            prediction = np.maximum(base + 0.01 * (method_index + 1), 0.0)
            save_numpy(prediction_path(config, method, seed), prediction)

    complete = run_evaluate(config, dataset=data)
    assert complete["rows"] == 20
    assert complete["prediction_files"] == 18
    assert complete["saa_p"] == 0.0
    assert complete["perfect_p"] == 1.0
    current = status(config)
    assert current["valid_prediction_files"] == 18
    assert current["predictions_complete"] is True
    assert current["evaluation_complete"] is True
