from __future__ import annotations

import json

import numpy as np
import pandas as pd
import torch

import dat_study.controlled_mdcev_revision as revision
from dat_study.controlled_mdcev_final import FinalPaths
from dat_study.controlled_mdcev_revision import (
    AGGREGATE_METHOD,
    DAY_METHOD,
    REVISED_P1_METHODS,
    SOURCE_METHOD,
    _merge_revised_tests,
)


def test_revision_uses_clean_three_model_performance_ladder():
    assert REVISED_P1_METHODS[:3] == (DAY_METHOD, AGGREGATE_METHOD, "E2E-Set")
    assert SOURCE_METHOD[AGGREGATE_METHOD] == "E2E-NN"
    assert SOURCE_METHOD[DAY_METHOD] == DAY_METHOD
    assert not any(method.startswith("P3-") for method in REVISED_P1_METHODS)


def test_adding_day_nn_recomputes_one_holm_family():
    old = pd.DataFrame(
        [
            {
                "candidate": "E2E-Set",
                "reference": "E2E-NN",
                "metric": "MeanCost",
                "p_value": 0.01,
                "p_value_holm": 0.02,
            },
            {
                "candidate": "E2E-Set",
                "reference": "E2E-L",
                "metric": "MeanCost",
                "p_value": 0.04,
                "p_value_holm": 0.04,
            },
        ]
    )
    day = pd.DataFrame(
        [
            {
                "candidate": "E2E-Set",
                "reference": DAY_METHOD,
                "metric": "MeanCost",
                "p_value": 0.02,
                "p_value_holm": 0.02,
            }
        ]
    )

    revised = _merge_revised_tests(old, day)

    assert set(revised["reference"]) == {AGGREGATE_METHOD, "E2E-L", DAY_METHOD}
    ordered = revised.sort_values("p_value")
    np.testing.assert_allclose(ordered["p_value_holm"], [0.03, 0.04, 0.04])


def test_day_nn_smoke_train_uses_direct_three_column_input(tmp_path, monkeypatch):
    paths = FinalPaths(
        root=tmp_path / "revision",
        data=tmp_path / "data",
        legacy=tmp_path / "legacy",
        pooling=tmp_path / "pooling",
    )
    paths.results.mkdir(parents=True)
    (paths.results / "complete.json").write_text("{}", encoding="utf-8")
    arrays = {
        "summary": np.asarray(
            [
                [0.1, -0.2, 0.3, 99.0, 98.0, 97.0],
                [-0.4, 0.5, -0.6, 96.0, 95.0, 94.0],
                [0.7, -0.8, 0.9, 93.0, 92.0, 91.0],
                [-1.0, 1.1, -1.2, 90.0, 89.0, 88.0],
            ],
            dtype=np.float32,
        ),
        "demand": np.asarray([0.0, 1.0, 2.0, 3.0], dtype=np.float32),
    }
    config = {
        "_fingerprint": "test-source-fingerprint",
        "decision": {"tau": 0.9},
        "training": {
            "estimator_seeds": [7],
            "device": "cpu",
            "deterministic": True,
            "batch_size": 2,
            "steps": 1,
            "warmup_steps": 0,
            "qr_learning_rate": 1e-3,
            "qr_minimum_lr": 1e-4,
            "pto_learning_rate": 5e-4,
            "pto_minimum_lr": 5e-5,
            "warmup_start_lr": 1e-5,
            "adam_betas": [0.9, 0.999],
            "adam_epsilon": 1e-8,
            "weight_decay": 1e-4,
            "gradient_clip": 1.0,
        },
        "inference": {"prediction_batch_size": 2},
    }
    monkeypatch.setattr(revision, "final_paths", lambda _: paths)
    monkeypatch.setattr(revision, "load_split", lambda _: (arrays, {}))

    revision.run_day_nn(config, device_override="cpu")

    prediction = np.load(paths.predictions / DAY_METHOD / "7.npy")
    checkpoint = torch.load(
        paths.checkpoints / DAY_METHOD / "7.pt",
        map_location="cpu",
        weights_only=False,
    )
    diagnostics = json.loads(
        (paths.diagnostics / "day_nn_revision.json").read_text(encoding="utf-8")
    )
    assert prediction.shape == (4,)
    assert np.isfinite(prediction).all()
    assert checkpoint["input_features"] == ["c", "I", "N_minus"]
    assert checkpoint["parameter_count"] == 1217
    assert diagnostics["complete"] is True
