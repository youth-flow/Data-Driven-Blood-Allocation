from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from dat_study.controlled_mdcev_final import (
    DETERMINISTIC_METHODS,
    LEGACY_PREDICTION_IMPORTS,
    P1_METHODS,
    P3_SOURCE,
    _atomic_copy,
    _atomic_numpy,
    _valid_prediction,
    final_paths,
    load_config,
    sha256_file,
    two_way_seed_day_tests,
)


def test_final_method_matrix_and_frozen_mean_pooling():
    config = load_config()

    assert P1_METHODS == (
        "E2E-L",
        "E2E-NN",
        "E2E-Set",
        "wSAA-kNN",
        "wSAA-Kernel",
        "wSAA-RF",
        "PTO-L-Normal",
        "PTO-NN-Normal",
        "PTO-Set-Normal",
        "PTO-L-Lognormal",
        "PTO-NN-Lognormal",
        "PTO-Set-Lognormal",
        "Flat-PTO",
    )
    assert P3_SOURCE == {
        "L0": "P3-L0",
        "L1": "P3-L1",
        "L2": "P3-L2",
        "L3": "E2E-Set",
    }
    assert config["sources"]["selected_pooling"] == "mean"
    assert config["training"]["estimator_seeds"] == [
        20261130,
        20261131,
        20261132,
        20261133,
        20261134,
    ]
    assert config["wsaa"]["neighborhood"]["neighbors"] == 512
    assert config["models"]["flat"]["convolution_draws"] == 16384
    assert "DAT" not in P1_METHODS
    assert "Oracle" not in P1_METHODS


def test_only_semantically_unchanged_pilot_predictions_are_imported():
    assert set(LEGACY_PREDICTION_IMPORTS) == {
        "E2E-L",
        "E2E-NN",
        "wSAA-RF",
        "PTO-L-Normal",
        "PTO-NN-Normal",
        "PTO-L-Lognormal",
        "PTO-NN-Lognormal",
    }
    assert not any("Set" in method for method in LEGACY_PREDICTION_IMPORTS)
    assert {"E2E-L", "wSAA-kNN", "wSAA-Kernel"}.issubset(
        DETERMINISTIC_METHODS
    )


def test_atomic_prediction_and_hashed_copy(tmp_path: Path):
    prediction = np.array([0.5, 1.5, 2.5], dtype=np.float64)
    source = tmp_path / "source.npy"
    destination = tmp_path / "nested" / "destination.npy"
    _atomic_numpy(source, prediction)

    source_hash = sha256_file(source)
    copied_hash = _atomic_copy(source, destination)

    assert copied_hash == source_hash == sha256_file(destination)
    assert _valid_prediction(destination, 3)
    np.testing.assert_array_equal(np.load(destination), prediction.astype(np.float32))


def test_two_way_bootstrap_pairs_seeds_and_days_reproducibly():
    days = 80
    demand = np.linspace(1.0, 10.0, days)
    inventory = np.full(days, 40.0)
    reference = np.stack([demand + offset for offset in (0.0, 0.1, -0.1)])
    candidate = reference + 2.0
    deterministic = np.mean(reference, axis=0, keepdims=True) + 1.0
    predictions = {
        "candidate": candidate,
        "reference": reference,
        "deterministic": deterministic,
    }
    keywords = dict(
        tau=0.9,
        target=40.0,
        replicates=200,
        seed=71,
        chunk_size=20,
    )

    first = two_way_seed_day_tests(
        predictions,
        demand,
        inventory,
        [("candidate", "reference"), ("deterministic", "reference")],
        **keywords,
    )
    second = two_way_seed_day_tests(
        predictions,
        demand,
        inventory,
        [("candidate", "reference"), ("deterministic", "reference")],
        **keywords,
    )

    assert first.equals(second)
    assert set(first["bootstrap_type"]) == {"paired_seed_and_day"}
    assert set(first["seeds"]) == {3}
    assert np.isfinite(first["exact_seed_sign_flip_p"]).all()
    assert np.isfinite(first[["difference", "ci_2.5", "ci_97.5"]]).all().all()


def test_repository_sources_resolve_and_selection_is_confirmed():
    config = load_config()
    paths = final_paths(config)
    selection = json.loads(
        (paths.pooling / "results" / "selection.json").read_text(encoding="utf-8")
    )

    assert paths.data.is_dir()
    assert selection["status"] == "confirmed_by_user"
    assert selection["selected_main"] == "E2E-Set-Mean"
    assert selection["test_split_accessed"] is False
