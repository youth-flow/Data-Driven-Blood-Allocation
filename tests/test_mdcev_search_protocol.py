import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "explore_mdcev_decision_cost",
    ROOT / "scripts" / "explore_mdcev_decision_cost.py",
)
SEARCH = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(SEARCH)


def _write_contract(path: Path, *, feature_fit_end: str = "2018-12-28") -> None:
    path.mkdir()
    (path / "split_manifest.json").write_text(
        json.dumps(
            {
                "train_start": "2013-01-18",
                "train_end": "2018-12-28",
                "validation_start": "2019-01-01",
                "validation_end": "2019-12-28",
                "test_start": "2020-01-01",
                "test_end": "2020-11-30",
                "evaluation_roles": ["validation", "test"],
                "boundary_separation_days": 3,
            }
        ),
        encoding="utf-8",
    )
    (path / "preprocessing_state.json").write_text(
        json.dumps({"feature_fit_end": feature_fit_end}),
        encoding="utf-8",
    )
    (path / "data_feature_schema.json").write_text(
        json.dumps({"temporal": {"feature_fit_end": feature_fit_end, "fold": "study2019_2020"}}),
        encoding="utf-8",
    )


def test_three_way_contract_accepts_training_only_preprocessing(tmp_path):
    processed = tmp_path / "processed"
    _write_contract(processed)

    SEARCH._validate_three_way_contract(processed, "2018-12-28", "2019-01-01", "2019-12-28")


def test_three_way_contract_rejects_validation_fitted_preprocessing(tmp_path):
    processed = tmp_path / "processed"
    _write_contract(processed, feature_fit_end="2019-12-28")

    with pytest.raises(ValueError, match="fitted only through 2018"):
        SEARCH._validate_three_way_contract(processed, "2018-12-28", "2019-01-01", "2019-12-28")


def test_aggregate_candidate_rows_merge_instead_of_overwrite(tmp_path):
    path = tmp_path / "summary.csv"
    first = [{"candidate": "r0_g32", "MeanCost": 2.9, "rank": 0, "gamma_anchor": 32.0}]
    second = [
        {"candidate": "r0_g32", "MeanCost": 2.8, "rank": 0, "gamma_anchor": 32.0},
        {"candidate": "r1_g16", "MeanCost": 3.0, "rank": 1, "gamma_anchor": 16.0},
    ]

    SEARCH._merge_csv_rows(path, first, key_fields=("candidate",))
    merged = SEARCH._merge_csv_rows(
        path,
        second,
        key_fields=("candidate",),
        sort_key=lambda row: float(row["MeanCost"]),
    )

    assert [row["candidate"] for row in merged] == ["r0_g32", "r1_g16"]
    assert float(merged[0]["MeanCost"]) == 2.8


def test_cached_evaluations_recover_prior_adaptive_rounds(tmp_path):
    evaluations = tmp_path / "evaluations"
    evaluations.mkdir()
    for candidate, draws, cost in (("r0_g32", 512, 2.9), ("r0_g32", 2048, 2.8), ("r1_g16", 2048, 3.0)):
        (evaluations / f"{candidate}_final_{draws}.json").write_text(
            json.dumps(
                {
                    "candidate": candidate,
                    "profile": "final",
                    "draws": draws,
                    "MeanCost": cost,
                    "cache_identity": "contract-a",
                }
            ),
            encoding="utf-8",
        )
    (evaluations / "r2_g16_final_2048.json").write_text(
        json.dumps(
            {
                "candidate": "r2_g16",
                "profile": "final",
                "draws": 2048,
                "MeanCost": 2.7,
                "cache_identity": "contract-b",
            }
        ),
        encoding="utf-8",
    )

    recovered = {
        row["candidate"]: row
        for row in SEARCH._cached_evaluation_rows(tmp_path, "final", "contract-a")
    }

    assert set(recovered) == {"r0_g32", "r1_g16"}
    assert recovered["r0_g32"]["draws"] == 2048
    assert recovered["r0_g32"]["MeanCost"] == 2.8


def test_search_contract_binds_cache_to_validation_experiment(tmp_path):
    output = tmp_path / "search"
    output.mkdir()
    (output / "calibration_2013_2018.json").write_text("{}", encoding="utf-8")
    contract = {
        "calibration_fingerprint": "calibration-a",
        "validation_fingerprint": "validation-a",
        "tau": 0.9,
        "target": 280.0,
        "mc_seed": 17,
    }

    identity = SEARCH._write_or_validate_search_contract(output, contract)

    assert identity == SEARCH._write_or_validate_search_contract(output, contract)
    with pytest.raises(ValueError, match="different validation experiment"):
        SEARCH._write_or_validate_search_contract(output, {**contract, "mc_seed": 18})


def test_screen_selection_requires_converged_candidates():
    rows = [
        {"candidate": "bad", "converged": False, "MeanCost": 1.0},
        {"candidate": "good", "converged": True, "MeanCost": 2.0},
    ]

    assert [row["candidate"] for row in SEARCH._converged_rows(rows, "test")] == ["good"]
    with pytest.raises(RuntimeError, match="No converged MDCEV candidate"):
        SEARCH._converged_rows(rows[:1], "test")


def test_cached_winner_prediction_is_recomputed_for_paired_bootstrap(tmp_path, monkeypatch):
    artifact = tmp_path / "winner.npz"
    artifact.write_bytes(b"fitted-model")
    winner = {
        "candidate": "r0_g64",
        "artifact": str(artifact),
        "artifact_sha256": SEARCH.sha256(artifact),
        "draws": 2048,
        "mc_seed": 31,
    }
    calls = []

    def fake_simulate(calibration, path, daily, orders, **settings):
        calls.append((calibration, path, settings))
        return np.array([10.0, 11.0])

    monkeypatch.setattr(SEARCH, "_simulate_quantiles", fake_simulate)
    predictions = {"SAA": np.array([12.0, 12.0])}
    args = SimpleNamespace(tau=0.9, chunk_paths=256)

    SEARCH._ensure_winner_prediction(
        predictions,
        winner,
        "calibration",
        pd.DataFrame(index=range(2)),
        pd.DataFrame(),
        args,
    )

    np.testing.assert_array_equal(predictions["r0_g64"], np.array([10.0, 11.0]))
    assert calls[0][1] == artifact
    assert calls[0][2] == {"draws": 2048, "tau": 0.9, "chunk_paths": 256, "seed": 31}


def test_search_defaults_cover_the_frozen_adaptive_candidate_space():
    args = SEARCH._parser().parse_args([])

    assert args.ranks == [0, 1, 2, 4, 8]
    assert args.anchors == [2.0, 3.0, 4.0, 4.5, 6.0, 8.0, 12.0, 16.0, 24.0, 32.0, 48.0, 64.0, 128.0]
    assert args.initial_anchor == 4.0
    assert args.screen_draws == 512
    assert args.final_draws == 2048
