from __future__ import annotations

import copy

import numpy as np
import pandas as pd

import dat_study.real_deepsets_final as final
from dat_study.real_deepsets_data import RealExperimentArrays, RealSplitArrays
from dat_study.real_deepsets_wsaa import fit_predict_neighborhood_wsaa


EXPECTED_P1 = (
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


def _split(days: int, patients: int, seed: int) -> RealSplitArrays:
    rng = np.random.default_rng(seed)
    mask = np.ones((days, patients), dtype=bool)
    labels = rng.uniform(0.0, 2.0, size=(days, patients)).astype(np.float32)
    demand_existing = labels.sum(axis=1, dtype=np.float32)
    demand_new = rng.uniform(0.0, 3.0, size=days).astype(np.float32)
    return RealSplitArrays(
        dates=np.arange(days).astype("datetime64[D]"),
        x=rng.normal(size=(days, 15)).astype(np.float32),
        summaries=rng.normal(size=(days, 8)).astype(np.float32),
        x_tilde=rng.normal(size=(days, 23)).astype(np.float32),
        patient_tokens=rng.normal(size=(days, patients, 17)).astype(np.float32),
        patient_mask=mask,
        patient_labels=labels,
        patient_label_observed=mask.copy(),
        demand=demand_existing + demand_new,
        demand_existing=demand_existing,
        demand_new=demand_new,
        inventory=np.full(days, 280.0, dtype=np.float32),
    )


def _arrays() -> RealExperimentArrays:
    return RealExperimentArrays(
        train=_split(80, 4, 1),
        test=_split(12, 5, 2),
        data_identity="unit-test-data",
        processed_root="read-only-test-root",
        source_test_role="validation",
        feature_fit_end="2018-12-28",
    )


def test_frozen_config_and_method_names():
    config = final.load_config()
    assert final.P1_METHODS == EXPECTED_P1
    assert final.P3_METHODS == ("P3-L0", "P3-L1", "P3-L2", "E2E-Set")
    assert config["training"]["batch_size"] == 64
    assert config["training"]["steps"] == 800
    assert config["training"]["warmup_steps"] == 50
    assert len(config["training"]["estimator_seeds"]) == 5
    assert config["models"]["pooling"] == "mean"
    assert config["decision"] == {"tau": 0.9, "target_inventory": 280.0}
    assert config["wsaa"]["rf"]["min_samples_leaf"] == 24
    assert config["wsaa"]["rf"]["min_samples_split"] == 48


def test_smoke_configuration_is_independent_and_does_not_mutate_formal(tmp_path):
    formal = final.load_config()
    formal["output_root"] = str(tmp_path / "formal")
    snapshot = copy.deepcopy(formal)
    smoke = final._smoke_config(formal)
    assert formal == snapshot
    assert smoke["output_root"] != formal["output_root"]
    assert smoke["training"]["steps"] == 2
    assert smoke["training"]["estimator_seeds"] == [20261130]
    assert smoke["training"]["device"] == "cpu"
    assert smoke["inference"]["bootstrap_replicates"] == 100


def test_circular_block_indices_preserve_contiguous_days_inside_blocks():
    indices = final._block_indices(days=19, block=7, replicates=13, seed=91)
    assert indices.shape == (13, 19)
    assert np.all((indices >= 0) & (indices < 19))
    for start in (0, 7, 14):
        stop = min(start + 7, 19)
        if stop - start > 1:
            assert np.all(np.diff(indices[:, start:stop], axis=1) % 19 == 1)


def test_linear_estimators_return_finite_aligned_quantiles():
    rng = np.random.default_rng(9)
    train = rng.normal(size=(80, 3))
    target = np.maximum(0.0, 10.0 + 2.0 * train[:, 0] - train[:, 1])
    query = rng.normal(size=(7, 3))
    direct, model = final._fit_linear_quantile(train, target, query, 0.9)
    normal, coefficient, sigma = final._fit_linear_pto(train, target, query, 0.9, "normal")
    lognormal, _, log_sigma = final._fit_linear_pto(train, target, query, 0.9, "lognormal")
    assert direct.shape == normal.shape == lognormal.shape == (7,)
    assert np.isfinite(direct).all() and np.isfinite(normal).all() and np.isfinite(lognormal).all()
    assert model.n_iter_ >= 0 and coefficient.shape == (4,)
    assert sigma > 0 and log_sigma > 0


def test_neighborhood_wsaa_shares_one_lookup_and_returns_training_support():
    rng = np.random.default_rng(12)
    train = rng.normal(size=(100, 23))
    demand = np.arange(100, dtype=float)
    query = rng.normal(size=(9, 23))
    predictions, diagnostics = fit_predict_neighborhood_wsaa(
        train, demand, query, tau=0.9, k=10, query_batch_size=4, n_jobs=1
    )
    assert set(predictions) == {"knn", "kernel"}
    assert predictions["knn"].shape == predictions["kernel"].shape == (9,)
    assert np.isin(predictions["knn"], demand).all()
    assert np.isin(predictions["kernel"], demand).all()
    assert diagnostics["shared_neighbor_search"] is True
    assert diagnostics["dimensions"] == 23


def test_evaluate_metadata_selects_only_implementable_methods(tmp_path, monkeypatch):
    config = final.load_config()
    config["output_root"] = str(tmp_path)
    arrays = _arrays()

    def fake_panel(_config, _arrays, *, panel, methods, comparisons):
        del _config, _arrays, comparisons
        return pd.DataFrame(
            {
                "method": [*methods, "SAA", "PerfectForesight"],
                "MeanCost": [10.0 + i for i in range(len(methods))] + [20.0, 0.0],
            }
        )

    monkeypatch.setattr(final, "_evaluate_panel", fake_panel)
    complete = final.run_evaluate(config, arrays)
    assert complete["p1_winner"] == final.P1_METHODS[0]
    assert complete["p3_best"] == final.P3_METHODS[0]
    assert complete["p1_winner"] != "PerfectForesight"
    assert complete["p3_best"] != "PerfectForesight"


def test_prepare_and_status_write_only_the_selected_output_root(tmp_path, monkeypatch):
    config = final.load_config()
    config["output_root"] = str(tmp_path / "formal")
    arrays = _arrays()
    plan = final.run_prepare(config, arrays)
    assert plan["rows"] == {
        "train_days": 80,
        "test_days": 12,
        "train_patients": 320,
        "test_patients": 60,
    }
    assert (tmp_path / "formal" / "plan.json").exists()
    monkeypatch.setattr(final, "_load_data", lambda _config: arrays)
    status = final._status(config)
    assert status["plan"] is True
    assert status["predictions"] == {"valid": 0, "expected": 60}
    assert not any(status["results"].values())

