from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

import dat_study.real_study as real_study
from dat_study.evaluation import circular_moving_block_indices, paired_moving_block_bootstrap
from dat_study.new_study_config import load_new_study_config
from dat_study.real_study import experiment_plan


ROOT = Path(__file__).resolve().parents[1]


def test_frozen_p1_p2_p3_plans_are_executable():
    config = load_new_study_config(ROOT / "configs" / "new_study.yaml", repo_root=ROOT)
    p1 = experiment_plan(config, "comparison")
    p2 = experiment_plan(config, "ablation")
    p3 = experiment_plan(config, "information")
    assert [cell["label"] for cell in p1] == config["groups"]["comparison"]
    assert next(cell for cell in p1 if cell["label"] == "DAT")["transfer_mode"] == "lora"
    assert next(cell for cell in p1 if cell["label"] == "MDCEV-PTO")["kind"] == "MDCEV-PTO"
    assert next(cell for cell in p1 if cell["label"] == "DeepSets-ETO")["backend"] == "Set-ETO"
    assert next(cell for cell in p2 if cell["label"] == "DAT")["transfer_mode"] == "lora"
    assert next(cell for cell in p2 if cell["label"] == "No-State-Patient")["ablation"] == "no_day_query"
    assert [(cell["label"], cell["information"]) for cell in p3] == [(f"L{i}", f"L{i}") for i in range(4)]


def test_real_study_provenance_requires_linear_outside_and_inventory_free_phi(monkeypatch, tmp_path):
    artifact = tmp_path / "mdcev.npz"
    artifact.write_bytes(b"test artifact")
    config = {
        "mech": {
            "mdcev_artifact": str(artifact),
            "gamma_intercept_mode": "fixed_empirical_anchor",
            "gamma_intercept_source": "train_positive_allocation_quantile",
            "gamma_intercept_anchor": 4.0,
            "gamma_anchor_quantile": 0.9,
            "error_scale": "estimated_mle",
            "day_shock": "normal_estimated_mle",
            "outside_good": "linear",
            "inventory_enters_phi": False,
            "phi_day_dim": 22,
            "hospital_target_inventory": None,
            "patient_allocation_cap": None,
            "gauss_hermite_nodes": 61,
            "quadrature_check_nodes": 101,
        }
    }
    fitted = SimpleNamespace(
        selected_rank=2,
        phi_day_dimension=22,
        inventory_enters_phi=False,
        outside_good="linear",
        gamma_intercept_mode="fixed_empirical_anchor",
        gamma_intercept_anchor=4.0,
        gumbel_scale_mode="estimated_mle",
        gumbel_scale=0.31,
        day_shock_scale_mode="normal_estimated_mle",
        day_shock_scale=0.3,
        calibration_fingerprint="calibration",
    )
    monkeypatch.setattr("axid_synthetic.linear_mdcev.LinearMDCEVFit.load", lambda _: fitted)

    provenance = real_study._mdcev_provenance(config)
    assert provenance["phi_day_dimension"] == 22
    assert provenance["inventory_enters_phi"] is False
    assert provenance["outside_good"] == "linear"
    assert provenance["gamma_intercept_anchor"] == 4.0
    assert provenance["gamma_anchor_quantile"] == 0.9
    assert provenance["gumbel_scale_mode"] == "estimated_mle"

    fitted.phi_day_dimension = 23
    with pytest.raises(ValueError, match="empirical gamma anchor"):
        real_study._mdcev_provenance(config)
    fitted.phi_day_dimension = 22
    fitted.gamma_intercept_anchor = 5.0
    with pytest.raises(ValueError, match="empirical gamma anchor"):
        real_study._mdcev_provenance(config)
    fitted.gamma_intercept_anchor = 4.0
    fitted.gumbel_scale_mode = "fixed_identification_normalization"
    fitted.gumbel_scale = 1.0
    with pytest.raises(ValueError, match="empirical gamma anchor"):
        real_study._mdcev_provenance(config)


def test_paired_moving_block_bootstrap_preserves_day_pairing():
    days = 35
    demand = np.linspace(8, 20, days)
    inventory = np.linspace(260, 300, days)
    reference = demand + np.sin(np.arange(days))
    predictions = {"reference": reference, "same": reference.copy(), "higher": reference + 2}
    first = circular_moving_block_indices(days, 7, 20, 9)
    second = circular_moving_block_indices(days, 7, 20, 9)
    assert np.array_equal(first, second)
    rows = paired_moving_block_bootstrap(
        predictions,
        "reference",
        demand,
        inventory,
        demand[:20],
        0.9,
        280,
        replicates=100,
        block_days=7,
        seed=11,
    )
    same = [row for row in rows if row["candidate"] == "same"]
    assert len(same) == 5
    assert all(abs(row["difference"]) < 1e-12 for row in same)
    assert all("p_value_holm" in row for row in rows)


def test_lightweight_iid_baselines_report_both_service_rates(monkeypatch, tmp_path):
    dates = pd.date_range("2020-01-01", periods=4)
    train = pd.DataFrame(
        {
            "decision_day": pd.date_range("2019-12-20", periods=5),
            "D": [4.0, 6.0, 8.0, 10.0, 12.0],
            "It": [300.0] * 5,
        }
    )
    evaluation = pd.DataFrame(
        {"decision_day": dates, "D": [5.0, 9.0, 13.0, 7.0], "It": [280.0] * 4}
    )

    class FakeFold:
        identity = "fake-fold"

        def daily_split(self, split):
            return train.copy() if split == "train" else evaluation.copy()

    monkeypatch.setattr(real_study, "FoldData", lambda _: FakeFold())
    monkeypatch.setattr(real_study, "_validate_real_fold", lambda *_: None)
    monkeypatch.setattr(
        "dat_study.mdcev_pto.predict_mdcev_pto",
        lambda *_, **__: np.array([[6.0], [10.0], [12.0], [8.0]]),
    )
    monkeypatch.setattr(real_study, "_mdcev_provenance", lambda _: {"outside_good": "linear"})
    config = {
        "seed": 9,
        "_meta": {"config_hash": "iid-test"},
        "data": {
            "processed_root": str(tmp_path / "processed"),
            "fold": "final2020",
            "test_start": "2020-01-01",
            "test_end": "2020-11-30",
        },
        "decision": {"tau": 0.9, "target_inventory": 280.0},
        "mech": {
            "calibration_artifact": str(tmp_path / "calibration.json"),
            "mdcev_artifact": str(tmp_path / "fit.npz"),
            "conditional_draws": 2048,
            "conditional_chunk_paths": 256,
            "seed": 3,
        },
        "evaluation": {
            "bootstrap": {"replicates": 20, "block_days": 2},
        },
        "output": {"root": str(tmp_path / "output")},
    }
    output = real_study.run_iid_baselines(config)
    summary = pd.read_csv(output / "summary.csv")
    assert summary["method"].tolist() == ["MDCEV-PTO", "SAA"]
    assert {"Coverage_0.9", "SL_280"} <= set(summary.columns)
    assert (output / "paired_block_bootstrap_7d.csv").is_file()
