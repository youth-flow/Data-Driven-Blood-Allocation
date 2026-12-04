import json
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
    assert next(cell for cell in p1 if cell["label"] == "L-PTO")["backend"] == "L-PTO"
    assert next(cell for cell in p1 if cell["label"] == "NN-PTO")["backend"] == "NN-PTO"
    assert next(cell for cell in p1 if cell["label"] == "NN-PTO")["transfer_mode"] == "full_finetune"
    assert next(cell for cell in p1 if cell["label"] == "Set-PTO")["backend"] == "Set-PTO"
    assert next(cell for cell in p2 if cell["label"] == "DAT")["transfer_mode"] == "lora"
    assert next(cell for cell in p2 if cell["label"] == "No-State-Patient")["ablation"] == "no_day_query"
    assert [(cell["label"], cell["information"]) for cell in p3] == [(f"L{i}", f"L{i}") for i in range(4)]


def test_real_models_share_mean_cost_validation_selection(tmp_path):
    selected = {
        "training": {"epochs": 1},
        "taus": [0.5],
        "targets": [1.0],
        "data_root": "unused",
        "output_root": "unused",
    }
    config = {
        "decision": {"tau": 0.9, "target_inventory": 280.0},
        "output": {"root": str(tmp_path / "output")},
    }
    data = SimpleNamespace(directory=tmp_path / "processed" / "fold")

    resolved = real_study._common_model_config(selected, config, data, seed=17)

    assert resolved["selection_metric"] == "MeanCost"
    assert resolved["taus"] == [0.9]
    assert resolved["targets"] == [280.0]


def test_real_study_provenance_requires_linear_outside_and_inventory_free_phi(monkeypatch, tmp_path):
    artifact = tmp_path / "mdcev.npz"
    artifact.write_bytes(b"test artifact")
    config = {
        "data": {"validation_start": "2019-01-01", "validation_end": "2019-12-28"},
        "mech": {
            "mdcev_artifact": str(artifact),
            "rank": 4,
            "gamma_intercept_mode": "fixed_validation_selected_anchor",
            "gamma_intercept_source": "validation_decision_cost_selection",
            "gamma_intercept_anchor": 6.0,
            "selection": {
                "metric": "MeanCost",
                "period": ["2019-01-01", "2019-12-28"],
                "rank_candidates": [0, 1, 2, 4, 8],
                "gamma_anchor_candidates": [2.0, 3.0, 4.0, 4.5, 6.0, 8.0],
            },
            "error_scale": "estimated_mle",
            "day_shock": "normal_estimated_mle",
            "outside_good": "linear",
            "inventory_enters_phi": False,
            "phi_day_dim": 22,
            "hospital_target_inventory": None,
            "patient_allocation_cap": None,
            "gauss_hermite_nodes": 61,
            "quadrature_check_nodes": 101,
        },
    }
    fitted = SimpleNamespace(
        selected_rank=4,
        phi_day_dimension=22,
        inventory_enters_phi=False,
        outside_good="linear",
        gamma_intercept_mode="fixed_validation_selected_anchor",
        gamma_intercept_anchor=6.0,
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
    assert provenance["gamma_intercept_anchor"] == 6.0
    assert provenance["mdcev_rank"] == 4
    assert provenance["selection_metric"] == "MeanCost"
    assert provenance["selection_period"] == ["2019-01-01", "2019-12-28"]
    assert provenance["gumbel_scale_mode"] == "estimated_mle"

    fitted.phi_day_dimension = 23
    with pytest.raises(ValueError, match="validation-selected gamma anchor"):
        real_study._mdcev_provenance(config)
    fitted.phi_day_dimension = 22
    fitted.gamma_intercept_anchor = 5.0
    with pytest.raises(ValueError, match="validation-selected gamma anchor"):
        real_study._mdcev_provenance(config)
    fitted.gamma_intercept_anchor = 6.0
    fitted.gumbel_scale_mode = "fixed_identification_normalization"
    fitted.gumbel_scale = 1.0
    with pytest.raises(ValueError, match="validation-selected gamma anchor"):
        real_study._mdcev_provenance(config)


def test_real_fold_maps_the_immutable_2019_source_rows_to_test():
    config = {
        "data": {
            "train_start": "2013-01-18",
            "train_end": "2018-12-28",
            "test_start": "2019-01-01",
            "test_end": "2019-12-28",
            "source_test_role": "validation",
            "training_protocol": "train_2013_2018_test_2019_fixed_final",
            "patient_dim": 17,
            "operational_day_dim": 22,
            "inventory_dim": 1,
        },
        "groups": {
            "information_columns": {
                "calendar": ["calendar"],
                "history": ["history"],
                "volume_pressure": ["volume"],
                "all_patient_summaries": ["volume", "clinical"],
            }
        },
    }
    data = SimpleNamespace(
        split={
            "train_start": "2013-01-18",
            "train_end": "2018-12-28",
            "validation_start": "2019-01-01",
            "validation_end": "2019-12-28",
            "test_start": "2020-01-01",
            "test_end": "2020-11-30",
            "evaluation_roles": ["validation", "test"],
            "boundary_separation_days": 3,
        },
        order_num_cols=[f"a{i}" for i in range(17)],
        day_cols=["calendar", "history", "volume", "clinical", *[f"x{i}" for i in range(18)]],
        schema={
            "information_groups": {
                "day_context": ["calendar", "history"],
                "day_basic": ["volume"],
                "day_clinical": ["clinical", *[f"x{i}" for i in range(18)]],
                "order_basic_num": [],
                "order_basic_cat": [],
            }
        },
    )
    config["groups"]["information_columns"]["all_patient_summaries"].extend([f"x{i}" for i in range(18)])

    real_study._validate_real_fold(config, data)
    data.split["evaluation_roles"] = ["test"]
    with pytest.raises(ValueError, match="does not contain"):
        real_study._validate_real_fold(config, data)


def test_ec_mope_target_selection_and_pretraining_diagnostics():
    daily = pd.DataFrame(
        {
            "split": ["train", "train", "test", "test"],
            "D": [0.0, 0.0, 0.0, 0.0],
            "D_mle": [8.0, 12.0, 10.0, 14.0],
            "oracle_q_mle": [15.0, 15.0, 12.0, 16.0],
        }
    )

    class Synthetic:
        def __init__(self):
            self.daily = daily.copy()

        def daily_split(self, split):
            role = "test" if split == "eval" else split
            return self.daily.loc[self.daily["split"].eq(role)].copy()

    synthetic = Synthetic()
    target, oracle = real_study._select_ec_mope_target(synthetic, "EC-MoPE-H")
    assert (target, oracle) == ("D_mle", "oracle_q_mle")
    np.testing.assert_array_equal(synthetic.daily.D, synthetic.daily.D_mle)

    diagnostics = real_study._pretraining_diagnostics(
        np.array([[12.0], [13.0]]), synthetic, target, oracle, tau=0.9, upper=70.0
    )
    assert diagnostics["diagnostic_days"] == 2
    assert diagnostics["coverage"] == 0.5
    assert diagnostics["pinball"] == pytest.approx(0.55)
    assert diagnostics["oracle_quantile_max"] == 16.0
    assert diagnostics["oracle_below_output_upper"] is True
    assert diagnostics["lower_boundary_share"] == 0.0
    assert diagnostics["upper_boundary_share"] == 0.0


def test_pretraining_sidecar_reuse_requires_full_data_and_teacher_identity():
    expected = {
        "complete": True,
        "pretraining_variant": "EC-MoPE-H",
        "structure": "full",
        "target_column": "D_mle",
        "oracle_column": "oracle_q_mle",
        "config_hash": "config",
        "data_identity": "fold",
        "optimizer_steps": 4096,
        "checkpoint_sha256": "checkpoint",
        "synthetic_generation_sha256": "generation",
        "weights_artifact_sha256": "weights",
        "feature_calibration_sha256": "calibration",
    }
    assert real_study._pretraining_sidecar_mismatches(expected.copy(), expected) == []

    for field in (
        "data_identity",
        "target_column",
        "weights_artifact_sha256",
        "feature_calibration_sha256",
    ):
        saved = expected.copy()
        saved[field] = "different"
        assert real_study._pretraining_sidecar_mismatches(saved, expected) == [field]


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
    evaluation = pd.DataFrame({"decision_day": dates, "D": [5.0, 9.0, 13.0, 7.0], "It": [280.0] * 4})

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
            "bootstrap": {"replicates": 20, "block_days": 2, "robustness_block_days": 3},
        },
        "output": {"root": str(tmp_path / "output")},
    }
    output = real_study.run_iid_baselines(config)
    summary = pd.read_csv(output / "summary.csv")
    assert summary["method"].tolist() == ["MDCEV-PTO", "SAA"]
    assert {"Coverage_0.9", "SL_280"} <= set(summary.columns)
    assert (output / "paired_block_bootstrap_7d.csv").is_file()
    assert (output / "paired_block_bootstrap_14d.csv").is_file()
    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    assert "paired_block_bootstrap_7d.csv" in manifest["artifacts"]
    assert "paired_block_bootstrap_14d.csv" in manifest["artifacts"]


def test_iid_nb_uses_multiple_seeds_and_reports_saa_and_mdcev_contrasts(monkeypatch, tmp_path):
    dates = pd.date_range("2020-01-01", periods=4)
    train = pd.DataFrame(
        {
            "decision_day": pd.date_range("2018-12-20", periods=5),
            "D": [4.0, 6.0, 8.0, 10.0, 12.0],
            "It": [300.0] * 5,
        }
    )
    evaluation = pd.DataFrame({"decision_day": dates, "D": [5.0, 9.0, 13.0, 7.0], "It": [280.0] * 4})

    class FakeFold:
        identity = "fake-fold"

        def daily_split(self, split):
            return train.copy() if split == "train" else evaluation.copy()

    monkeypatch.setattr(real_study, "FoldData", lambda _: FakeFold())
    monkeypatch.setattr(real_study, "_validate_real_fold", lambda *_: None)
    monkeypatch.setattr(
        real_study,
        "_fit_cell",
        lambda _cell, _config, _data, seed, _smoke: (
            np.array([6.0, 10.0, 12.0, 8.0]) + (seed - 1) * 0.25,
            {"optimizer_steps": 800},
            None,
        ),
    )
    provenance = {
        "mdcev_artifact_sha256": "frozen-model",
        "mdcev_rank": 0,
        "outside_good": "linear",
        "gamma_intercept_anchor": 64.0,
        "calibration_fingerprint": "frozen-calibration",
    }
    monkeypatch.setattr(real_study, "_mdcev_provenance", lambda _: provenance)
    nb_config = tmp_path / "nb.yaml"
    nb_config.write_text("method: NB\n", encoding="utf-8")
    monkeypatch.setitem(real_study.BASELINE_CONFIGS, "NB", str(nb_config))
    config = {
        "seed": 1,
        "_meta": {"config_hash": "iid-nb-test"},
        "data": {
            "processed_root": str(tmp_path / "processed"),
            "fold": "study2019_2020",
            "train_start": "2013-01-18",
            "train_end": "2018-12-28",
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
        "dat": {"seeds": [1, 2]},
        "evaluation": {
            "bootstrap": {"replicates": 20, "block_days": 2, "robustness_block_days": 3},
        },
        "output": {"root": str(tmp_path / "output")},
    }
    source = tmp_path / "output" / "real" / "iid-mdcev-saa"
    source.mkdir(parents=True)
    source_quantiles = source / "daily_quantiles.csv"
    pd.DataFrame(
        {
            "decision_day": dates,
            "MDCEV-PTO": [6.5, 9.5, 12.5, 8.5],
            "SAA": [10.0] * 4,
        }
    ).to_csv(source_quantiles, index=False)
    (source / "manifest.json").write_text(
        json.dumps(
            {
                "complete": True,
                "group": "iid-mdcev-saa",
                "data_identity": "fake-fold",
                "evaluation_period": ["2020-01-01", "2020-11-30"],
                "draws": 2048,
                **provenance,
                "artifacts": {"daily_quantiles.csv": real_study.sha256(source_quantiles)},
            }
        ),
        encoding="utf-8",
    )

    output = real_study.run_iid_nb(config)
    summary = pd.read_csv(output / "summary.csv")
    assert summary["method"].tolist() == ["NB", "MDCEV-PTO", "SAA"]
    assert summary.set_index("method").loc["NB", "seeds"] == 2
    assert {"Coverage_0.9", "SL_280"} <= set(summary.columns)
    for name in (
        "paired_block_bootstrap_vs_saa_7d.csv",
        "paired_block_bootstrap_vs_saa_14d.csv",
        "paired_block_bootstrap_nb_vs_mdcev_7d.csv",
        "paired_block_bootstrap_nb_vs_mdcev_14d.csv",
    ):
        assert (output / name).is_file()
    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["evaluation_status"] == "post_unblinding_exploratory"
    assert manifest["validation_used"] is False
    assert manifest["nb_seeds"] == [1, 2]
    assert manifest["reused_mdcev"] is True
    assert manifest["source_iid_mdcev_daily_quantiles_sha256"] == real_study.sha256(source_quantiles)
    compact = real_study.summarize_real_study(config, output)
    assert compact["methods"] == ["NB", "MDCEV-PTO", "SAA"]
    assert compact["bootstrap_vs_saa_7d"].endswith("paired_block_bootstrap_vs_saa_7d.csv")
    assert compact["bootstrap_nb_vs_mdcev_14d"].endswith("paired_block_bootstrap_nb_vs_mdcev_14d.csv")
    source_manifest = source / "manifest.json"
    incompatible = json.loads(source_manifest.read_text(encoding="utf-8"))
    incompatible["mdcev_rank"] = 1
    source_manifest.write_text(json.dumps(incompatible), encoding="utf-8")
    with pytest.raises(ValueError, match="mdcev_rank"):
        real_study._reuse_frozen_iid_mdcev(config, FakeFold(), evaluation, provenance)


def test_dat_full_runner_reuses_hashed_p1_reference_and_fits_only_full_ft(monkeypatch, tmp_path):
    dates = pd.date_range("2019-01-01", periods=4)
    train = pd.DataFrame(
        {
            "decision_day": pd.date_range("2018-12-20", periods=5),
            "D": [4.0, 6.0, 8.0, 10.0, 12.0],
            "It": [280.0] * 5,
        }
    )
    evaluation = pd.DataFrame({"decision_day": dates, "D": [5.0, 9.0, 13.0, 7.0], "It": [280.0] * 4})

    class FakeFold:
        identity = "fake-fold"
        source_role = "validation"

        def daily_split(self, split):
            return train.copy() if split == "train" else evaluation.copy()

    monkeypatch.setattr(real_study, "_load_real_test_data", lambda _: FakeFold())
    fitted_cells = []

    def fake_fit(cell, _config, _data, seed, _smoke):
        fitted_cells.append((cell.copy(), seed))
        return (
            np.array([6.0, 10.0, 12.0, 8.0]) + (seed - 1) * 0.25,
            {"optimizer_steps": 800, "epochs": 0, "transfer_mode": "full_finetune"},
            None,
        )

    monkeypatch.setattr(real_study, "_fit_cell", fake_fit)
    config = {
        "seed": 1,
        "_meta": {"config_hash": "dat-full-test"},
        "data": {
            "processed_root": str(tmp_path / "processed"),
            "fold": "study2019_2020",
            "test_start": "2019-01-01",
            "test_end": "2019-12-28",
            "source_test_role": "validation",
            "training_protocol": "train_2013_2018_test_2019_fixed_final",
        },
        "decision": {"tau": 0.9, "target_inventory": 280.0},
        "dat": {"seeds": [1, 2], "real_training": {"checkpoint_policy": "fixed_final"}},
        "evaluation": {
            "bootstrap": {"replicates": 20, "block_days": 2, "robustness_block_days": 3},
        },
        "output": {"root": str(tmp_path / "output")},
    }
    source = tmp_path / "output" / "real" / real_study.GROUP_NAMES["comparison"]
    source.mkdir(parents=True)
    source_quantiles = source / "daily_quantiles.csv"
    pd.DataFrame(
        {
            "decision_day": dates,
            "DAT__seed_1": [6.5, 9.5, 12.5, 8.5],
            "DAT__seed_2": [6.75, 9.75, 12.75, 8.75],
        }
    ).to_csv(source_quantiles, index=False)
    source_manifest = source / "manifest.json"
    source_manifest.write_text(
        json.dumps(
            {
                "complete": True,
                "group": "comparison",
                "config_hash": "dat-full-test",
                "data_identity": "fake-fold",
                "evaluation_period": ["2019-01-01", "2019-12-28"],
                "artifacts": {"daily_quantiles.csv": real_study.sha256(source_quantiles)},
            }
        ),
        encoding="utf-8",
    )

    output = real_study.run_dat_full_ablation(config)

    assert len(fitted_cells) == 2
    assert all(cell["transfer_mode"] == "full_finetune" for cell, _seed in fitted_cells)
    assert all(cell["label"] == "PT-Full-FT" for cell, _seed in fitted_cells)
    summary = pd.read_csv(output / "summary.csv")
    assert summary["method"].tolist() == ["DAT", "PT-Full-FT", "SAA", "PerfectForesight"]
    assert (output / "paired_block_bootstrap_7d.csv").is_file()
    assert (output / "paired_block_bootstrap_14d.csv").is_file()
    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["group"] == "dat-full"
    assert manifest["source_p1_manifest_sha256"] == real_study.sha256(source_manifest)
    assert manifest["source_p1_daily_quantiles_sha256"] == real_study.sha256(source_quantiles)
    assert manifest["validation_used"] is False
    assert manifest["checkpoint_policy"] == "fixed_final"

    source_quantiles.write_text("tampered", encoding="utf-8")
    with pytest.raises(ValueError, match="manifest hash"):
        real_study._reuse_p1_dat_reference(config, FakeFold(), evaluation)
