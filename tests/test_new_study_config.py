from copy import deepcopy
import json
from pathlib import Path
import subprocess
import sys

import pytest
import yaml

from dat_study.new_study_config import NewStudyConfigError, load_new_study_config, validate_new_study_config


ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "configs" / "new_study.yaml"


def _raw_config():
    return yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))


def test_new_study_config_freezes_data_decision_and_algorithms():
    config = load_new_study_config(CONFIG_PATH, repo_root=ROOT)

    assert config["data"]["fold"] == "study2019_2020"
    assert str(config["data"]["train_end"]) == "2018-12-28"
    assert "validation_start" not in config["data"]
    assert str(config["data"]["test_start"]) == "2019-01-01"
    assert str(config["data"]["test_end"]) == "2019-12-28"
    assert config["data"]["source_test_role"] == "validation"
    assert config["data"]["training_protocol"] == "train_2013_2018_test_2019_fixed_final"
    assert config["mech"]["rank"] == 0
    assert config["mech"]["role"] == "structured_pto_baseline"
    assert config["mech"]["outside_good"] == "linear"
    assert config["mech"]["gamma_intercept_mode"] == "fixed_validation_selected_anchor"
    assert config["mech"]["gamma_intercept_source"] == "validation_decision_cost_selection"
    assert config["mech"]["gamma_intercept_anchor"] == 64.0
    assert config["mech"]["selection"] == {
        "metric": "MeanCost",
        "eligibility": "formal_MLE_converged",
        "period": ["2019-01-01", "2019-12-28"],
        "rank_candidates": [0, 1, 2, 4, 8],
        "gamma_anchor_candidates": [2.0, 3.0, 4.0, 4.5, 6.0, 8.0, 12.0, 16.0, 24.0, 32.0, 48.0, 64.0, 128.0],
        "screen_draws": 512,
        "final_draws": 2048,
        "common_random_numbers": True,
    }
    assert config["mech"]["mdcev_artifact"].endswith("mech_mdcev_train2013_2018_rank0_gamma64_sigma_mle_gh61.npz")
    assert config["mech"]["error_scale"] == "estimated_mle"
    assert config["mech"]["quadrature"] == "fixed_gauss_hermite"
    assert config["mech"]["gauss_hermite_nodes"] == 61
    assert config["mech"]["quadrature_check_nodes"] == 101
    assert config["mech"]["phi_day_dim"] == 22
    assert config["mech"]["inventory_enters_phi"] is False
    assert config["mech"]["hospital_target_inventory"] is None
    assert config["mech"]["patient_allocation_cap"] is None
    assert config["mech"]["conditional_draws"] == 2048
    assert config["mech"]["conditional_chunk_paths"] == 256
    assert config["mech"]["fit"]["refine_lbfgs_steps"] == 500
    assert config["ec_mope_pretraining"] == {
        "role": "synthetic_pretraining_only",
        "weights_artifact": str(ROOT / "outputs/new/real/ec-mope/weights.json"),
        "expert_artifact_root": str(ROOT / "outputs/new/real/iid-seven"),
        "feature_calibration_artifact": str(
            ROOT / "outputs/new/artifacts/ec_mope_h_feature_calibration_train2013_2018.json"
        ),
        "synthetic_root": str(ROOT / "outputs/new/artifacts/ec_mope_h_pretraining_train2013_2018"),
        "hierarchical_neighbor_k": 3,
        "training_days": 262144,
        "diagnostic_days": 4096,
        "feature_seed": 2026111401,
        "diagnostic_seed": 2026111402,
        "chunk_days": 2048,
        "expert_batch_size": 512,
        "demand_unit": 0.5,
        "patient_count_upper": 136,
        "primary_variant": "EC-MoPE-H",
        "common_random_numbers": False,
    }
    assert config["dat"]["pretraining"]["steps"] == 4096
    assert config["dat"]["pretraining"]["batch_size"] == 512
    assert config["dat"]["pretraining"]["precision"] == "fp32"
    assert config["dat"]["pretraining"]["num_workers"] == 4
    assert config["dat"]["real_training"]["steps"] == 800
    assert config["dat"]["real_training"]["checkpoint_policy"] == "fixed_final"
    assert config["transfer"]["lora"]["rank"] == 4
    assert config["transfer"]["lora"]["alpha"] == 8.0
    assert config["transfer"]["lora"]["modules_to_save"] == [
        "head",
        "sa_norm",
        "query_norm",
        "memory_norm",
    ]
    assert set(config["dat"]["pretrained_checkpoints"]) == {"EC-MoPE-H"}
    assert set(config["dat"]["pretrained_checkpoints"]["EC-MoPE-H"]) == {"full"}
    assert config["decision"]["tau"] == 0.9
    assert config["decision"]["target_inventory"] == 280.0


def test_new_study_config_defines_p1_p2_p3_and_two_service_metrics():
    config = load_new_study_config(CONFIG_PATH, repo_root=ROOT)

    assert config["groups"]["comparison"] == [
        "L-PTO",
        "NN-PTO",
        "Set-PTO",
        "LQR",
        "NN-QR",
        "Set-QR",
        "DAT",
    ]
    assert "No-State-Patient" in config["groups"]["ablation"]
    assert set(config["groups"]["information"]) == {"L0", "L1", "L2", "L3"}
    assert config["groups"]["information"]["L3"]["patient_tokens"] is True
    assert config["groups"]["information"]["L2"]["patient_tokens"] is False
    assert {"Coverage_0.9", "SL_280"} <= set(config["evaluation"]["metrics"])
    assert "P_Oracle" not in config["evaluation"]["metrics"]
    assert config["evaluation"]["bootstrap"] == {
        "type": "paired_moving_block",
        "replicates": 2000,
        "block_days": 7,
        "robustness_block_days": 14,
    }


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (lambda value: value["mech"].update(rank=3), "outside the 2019 decision-cost grid"),
        (lambda value: value["mech"].update(gamma_intercept_anchor=5.0), "outside the 2019 decision-cost grid"),
        (lambda value: value["mech"].update(rank=1), "frozen 2019 validation winner"),
        (lambda value: value["mech"].update(gamma_intercept_anchor=48.0), "frozen 2019 validation winner"),
        (
            lambda value: value["mech"]["selection"].update(eligibility="all_candidates"),
            "frozen CRN grid",
        ),
        (
            lambda value: value["mech"].update(mdcev_artifact="outputs/new/artifacts/old.npz"),
            "frozen train2013_2018 rank0/gamma64",
        ),
        (
            lambda value: value["mech"].update(error_scale="fixed_identification_normalization"),
            "estimated conditional",
        ),
        (lambda value: value["mech"].update(phi_day_dim=23), "phi"),
        (lambda value: value["mech"].update(inventory_enters_phi=True), "inventory"),
        (lambda value: value["mech"].update(hospital_target_inventory=280.0), "no target inventory"),
        (lambda value: value["mech"].update(patient_allocation_cap=20.0), "no structural"),
        (lambda value: value["mech"].update(role="synthetic_pretraining_only"), "structured MDCEV-PTO"),
        (lambda value: value["ec_mope_pretraining"].update(training_days=131072), "262144 training days"),
        (lambda value: value["ec_mope_pretraining"].update(expert_batch_size=256), "generation budget"),
        (lambda value: value["ec_mope_pretraining"].update(hierarchical_neighbor_k=20), "generation budget"),
        (
            lambda value: value["ec_mope_pretraining"].update(primary_variant="EC-MoPE-P"),
            "global MLE gate",
        ),
        (lambda value: value["dat"]["pretraining"].update(batch_size=128), "4096-step profile"),
        (lambda value: value["data"].update(train_end="2019-12-28"), "frozen protocol"),
        (lambda value: value["data"].update(validation_start="2019-01-02"), "Unknown data"),
        (lambda value: value["data"].update(test_start="2020-01-01"), "frozen protocol"),
        (
            lambda value: value["data"].update(training_protocol="fixed_steps_no_validation"),
            "fixed-final test",
        ),
        (
            lambda value: value["dat"]["real_training"].update(checkpoint_policy="validation_best"),
            "final checkpoint",
        ),
        (lambda value: value["theory"].update(performance_comparisons=True), "no performance comparisons"),
        (lambda value: value["evaluation"]["metrics"].append("P_Oracle"), "obsolete ratios"),
    ],
)
def test_new_study_config_rejects_design_drift(mutate, message):
    config = deepcopy(_raw_config())
    mutate(config)
    with pytest.raises(NewStudyConfigError, match=message):
        validate_new_study_config(config, repo_root=ROOT)


@pytest.mark.parametrize(
    "arguments, expected",
    [
        (["theory"], {"command": "theory", "scope": "controlled_theory_only"}),
        (
            ["bridge", "--stage", "fit-mdcev"],
            {"command": "bridge", "stage": "fit-mdcev", "mdcev_rank": 0},
        ),
        (
            ["bridge", "--stage", "generate"],
            {
                "command": "bridge",
                "stage": "generate",
                "scope": "ec_mope_synthetic_pretraining_bridge",
                "ec_mope_primary_variant": "EC-MoPE-H",
            },
        ),
        (["real", "--group", "all"], {"command": "real", "protocols": ["P1", "P2", "P3"]}),
        (
            ["real", "--group", "dat-full"],
            {"command": "real", "protocols": ["P2-DAT-FULL-FT"]},
        ),
        (
            ["real", "--group", "ec-mope"],
            {"command": "real", "protocols": ["EC-MoPE-WEIGHT-FIT"]},
        ),
        (
            ["ec-mope-h"],
            {
                "command": "ec-mope-h",
                "scope": "ec_mope_h_primary_pipeline",
                "stages": ["calibrate", "generate", "main_pretraining", "real_P1_comparison"],
            },
        ),
        (["summarize", "--run", "paper"], {"command": "summarize", "run": "paper"}),
    ],
)
def test_new_study_cli_dry_run_is_side_effect_free(arguments, expected):
    completed = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "run_new_study.py"), "--dry-run", *arguments],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    plan = json.loads(completed.stdout)
    for key, value in expected.items():
        assert plan[key] == value
    assert plan["train_window"] == ["2013-01-18", "2018-12-28"]
    assert "validation_window" not in plan
    assert plan["test_window"] == ["2019-01-01", "2019-12-28"]
    assert plan["validation_used"] is False
    assert plan["checkpoint_policy"] == "fixed_final"
    assert plan["synthetic_pretrain_days"] == 262144
    assert plan["dat_pretraining"]["steps"] == 4096
    assert plan["dat_real_training"]["steps"] == 800
    assert plan["lora"]["rank"] == 4


def test_ec_mope_smoke_reads_formal_weights_but_writes_isolated_artifacts():
    completed = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "run_new_study.py"),
            "--dry-run",
            "bridge",
            "--stage",
            "generate",
            "--smoke",
        ],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    plan = json.loads(completed.stdout)
    assert plan["ec_mope_weights"] == str(ROOT / "outputs/new/real/ec-mope/weights.json")
    assert plan["ec_mope_experts"] == str(ROOT / "outputs/new/real/iid-seven")
    assert plan["synthetic_root"] == str(ROOT / "outputs/new/smoke/artifacts/ec_mope_h_pretraining")
    assert plan["feature_calibration"] == str(
        ROOT / "outputs/new/smoke/artifacts/ec_mope_h_feature_calibration.json"
    )
