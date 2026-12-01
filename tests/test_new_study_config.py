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

    assert config["data"]["fold"] == "final2020"
    assert str(config["data"]["test_start"]) == "2020-01-01"
    assert str(config["data"]["test_end"]) == "2020-11-30"
    assert config["data"]["training_protocol"] == "fixed_steps_no_validation"
    assert config["mech"]["rank"] == 2
    assert config["mech"]["phi_day_dim"] == 23
    assert config["mech"]["inventory_enters_phi"] is True
    assert config["mech"]["conditional_draws"] == 2048
    assert config["mech"]["conditional_chunk_paths"] == 256
    assert config["mech"]["synthetic_pretrain_days"] == 262144
    assert config["mech"]["synthetic_diagnostic_days"] == 4096
    assert config["dat"]["pretraining"]["steps"] == 4096
    assert config["dat"]["pretraining"]["batch_size"] == 128
    assert config["dat"]["real_training"]["steps"] == 800
    assert config["transfer"]["lora"]["rank"] == 4
    assert config["transfer"]["lora"]["alpha"] == 8.0
    assert set(config["dat"]["pretrained_checkpoints"]) == {
        "full",
        "no_self_attention",
        "no_day_query",
        "mean_pool",
        "sum_pool",
    }
    assert config["decision"]["tau"] == 0.9
    assert config["decision"]["target_inventory"] == 280.0


def test_new_study_config_defines_p1_p2_p3_and_two_service_metrics():
    config = load_new_study_config(CONFIG_PATH, repo_root=ROOT)

    assert config["groups"]["comparison"] == [
        "DAT",
        "MDCEV-PTO",
        "SAA",
        "wSAA",
        "LQR",
        "GBQR",
        "DeepQR",
        "DeepSets-ETO",
        "DAT-Scratch",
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
        (lambda value: value["mech"].update(rank=1), "rank is frozen at 2"),
        (lambda value: value["mech"].update(phi_day_dim=22), "phi"),
        (lambda value: value["mech"].update(inventory_enters_phi=False), "inventory"),
        (lambda value: value["data"].update(test_start="2019-01-01"), "test window"),
        (lambda value: value["theory"].update(performance_comparisons=True), "no performance comparisons"),
        (lambda value: value["evaluation"]["metrics"].append("P_Oracle"), "exclude P_Oracle"),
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
            {"command": "bridge", "stage": "fit-mdcev", "mdcev_rank": 2},
        ),
        (["real", "--group", "all"], {"command": "real", "protocols": ["P1", "P2", "P3"]}),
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
    assert plan["test_window"] == ["2020-01-01", "2020-11-30"]
    assert plan["synthetic_pretrain_days"] == 262144
    assert plan["dat_pretraining"]["steps"] == 4096
    assert plan["dat_real_training"]["steps"] == 800
    assert plan["lora"]["rank"] == 4
