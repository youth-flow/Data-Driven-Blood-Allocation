from pathlib import Path
from types import SimpleNamespace

import numpy as np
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


def test_real_study_provenance_requires_inventory_augmented_phi(monkeypatch, tmp_path):
    artifact = tmp_path / "mdcev.npz"
    artifact.write_bytes(b"test artifact")
    config = {
        "mech": {
            "mdcev_artifact": str(artifact),
            "error_scale": "estimated_mle",
            "day_shock": "normal_estimated_mle",
            "inventory_enters_phi": True,
            "phi_day_dim": 23,
            "gauss_hermite_nodes": 301,
        }
    }
    fitted = SimpleNamespace(
        selected_rank=2,
        phi_day_dimension=23,
        gumbel_scale_mode="estimated_mle",
        gumbel_scale=0.4,
        day_shock_scale_mode="normal_estimated_mle",
        day_shock_scale=0.3,
        calibration_fingerprint="calibration",
    )
    monkeypatch.setattr("axid_synthetic.generator_mech.MECHMDCEVFit.load", lambda _: fitted)

    provenance = real_study._mdcev_provenance(config)
    assert provenance["phi_day_dimension"] == 23
    assert provenance["inventory_enters_phi"] is True

    fitted.phi_day_dimension = 22
    with pytest.raises(ValueError, match="estimated positive patient and day disturbance scales"):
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
