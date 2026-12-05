from pathlib import Path

from dat_study.experiments.e2e_set_tuning import BASELINE_ID, load_tuning_config, plan


ROOT = Path(__file__).resolve().parents[1]


def test_e2e_set_tuning_grid_is_complete_and_unique():
    config = load_tuning_config(ROOT / "configs" / "real_e2e_set_tuning.yaml")
    summary = plan(config)
    assert summary["screen_candidates"] == 52
    assert len(set(summary["candidate_ids"])) == 52
    assert BASELINE_ID in summary["candidate_ids"]
    assert summary["confirm_anchors"] == ["T00-base", "T16-width8", "T36-w8-steps600"]
    assert len(summary["confirm_pool"]) == 12
    assert summary["confirm_top_k"] == 3
    assert len(summary["confirm_seeds"]) == 5
