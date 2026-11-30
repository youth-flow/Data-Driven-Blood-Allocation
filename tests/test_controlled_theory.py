import json

import numpy as np
import pandas as pd

from dat_study.controlled_theory import (
    ApproximationDesign,
    ConsistencyDesign,
    ControlledTheoryConfig,
    EstimationDesign,
    constant_quantile_excess_risk,
    oracle_permutation_gap,
    run_controlled_theory,
    sample_controlled_dgp,
)


def _smoke_config() -> ControlledTheoryConfig:
    return ControlledTheoryConfig(
        tau=0.9,
        seed=31,
        max_patients=4,
        output_upper_bound=32.0,
        device="cpu",
        estimation=EstimationDesign(sample_sizes=(32, 64), replications=2),
        approximation=ApproximationDesign(
            widths=(4,),
            train_states=32,
            test_states=24,
            seeds=(0,),
            epochs=1,
            batch_size=16,
            learning_rate=2e-3,
        ),
        consistency=ConsistencyDesign(
            sample_sizes=(32,),
            replications=1,
            test_states=24,
            epochs=1,
            batch_size=16,
            learning_rate=2e-3,
        ),
    )


def test_analytic_dgp_and_oracle_are_permutation_invariant():
    sample = sample_controlled_dgp(20, seed=7, tau=0.9, max_patients=4)

    assert sample.patients.shape == (20, 4, 2)
    assert sample.mask.shape == (20, 4)
    assert sample.day.shape == (20, 2)
    assert sample.oracle_quantile.shape == (20,)
    assert np.all(sample.mask.sum(axis=1) >= 1)
    assert oracle_permutation_gap(sample, seed=8) < 1e-5


def test_exact_pinball_excess_risk_is_minimized_at_ground_truth():
    offsets = np.array([-0.75, -0.25, 0.0, 0.25, 0.75])
    excess = constant_quantile_excess_risk(offsets, tau=0.9)

    assert np.isclose(excess[2], 0.0, atol=1e-12)
    assert np.all(excess >= -1e-12)
    assert excess[0] > excess[1] > excess[2]
    assert excess[4] > excess[3] > excess[2]


def test_smoke_run_writes_only_theory_outputs(tmp_path):
    manifest = run_controlled_theory(_smoke_config(), tmp_path)

    records_path = tmp_path / "theory_records.csv"
    summary_path = tmp_path / "theory_summary.csv"
    manifest_path = tmp_path / "theory_manifest.json"
    assert records_path.is_file()
    assert summary_path.is_file()
    assert manifest_path.is_file()

    records = pd.read_csv(records_path)
    assert set(records["experiment"]) == {"estimation", "approximation", "consistency"}
    assert records.loc[records["experiment"] == "approximation", "permutation_gap"].max() < 1e-5
    assert records.loc[records["experiment"] == "consistency", "permutation_gap"].max() < 1e-5

    saved = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest == saved
    assert saved["scope"] == "controlled_theory_only"
    assert saved["forbidden_performance_groups"] == ["comparison", "ablation", "information"]
    assert saved["record_count"] == len(records)
