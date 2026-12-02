import numpy as np

from dat_study.real_performance_metrics import evaluate_real_methods, paired_real_block_bootstrap


def _evaluation():
    demand = np.array([0.0, 2.0, 4.0, 6.0])
    inventory = np.full(4, 10.0)
    return evaluate_real_methods(
        {
            "DAT": np.array([[0.0, 0.0, 0.0, 0.0], [4.0, 4.0, 4.0, 4.0]]),
            "baseline": np.zeros(4),
        },
        demand,
        inventory,
        np.array([0.0, 0.0, 8.0, 8.0]),
        tau=0.5,
        target=10.0,
    )


def test_real_benchmarks_define_the_only_performance_ratio():
    result = _evaluation()
    summary = result["summary"].set_index("method")

    assert summary.loc["SAA", "P"] == 0.0
    assert summary.loc["PerfectForesight", "P"] == 1.0
    assert np.isclose(summary.loc["DAT", "P"], 0.5)
    assert summary.P.max() == 1.0
    assert "P_vs_SAA" not in summary.columns


def test_real_perfect_foresight_cannot_dispose_excess_starting_inventory():
    result = evaluate_real_methods(
        {"candidate": np.zeros(2)},
        np.array([2.0, 4.0]),
        np.array([20.0, 10.0]),
        np.array([0.0, 10.0]),
        tau=0.5,
        target=10.0,
    )

    assert np.allclose(result["daily"]["PerfectForesight"]["MeanCost"], [4.0, 0.0])


def test_real_block_bootstrap_is_paired_reproducible_and_uses_p():
    evaluation = _evaluation()
    kwargs = dict(reference="DAT", comparison_methods=["baseline", "SAA", "PerfectForesight"], replicates=100, block_days=2, seed=71)
    first = paired_real_block_bootstrap(evaluation, **kwargs)
    second = paired_real_block_bootstrap(evaluation, **kwargs)

    assert first == second
    assert {row["metric"] for row in first} == {"MeanCost", "Coverage", "SL", "Pinball", "P"}
    assert all("p_value_holm" in row for row in first)
    perfect = [row for row in first if row["candidate"] == "PerfectForesight" and row["metric"] == "P"]
    assert len(perfect) == 1
    assert perfect[0]["difference"] > 0.0
