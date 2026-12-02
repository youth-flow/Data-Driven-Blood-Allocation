import numpy as np

from dat_study.synthetic_performance_metrics import (
    evaluate_synthetic_methods,
    paired_iid_bootstrap,
)


def _evaluation():
    demand = np.array([0.0, 2.0, 4.0, 6.0])
    inventory = np.full(4, 10.0)
    training = np.array([0.0, 0.0, 8.0, 8.0])
    predictions = {
        "DAT": np.array([[0.0, 0.0, 0.0, 0.0], [4.0, 4.0, 4.0, 4.0]]),
        "L-PTO": np.zeros(4),
    }
    return evaluate_synthetic_methods(
        predictions,
        demand,
        inventory,
        training,
        oracle_prediction=demand,
        tau=0.5,
        target=10.0,
    )


def test_synthetic_references_and_seed_level_outcomes():
    result = _evaluation()
    summary = result["summary"].set_index("method")
    assert result["saa_quantile"] == 8.0
    assert summary.loc["SAA", "P_SAA"] == 0.0
    assert summary.loc["SAA", "P_Oracle"] == 0.0
    assert summary.loc["Oracle", "P_Oracle"] == 1.0
    assert summary.loc["DAT", "seeds"] == 2
    assert np.isclose(summary.loc["DAT", "MeanCost"], 1.25)
    assert np.isclose(summary.loc["DAT", "P_SAA"], 0.5)
    assert np.isclose(summary.loc["DAT", "P_Oracle"], 0.5)
    assert summary.loc["DAT", "MeanCost_seed_sd"] > 0.0

    # The contract averages daily seed outcomes, not predictions into an ensemble.
    ensemble_prediction_cost = 1.0
    assert not np.isclose(summary.loc["DAT", "MeanCost"], ensemble_prediction_cost)


def test_synthetic_prediction_bounds_are_common_and_explicit():
    demand = np.array([0.0, 10.0])
    result = evaluate_synthetic_methods(
        {"bounded": np.array([100.0, 100.0])},
        demand,
        np.array([20.0, 20.0]),
        np.array([0.0, 20.0]),
        oracle_prediction=demand,
        tau=0.5,
        target=20.0,
        prediction_bounds=(0.0, 70.0),
    )
    expected = np.array([35.0, 30.0]).mean()
    observed = result["summary"].set_index("method").loc["bounded", "MeanCost"]
    assert np.isclose(observed, expected)


def test_paired_iid_bootstrap_is_reproducible_and_holm_adjusted():
    evaluation = _evaluation()
    kwargs = {
        "reference": "DAT",
        "comparison_methods": ["L-PTO"],
        "replicates": 200,
        "seed": 71,
        "chunk_size": 25,
    }
    first = paired_iid_bootstrap(evaluation, **kwargs)
    second = paired_iid_bootstrap(evaluation, **kwargs)
    assert first["bootstrap_type"] == "paired_iid_days"
    assert first["intervals"].equals(second["intervals"])
    assert first["dat_comparisons"].equals(second["dat_comparisons"])
    comparison = first["dat_comparisons"].iloc[0]
    assert comparison["candidate"] == "DAT"
    assert comparison["reference"] == "L-PTO"
    assert comparison["better_if"] == "negative"
    assert "p_value_holm" in first["dat_comparisons"]

    intervals = first["intervals"]
    assert set(intervals.metric) == {
        "MeanCost",
        "Pinball",
        "Coverage_0.5",
        "SL_10",
        "P_SAA",
        "P_Oracle",
    }
    oracle_p = intervals[(intervals.method == "Oracle") & (intervals.metric == "P_Oracle")]
    assert np.isclose(oracle_p.iloc[0].estimate, 1.0)


def test_synthetic_metrics_reject_reserved_or_misaligned_predictions():
    demand = np.array([1.0, 2.0])
    inventory = np.array([10.0, 10.0])
    common = (demand, inventory, np.array([1.0, 4.0]), demand, 0.5, 10.0)
    try:
        evaluate_synthetic_methods({"SAA": demand}, *common)
    except ValueError as error:
        assert "reserved" in str(error)
    else:
        raise AssertionError("reserved SAA name was accepted")

    try:
        evaluate_synthetic_methods({"bad": np.array([1.0])}, *common)
    except ValueError as error:
        assert "aligned" in str(error)
    else:
        raise AssertionError("misaligned predictions were accepted")
