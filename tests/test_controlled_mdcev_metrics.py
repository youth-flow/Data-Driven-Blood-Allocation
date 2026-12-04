import numpy as np

from dat_study.controlled_mdcev_metrics import (
    daily_outcomes,
    evaluate_methods,
    holm_adjust,
    holm_adjust_pvalues,
    paired_iid_bootstrap,
    perfect_improvement_ratio,
)


def _evaluation():
    demand = np.array([0.0, 5.0, 10.0, 15.0])
    inventory = np.full(4, 20.0)
    training = np.arange(0.0, 20.0, 2.0)
    predictions = {
        "DAT": np.array(
            [
                [0.0, 0.0, 0.0, 0.0],
                [20.0, 20.0, 20.0, 20.0],
            ]
        ),
        "LQR": np.full(4, 12.0),
    }
    return evaluate_methods(predictions, demand, inventory, training)


def test_feasible_prediction_decision_and_daily_metrics_are_exact():
    outcomes = daily_outcomes(
        np.array([-3.0, 100.0]),
        np.array([8.0, 5.0]),
        np.array([10.0, 50.0]),
    )
    np.testing.assert_allclose(outcomes["Prediction"], [0.0, 50.0])
    np.testing.assert_allclose(outcomes["Order"], [30.0, 40.0])
    np.testing.assert_allclose(outcomes["EndingInventory"], [32.0, 85.0])
    np.testing.assert_allclose(outcomes["MeanCost"], [7.2, 4.5])
    np.testing.assert_allclose(outcomes["Pinball"], [7.2, 4.5])
    np.testing.assert_allclose(outcomes["Coverage"], [0.0, 1.0])
    np.testing.assert_allclose(outcomes["Service"], [0.0, 1.0])


def test_perfect_foresight_service_is_not_lost_to_roundoff():
    rng = np.random.default_rng(20261203)
    inventory = rng.uniform(10.0, 70.0, size=2000)
    demand = inventory * rng.uniform(0.0, 0.99, size=2000)

    outcomes = daily_outcomes(demand, demand, inventory, target=40.0)

    np.testing.assert_array_equal(outcomes["Service"], np.ones(len(demand)))


def test_references_use_higher_saa_and_seed_outcomes_not_prediction_ensemble():
    result = _evaluation()
    summary = result["summary"].set_index("method")
    assert result["seed"].equals(result["seed_metrics"])
    assert result["saa_quantile"] == 18.0
    assert summary.loc["SAA", "P_Perfect"] == 0.0
    assert summary.loc["PerfectForesight", "P_Perfect"] == 1.0
    assert summary.loc["DAT", "seeds"] == 2
    assert summary.loc["DAT", "MeanCost_seed_sd"] > 0.0

    expected = np.mean(
        np.stack(
            [
                daily_outcomes(np.zeros(4), [0.0, 5.0, 10.0, 15.0], np.full(4, 20.0))[
                    "MeanCost"
                ],
                daily_outcomes(
                    np.full(4, 20.0), [0.0, 5.0, 10.0, 15.0], np.full(4, 20.0)
                )["MeanCost"],
            ]
        ),
        axis=0,
    )
    np.testing.assert_allclose(result["daily"]["DAT"]["MeanCost"], expected)
    ensemble = daily_outcomes(
        np.full(4, 10.0), [0.0, 5.0, 10.0, 15.0], np.full(4, 20.0)
    )["MeanCost"]
    assert not np.allclose(result["daily"]["DAT"]["MeanCost"], ensemble)


def test_near_zero_perfect_gap_is_reported_as_na():
    result = evaluate_methods(
        {"DAT": np.zeros(3)},
        np.zeros(3),
        np.full(3, 100.0),
        np.zeros(4),
    )
    summary = result["summary"].set_index("method")
    assert summary["P_Perfect"].isna().all()
    assert not summary["P_Perfect_defined"].any()
    assert np.isnan(perfect_improvement_ratio(1.0, 2.0, 2.0))


def test_paired_iid_bootstrap_is_chunked_reproducible_and_recomputes_p():
    evaluation = _evaluation()
    kwargs = {
        "reference": "DAT",
        "comparison_methods": ["LQR"],
        "replicates": 400,
        "seed": 71,
    }
    first = paired_iid_bootstrap(evaluation, chunk_size=17, **kwargs)
    second = paired_iid_bootstrap(evaluation, chunk_size=64, **kwargs)
    assert first["bootstrap_type"] == "paired_iid_days"
    assert first["confidence_interval"] == "percentile_95"
    assert first["intervals"].equals(second["intervals"])
    assert first["comparisons"].equals(second["comparisons"])
    assert "p_value_holm" in first["comparisons"]

    intervals = first["intervals"]
    assert set(intervals.metric) == {
        "MeanCost",
        "Pinball",
        "Coverage",
        "Service",
        "P_Perfect",
    }
    perfect = intervals[
        (intervals.method == "PerfectForesight")
        & (intervals.metric == "P_Perfect")
    ]
    assert perfect.iloc[0].estimate == 1.0
    assert perfect.iloc[0]["ci_2.5"] == 1.0
    assert perfect.iloc[0]["ci_97.5"] == 1.0


def test_holm_step_down_is_monotone_within_each_family():
    adjusted = holm_adjust_pvalues([0.01, 0.04, 0.03, np.nan])
    np.testing.assert_allclose(adjusted[:3], [0.03, 0.06, 0.06])
    assert np.isnan(adjusted[3])

    rows = holm_adjust(
        [
            {"metric": "cost", "p_value": 0.01},
            {"metric": "cost", "p_value": 0.04},
            {"metric": "service", "p_value": 0.04},
        ]
    )
    assert rows[0]["p_value_holm"] == 0.02
    assert rows[1]["p_value_holm"] == 0.04
    assert rows[2]["p_value_holm"] == 0.04


def test_reserved_and_misaligned_predictions_are_rejected():
    common = (
        np.array([1.0, 2.0]),
        np.array([10.0, 10.0]),
        np.array([1.0, 4.0]),
    )
    try:
        evaluate_methods({"SAA": np.array([1.0, 2.0])}, *common)
    except ValueError as error:
        assert "Reserved" in str(error)
    else:
        raise AssertionError("Reserved SAA method name was accepted")

    try:
        evaluate_methods({"bad": np.array([1.0])}, *common)
    except ValueError as error:
        assert "aligned" in str(error)
    else:
        raise AssertionError("Misaligned prediction was accepted")
