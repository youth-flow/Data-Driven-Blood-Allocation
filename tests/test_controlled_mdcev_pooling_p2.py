import pandas as pd
import numpy as np
import pytest

from dat_study.controlled_mdcev_pooling_p2 import (
    _exact_sign_flip_pvalue,
    _pairwise_two_way_bootstrap,
    _select,
    load_pooling_config,
)


def test_pooling_config_forbids_test_selection():
    config = load_pooling_config("configs/controlled_mdcev_set_pooling_p2.yaml")
    assert config["selection_split"] == "diagnostic"
    assert config["models"]["poolings"] == ["sum", "sqrt", "mean"]
    assert len(config["training"]["estimator_seeds"]) == 5


def test_five_seed_exact_sign_flip_has_expected_resolution():
    assert _exact_sign_flip_pvalue([1, 1, 1, 1, 1]) == pytest.approx(0.0625)


def test_selection_uses_only_mean_cost_and_records_practical_ties():
    config = load_pooling_config("configs/controlled_mdcev_set_pooling_p2.yaml")
    summary = pd.DataFrame(
        {
            "method": ["E2E-Set-Sum", "E2E-Set-Sqrt", "E2E-Set-Mean"],
            "MeanCost": [1.0, 0.999, 1.01],
            "Coverage": [0.9, 0.1, 0.9],
        }
    )
    selected = _select(summary, config)
    assert selected["numeric_winner"] == "E2E-Set-Sqrt"
    assert selected["canonical_recommendation_within_practical_tie"] == "E2E-Set-Sum"
    assert not selected["test_split_accessed"]


def test_two_way_bootstrap_preserves_seed_and_day_pairing():
    days = 20
    demand = np.linspace(1.0, 3.0, days)
    inventory = np.full(days, 10.0)
    methods = ("E2E-Set-Sum", "E2E-Set-Sqrt", "E2E-Set-Mean")
    base = np.stack([demand + offset for offset in (0.0, 0.1, -0.1)])
    predictions = {
        methods[0]: base,
        methods[1]: base + 0.2,
        methods[2]: base - 0.2,
    }
    config = {
        "decision": {"tau": 0.9, "target_inventory": 4.0},
        "inference": {
            "bootstrap_replicates": 20,
            "bootstrap_seed": 7,
            "bootstrap_chunk": 4,
        },
    }
    result = _pairwise_two_way_bootstrap(
        predictions, demand, inventory, methods, config
    )
    assert len(result) == 3
    assert set(result["bootstrap_type"]) == {"paired_seed_and_day"}
    assert set(result["seeds"]) == {3}
    assert set(result["days"]) == {days}
