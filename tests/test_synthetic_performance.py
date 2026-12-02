import pytest

from dat_study.synthetic_performance import (
    LEARNING_METHODS,
    _active_learning_methods,
    _upgradeable_evaluation_plan,
    _upgradeable_partial_plan,
)


def test_optional_skip_preserves_order_and_dat_reference():
    active = _active_learning_methods(("LQR",))

    assert active == tuple(method for method in LEARNING_METHODS if method != "LQR")
    assert "DAT" in active
    with pytest.raises(ValueError, match="cannot be skipped"):
        _active_learning_methods(("DAT",))


def test_interrupted_plan_can_upgrade_linear_qr_to_five_seeds():
    current = {
        "protocol_version": "v1",
        "seeds": {"L-PTO": [1], "LQR": [1, 2, 3, 4, 5], "DAT": [1, 2, 3, 4, 5]},
        "plan_fingerprint": "new",
    }
    previous = {
        "protocol_version": "v1",
        "seeds": {"L-PTO": [1], "LQR": [1], "DAT": [1, 2, 3, 4, 5]},
        "plan_fingerprint": "old",
    }

    assert _upgradeable_partial_plan(previous, current)
    previous["seeds"]["L-PTO"] = [2]
    assert not _upgradeable_partial_plan(previous, current)
    previous["seeds"]["L-PTO"] = [1]
    previous["protocol_version"] = "other"
    assert not _upgradeable_partial_plan(previous, current)


def test_completed_plan_can_upgrade_only_the_perfect_foresight_evaluation_contract():
    current = {
        "protocol_version": "v1",
        "evaluation_contract": "perfect_foresight_normalized_p_v1",
        "methods": ["SAA", "DAT", "Oracle", "PerfectForesight"],
        "seeds": {"DAT": [1, 2]},
        "plan_fingerprint": "new",
    }
    previous = {
        "protocol_version": "v1",
        "methods": ["SAA", "DAT", "Oracle"],
        "seeds": {"DAT": [1, 2]},
        "plan_fingerprint": "old",
    }

    assert _upgradeable_evaluation_plan(previous, current)
    previous["seeds"] = {"DAT": [2, 3]}
    assert not _upgradeable_evaluation_plan(previous, current)
