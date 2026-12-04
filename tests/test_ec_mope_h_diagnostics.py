from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from axid_synthetic.mech_calibration import PATIENT_FEATURES, SUMMARY_FEATURES, visible_summaries
from dat_study.ec_mope_h_diagnostics import (
    counts_by_delta,
    hierarchy_consistency,
    marginal_diagnostics,
    training_boundary_diagnostics,
)


def _patients():
    result = np.zeros((3, len(PATIENT_FEATURES)), dtype=float)
    result[:, 0] = [1, 3, 2]
    result[:, 1] = [1, 2, 1]
    result[:, 2] = [0, 1, 3]
    result[:, 3] = [80, 100, 120]
    result[:, 4] = [24, 30, 36]
    result[:, 5] = [40, 60, 80]
    result[:, 6] = [10, 20, 30]
    return result


def test_marginal_diagnostics_identical_samples_are_exact():
    values = np.array([[0.0, 1.0], [1.0, 3.0], [2.0, 2.0], [3.0, 4.0]])
    result = marginal_diagnostics(values, values.copy(), ["a", "b"])
    assert result["summary"]["mean_abs_smd"] == 0.0
    assert result["summary"]["max_abs_smd"] == 0.0
    assert result["summary"]["min_variance_ratio"] == 1.0
    assert result["summary"]["max_variance_ratio"] == 1.0
    assert result["summary"]["max_quantile_error_over_real_iqr"] == 0.0
    assert result["summary"]["correlation"]["max_abs_error"] == pytest.approx(0.0)


def test_delta_counts_and_summaries_are_reconstructed_from_tokens():
    patients = _patients()
    offsets = np.array([0, 2, 3])
    counts = counts_by_delta(patients, offsets)
    np.testing.assert_array_equal(counts, [[1, 0, 1, 2], [0, 1, 0, 1]])
    summaries = np.vstack([visible_summaries(patients[:2]), visible_summaries(patients[2:])])
    daily = pd.DataFrame(summaries, columns=SUMMARY_FEATURES)
    result = hierarchy_consistency(patients, offsets, daily)
    assert result["count_exact"] is True
    assert result["summaries_reconstructed"] is True
    assert result["max_abs_count_error"] == 0.0
    assert result["max_abs_summary_error"] == 0.0


def test_invalid_visible_delta_is_rejected():
    patients = _patients()
    patients[0, 0] = 0
    with pytest.raises(ValueError, match="delta in"):
        counts_by_delta(patients, [0, 3])


def test_training_boundary_proves_no_post_train_rows_are_selected():
    daily = pd.DataFrame(
        {"decision_day": pd.to_datetime(["2018-12-27", "2018-12-28"]), "split": "train"}
    )
    data = SimpleNamespace(
        split={"train_end": "2018-12-28"},
        state={"feature_fit_end": "2018-12-28"},
        daily_split=lambda split: daily.copy(),
    )
    result = training_boundary_diagnostics(data, "2018-12-28")
    assert result["passed"] is True
    assert result["post_train_rows_used"] == 0
    assert result["selected_day_max"] == "2018-12-28"


def test_training_boundary_rejects_a_later_selected_day():
    daily = pd.DataFrame({"decision_day": pd.to_datetime(["2018-12-28", "2019-01-01"])})
    data = SimpleNamespace(
        split={"train_end": "2018-12-28"},
        state={"feature_fit_end": "2018-12-28"},
        daily_split=lambda split: daily.copy(),
    )
    with pytest.raises(ValueError, match="crosses"):
        training_boundary_diagnostics(data, "2018-12-28")
