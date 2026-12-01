import numpy as np
import pytest

from axid_synthetic.mech_calibration import (
    CALENDAR_FEATURES,
    HISTORY_FEATURES,
    PATIENT_FEATURES,
    SUMMARY_FEATURES,
    visible_summaries,
)
from dat_study.hpto_features import build_hpto_row_day_features, leave_one_out_patient_summaries


def _patients(count, seed=19):
    rng = np.random.default_rng(seed)
    values = rng.normal(size=(count, len(PATIENT_FEATURES)))
    if count:
        # Include ties and realistic nonnegative magnitudes in all four fields
        # that enter the set summaries.
        values[:, 1] = rng.integers(0, 8, size=count) / 2
        values[:, 2] = rng.integers(0, 6, size=count) / 2
        values[:, 3] = rng.integers(42, 171, size=count)
        values[:, 4] = rng.integers(15, 56, size=count) / 2
    return values


@pytest.mark.parametrize("count", [0, 1, 2, 3, 17])
def test_leave_one_out_summaries_match_literal_deletion(count):
    patients = _patients(count)
    actual = leave_one_out_patient_summaries(patients)
    expected = np.vstack(
        [visible_summaries(np.delete(patients, index, axis=0)) for index in range(count)]
    ) if count else np.empty((0, len(SUMMARY_FEATURES)))
    assert actual.shape == (count, len(SUMMARY_FEATURES))
    np.testing.assert_allclose(actual, expected, rtol=0.0, atol=1e-12)


def test_single_patient_uses_empty_set_zero_convention():
    summaries = leave_one_out_patient_summaries(_patients(1))
    np.testing.assert_array_equal(summaries, np.zeros((1, len(SUMMARY_FEATURES))))


def test_quantiles_use_numpy_linear_interpolation_with_ties():
    patients = _patients(6)
    patients[:, 1] = [0.0, 0.0, 1.0, 2.0, 4.0, 8.0]
    patients[:, 2] = [0.0, 1.0, 1.0, 1.0, 3.0, 5.0]
    patients[:, 3] = [60.0, 60.0, 70.0, 80.0, 100.0, 140.0]
    patients[:, 4] = [20.0, 20.0, 22.0, 25.0, 30.0, 40.0]
    actual = leave_one_out_patient_summaries(patients)
    for index in range(len(patients)):
        other = np.delete(patients, index, axis=0)
        assert actual[index, 2] == pytest.approx(np.quantile(other[:, 3], 0.1, method="linear"))
        assert actual[index, 4] == pytest.approx(np.quantile(other[:, 4], 0.1, method="linear"))
        assert actual[index, 6] == pytest.approx(np.quantile(other[:, 1], 0.9, method="linear"))
        assert actual[index, 8] == pytest.approx(np.quantile(other[:, 2], 0.9, method="linear"))


def test_row_day_features_have_canonical_5_9_8_order():
    patients = _patients(4)
    calendar = np.arange(len(CALENDAR_FEATURES), dtype=float) + 10.0
    history = np.arange(len(HISTORY_FEATURES), dtype=float) + 100.0
    summaries = leave_one_out_patient_summaries(patients)
    actual = build_hpto_row_day_features(patients, calendar, history)
    expected = np.column_stack(
        [
            np.broadcast_to(calendar, (len(patients), len(calendar))),
            summaries,
            np.broadcast_to(history, (len(patients), len(history))),
        ]
    )
    assert actual.shape == (len(patients), 22)
    np.testing.assert_array_equal(actual, expected)


def test_row_day_features_preserve_empty_shape():
    actual = build_hpto_row_day_features(
        _patients(0),
        np.zeros(len(CALENDAR_FEATURES)),
        np.zeros(len(HISTORY_FEATURES)),
    )
    assert actual.shape == (0, 22)


@pytest.mark.parametrize(
    "patients,calendar,history",
    [
        (np.zeros((2, 16)), np.zeros(5), np.zeros(8)),
        (np.zeros((2, 17)), np.zeros(4), np.zeros(8)),
        (np.zeros((2, 17)), np.zeros(5), np.zeros(7)),
        (np.full((2, 17), np.nan), np.zeros(5), np.zeros(8)),
    ],
)
def test_invalid_feature_contract_is_rejected(patients, calendar, history):
    with pytest.raises(ValueError):
        build_hpto_row_day_features(patients, calendar, history)
