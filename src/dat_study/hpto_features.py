"""Row-level set features for the hierarchical predict-then-optimize model.

The hospital demand model is fitted on the complete daily patient set
``A_t = A_t^- union A_t^+``.  For each patient, the nine set statistics are
therefore recomputed after removing that patient.  This module contains no
outcome, inventory, or random-number logic; it only constructs raw features.
"""

from __future__ import annotations

import numpy as np

from axid_synthetic.mech_calibration import (
    CALENDAR_FEATURES,
    HISTORY_FEATURES,
    PATIENT_FEATURES,
    SUMMARY_FEATURES,
)


_PATIENT_INDEX = {name: position for position, name in enumerate(PATIENT_FEATURES)}


def _leave_one_out_linear_quantile(values: np.ndarray, probability: float) -> np.ndarray:
    """Return one linearly interpolated quantile for every leave-one-out sample.

    The result is exactly the order-statistic definition used by
    ``np.quantile(sample, probability, method="linear")`` but is evaluated for
    all removed observations in ``O(n log n)`` time rather than constructing
    ``n`` separate arrays.
    """

    values = np.asarray(values, dtype=float)
    probability = float(probability)
    if values.ndim != 1 or not np.isfinite(values).all():
        raise ValueError("Leave-one-out quantiles require one finite vector")
    if not 0.0 <= probability <= 1.0:
        raise ValueError("Quantile probability must lie in [0, 1]")
    count = len(values)
    if count == 0:
        return np.empty(0, dtype=float)
    if count == 1:
        # The agreed empty-set convention matches visible_summaries(empty).
        return np.zeros(1, dtype=float)

    # After removing one observation, the remaining sample size is m=n-1.
    # NumPy's linear rule uses h=(m-1)q=(n-2)q.
    location = (count - 2) * probability
    lower = int(np.floor(location))
    upper = int(np.ceil(location))
    weight = location - lower

    order = np.argsort(values, kind="stable")
    sorted_values = values[order]
    rank = np.empty(count, dtype=np.int64)
    rank[order] = np.arange(count, dtype=np.int64)

    # If the removed rank is at or before a requested remaining-sample rank,
    # that order statistic shifts one position to the right in the full sort.
    lower_values = sorted_values[lower + (rank <= lower)]
    upper_values = sorted_values[upper + (rank <= upper)]
    return lower_values + weight * (upper_values - lower_values)


def leave_one_out_patient_summaries(patient_features: np.ndarray) -> np.ndarray:
    """Compute the nine patient-set summaries after excluding each row.

    Parameters
    ----------
    patient_features:
        Raw ``n x 17`` patient matrix in ``PATIENT_FEATURES`` order.  It must
        contain the complete modeled set for one day, including both observed
        ``A^-`` patients and generated/observed ``A^+`` patients as applicable.

    Returns
    -------
    numpy.ndarray
        Raw ``n x 9`` matrix in ``SUMMARY_FEATURES`` order:
        ``n_orders, hb_mean, hb_p10, hct_mean, hct_p10, request_use_sum,
        request_use_p90, request_reserve_sum, request_reserve_p90``.
        A one-patient day produces one all-zero row; an empty day produces an
        empty ``0 x 9`` matrix.
    """

    patients = np.asarray(patient_features, dtype=float)
    if patients.ndim != 2 or patients.shape[1] != len(PATIENT_FEATURES):
        raise ValueError(f"Expected an n x {len(PATIENT_FEATURES)} patient matrix")
    if not np.isfinite(patients).all():
        raise ValueError("Patient features must be finite")
    count = len(patients)
    if count == 0:
        return np.empty((0, len(SUMMARY_FEATURES)), dtype=float)
    if count == 1:
        return np.zeros((1, len(SUMMARY_FEATURES)), dtype=float)

    use = patients[:, _PATIENT_INDEX["request_use"]]
    reserve = patients[:, _PATIENT_INDEX["request_reserve"]]
    hb = patients[:, _PATIENT_INDEX["hb"]]
    hct = patients[:, _PATIENT_INDEX["hct"]]
    other_count = float(count - 1)

    result = np.column_stack(
        [
            np.full(count, other_count, dtype=float),
            (hb.sum() - hb) / other_count,
            _leave_one_out_linear_quantile(hb, 0.1),
            (hct.sum() - hct) / other_count,
            _leave_one_out_linear_quantile(hct, 0.1),
            use.sum() - use,
            _leave_one_out_linear_quantile(use, 0.9),
            reserve.sum() - reserve,
            _leave_one_out_linear_quantile(reserve, 0.9),
        ]
    )
    if result.shape != (count, len(SUMMARY_FEATURES)) or not np.isfinite(result).all():
        raise RuntimeError("Leave-one-out summary construction failed")
    return result


def build_hpto_row_day_features(
    patient_features: np.ndarray,
    calendar_features: np.ndarray,
    history_features: np.ndarray,
) -> np.ndarray:
    """Construct raw H-PTO row contexts as calendar5 + LOO9 + history8.

    ``calendar_features`` and ``history_features`` are the one-day raw vectors
    in ``CALENDAR_FEATURES`` and ``HISTORY_FEATURES`` order.  Inventory is
    intentionally absent.  Standardization is a later, training-only step.
    """

    patients = np.asarray(patient_features, dtype=float)
    if patients.ndim != 2 or patients.shape[1] != len(PATIENT_FEATURES):
        raise ValueError(f"Expected an n x {len(PATIENT_FEATURES)} patient matrix")
    calendar = np.asarray(calendar_features, dtype=float)
    history = np.asarray(history_features, dtype=float)
    if calendar.shape != (len(CALENDAR_FEATURES),):
        raise ValueError(f"Expected {len(CALENDAR_FEATURES)} calendar features")
    if history.shape != (len(HISTORY_FEATURES),):
        raise ValueError(f"Expected {len(HISTORY_FEATURES)} history features")
    if not np.isfinite(calendar).all() or not np.isfinite(history).all():
        raise ValueError("Day features must be finite")

    summaries = leave_one_out_patient_summaries(patients)
    count = len(patients)
    result = np.column_stack(
        [
            np.broadcast_to(calendar, (count, len(CALENDAR_FEATURES))),
            summaries,
            np.broadcast_to(history, (count, len(HISTORY_FEATURES))),
        ]
    )
    expected_width = len(CALENDAR_FEATURES) + len(SUMMARY_FEATURES) + len(HISTORY_FEATURES)
    if result.shape != (count, expected_width):
        raise RuntimeError("H-PTO row-day feature construction failed")
    return result


__all__ = ["build_hpto_row_day_features", "leave_one_out_patient_summaries"]
