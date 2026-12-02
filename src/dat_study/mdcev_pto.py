"""Predict-then-optimize baseline from the validation-selected MECH model."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from axid_synthetic.generator_mech import MECHDGP
from axid_synthetic.linear_mdcev import LinearMDCEVFit
from axid_synthetic.mech_calibration import DAY_OPERATIONAL_FEATURES, PATIENT_FEATURES, MECHCalibration


EXPECTED_SPLIT = {
    "train_start": "2013-01-18",
    "train_end": "2018-12-28",
    "validation_start": "2019-01-01",
    "validation_end": "2019-12-28",
    "test_start": "2020-01-01",
    "test_end": "2020-11-30",
}


def predict_mdcev_pto(
    data,
    calibration_path,
    mdcev_path,
    tau=0.9,
    draws=2048,
    chunk_paths=256,
    seed=20261130,
    role="test",
):
    """Return conditional MECH demand quantiles for one frozen evaluation role.

    The fitted hierarchical generator supplies the conditional distribution;
    the operational decision is still made by the common evaluation layer.
    Only the privacy-safe derived fold is read and no row-level artifact is
    written.  ``role`` may be ``"validation"`` or ``"test"``; the returned
    array has shape ``(role_days, 1)``.
    """
    tau = float(tau)
    draws, chunk_paths, seed = int(draws), int(chunk_paths), int(seed)
    role = str(role)
    if not 0 < tau < 1 or min(draws, chunk_paths) <= 0:
        raise ValueError("MDCEV-PTO requires a valid quantile and positive Monte Carlo sizes")
    if role not in {"validation", "test"}:
        raise ValueError("MDCEV-PTO role must be validation or test")
    if getattr(data, "eval_role", None) != "test" or set(getattr(data, "evaluation_roles", ())) != {
        "validation",
        "test",
    }:
        raise ValueError("MDCEV-PTO requires the strict train/validation/test fold")
    split = getattr(data, "split", {})
    if any(split.get(name) != expected for name, expected in EXPECTED_SPLIT.items()):
        raise ValueError("MDCEV-PTO requires frozen 2013--2018 train, 2019 validation, and 2020 test windows")
    if list(data.order_num_cols) != list(PATIENT_FEATURES):
        raise ValueError("MDCEV-PTO patient feature contract must be the fixed 17-dimensional profile")
    if list(data.day_cols) != list(DAY_OPERATIONAL_FEATURES):
        raise ValueError("MDCEV-PTO day feature contract must contain the fixed 22 operational variables")

    calibration_path, mdcev_path = Path(calibration_path), Path(mdcev_path)
    calibration = MECHCalibration.load(calibration_path)
    if calibration.metadata.get("train_start") != EXPECTED_SPLIT["train_start"] or calibration.metadata.get(
        "train_end"
    ) != EXPECTED_SPLIT["train_end"]:
        raise ValueError("MDCEV-PTO calibration must be frozen at the end of 2018")
    fitted = LinearMDCEVFit.load(mdcev_path)
    if not 0 <= int(fitted.selected_rank) <= min(len(PATIENT_FEATURES), len(DAY_OPERATIONAL_FEATURES)):
        raise ValueError("The validation-selected MDCEV interaction rank is invalid")
    if fitted.phi_day_dimension != len(DAY_OPERATIONAL_FEATURES):
        raise ValueError("MDCEV-PTO requires the 22-dimensional operational phi state with inventory excluded")
    if getattr(fitted, "inventory_enters_phi", False):
        raise ValueError("Opening inventory may enter the hospital resource constraint, not phi")
    if getattr(fitted, "outside_good", "linear") != "linear":
        raise ValueError("MDCEV-PTO requires the linear outside-good hospital model")
    mechanism = MECHDGP(calibration, fitted)

    daily = data.daily_split(role).sort_values("decision_day", kind="stable").reset_index(drop=True)
    orders = data.order_split(role).reset_index(drop=True)
    grouped = orders.groupby("decision_day", sort=False).indices
    quantiles = np.empty(len(daily), dtype=float)
    for position, row in enumerate(daily.itertuples(index=False)):
        indices = grouped.get(row.decision_day, np.empty(0, dtype=np.int64))
        patients = orders.iloc[np.asarray(indices, dtype=np.int64)][PATIENT_FEATURES].to_numpy(float)
        day_state = np.asarray([getattr(row, name) for name in DAY_OPERATIONAL_FEATURES], dtype=float)
        simulations = mechanism.simulate_conditional_demand(
            patients,
            day_state,
            float(row.It),
            draws=draws,
            chunk_paths=chunk_paths,
            seed=seed + position,
        )
        quantiles[position] = np.quantile(simulations, tau, method="higher")
    if not np.isfinite(quantiles).all() or (quantiles < 0).any():
        raise RuntimeError("MDCEV-PTO produced an invalid conditional quantile")
    return quantiles[:, None]
