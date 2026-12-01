"""Privacy-safe real-data fitting and conditional simulation for H-PTO.

The adapter is the only layer that knows the real 17-patient/22-row-context
contract. It reads the full training patient-day panel in memory, constructs
exact leave-one-out set summaries, and passes only standardized numeric arrays
to the generic :mod:`hpto` likelihood. No patient row is serialized.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from axid_synthetic.mech_calibration import (
    CALENDAR_FEATURES,
    HISTORY_FEATURES,
    PATIENT_FEATURES,
    SUMMARY_FEATURES,
    MECHCalibration,
)
from hpto import HPTOMLEFit, HPTOPackedData, fit_hpto, sample_packed_path_totals

from .hpto_features import build_hpto_row_day_features
from .io import sha256


EXPECTED_SPLIT = {
    "train_start": "2013-01-18",
    "train_end": "2018-12-28",
    "validation_start": "2019-01-01",
    "validation_end": "2019-12-28",
    "test_start": "2020-01-01",
    "test_end": "2020-11-30",
}
ROW_DAY_FEATURES = (*CALENDAR_FEATURES, *SUMMARY_FEATURES, *HISTORY_FEATURES)
FEATURE_NAMES = tuple(
    [f"patient::{name}" for name in PATIENT_FEATURES]
    + [f"row_day::{name}" for name in ROW_DAY_FEATURES]
)


def _validate_real_contract(data) -> None:
    if getattr(data, "eval_role", None) != "test" or set(getattr(data, "evaluation_roles", ())) != {
        "validation",
        "test",
    }:
        raise ValueError("H-PTO requires the strict train/validation/test fold")
    split = getattr(data, "split", {})
    if any(str(split.get(name)) != expected for name, expected in EXPECTED_SPLIT.items()):
        raise ValueError("H-PTO requires frozen 2013--2018 train, 2019 validation, and 2020 test windows")
    if list(data.order_num_cols) != list(PATIENT_FEATURES):
        raise ValueError("H-PTO requires the fixed 17-dimensional patient profile")
    if list(data.day_cols) != list(ROW_DAY_FEATURES):
        raise ValueError("H-PTO requires the fixed 22-dimensional operational-day schema")


def _validate_calibration(calibration: MECHCalibration, data) -> None:
    if (
        calibration.metadata.get("train_start") != EXPECTED_SPLIT["train_start"]
        or calibration.metadata.get("train_end") != EXPECTED_SPLIT["train_end"]
    ):
        raise ValueError("H-PTO calibration must use only 2013--2018 training data")
    expected_manifest = calibration.metadata.get("processed_manifest_sha256")
    if expected_manifest is not None and expected_manifest != sha256(Path(data.directory) / "manifest.json"):
        raise ValueError("H-PTO calibration and processed fold identities do not match")


def _safe_center_scale(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    values = np.asarray(values, dtype=np.float64)
    if values.ndim != 2 or not len(values) or not np.isfinite(values).all():
        raise ValueError("H-PTO scaler requires one finite nonempty matrix")
    center = values.mean(axis=0)
    scale = values.std(axis=0, ddof=0)
    scale = np.where(np.isfinite(scale) & (scale > 1e-12), scale, 1.0)
    return center, scale


def _load_schema_and_manifest(directory: Path) -> tuple[dict, dict]:
    schema_path = directory / "data_feature_schema.json"
    manifest_path = directory / "manifest.json"
    if not schema_path.is_file() or not manifest_path.is_file():
        raise FileNotFoundError("Processed H-PTO fold is missing schema or manifest")
    schema = json.loads(schema_path.read_text(encoding="utf-8-sig"))
    manifest = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
    if schema.get("order_num_cols") != list(PATIENT_FEATURES) or schema.get("order_cat_cols") not in ([], None):
        raise ValueError("Processed fold does not expose the exact H-PTO patient schema")
    if schema.get("day_feature_cols") != list(ROW_DAY_FEATURES):
        raise ValueError("Processed fold does not expose the exact H-PTO day schema")
    return schema, manifest


def load_hpto_training_data(data, calibration: MECHCalibration) -> HPTOPackedData:
    """Build the full 2013--2018 patient-level MLE panel in memory.

    Exported daily patient summaries are deliberately ignored. For every full
    set ``A^- union A^+``, each row context is rebuilt after deleting that
    patient. Raw covariates are standardized using row-weighted training-only
    moments that are retained in the aggregate fitted artifact.
    """

    _validate_real_contract(data)
    _validate_calibration(calibration, data)
    directory = Path(data.directory)
    schema, manifest = _load_schema_and_manifest(directory)
    daily_name = schema.get("daily_table", "daily_features.csv")
    patient_name = schema.get("mdcev_patient_day_table", "mdcev_patient_days.csv")
    patient_path = directory / patient_name
    recorded_patient_hash = manifest.get("artifacts", {}).get(patient_name)
    if not recorded_patient_hash or sha256(patient_path) != recorded_patient_hash:
        raise ValueError("H-PTO patient-day table fails its processed-manifest hash")
    daily_columns = [
        "decision_day",
        "split",
        "supervised_eligible",
        "D",
        *CALENDAR_FEATURES,
        *HISTORY_FEATURES,
    ]
    patient_columns = [
        "decision_day",
        "split",
        "supervised_eligible",
        "order_label_observed",
        "real_demand",
        *PATIENT_FEATURES,
    ]
    daily = pd.read_csv(directory / daily_name, usecols=daily_columns, parse_dates=["decision_day"])
    rows = pd.read_csv(patient_path, usecols=patient_columns, parse_dates=["decision_day"])
    cutoff = pd.Timestamp(EXPECTED_SPLIT["train_end"])
    daily = daily.loc[
        daily["split"].eq("train")
        & daily["supervised_eligible"].astype(bool)
        & daily["decision_day"].le(cutoff)
    ].copy()
    rows = rows.loc[
        rows["split"].eq("train")
        & rows["supervised_eligible"].astype(bool)
        & rows["order_label_observed"].astype(bool)
        & rows["decision_day"].le(cutoff)
    ].copy()
    daily = daily.sort_values("decision_day", kind="stable").drop_duplicates("decision_day", keep=False)
    rows = rows.loc[rows["decision_day"].isin(daily["decision_day"])].sort_values("decision_day", kind="stable")
    counts_by_day = rows.groupby("decision_day", sort=False).size()
    daily = daily.loc[daily["decision_day"].isin(counts_by_day.index)].reset_index(drop=True)
    rows = rows.loc[rows["decision_day"].isin(daily["decision_day"])].reset_index(drop=True)
    counts = counts_by_day.reindex(daily["decision_day"]).to_numpy(np.int64)
    if not len(daily) or not len(rows) or (counts <= 0).any():
        raise ValueError("H-PTO training requires nonempty full patient sets")
    offsets = np.r_[0, np.cumsum(counts, dtype=np.int64)]
    if int(offsets[-1]) != len(rows):
        raise RuntimeError("H-PTO training rows are not aligned to daily offsets")

    patient_raw = rows[PATIENT_FEATURES].to_numpy(np.float64)
    outcome = rows["real_demand"].to_numpy(np.float64)
    contexts = []
    for position, day in enumerate(daily.itertuples(index=False)):
        left, right = int(offsets[position]), int(offsets[position + 1])
        calendar = np.asarray([getattr(day, name) for name in CALENDAR_FEATURES], dtype=np.float64)
        history = np.asarray([getattr(day, name) for name in HISTORY_FEATURES], dtype=np.float64)
        contexts.append(build_hpto_row_day_features(patient_raw[left:right], calendar, history))
    row_day_raw = np.vstack(contexts)
    raw_features = np.column_stack([patient_raw, row_day_raw])
    center, scale = _safe_center_scale(raw_features)
    standardized = (raw_features - center) / scale
    day_index = np.repeat(np.arange(len(daily), dtype=np.int64), counts)

    daily_from_patients = np.asarray(
        [outcome[offsets[j] : offsets[j + 1]].sum() for j in range(len(daily))], dtype=np.float64
    )
    if not np.allclose(daily_from_patients, daily["D"].to_numpy(float), rtol=0.0, atol=1e-8):
        raise ValueError("H-PTO patient outcomes do not aggregate exactly to daily demand")
    artifact_hashes = manifest.get("artifacts", {})
    provenance = {
        "data_identity": str(data.identity),
        "processed_manifest_sha256": sha256(directory / "manifest.json"),
        "patient_day_table_sha256": artifact_hashes.get(patient_name),
        "calibration_fingerprint": calibration.fingerprint(),
        "training_period": [EXPECTED_SPLIT["train_start"], EXPECTED_SPLIT["train_end"]],
        "patient_dimension": len(PATIENT_FEATURES),
        "row_day_dimension": len(ROW_DAY_FEATURES),
        "input_dimension": len(FEATURE_NAMES),
        "inventory_enters_model": False,
        "row_context": "calendar5_complete_set_leave_one_out9_history8",
    }
    return HPTOPackedData.from_outcomes(
        standardized,
        day_index,
        outcome,
        feature_names=FEATURE_NAMES,
        demand_unit=0.5,
        feature_center=center,
        feature_scale=scale,
        provenance=provenance,
    )


def fit_hpto_pto(data, calibration_path, *, artifact_path=None, fit_options=None) -> HPTOMLEFit:
    """Fit H-PTO once and optionally save its aggregate-only NPZ artifact."""

    calibration = MECHCalibration.load(calibration_path)
    training = load_hpto_training_data(data, calibration)
    fitted = fit_hpto(training, **({} if fit_options is None else dict(fit_options)))
    if fitted.input_dim != len(FEATURE_NAMES) or fitted.feature_names != FEATURE_NAMES:
        raise RuntimeError("H-PTO fit did not preserve the 17+22 feature contract")
    if fitted.diagnostics.get("converged") is not True:
        raise RuntimeError(
            "H-PTO marginal MLE did not converge; "
            f"gradient_inf={fitted.diagnostics.get('gradient_inf')}, "
            f"quadrature_error_per_day={fitted.diagnostics.get('quadrature_error_per_day')}"
        )
    if artifact_path is not None:
        artifact_path = Path(artifact_path)
        if artifact_path.exists():
            raise FileExistsError(f"H-PTO artifact already exists: {artifact_path}")
        fitted.save(artifact_path)
    return fitted


def _validate_fitted(fitted: HPTOMLEFit, data, calibration: MECHCalibration) -> None:
    provenance = {} if fitted.provenance is None else fitted.provenance
    if (
        fitted.input_dim != len(FEATURE_NAMES)
        or fitted.feature_names != FEATURE_NAMES
        or fitted.feature_center is None
        or fitted.feature_scale is None
        or np.asarray(fitted.feature_center).shape != (len(FEATURE_NAMES),)
        or np.asarray(fitted.feature_scale).shape != (len(FEATURE_NAMES),)
        or provenance.get("data_identity") != str(data.identity)
        or provenance.get("calibration_fingerprint") != calibration.fingerprint()
        or provenance.get("training_period") != [EXPECTED_SPLIT["train_start"], EXPECTED_SPLIT["train_end"]]
        or provenance.get("inventory_enters_model") is not False
    ):
        raise ValueError("H-PTO artifact is incompatible with the frozen real-data contract")


def _derived_seed(seed: int, *coordinates: int) -> int:
    sequence = np.random.SeedSequence([int(seed), *(int(value) for value in coordinates)])
    return int(sequence.generate_state(1, dtype=np.uint32)[0])


def _packed_path_features(
    fitted: HPTOMLEFit,
    existing: np.ndarray,
    generated: np.ndarray,
    generated_offsets: np.ndarray,
    calendar: np.ndarray,
    history: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return standardized nonempty paths and their locations in the chunk."""

    paths, feature_blocks, counts = len(generated_offsets) - 1, [], []
    nonempty = []
    for path in range(paths):
        new = generated[int(generated_offsets[path]) : int(generated_offsets[path + 1])]
        patients = np.vstack([existing, new]) if len(existing) and len(new) else (existing if len(existing) else new)
        if not len(patients):
            continue
        row_day = build_hpto_row_day_features(patients, calendar, history)
        raw = np.column_stack([patients, row_day])
        feature_blocks.append(fitted.standardize_features(raw))
        counts.append(len(patients))
        nonempty.append(path)
    if not feature_blocks:
        return np.empty((0, fitted.input_dim)), np.zeros(1, dtype=np.int64), np.empty(0, dtype=np.int64)
    return (
        np.vstack(feature_blocks),
        np.r_[0, np.cumsum(counts, dtype=np.int64)],
        np.asarray(nonempty, dtype=np.int64),
    )


def predict_hpto_pto(
    data,
    calibration_path,
    fitted,
    *,
    role="test",
    tau=0.9,
    draws=2048,
    chunk_paths=256,
    seed=20261201,
) -> np.ndarray:
    """Return validation/test demand quantiles from sampled ``A+`` paths.

    Each path conditions on the real morning-visible ``A-`` set, samples a new
    ``A+`` count and profile, rebuilds complete-set leave-one-out covariates,
    and draws one H-PTO realization. Opening inventory is never read here.
    """

    _validate_real_contract(data)
    calibration = MECHCalibration.load(calibration_path)
    _validate_calibration(calibration, data)
    fitted = HPTOMLEFit.load(fitted) if isinstance(fitted, (str, Path)) else fitted
    _validate_fitted(fitted, data, calibration)
    role = str(role)
    if role not in {"validation", "test"}:
        raise ValueError("H-PTO prediction role must be validation or test")
    tau, draws, chunk_paths, seed = float(tau), int(draws), int(chunk_paths), int(seed)
    if not 0 < tau < 1 or draws <= 0 or chunk_paths <= 0:
        raise ValueError("H-PTO prediction requires a valid quantile and positive simulation sizes")

    daily = data.daily_split(role).sort_values("decision_day", kind="stable").reset_index(drop=True)
    orders = data.order_split(role).reset_index(drop=True)
    grouped = orders.groupby("decision_day", sort=False).indices
    quantiles = np.empty(len(daily), dtype=np.float64)
    for position, day in enumerate(daily.itertuples(index=False)):
        indices = np.asarray(grouped.get(day.decision_day, np.empty(0, dtype=np.int64)), dtype=np.int64)
        existing = orders.iloc[indices][PATIENT_FEATURES].to_numpy(np.float64)
        calendar = np.asarray([getattr(day, name) for name in CALENDAR_FEATURES], dtype=np.float64)
        history = np.asarray([getattr(day, name) for name in HISTORY_FEATURES], dtype=np.float64)
        simulations = np.zeros(draws, dtype=np.float64)
        patient_rng = np.random.default_rng(_derived_seed(seed, position, 0))
        for start in range(0, draws, chunk_paths):
            paths = min(chunk_paths, draws - start)
            design = calibration.counts.design(
                np.broadcast_to(calendar, (paths, len(calendar))),
                np.broadcast_to(history, (paths, len(history))),
            )
            new_count = np.clip(
                calibration.counts.new.sample(patient_rng, design), 0, calibration.counts.new_upper
            ).astype(np.int64)
            new_offsets = np.r_[0, np.cumsum(new_count, dtype=np.int64)]
            generated = calibration.patients.sample(
                patient_rng,
                int(new_offsets[-1]),
                np.zeros(int(new_offsets[-1]), dtype=np.float64),
            )
            features, offsets, nonempty = _packed_path_features(
                fitted, existing, generated, new_offsets, calendar, history
            )
            chunk_total = np.zeros(paths, dtype=np.float64)
            if len(nonempty):
                chunk_total[nonempty] = sample_packed_path_totals(
                    fitted,
                    features,
                    offsets,
                    seed=_derived_seed(seed, position, start, 1),
                )
            simulations[start : start + paths] = chunk_total
        quantiles[position] = np.quantile(simulations, tau, method="higher")
    if not np.isfinite(quantiles).all() or (quantiles < 0).any():
        raise RuntimeError("H-PTO produced invalid conditional quantiles")
    return quantiles[:, None]


__all__ = ["fit_hpto_pto", "load_hpto_training_data", "predict_hpto_pto"]
