from pathlib import Path
import json

import numpy as np
import pandas as pd
import pytest

from axid_synthetic.mech_calibration import (
    CALENDAR_FEATURES,
    HISTORY_FEATURES,
    PATIENT_FEATURES,
    MECHCalibration,
)
from dat_study.data import FoldData
from dat_study.hpto_pto import (
    EXPECTED_SPLIT,
    FEATURE_NAMES,
    ROW_DAY_FEATURES,
    fit_hpto_pto,
    load_hpto_training_data,
    predict_hpto_pto,
)
from dat_study.io import sha256
from hpto import HPTOMLEFit, HierarchicalHurdleNB


ROOT = Path(__file__).resolve().parents[1]
REAL_FOLD = ROOT / "Data" / "processed_study2019_2020" / "study2019_2020"
REAL_CALIBRATION = ROOT / "outputs" / "new" / "artifacts" / "mech_calibration_train2013_2018.json"


@pytest.mark.skipif(
    not REAL_CALIBRATION.is_file() or not (REAL_FOLD / "manifest.json").is_file(),
    reason="private local fold is intentionally absent",
)
def test_current_private_training_panel_has_the_frozen_aggregate_contract():
    data = FoldData(REAL_FOLD)
    calibration = MECHCalibration.load(REAL_CALIBRATION)
    packed = load_hpto_training_data(data, calibration)
    assert packed.features.shape == (176_791, 39)
    assert packed.n_days == 2_171
    assert packed.n_positive == 17_311
    assert packed.feature_names == FEATURE_NAMES
    assert packed.provenance["inventory_enters_model"] is False
    np.testing.assert_allclose(packed.features.mean(axis=0), 0.0, rtol=0.0, atol=5e-12)
    np.testing.assert_allclose(packed.features.std(axis=0), 1.0, rtol=0.0, atol=5e-12)


class _NewCount:
    def sample(self, _rng, design):
        return np.arange(len(design), dtype=np.int64) % 2


class _Counts:
    new = _NewCount()
    new_upper = 1

    def design(self, calendar, history):
        assert np.asarray(calendar).shape[1] == len(CALENDAR_FEATURES)
        assert np.asarray(history).shape[1] == len(HISTORY_FEATURES)
        return np.zeros((len(calendar), 2), dtype=float)


class _Patients:
    def sample(self, _rng, size, deltas):
        result = np.zeros((int(size), len(PATIENT_FEATURES)), dtype=float)
        if size:
            result[:, 0] = np.asarray(deltas)
            result[:, 1:5] = [1.0, 0.0, 90.0, 28.0]
        return result


class _Calibration:
    metadata = {
        "train_start": EXPECTED_SPLIT["train_start"],
        "train_end": EXPECTED_SPLIT["train_end"],
    }
    counts = _Counts()
    patients = _Patients()

    @staticmethod
    def fingerprint():
        return "fake-calibration"


class _TestData:
    eval_role = "test"
    evaluation_roles = ("validation", "test")
    split = dict(EXPECTED_SPLIT)
    order_num_cols = list(PATIENT_FEATURES)
    day_cols = list(ROW_DAY_FEATURES)
    identity = "fake-data"

    def __init__(self, directory, inventory):
        self.directory = directory
        day = pd.Timestamp("2020-01-01")
        self.daily = pd.DataFrame(
            {
                "decision_day": [day],
                "It": [float(inventory)],
                **{name: [0.0] for name in CALENDAR_FEATURES},
                **{name: [0.0] for name in HISTORY_FEATURES},
            }
        )
        patient = np.zeros((2, len(PATIENT_FEATURES)), dtype=float)
        patient[:, 0] = [1.0, 2.0]
        patient[:, 1:5] = [[1.0, 0.0, 80.0, 25.0], [2.0, 1.0, 100.0, 30.0]]
        self.orders = pd.DataFrame(patient, columns=PATIENT_FEATURES)
        self.orders.insert(0, "decision_day", day)
        self.requested_splits = []

    def daily_split(self, split):
        self.requested_splits.append(("daily", split))
        assert split == "test"
        return self.daily.copy()

    def order_split(self, split):
        self.requested_splits.append(("orders", split))
        assert split == "test"
        return self.orders.copy()


def _fake_fit():
    model = HierarchicalHurdleNB(len(FEATURE_NAMES))
    return HPTOMLEFit.from_model(
        model,
        {"converged": True},
        FEATURE_NAMES,
        0.5,
        np.zeros(len(FEATURE_NAMES)),
        np.ones(len(FEATURE_NAMES)),
        {
            "data_identity": "fake-data",
            "calibration_fingerprint": "fake-calibration",
            "training_period": [EXPECTED_SPLIT["train_start"], EXPECTED_SPLIT["train_end"]],
            "inventory_enters_model": False,
        },
    )


def test_prediction_reads_only_visible_test_patients_and_is_inventory_invariant(tmp_path, monkeypatch):
    calibration = _Calibration()
    monkeypatch.setattr("dat_study.hpto_pto.MECHCalibration.load", lambda _path: calibration)
    low_inventory = _TestData(tmp_path, 1.0)
    high_inventory = _TestData(tmp_path, 10_000.0)
    fitted = _fake_fit()
    low = predict_hpto_pto(low_inventory, tmp_path / "calibration.json", fitted, draws=16, chunk_paths=5, seed=7)
    high = predict_hpto_pto(high_inventory, tmp_path / "calibration.json", fitted, draws=16, chunk_paths=5, seed=7)
    np.testing.assert_array_equal(low, high)
    assert low.shape == (1, 1) and np.isfinite(low).all() and (low >= 0).all()
    assert low_inventory.requested_splits == [("daily", "test"), ("orders", "test")]
    assert high_inventory.requested_splits == [("daily", "test"), ("orders", "test")]


def test_prediction_rejects_training_role(tmp_path, monkeypatch):
    monkeypatch.setattr("dat_study.hpto_pto.MECHCalibration.load", lambda _path: _Calibration())
    with pytest.raises(ValueError, match="validation or test"):
        predict_hpto_pto(
            _TestData(tmp_path, 1.0),
            tmp_path / "calibration.json",
            _fake_fit(),
            role="train",
            draws=2,
        )


def test_hpto_artifact_contains_parameters_scaler_and_aggregate_metadata_only(tmp_path):
    path = tmp_path / "hpto.npz"
    _fake_fit().save(path)
    with np.load(path, allow_pickle=False) as archive:
        names = set(archive.files)
        assert {"feature_center", "feature_scale", "metadata"} <= names
        assert not names & {"features", "patients", "outcomes", "day_index", "offsets", "decision_day"}
        assert all(name.startswith("state__") for name in names - {"feature_center", "feature_scale", "metadata"})


def test_training_loader_rejects_patient_table_that_fails_manifest_hash(tmp_path):
    patient_name = "mdcev_patient_days.csv"
    (tmp_path / "data_feature_schema.json").write_text(
        json.dumps(
            {
                "order_num_cols": list(PATIENT_FEATURES),
                "order_cat_cols": [],
                "day_feature_cols": list(ROW_DAY_FEATURES),
                "daily_table": "daily_features.csv",
                "mdcev_patient_day_table": patient_name,
            }
        ),
        encoding="utf-8",
    )
    (tmp_path / "daily_features.csv").write_text("placeholder\n", encoding="utf-8")
    patient_path = tmp_path / patient_name
    patient_path.write_text("original\n", encoding="utf-8")
    (tmp_path / "manifest.json").write_text(
        json.dumps({"artifacts": {patient_name: sha256(patient_path)}}), encoding="utf-8"
    )
    patient_path.write_text("tampered\n", encoding="utf-8")
    with pytest.raises(ValueError, match="manifest hash"):
        load_hpto_training_data(_TestData(tmp_path, 1.0), _Calibration())


def test_formal_fit_fails_closed_before_saving_nonconverged_mle(tmp_path, monkeypatch):
    fitted = _fake_fit()
    fitted.diagnostics = {
        "converged": False,
        "gradient_inf": 0.2,
        "quadrature_error_per_day": 0.01,
    }
    monkeypatch.setattr("dat_study.hpto_pto.MECHCalibration.load", lambda _path: _Calibration())
    monkeypatch.setattr("dat_study.hpto_pto.load_hpto_training_data", lambda *_args: object())
    monkeypatch.setattr("dat_study.hpto_pto.fit_hpto", lambda *_args, **_kwargs: fitted)
    artifact = tmp_path / "must-not-exist.npz"
    with pytest.raises(RuntimeError, match="did not converge"):
        fit_hpto_pto(_TestData(tmp_path, 1.0), tmp_path / "calibration.json", artifact_path=artifact)
    assert not artifact.exists()
