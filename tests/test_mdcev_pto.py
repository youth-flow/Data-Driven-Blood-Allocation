from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

import dat_study.mdcev_pto as pto
from axid_synthetic.mech_calibration import DAY_OPERATIONAL_FEATURES, PATIENT_FEATURES


def _fold():
    days = pd.to_datetime(["2020-01-01", "2020-01-02"])
    daily = pd.DataFrame(
        {
            "decision_day": days,
            "It": [300.0, 310.0],
            **{name: np.arange(2, dtype=float) + j for j, name in enumerate(DAY_OPERATIONAL_FEATURES)},
        }
    )
    orders = pd.DataFrame(
        {
            "decision_day": [days[1], days[1]],
            **{name: [float(j), float(j + 1)] for j, name in enumerate(PATIENT_FEATURES)},
        }
    )
    requested = []

    def daily_split(split):
        requested.append(("daily", split))
        return daily.copy()

    def order_split(split):
        requested.append(("orders", split))
        return orders.copy()

    return SimpleNamespace(
        eval_role="test",
        evaluation_roles=("validation", "test"),
        split={
            "train_start": "2013-01-18",
            "train_end": "2018-12-28",
            "validation_start": "2019-01-01",
            "validation_end": "2019-12-28",
            "test_start": "2020-01-01",
            "test_end": "2020-11-30",
        },
        order_num_cols=list(PATIENT_FEATURES),
        day_cols=list(DAY_OPERATIONAL_FEATURES),
        daily_split=daily_split,
        order_split=order_split,
        requested=requested,
    )


def test_predict_mdcev_pto_is_aligned_and_uses_fixed_mc(monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr(
        pto.MECHCalibration,
        "load",
        lambda _: SimpleNamespace(metadata={"train_start": "2013-01-18", "train_end": "2018-12-28"}),
    )
    monkeypatch.setattr(
        pto.LinearMDCEVFit,
        "load",
        lambda _: SimpleNamespace(
            selected_rank=2,
            phi_day_dimension=22,
            inventory_enters_phi=False,
            outside_good="linear",
        ),
    )

    class FakeMechanism:
        def __init__(self, calibration, fitted):
            pass

        def simulate_conditional_demand(self, patients, day, inventory, **kwargs):
            calls.append((patients.shape, day.copy(), inventory, kwargs))
            return np.array([1.0, 3.0, 2.0, 4.0]) + len(patients)

    monkeypatch.setattr(pto, "MECHDGP", FakeMechanism)
    fold = _fold()
    result = pto.predict_mdcev_pto(
        fold, tmp_path / "calibration.json", tmp_path / "fit.npz", draws=4, chunk_paths=2, seed=17
    )
    assert result.shape == (2, 1)
    assert result[:, 0].tolist() == [4.0, 6.0]
    assert calls[0][0] == (0, 17)
    assert calls[1][0] == (2, 17)
    assert calls[0][1].shape == calls[1][1].shape == (22,)
    np.testing.assert_array_equal(calls[0][1], np.arange(22, dtype=float))
    np.testing.assert_array_equal(calls[1][1], np.arange(22, dtype=float) + 1)
    assert calls[0][2] == 300.0
    assert calls[1][2] == 310.0
    assert calls[0][3] == {"draws": 4, "chunk_paths": 2, "seed": 17}
    assert calls[1][3]["seed"] == 18
    assert fold.requested == [("daily", "test"), ("orders", "test")]


def test_predict_mdcev_pto_supports_frozen_validation_role(monkeypatch, tmp_path):
    monkeypatch.setattr(
        pto.MECHCalibration,
        "load",
        lambda _: SimpleNamespace(metadata={"train_start": "2013-01-18", "train_end": "2018-12-28"}),
    )
    monkeypatch.setattr(
        pto.LinearMDCEVFit,
        "load",
        lambda _: SimpleNamespace(
            selected_rank=0,
            phi_day_dimension=22,
            inventory_enters_phi=False,
            outside_good="linear",
        ),
    )

    class FakeMechanism:
        def __init__(self, calibration, fitted):
            pass

        def simulate_conditional_demand(self, patients, day, inventory, **kwargs):
            return np.arange(4, dtype=float)

    monkeypatch.setattr(pto, "MECHDGP", FakeMechanism)
    fold = _fold()
    result = pto.predict_mdcev_pto(
        fold,
        tmp_path / "calibration.json",
        tmp_path / "fit.npz",
        draws=4,
        role="validation",
    )
    assert result.shape == (2, 1)
    assert fold.requested == [("daily", "validation"), ("orders", "validation")]


def test_predict_mdcev_pto_rejects_unknown_role(tmp_path):
    with pytest.raises(ValueError, match="role must be validation or test"):
        pto.predict_mdcev_pto(
            _fold(),
            tmp_path / "calibration.json",
            tmp_path / "fit.npz",
            draws=4,
            role="future",
        )


def test_predict_mdcev_pto_accepts_validation_selected_non_two_rank(monkeypatch, tmp_path):
    monkeypatch.setattr(
        pto.MECHCalibration,
        "load",
        lambda _: SimpleNamespace(metadata={"train_start": "2013-01-18", "train_end": "2018-12-28"}),
    )
    monkeypatch.setattr(
        pto.LinearMDCEVFit,
        "load",
        lambda _: SimpleNamespace(
            selected_rank=1,
            phi_day_dimension=22,
            inventory_enters_phi=False,
            outside_good="linear",
        ),
    )
    class FakeMechanism:
        def __init__(self, calibration, fitted):
            assert fitted.selected_rank == 1

        def simulate_conditional_demand(self, patients, day, inventory, **kwargs):
            return np.arange(4, dtype=float)

    monkeypatch.setattr(pto, "MECHDGP", FakeMechanism)
    result = pto.predict_mdcev_pto(_fold(), tmp_path / "calibration.json", tmp_path / "fit.npz", draws=4)
    assert result.shape == (2, 1)


def test_predict_mdcev_pto_rejects_inventory_augmented_phi_day_dimension(monkeypatch, tmp_path):
    monkeypatch.setattr(
        pto.MECHCalibration,
        "load",
        lambda _: SimpleNamespace(metadata={"train_start": "2013-01-18", "train_end": "2018-12-28"}),
    )
    monkeypatch.setattr(
        pto.LinearMDCEVFit,
        "load",
        lambda _: SimpleNamespace(
            selected_rank=2,
            phi_day_dimension=23,
            inventory_enters_phi=True,
            outside_good="linear",
        ),
    )
    with pytest.raises(ValueError, match="22-dimensional"):
        pto.predict_mdcev_pto(_fold(), tmp_path / "calibration.json", tmp_path / "fit.npz", draws=4)


def test_predict_mdcev_pto_rejects_non_three_way_or_late_calibration(monkeypatch, tmp_path):
    legacy = _fold()
    legacy.evaluation_roles = ("test",)
    with pytest.raises(ValueError, match="strict train/validation/test"):
        pto.predict_mdcev_pto(legacy, tmp_path / "calibration.json", tmp_path / "fit.npz", draws=4)

    monkeypatch.setattr(
        pto.MECHCalibration,
        "load",
        lambda _: SimpleNamespace(metadata={"train_start": "2013-01-18", "train_end": "2019-12-28"}),
    )
    with pytest.raises(ValueError, match="end of 2018"):
        pto.predict_mdcev_pto(_fold(), tmp_path / "calibration.json", tmp_path / "fit.npz", draws=4)
