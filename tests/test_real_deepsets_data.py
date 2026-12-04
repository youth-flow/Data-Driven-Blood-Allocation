from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from dat_study.data import NumericScaler
from dat_study.real_deepsets_data import (
    CALENDAR_COLUMNS,
    HISTORY_COLUMNS,
    PATIENT_COLUMNS,
    SUMMARY_COLUMNS,
    X_COLUMNS,
    X_TILDE_COLUMNS,
    build_real_split,
)


class _FakeRealData:
    order_num_cols = list(PATIENT_COLUMNS)
    order_cat_cols = []
    day_cols = [*CALENDAR_COLUMNS, "n_orders", *SUMMARY_COLUMNS, *HISTORY_COLUMNS]

    def __init__(self):
        dates = pd.to_datetime(["2018-01-01", "2018-01-02"])
        values = {name: np.arange(2, dtype=float) + index for index, name in enumerate(self.day_cols)}
        values["n_orders"] = np.array([2.0, 1.0])
        self.daily = pd.DataFrame(
            {
                "decision_day": dates,
                "D": [5.0, 2.0],
                "It": [100.0, 120.0],
                **values,
            }
        )
        # Deliberately interleave days: the adapter must group by date rather
        # than assume file order is already day-contiguous.
        matrix = np.arange(3 * len(PATIENT_COLUMNS), dtype=float).reshape(3, -1)
        self.orders = pd.DataFrame(matrix, columns=PATIENT_COLUMNS)
        self.orders.insert(0, "order_label_observed", [True, True, False])
        self.orders.insert(0, "real_demand", [2.0, 1.0, 3.0])
        self.orders.insert(0, "decision_day", dates[[0, 1, 0]])
        day_state = {name: {"mean": 0.0, "std": 1.0} for name in self.day_cols}
        order_state = {name: {"mean": 0.0, "std": 1.0} for name in PATIENT_COLUMNS}
        self.day_scaler = NumericScaler(self.day_cols, day_state)
        self.order_scaler = NumericScaler(PATIENT_COLUMNS, order_state)
        self.inventory_scaler = NumericScaler(["It"], {"It": {"mean": 100.0, "std": 10.0}})

    def daily_split(self, split):
        assert split == "train"
        return self.daily.copy()

    def order_split(self, split):
        assert split == "train"
        return self.orders.copy()


def test_final_real_feature_contract_dimensions_and_names():
    assert len(PATIENT_COLUMNS) == 17
    assert len(X_COLUMNS) == 15
    assert len(SUMMARY_COLUMNS) == 8
    assert len(X_TILDE_COLUMNS) == 23
    assert X_COLUMNS[-2:] == ("It", "n_orders")
    assert "n_orders" not in SUMMARY_COLUMNS


def test_build_real_split_exposes_x_summary_tabular_and_padded_patients():
    data = _FakeRealData()
    result = build_real_split(data, "train")

    assert result.x.shape == (2, 15)
    assert result.summaries.shape == (2, 8)
    assert result.x_tilde.shape == (2, 23)
    assert result.patient_tokens.shape == (2, 2, 17)
    assert result.patient_counts.tolist() == [2, 1]
    np.testing.assert_allclose(result.x_tilde[:, :15], result.x)
    np.testing.assert_allclose(result.x_tilde[:, 15:], result.summaries)
    np.testing.assert_allclose(result.x[:, -2], [0.0, 2.0])  # standardized opening inventory
    np.testing.assert_allclose(result.x[:, -1], [2.0, 1.0])  # standardized N (identity fake scaler)
    np.testing.assert_allclose(
        result.patient_tokens[0, 0], data.orders.iloc[0][list(PATIENT_COLUMNS)].to_numpy(float)
    )
    np.testing.assert_allclose(
        result.patient_tokens[0, 1], data.orders.iloc[2][list(PATIENT_COLUMNS)].to_numpy(float)
    )
    assert result.patient_label_observed[0].tolist() == [True, False]
    assert result.patient_labels[0].tolist() == [2.0, 3.0]
    assert result.demand.tolist() == [5.0, 2.0]
    assert result.demand_existing.tolist() == [5.0, 1.0]
    assert result.demand_new.tolist() == [0.0, 1.0]
    assert result.inventory.tolist() == [100.0, 120.0]


def test_build_real_split_rejects_disagreement_between_mask_and_n_orders():
    data = _FakeRealData()
    data.daily.loc[0, "n_orders"] = 99
    with pytest.raises(ValueError, match="count disagrees"):
        build_real_split(data, "train")
