"""Fixed tabular views of the current 17+22+1 information contract."""

import numpy as np


def ordered_quantiles(values):
    """Fixed rearrangement for independently fitted quantiles; never uses labels."""
    values = np.asarray(values, dtype=float)
    if values.ndim != 2 or not np.isfinite(values).all():
        raise ValueError("Invalid quantile predictions")
    return np.sort(np.maximum(values, 0), axis=1)


class PsiFeatures:
    """Use only the 22 standardized operational-day features.

    The nine visible-patient summaries are part of the day state, so tabular
    baselines need no second hand-crafted summary layer.  Patient-level neural
    baselines receive the standardized 17-dimensional token plus that state.
    Opening inventory is deliberately excluded from prediction and remains a
    separate input to the downstream replenishment decision.
    """

    def fit(self, data):
        if data.schema.get("schema_version") not in {"morning_t_v1", "synthetic_mech_dgp_v1"}:
            raise ValueError("Unsupported tabular feature contract")
        if len(data.order_num_cols) != 17 or len(data.day_cols) != 22:
            raise ValueError("The current feature contract is patient=17 and operational day=22")
        return self

    def transform(self, data, daily):
        return data.day_scaler.transform(daily)

    def patient_input(self, data, orders):
        unique_days = (
            data.daily.loc[data.daily.decision_day.isin(orders.decision_day), ["decision_day", *data.day_cols]]
            .drop_duplicates("decision_day")
            .reset_index(drop=True)
        )
        day_state = self.transform(data, unique_days)
        lookup = {day: value for day, value in zip(unique_days.decision_day.to_numpy(), day_state)}
        repeated = np.vstack([lookup[day] for day in orders.decision_day.to_numpy()])
        return np.column_stack([data.order_scaler.transform(orders), repeated])
