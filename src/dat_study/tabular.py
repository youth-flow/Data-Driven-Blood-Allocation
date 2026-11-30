"""Training-fitted tabular inputs built exclusively from observable pre-decision fields."""

import numpy as np


def ordered_quantiles(values):
    """Fixed rearrangement for independently fitted quantiles; never uses labels."""
    values = np.asarray(values, dtype=float)
    if values.ndim != 2 or not np.isfinite(values).all():
        raise ValueError("Invalid quantile predictions")
    return np.sort(np.maximum(values, 0), axis=1)


class PsiFeatures:
    """Fixed pre-decision summaries built from the authorized patient set.

    AXID-DC v10 uses Hb in its original direction everywhere in the model
    interface.  Its cached ``u_hb``/``r_hb`` column names are retained for
    artifact compatibility, but they contain products with normalized Hb,
    never a haemoglobin-shortage transform.
    """

    V8_COLUMNS = ["ur", "u_hb", "r_hb", "u_min", "u_max", "r_min", "r_max", "hb_min", "hb_max"]
    V6_COLUMNS = ["ur", "us", "rs", "u_min", "u_max", "r_min", "r_max", "s_min", "s_max"]
    V4_COLUMNS = [
        "u2",
        "v2",
        "uv",
        "ur",
        "vr",
        "us",
        "vs",
        "rs",
        "u_min",
        "u_max",
        "v_min",
        "v_max",
        "r_min",
        "r_max",
    ]

    def fit(self, data):
        self.version = (
            11
            if data.schema.get("schema_version") == "synthetic_mech_dgp_v1"
            else int(data.schema.get("generator_version", 4))
        )
        self.columns = (
            []
            if self.version == 11
            else self.V8_COLUMNS
            if self.version in {9, 10}
            else self.V6_COLUMNS
            if self.version in {6, 7, 8}
            else self.V4_COLUMNS
        )
        return self

    def _daily_summary(self, data, daily):
        if self.version == 11:
            # MECH-DGP already carries the authorized A- summaries in X_t.
            return np.empty((len(daily), 0), dtype=float)
        cached = [f"psi_{name}" for name in self.V8_COLUMNS]
        if self.version == 10 and all(name in daily.columns for name in cached):
            return daily[cached].to_numpy(float)
        orders = data.orders[data.orders.decision_day.isin(daily.decision_day)].copy()
        if self.version in {9, 10}:
            if self.version == 10:
                orders["u_scaled"] = orders["u"] / 10.0
                orders["hb_scaled"] = (orders["hb"] - 42.0) / 128.0
            else:
                orders["u_scaled"] = orders["u"]
                # v9's historical feature contract used the reverse Hb scale.
                orders["hb_scaled"] = 1.0 - orders["hb"]
            orders["ur"] = orders["u_scaled"] * orders["r"]
            orders["u_hb"] = orders["u_scaled"] * orders["hb_scaled"]
            orders["r_hb"] = orders["r"] * orders["hb_scaled"]
            summary = orders.groupby("decision_day").agg(
                ur=("ur", "mean"),
                u_hb=("u_hb", "mean"),
                r_hb=("r_hb", "mean"),
                u_min=("u_scaled", "min"),
                u_max=("u_scaled", "max"),
                r_min=("r", "min"),
                r_max=("r", "max"),
                hb_min=("hb_scaled", "min"),
                hb_max=("hb_scaled", "max"),
            )
        elif self.version in {6, 7, 8}:
            orders["ur"] = orders["u"] * orders["r"]
            orders["us"] = orders["u"] * orders["s"]
            orders["rs"] = orders["r"] * orders["s"]
            summary = orders.groupby("decision_day").agg(
                ur=("ur", "mean"),
                us=("us", "mean"),
                rs=("rs", "mean"),
                u_min=("u", "min"),
                u_max=("u", "max"),
                r_min=("r", "min"),
                r_max=("r", "max"),
                s_min=("s", "min"),
                s_max=("s", "max"),
            )
        else:
            orders["u2"] = orders["u"] ** 2
            orders["v2"] = orders["v"] ** 2
            orders["uv"] = orders["u"] * orders["v"]
            orders["ur"] = orders["u"] * orders["risk"]
            orders["vr"] = orders["v"] * orders["risk"]
            orders["us"] = orders["u"] * orders["surgery_type"]
            orders["vs"] = orders["v"] * orders["surgery_type"]
            orders["rs"] = orders["risk"] * orders["surgery_type"]
            summary = orders.groupby("decision_day").agg(
                u2=("u2", "mean"),
                v2=("v2", "mean"),
                uv=("uv", "mean"),
                ur=("ur", "mean"),
                vr=("vr", "mean"),
                us=("us", "mean"),
                vs=("vs", "mean"),
                rs=("rs", "mean"),
                u_min=("u", "min"),
                u_max=("u", "max"),
                v_min=("v", "min"),
                v_max=("v", "max"),
                r_min=("risk", "min"),
                r_max=("risk", "max"),
            )
        aligned = daily[["decision_day"]].merge(summary, left_on="decision_day", right_index=True, how="left")
        return aligned[self.columns].fillna(0.0).to_numpy(float)

    def transform(self, data, daily):
        return np.column_stack([data.context(daily), self._daily_summary(data, daily)])

    def patient_input(self, data, orders):
        unique_days = (
            data.daily.loc[data.daily.decision_day.isin(orders.decision_day), ["decision_day", *data.day_cols, "It"]]
            .drop_duplicates("decision_day")
            .reset_index(drop=True)
        )
        psi = self.transform(data, unique_days)
        lookup = {day: value for day, value in zip(unique_days.decision_day.to_numpy(), psi)}
        psi_rows = np.vstack([lookup[day] for day in orders.decision_day.to_numpy()])
        if self.version == 11:
            return np.column_stack([data.order_scaler.transform(orders), psi_rows])
        if self.version in {9, 10}:
            if self.version == 10:
                patient = np.column_stack(
                    [
                        orders["u"].to_numpy(float) / 10.0,
                        orders["r"].to_numpy(float),
                        (orders["hb"].to_numpy(float) - 42.0) / 128.0,
                    ]
                )
            else:
                patient = orders[["u", "r", "hb"]].to_numpy(float)
            return np.column_stack(
                [
                    patient,
                    psi_rows,
                ]
            )
        if self.version in {6, 7, 8}:
            return np.column_stack(
                [
                    orders["u"].to_numpy(float),
                    orders["r"].to_numpy(float),
                    orders["s"].to_numpy(float),
                    psi_rows,
                ]
            )
        return np.column_stack(
            [
                orders["u"].to_numpy(float),
                orders["v"].to_numpy(float),
                orders["risk"].to_numpy(float),
                orders["surgery_type"].to_numpy(float),
                psi_rows,
            ]
        )
