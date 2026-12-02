"""Artifact inference for GB-PTO."""

import numpy as np

from .model import distribution_quantiles
from .training import _check_features


def predict_artifact(state, data, config):
    if (
        state.get("distribution") != "negative_binomial_nb2"
        or int(state.get("input_dimension", -1)) != 23
        or float(state.get("demand_unit", 0)) != float(config["gb_pto"]["demand_unit"])
    ):
        raise ValueError("Incompatible GB-PTO artifact")
    roles = tuple(getattr(data, "evaluation_roles", (getattr(data, "eval_role", "eval"),)))
    daily = data.daily_split("test") if "test" in roles else data.daily_split("eval")
    x = _check_features(state["features"].transform(data, daily))
    mean = np.maximum(np.asarray(state["model"].predict(x), float), float(state["minimum_mean"]))
    return distribution_quantiles(mean, float(state["dispersion"]), config["taus"], float(state["demand_unit"]))
