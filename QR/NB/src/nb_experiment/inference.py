"""Artifact inference for the fixed-state NB baseline."""

from dat_study.runtime import seed_everything
from dat_study.tabular import PsiFeatures

from .training import _new_model, predict


def predict_artifact(state, data, config):
    expected_dimension = int(config["nb"]["input_dimension"])
    if (
        state.get("distribution") != "negative_binomial_nb2"
        or float(state.get("demand_unit", 0)) != float(config["nb"]["demand_unit"])
        or expected_dimension != 22
        or config["nb"].get("inventory_enters_model") is not False
        or int(state.get("input_dimension", -1)) != expected_dimension
        or state.get("inventory_enters_model") is not False
    ):
        raise ValueError("Incompatible NB artifact")
    seed_everything(config["seed"])
    features = PsiFeatures().fit(data)
    model = _new_model(data, config)
    model.load_state_dict(state["model_state"], strict=True)
    return predict(model, features.transform(data, data.daily_split("eval")), config)
