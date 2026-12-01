"""Artifact inference for Set-QR."""

from dat_study.data import DailySets
from dat_study.runtime import seed_everything

from .training import new_model, predict


def predict_artifact(state, data, config):
    if state.get("architecture") != "DeepSets-mean-17+23":
        raise ValueError("Incompatible Set-QR artifact")
    seed_everything(config["seed"])
    model = new_model(data, config)
    model.load_state_dict(state["model_state"], strict=True)
    return predict(model, DailySets(data, "eval"), config)
