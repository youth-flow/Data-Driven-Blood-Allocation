"""Artifact inference for fixed-dimensional DeepQR."""

from dat_study.runtime import seed_everything
from dat_study.tabular import PsiFeatures

from .training import new_model, predict


def predict_artifact(state, data, config):
    if state.get("input_dimension") != 23:
        raise ValueError("Incompatible DeepQR artifact")
    seed_everything(config["seed"])
    model = new_model(data, config)
    model.load_state_dict(state["model_state"], strict=True)
    features = PsiFeatures().fit(data).transform(data, data.daily_split("eval"))
    return predict(model, features, config)
