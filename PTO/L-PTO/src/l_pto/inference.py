"""Artifact inference for L-PTO."""

from dat_study.tabular import PsiFeatures

from .model import LinearNB2


def predict_artifact(state, data, config):
    model = LinearNB2.from_state(state)
    features = PsiFeatures().fit(data)
    evaluation = data.daily_split("eval")
    return model.quantiles(features.transform(data, evaluation), config["taus"])
