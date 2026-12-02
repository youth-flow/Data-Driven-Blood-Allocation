"""Training entry point for L-PTO."""

import numpy as np

from dat_study.tabular import PsiFeatures

from .model import LinearNB2


def fit_predict(data, config, recipe=None):
    del recipe
    np.random.seed(int(config["seed"]))
    training = data.daily_split("train")
    evaluation_role = "test" if "test" in getattr(data, "evaluation_roles", ()) else "eval"
    evaluation = data.daily_split(evaluation_role)
    features = PsiFeatures().fit(data)
    train_x = features.transform(data, training)
    evaluation_x = features.transform(data, evaluation)
    model, diagnostics = LinearNB2.fit(train_x, training.D.to_numpy(float), config["l_pto"])
    prediction = model.quantiles(evaluation_x, config["taus"])
    result = {
        "epochs": 0,
        "optimizer_steps": diagnostics["iterations"],
        "distribution": "negative_binomial_nb2",
        "demand_unit": model.demand_unit,
        "l2": model.l2,
        **diagnostics,
    }
    return prediction, result, model.state()
