"""Two-stage GB-PTO estimation with a fixed NB2 output family."""

from __future__ import annotations

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor

from dat_study.runtime import prepare_fit
from dat_study.tabular import PsiFeatures

from .model import (
    demand_counts,
    distribution_quantiles,
    nb2_negative_log_likelihood,
    profile_dispersion,
)


def _parameters(config):
    settings = dict(config["gb_pto"])
    for key in ("demand_unit", "minimum_mean", "minimum_dispersion", "maximum_dispersion"):
        settings.pop(key)
    expected = {
        "learning_rate": 0.05,
        "max_leaf_nodes": 15,
        "min_samples_leaf": 20,
        "max_iter": 200,
        "l2_regularization": 0.001,
    }
    if settings != expected:
        raise ValueError("GB-PTO requires the frozen gradient-boosting parameters")
    return settings


def _mean(model, features, minimum: float):
    values = np.asarray(model.predict(features), dtype=float).reshape(-1)
    if not np.isfinite(values).all():
        raise RuntimeError("GB-PTO produced nonfinite conditional means")
    return np.maximum(values, float(minimum))


def _check_features(values):
    values = np.asarray(values, dtype=float)
    if values.ndim != 2 or values.shape[1] != 23 or not np.isfinite(values).all():
        raise ValueError("GB-PTO requires finite standardized 23-dimensional inputs")
    return values


def fit_predict(data, config, recipe=None):
    training, evaluation, validation, _epochs = prepare_fit(data, config, recipe)
    features = PsiFeatures().fit(data)
    train_x = _check_features(features.transform(data, training.daily))
    evaluation_x = _check_features(features.transform(data, evaluation.daily))
    settings = config["gb_pto"]
    unit = float(settings["demand_unit"])
    minimum_mean = float(settings["minimum_mean"])
    counts = demand_counts(training.daily.D.to_numpy(float), unit)
    model = HistGradientBoostingRegressor(
        loss="poisson",
        early_stopping=False,
        random_state=int(config["seed"]),
        **_parameters(config),
    ).fit(train_x, counts)
    train_mean = _mean(model, train_x, minimum_mean)
    dispersion, profile_nll = profile_dispersion(
        counts,
        train_mean,
        minimum=float(settings["minimum_dispersion"]),
        maximum=float(settings["maximum_dispersion"]),
    )
    evaluation_mean = _mean(model, evaluation_x, minimum_mean)
    prediction = distribution_quantiles(evaluation_mean, dispersion, config["taus"], unit)
    validation_nll = None
    if validation is not None:
        validation_x = _check_features(features.transform(data, validation.daily))
        validation_mean = _mean(model, validation_x, minimum_mean)
        validation_counts = demand_counts(validation.daily.D.to_numpy(float), unit)
        validation_nll = nb2_negative_log_likelihood(validation_counts, validation_mean, dispersion)
    parameters = _parameters(config)
    result = {
        "epochs": 0,
        "distribution": "negative_binomial_nb2",
        "mean_estimator": "hist_gradient_boosting_poisson_deviance",
        "parameters": parameters,
        "demand_unit": unit,
        "dispersion": dispersion,
        "dispersion_estimator": "exact_nb2_profile_likelihood",
        "training_profile_nll": profile_nll,
        "validation_nll": validation_nll,
    }
    artifact = {
        "features": features,
        "model": model,
        "distribution": "negative_binomial_nb2",
        "demand_unit": unit,
        "input_dimension": 23,
        "dispersion": dispersion,
        "minimum_mean": minimum_mean,
    }
    return prediction, result, artifact
