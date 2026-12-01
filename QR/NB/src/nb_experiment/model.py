"""Negative-binomial MLP for half-unit daily blood demand."""

from __future__ import annotations

import math

import numpy as np
from scipy.stats import nbinom
import torch
from torch import nn
from torch.nn import functional as F


def _inverse_softplus(value: float) -> float:
    value = float(value)
    if not math.isfinite(value) or value <= 0:
        raise ValueError("Softplus initialization must be finite and positive")
    return value if value > 20.0 else math.log(math.expm1(value))


def demand_counts(demand, unit: float) -> np.ndarray:
    """Map exact half-unit demand onto the nonnegative integer NB support."""

    unit = float(unit)
    values = np.asarray(demand, dtype=float)
    if unit <= 0 or not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("Demand and its unit must be finite and nonnegative")
    scaled = values / unit
    rounded = np.rint(scaled)
    if not np.allclose(scaled, rounded, rtol=0.0, atol=1e-8):
        raise ValueError("Daily demand does not lie on the configured unit grid")
    return rounded.astype(np.float32)


def moment_initialization(counts) -> tuple[float, float]:
    """Return stable NB2 mean and dispersion starts from training counts."""

    values = np.asarray(counts, dtype=float).reshape(-1)
    if not len(values) or not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("Training counts must be finite, nonnegative, and nonempty")
    mean = max(float(values.mean()), 1e-3)
    variance = float(values.var(ddof=1)) if len(values) > 1 else mean
    dispersion = mean * mean / max(variance - mean, mean * 1e-3)
    return mean, max(dispersion, 1e-3)


class NegativeBinomialMLP(nn.Module):
    """Conditional NB2 mean with one globally identified dispersion parameter."""

    def __init__(self, input_dim: int, config, initial_mean: float, initial_dispersion: float):
        super().__init__()
        settings = config["nb"]
        widths = [int(value) for value in settings["hidden_dims"]]
        configured_dim = int(settings["input_dimension"])
        if settings.get("inventory_enters_model") is not False:
            raise ValueError("NB must exclude opening inventory from prediction")
        if int(input_dim) != configured_dim or configured_dim != 22 or widths != [64, 32]:
            raise ValueError("NB requires the frozen 22-64-32 architecture")
        layers = []
        previous = int(input_dim)
        dropout = float(settings.get("dropout", 0.0))
        for width in widths:
            layers.extend([nn.Linear(previous, width), nn.ReLU()])
            if dropout:
                layers.append(nn.Dropout(dropout))
            previous = width
        self.encoder = nn.Sequential(*layers)
        self.mean_head = nn.Linear(previous, 1)
        self.raw_dispersion = nn.Parameter(torch.tensor(_inverse_softplus(initial_dispersion)))
        self.minimum = float(settings.get("minimum_parameter", 1e-6))
        if self.minimum <= 0:
            raise ValueError("NB minimum parameter must be positive")
        nn.init.zeros_(self.mean_head.weight)
        nn.init.constant_(self.mean_head.bias, _inverse_softplus(initial_mean))

    def forward(self, features):
        mean = F.softplus(self.mean_head(self.encoder(features)).squeeze(-1)) + self.minimum
        dispersion = F.softplus(self.raw_dispersion) + self.minimum
        return mean, dispersion


def negative_log_likelihood(mean, dispersion, counts):
    """NB2 likelihood with Var(Z|x)=mu+mu^2/r."""

    logits = torch.log(mean) - torch.log(dispersion)
    distribution = torch.distributions.NegativeBinomial(total_count=dispersion, logits=logits)
    return -distribution.log_prob(counts).mean()


def distribution_quantiles(mean, dispersion: float, taus, unit: float) -> np.ndarray:
    """Return ordered demand quantiles in the original blood-unit scale."""

    mean = np.asarray(mean, dtype=float).reshape(-1)
    taus = np.asarray(taus, dtype=float).reshape(-1)
    dispersion = float(dispersion)
    unit = float(unit)
    if (
        not len(mean)
        or not len(taus)
        or not np.isfinite(mean).all()
        or (mean <= 0).any()
        or not math.isfinite(dispersion)
        or dispersion <= 0
        or not np.all((taus > 0) & (taus < 1))
        or unit <= 0
    ):
        raise ValueError("Invalid negative-binomial quantile arguments")
    success_probability = dispersion / (dispersion + mean)
    values = nbinom.ppf(taus[None, :], dispersion, success_probability[:, None]) * unit
    if not np.isfinite(values).all() or (values < 0).any():
        raise RuntimeError("Negative-binomial quantile evaluation failed")
    return np.maximum.accumulate(values, axis=1)
