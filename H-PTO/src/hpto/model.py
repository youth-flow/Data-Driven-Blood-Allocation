"""Hurdle-logit and shifted-NB2 model with correlated day intercepts."""

from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F


def inverse_softplus(value: float) -> float:
    value = float(value)
    if not math.isfinite(value) or value <= 0:
        raise ValueError("Softplus initialization must be finite and positive")
    return value if value > 20.0 else math.log(math.expm1(value))


class HierarchicalHurdleNB(nn.Module):
    """Two generalized-linear equations; both bilinear interaction matrices are zero."""

    def __init__(
        self,
        input_dim: int,
        *,
        initial_positive_rate=0.1,
        initial_count_mean=4.0,
        initial_dispersion=2.5,
        initial_day_scale=0.1,
        minimum_parameter=1e-6,
    ):
        super().__init__()
        if int(input_dim) <= 0:
            raise ValueError("H-PTO input dimension must be positive")
        rate = float(initial_positive_rate)
        if not 0 < rate < 1:
            raise ValueError("Initial positive rate must lie in (0, 1)")
        self.input_dim = int(input_dim)
        self.minimum_parameter = float(minimum_parameter)
        self.hurdle = nn.Linear(self.input_dim, 1, bias=True, dtype=torch.float64)
        self.amount = nn.Linear(self.input_dim, 1, bias=True, dtype=torch.float64)
        nn.init.zeros_(self.hurdle.weight)
        nn.init.constant_(self.hurdle.bias, math.log(rate / (1.0 - rate)))
        nn.init.zeros_(self.amount.weight)
        nn.init.constant_(self.amount.bias, math.log(float(initial_count_mean)))
        self.raw_dispersion = nn.Parameter(
            torch.tensor(inverse_softplus(initial_dispersion), dtype=torch.float64)
        )
        scale = inverse_softplus(initial_day_scale)
        self.raw_sigma_hurdle = nn.Parameter(torch.tensor(scale, dtype=torch.float64))
        self.raw_sigma_amount = nn.Parameter(torch.tensor(scale, dtype=torch.float64))
        self.raw_correlation = nn.Parameter(torch.tensor(0.0, dtype=torch.float64))

    def fixed_predictors(self, features):
        return self.hurdle(features).squeeze(-1), self.amount(features).squeeze(-1)

    def distribution_parameters(self):
        floor = self.minimum_parameter
        dispersion = F.softplus(self.raw_dispersion) + floor
        sigma_hurdle = F.softplus(self.raw_sigma_hurdle) + floor
        sigma_amount = F.softplus(self.raw_sigma_amount) + floor
        correlation = (1.0 - floor) * torch.tanh(self.raw_correlation)
        return dispersion, sigma_hurdle, sigma_amount, correlation
