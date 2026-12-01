"""Fixed-dimensional neural quantile regression."""

from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F


def _inverse_softplus(value: float) -> float:
    value = float(value)
    if not math.isfinite(value) or value <= 0:
        raise ValueError("Quantile initialization must be finite and positive")
    return value if value > 20.0 else math.log(math.expm1(value))


class FixedQuantileMLP(nn.Module):
    """The frozen 23-64-32 MLP used by DeepQR."""

    def __init__(self, input_dim: int, config, initial):
        super().__init__()
        settings = config["deep_qr"]
        widths = [int(value) for value in settings["hidden_dims"]]
        if int(input_dim) != 23 or widths != [64, 32]:
            raise ValueError("DeepQR requires the frozen 23-64-32 architecture")
        dropout = float(settings.get("dropout", 0.0))
        layers: list[nn.Module] = []
        previous = int(input_dim)
        for width in widths:
            layers.extend([nn.Linear(previous, width), nn.ReLU()])
            if dropout:
                layers.append(nn.Dropout(dropout))
            previous = width
        self.encoder = nn.Sequential(*layers)
        self.head = nn.Linear(previous, len(initial))
        self.minimum = float(settings.get("minimum_parameter", 1e-6))
        if self.minimum <= 0:
            raise ValueError("DeepQR minimum parameter must be positive")
        nn.init.zeros_(self.head.weight)
        with torch.no_grad():
            self.head.bias.copy_(torch.tensor([_inverse_softplus(value) for value in initial]))

    def forward(self, features):
        quantiles = F.softplus(self.head(self.encoder(features))) + self.minimum
        return torch.sort(quantiles, dim=-1).values


def quantile_loss(prediction, demand, config):
    residual = demand[:, None] - prediction
    tau = prediction.new_tensor(config["taus"])[None, :]
    return torch.maximum(tau * residual, (tau - 1) * residual).mean()
