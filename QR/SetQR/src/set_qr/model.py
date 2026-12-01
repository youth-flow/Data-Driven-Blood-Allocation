"""DeepSets model for direct conditional-quantile estimation."""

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


def _mlp(input_dim, widths, output_dim, dropout):
    layers: list[nn.Module] = []
    current = int(input_dim)
    for width in widths:
        layers.extend([nn.Linear(current, int(width)), nn.ReLU()])
        if dropout:
            layers.append(nn.Dropout(float(dropout)))
        current = int(width)
    layers.append(nn.Linear(current, int(output_dim)))
    return nn.Sequential(*layers)


class SetQuantileNet(nn.Module):
    """Mean-pooled patient encoder fused with the full 23-dimensional day state."""

    def __init__(self, metadata, config, initial):
        super().__init__()
        settings = config["set_qr"]
        patient = [int(value) for value in settings["patient_hidden_dims"]]
        day = [int(value) for value in settings["day_hidden_dims"]]
        head = [int(value) for value in settings["head_hidden_dims"]]
        if (
            int(metadata["order_num_dim"]) != 17
            or int(metadata["day_feature_dim"]) != 23
            or patient != [64, 32]
            or day != [64, 32]
            or head != [64]
        ):
            raise ValueError("Set-QR requires the frozen 17-(64,32), 23-(64,32), head-64 architecture")
        category_sizes = [
            min(int(settings["embedding_dim_cap"]), max(2, math.ceil(cardinality**0.25 * 2)))
            for cardinality in metadata["order_cat_cardinalities"]
        ]
        self.embeddings = nn.ModuleList(
            [
                nn.Embedding(cardinality, size, padding_idx=0)
                for cardinality, size in zip(metadata["order_cat_cardinalities"], category_sizes)
            ]
        )
        dropout = float(settings.get("dropout", 0.0))
        self.patient_encoder = _mlp(17 + sum(category_sizes), patient[:-1], patient[-1], dropout)
        self.day_encoder = _mlp(23, day[:-1], day[-1], dropout)
        self.head = _mlp(patient[-1] + day[-1], head, len(initial), dropout)
        self.minimum = float(settings.get("minimum_parameter", 1e-6))
        if self.minimum <= 0:
            raise ValueError("Set-QR minimum parameter must be positive")
        nn.init.zeros_(self.head[-1].weight)
        with torch.no_grad():
            self.head[-1].bias.copy_(torch.tensor([_inverse_softplus(value) for value in initial]))

    def forward(self, batch):
        embedded = [layer(batch["order_cat"][:, :, j]) for j, layer in enumerate(self.embeddings)]
        patients = self.patient_encoder(torch.cat([batch["order_num"], *embedded], dim=-1))
        mask = batch["order_mask"].to(patients.dtype)
        pooled = (patients * mask.unsqueeze(-1)).sum(dim=1) / mask.sum(dim=1, keepdim=True).clamp_min(1.0)
        day = self.day_encoder(batch["day_features"])
        quantiles = F.softplus(self.head(torch.cat([pooled, day], dim=-1))) + self.minimum
        return torch.sort(quantiles, dim=-1).values


def quantile_loss(prediction, demand, config):
    residual = demand[:, None] - prediction
    tau = prediction.new_tensor(config["taus"])[None, :]
    return torch.maximum(tau * residual, (tau - 1) * residual).mean()
