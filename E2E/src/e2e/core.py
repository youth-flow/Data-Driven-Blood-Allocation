"""End-to-end conditional-quantile models.

The public E2E family contains exactly three representations: a linear
quantile regressor, a fixed-dimensional MLP, and a permutation-invariant
DeepSets model.  Domain-specific dimensions are constructor arguments so the
same implementation serves the controlled synthetic and private real-data
experiments.
"""

from __future__ import annotations

import math

import numpy as np
import torch
from sklearn.linear_model import QuantileRegressor
from torch import Tensor, nn
from torch.nn import functional as F


def pinball_loss(prediction: Tensor, target: Tensor, tau: float) -> Tensor:
    """Return the mean pinball loss at ``tau``."""

    if not 0.0 < float(tau) < 1.0:
        raise ValueError("tau must lie strictly between zero and one")
    residual = target - prediction
    return torch.maximum(float(tau) * residual, (float(tau) - 1.0) * residual).mean()


def huberized_pinball_loss(prediction: Tensor, target: Tensor, tau: float, delta: float) -> Tensor:
    """Smooth the absolute-value kink in pinball loss with a Huber envelope."""

    if not 0.0 < float(tau) < 1.0 or float(delta) <= 0.0:
        raise ValueError("tau and delta are invalid")
    residual = target - prediction
    magnitude = residual.abs()
    smooth_absolute = torch.where(
        magnitude <= float(delta),
        0.5 * magnitude.square() / float(delta),
        magnitude - 0.5 * float(delta),
    )
    weight = torch.where(residual >= 0.0, float(tau), 1.0 - float(tau))
    return (weight * smooth_absolute).mean()


def softplus_pinball_loss(prediction: Tensor, target: Tensor, tau: float, temperature: float) -> Tensor:
    """Use a softplus approximation of the positive part in pinball loss."""

    if not 0.0 < float(tau) < 1.0 or float(temperature) <= 0.0:
        raise ValueError("tau and temperature are invalid")
    residual = target - prediction
    return (float(tau) * residual + float(temperature) * F.softplus(-residual / float(temperature))).mean()


def quantile_loss(
    prediction: Tensor,
    target: Tensor,
    tau: float,
    *,
    family: str = "pinball",
    smoothing: float | None = None,
) -> Tensor:
    """Dispatch among exact and smooth quantile-loss families."""

    name = str(family).lower()
    if name == "pinball":
        return pinball_loss(prediction, target, tau)
    if smoothing is None:
        raise ValueError(f"{name} loss requires a smoothing scale")
    if name == "huber":
        return huberized_pinball_loss(prediction, target, tau, smoothing)
    if name == "softplus":
        return softplus_pinball_loss(prediction, target, tau, smoothing)
    raise ValueError(f"Unknown quantile-loss family: {family}")


def fit_linear_e2e(
    x: np.ndarray,
    target: np.ndarray,
    *,
    tau: float,
    alpha: float = 0.0,
    solver: str = "highs-ipm",
) -> QuantileRegressor:
    """Fit the exact linear quantile baseline."""

    design = np.asarray(x, dtype=np.float64)
    response = np.asarray(target, dtype=np.float64).reshape(-1)
    if design.ndim != 2 or design.shape[0] != len(response) or not len(response):
        raise ValueError("x and target must be aligned nonempty arrays")
    if not np.isfinite(design).all() or not np.isfinite(response).all():
        raise ValueError("linear E2E inputs must be finite")
    if not 0.0 < float(tau) < 1.0 or float(alpha) < 0.0:
        raise ValueError("invalid quantile or regularization")
    return QuantileRegressor(quantile=float(tau), alpha=float(alpha), solver=str(solver), fit_intercept=True).fit(
        design, response
    )


class TabularBackbone(nn.Module):
    """Two-layer MLP for fixed-dimensional day/aggregate inputs."""

    def __init__(self, input_dim: int, width: int = 32) -> None:
        super().__init__()
        if int(input_dim) <= 0 or int(width) <= 0:
            raise ValueError("input_dim and width must be positive")
        self.input_dim = int(input_dim)
        self.output_dim = int(width)
        self.encoder = nn.Sequential(
            nn.Linear(self.input_dim, self.output_dim),
            nn.ReLU(),
            nn.Linear(self.output_dim, self.output_dim),
            nn.ReLU(),
        )

    def forward(self, features: Tensor) -> Tensor:
        if features.ndim != 2 or features.shape[-1] != self.input_dim:
            raise ValueError(f"features must have shape [batch, {self.input_dim}]")
        return self.encoder(features)


class SetBackbone(nn.Module):
    """DeepSets mean-pooling backbone with a separate day-state encoder."""

    def __init__(
        self,
        day_dim: int,
        patient_dim: int,
        width: int = 32,
        *,
        patient_width: int | None = None,
        day_width: int | None = None,
        fusion_width: int | None = None,
        layer_norm: bool = False,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if min(int(day_dim), int(patient_dim), int(width)) <= 0:
            raise ValueError("day_dim, patient_dim and width must be positive")
        if not 0.0 <= float(dropout) < 1.0:
            raise ValueError("dropout must lie in [0, 1)")
        self.day_dim = int(day_dim)
        self.patient_dim = int(patient_dim)
        self.patient_width = int(patient_width if patient_width is not None else width)
        self.day_width = int(day_width if day_width is not None else width)
        self.output_dim = int(fusion_width if fusion_width is not None else width)
        if min(self.patient_width, self.day_width, self.output_dim) <= 0:
            raise ValueError("All representation widths must be positive")

        def encoder(input_dim: int, output_dim: int) -> nn.Sequential:
            layers: list[nn.Module] = [nn.Linear(input_dim, output_dim)]
            if layer_norm:
                layers.append(nn.LayerNorm(output_dim))
            layers.append(nn.ReLU())
            if dropout:
                layers.append(nn.Dropout(float(dropout)))
            layers.append(nn.Linear(output_dim, output_dim))
            if layer_norm:
                layers.append(nn.LayerNorm(output_dim))
            return nn.Sequential(*layers)

        self.patient_encoder = encoder(self.patient_dim, self.patient_width)
        self.day_encoder = encoder(self.day_dim, self.day_width)
        fusion_hidden = 2 * self.output_dim
        fusion_layers: list[nn.Module] = [nn.Linear(self.patient_width + self.day_width, fusion_hidden)]
        if layer_norm:
            fusion_layers.append(nn.LayerNorm(fusion_hidden))
        fusion_layers.append(nn.ReLU())
        if dropout:
            fusion_layers.append(nn.Dropout(float(dropout)))
        fusion_layers.append(nn.Linear(fusion_hidden, self.output_dim))
        if layer_norm:
            fusion_layers.append(nn.LayerNorm(self.output_dim))
        fusion_layers.append(nn.ReLU())
        if dropout:
            fusion_layers.append(nn.Dropout(float(dropout)))
        self.fusion = nn.Sequential(*fusion_layers)

    def pool(self, patients: Tensor, mask: Tensor) -> Tensor:
        if patients.ndim != 3 or patients.shape[-1] != self.patient_dim:
            raise ValueError(f"patients must have shape [batch, patients, {self.patient_dim}]")
        if mask.shape != patients.shape[:2] or mask.dtype != torch.bool:
            raise ValueError("mask must be boolean with shape [batch, patients]")
        if patients.shape[1] == 0:
            return patients.new_zeros((patients.shape[0], self.patient_width))
        encoded = self.patient_encoder(patients)
        valid = mask.to(encoded.dtype).unsqueeze(-1)
        pooled = (encoded * valid).sum(dim=1) / valid.sum(dim=1).clamp_min(1.0)
        return pooled.masked_fill((~mask.any(dim=1)).unsqueeze(-1), 0.0)

    def forward(self, day: Tensor, patients: Tensor, mask: Tensor) -> Tensor:
        if day.ndim != 2 or day.shape[-1] != self.day_dim:
            raise ValueError(f"day must have shape [batch, {self.day_dim}]")
        if patients.shape[0] != day.shape[0]:
            raise ValueError("day and patients must share the batch dimension")
        return self.fusion(torch.cat((self.day_encoder(day), self.pool(patients, mask)), dim=-1))


class E2ERegressor(nn.Module):
    """Scalar conditional-quantile head on an NN or Set backbone."""

    def __init__(self, backbone: nn.Module, initial_quantile: float | None = None) -> None:
        super().__init__()
        output_dim = int(getattr(backbone, "output_dim", 0))
        if output_dim <= 0:
            raise ValueError("backbone must expose a positive output_dim")
        self.backbone = backbone
        self.head = nn.Linear(output_dim, 1)
        if initial_quantile is not None:
            if not math.isfinite(float(initial_quantile)):
                raise ValueError("initial_quantile must be finite")
            nn.init.zeros_(self.head.weight)
            nn.init.constant_(self.head.bias, float(initial_quantile))

    def forward(self, *inputs: Tensor) -> Tensor:
        return self.head(self.backbone(*inputs)).squeeze(-1)


def build_e2e_nn(input_dim: int, *, width: int = 32, initial_quantile: float | None = None) -> E2ERegressor:
    return E2ERegressor(TabularBackbone(input_dim, width), initial_quantile)


def build_e2e_set(
    day_dim: int,
    patient_dim: int,
    *,
    width: int = 32,
    initial_quantile: float | None = None,
    patient_width: int | None = None,
    day_width: int | None = None,
    fusion_width: int | None = None,
    layer_norm: bool = False,
    dropout: float = 0.0,
) -> E2ERegressor:
    return E2ERegressor(
        SetBackbone(
            day_dim,
            patient_dim,
            width,
            patient_width=patient_width,
            day_width=day_width,
            fusion_width=fusion_width,
            layer_norm=layer_norm,
            dropout=dropout,
        ),
        initial_quantile,
    )


__all__ = [
    "E2ERegressor",
    "SetBackbone",
    "TabularBackbone",
    "build_e2e_nn",
    "build_e2e_set",
    "fit_linear_e2e",
    "huberized_pinball_loss",
    "pinball_loss",
    "quantile_loss",
    "softplus_pinball_loss",
]
