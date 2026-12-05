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


def pinball_loss(prediction: Tensor, target: Tensor, tau: float) -> Tensor:
    """Return the mean pinball loss at ``tau``."""

    if not 0.0 < float(tau) < 1.0:
        raise ValueError("tau must lie strictly between zero and one")
    residual = target - prediction
    return torch.maximum(float(tau) * residual, (float(tau) - 1.0) * residual).mean()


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

    def __init__(self, day_dim: int, patient_dim: int, width: int = 32) -> None:
        super().__init__()
        if min(int(day_dim), int(patient_dim), int(width)) <= 0:
            raise ValueError("day_dim, patient_dim and width must be positive")
        self.day_dim = int(day_dim)
        self.patient_dim = int(patient_dim)
        self.output_dim = int(width)
        self.patient_encoder = nn.Sequential(
            nn.Linear(self.patient_dim, self.output_dim),
            nn.ReLU(),
            nn.Linear(self.output_dim, self.output_dim),
        )
        self.day_encoder = nn.Sequential(
            nn.Linear(self.day_dim, self.output_dim),
            nn.ReLU(),
            nn.Linear(self.output_dim, self.output_dim),
        )
        self.fusion = nn.Sequential(
            nn.Linear(2 * self.output_dim, 2 * self.output_dim),
            nn.ReLU(),
            nn.Linear(2 * self.output_dim, self.output_dim),
            nn.ReLU(),
        )

    def pool(self, patients: Tensor, mask: Tensor) -> Tensor:
        if patients.ndim != 3 or patients.shape[-1] != self.patient_dim:
            raise ValueError(f"patients must have shape [batch, patients, {self.patient_dim}]")
        if mask.shape != patients.shape[:2] or mask.dtype != torch.bool:
            raise ValueError("mask must be boolean with shape [batch, patients]")
        if patients.shape[1] == 0:
            return patients.new_zeros((patients.shape[0], self.output_dim))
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
) -> E2ERegressor:
    return E2ERegressor(SetBackbone(day_dim, patient_dim, width), initial_quantile)


__all__ = [
    "E2ERegressor",
    "SetBackbone",
    "TabularBackbone",
    "build_e2e_nn",
    "build_e2e_set",
    "fit_linear_e2e",
    "pinball_loss",
]
