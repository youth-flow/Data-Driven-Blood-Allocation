"""Frozen neural models for the real-world DeepSets experiment.

The module mirrors the registered synthetic-experiment names and learning
objectives while using a physically independent real-data contract:

* fixed-dimensional methods read ``x_tilde`` with 23 standardized features;
* set methods read ``x`` with 15 standardized day features and a variable
  patient set whose tokens have 17 standardized features;
* every hidden representation has width 32;
* E2E models minimize pinball loss directly;
* PTO models fit a Normal or log1p-Lognormal conditional distribution and use
  one global scale parameter.

No data loading or training policy lives here.  Keeping this module independent
of the historical DAT and controlled-DGP modules prevents checkpoint or feature
contracts from being mixed accidentally.
"""

from __future__ import annotations

import math
from typing import Iterable

import torch
from torch import Tensor, nn
from torch.nn import functional as F


TABULAR_DIM = 23
DAY_DIM = 15
PATIENT_DIM = 17
AGGREGATE_DIM = 8
WIDTH = 32
INFORMATION_LEVELS = frozenset({"L0", "L1", "L2", "L3"})


def _embedding_mlp(input_dim: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(int(input_dim), WIDTH),
        nn.ReLU(),
        nn.Linear(WIDTH, WIDTH),
        nn.ReLU(),
    )


def _check_matrix(value: Tensor, *, name: str, width: int) -> None:
    if value.ndim != 2 or value.shape[-1] != int(width):
        raise ValueError(f"{name} must have shape [batch, {width}]")
    if not value.is_floating_point():
        raise TypeError(f"{name} must be floating point")
    if not bool(torch.isfinite(value).all()):
        raise ValueError(f"{name} must be finite")


def _check_patients(
    tokens: Tensor | None,
    mask: Tensor | None,
    *,
    batch: int,
) -> tuple[Tensor, Tensor]:
    if tokens is None:
        raise ValueError("patient tokens are required")
    if tokens.ndim != 3 or tokens.shape[0] != int(batch) or tokens.shape[-1] != PATIENT_DIM:
        raise ValueError(f"tokens must have shape [batch, patients, {PATIENT_DIM}]")
    if not tokens.is_floating_point():
        raise TypeError("tokens must be floating point")
    if not bool(torch.isfinite(tokens).all()):
        raise ValueError("tokens must be finite")
    if mask is None:
        mask = torch.ones(tokens.shape[:2], dtype=torch.bool, device=tokens.device)
    if mask.shape != tokens.shape[:2] or mask.dtype != torch.bool:
        raise ValueError("mask must be boolean with shape [batch, patients]")
    if mask.device != tokens.device:
        raise ValueError("tokens and mask must be on the same device")
    return tokens, mask


class RealTabularBackbone(nn.Module):
    """The fixed ``23 -> 32 -> 32`` backbone used by E2E-NN and PTO-NN."""

    output_dim = WIDTH

    def __init__(self) -> None:
        super().__init__()
        self.encoder = _embedding_mlp(TABULAR_DIM)

    def forward(
        self,
        tabular: Tensor,
        tokens: Tensor | None = None,
        mask: Tensor | None = None,
        aggregate: Tensor | None = None,
    ) -> Tensor:
        del tokens, mask, aggregate
        _check_matrix(tabular, name="tabular", width=TABULAR_DIM)
        return self.encoder(tabular)


class RealSetBackbone(nn.Module):
    """Mean-pooled real-data DeepSets backbone.

    Architecture: patient ``17 -> 32 -> 32``; day ``15 -> 32 -> 32``;
    fusion ``64 -> 64 -> 32``.  The visible patient count is already one of
    the 15 day features, so mean pooling does not discard cardinality from the
    model's information set.
    """

    output_dim = WIDTH

    def __init__(self, information: str = "L3") -> None:
        super().__init__()
        level = str(information).upper()
        if level not in INFORMATION_LEVELS:
            raise ValueError(f"Unknown information level {information!r}")
        self.information = level
        self.patient_encoder = _embedding_mlp(PATIENT_DIM)
        self.day_encoder = _embedding_mlp(DAY_DIM)
        self.fusion = nn.Sequential(
            nn.Linear(2 * WIDTH, 2 * WIDTH),
            nn.ReLU(),
            nn.Linear(2 * WIDTH, WIDTH),
            nn.ReLU(),
        )

    def pooled_patients(self, day: Tensor, tokens: Tensor | None, mask: Tensor | None) -> Tensor:
        tokens, mask = _check_patients(tokens, mask, batch=day.shape[0])
        if tokens.shape[1] == 0:
            return day.new_zeros((day.shape[0], WIDTH))
        encoded = self.patient_encoder(tokens)
        valid = mask.to(encoded.dtype).unsqueeze(-1)
        total = (encoded * valid).sum(dim=1)
        count = valid.sum(dim=1).clamp_min(1.0)
        pooled = total / count
        empty = ~mask.any(dim=1)
        return pooled.masked_fill(empty.unsqueeze(-1), 0.0)

    @staticmethod
    def _pseudo_patient(day: Tensor, aggregate: Tensor | None, level: str) -> Tensor:
        if aggregate is None:
            raise ValueError(f"aggregate summaries are required for information level {level}")
        _check_matrix(aggregate, name="aggregate", width=AGGREGATE_DIM)
        if aggregate.shape[0] != day.shape[0] or aggregate.device != day.device:
            raise ValueError("day and aggregate must have aligned batches on the same device")
        # Aggregate order is clinical first (Hb/HCT; four fields), followed by
        # application-volume summaries (u/v; four fields).  L1 exposes only
        # the latter; L2 exposes all eight fields.
        values = aggregate if level == "L2" else torch.cat(
            (torch.zeros_like(aggregate[:, :4]), aggregate[:, 4:]), dim=-1
        )
        # The fixed zero padding makes the summary context use exactly the same
        # 17 -> 32 -> 32 encoder and parameter count as the patient-set context.
        return torch.cat(
            (values, values.new_zeros((values.shape[0], PATIENT_DIM - AGGREGATE_DIM))),
            dim=-1,
        )

    def information_context(
        self,
        day: Tensor,
        tokens: Tensor | None,
        mask: Tensor | None,
        aggregate: Tensor | None,
    ) -> Tensor:
        if self.information == "L0":
            return day.new_zeros((day.shape[0], WIDTH))
        if self.information in {"L1", "L2"}:
            return self.patient_encoder(self._pseudo_patient(day, aggregate, self.information))
        return self.pooled_patients(day, tokens, mask)

    def forward(
        self,
        day: Tensor,
        tokens: Tensor | None = None,
        mask: Tensor | None = None,
        aggregate: Tensor | None = None,
    ) -> Tensor:
        _check_matrix(day, name="day", width=DAY_DIM)
        context = self.information_context(day, tokens, mask, aggregate)
        state = self.day_encoder(day)
        return self.fusion(torch.cat((state, context), dim=-1))


class QuantileRegressor(nn.Module):
    """One direct conditional-quantile head, matching E2E-NN/E2E-Set."""

    def __init__(self, backbone: nn.Module, initial_quantile: float | None = None) -> None:
        super().__init__()
        if getattr(backbone, "output_dim", None) != WIDTH:
            raise ValueError(f"backbone must expose output_dim={WIDTH}")
        self.backbone = backbone
        self.head = nn.Linear(WIDTH, 1)
        if initial_quantile is not None:
            if not math.isfinite(float(initial_quantile)):
                raise ValueError("initial_quantile must be finite")
            nn.init.zeros_(self.head.weight)
            nn.init.constant_(self.head.bias, float(initial_quantile))

    def forward(
        self,
        features: Tensor,
        tokens: Tensor | None = None,
        mask: Tensor | None = None,
        aggregate: Tensor | None = None,
    ) -> Tensor:
        return self.head(self.backbone(features, tokens, mask, aggregate)).squeeze(-1)


class GaussianPTO(nn.Module):
    """Conditional location backbone with one global Normal-family scale."""

    def __init__(
        self,
        backbone: nn.Module,
        family: str,
        scale_floor: float,
        initial_location: float | None = None,
        initial_sigma: float = 1.0,
    ) -> None:
        super().__init__()
        family = str(family).lower()
        if family not in {"normal", "lognormal"}:
            raise ValueError("family must be 'normal' or 'lognormal'")
        if getattr(backbone, "output_dim", None) != WIDTH:
            raise ValueError(f"backbone must expose output_dim={WIDTH}")
        if not math.isfinite(float(scale_floor)) or float(scale_floor) <= 0:
            raise ValueError("scale_floor must be finite and positive")
        if not math.isfinite(float(initial_sigma)) or float(initial_sigma) <= 0:
            raise ValueError("initial_sigma must be finite and positive")
        self.backbone = backbone
        self.family = family
        self.scale_floor = float(scale_floor)
        self.location_head = nn.Linear(WIDTH, 1)
        self.log_sigma = nn.Parameter(torch.tensor(math.log(float(initial_sigma))))
        if initial_location is not None:
            if not math.isfinite(float(initial_location)):
                raise ValueError("initial_location must be finite")
            nn.init.zeros_(self.location_head.weight)
            nn.init.constant_(self.location_head.bias, float(initial_location))

    @property
    def sigma(self) -> Tensor:
        return self.log_sigma.exp().clamp_min(self.scale_floor)

    def forward(
        self,
        features: Tensor,
        tokens: Tensor | None = None,
        mask: Tensor | None = None,
        aggregate: Tensor | None = None,
    ) -> Tensor:
        return self.location_head(self.backbone(features, tokens, mask, aggregate)).squeeze(-1)


class FlatPTO(nn.Module):
    """Independent-patient hurdle PTO for the real-data experiment.

    Each visible patient is processed independently from its 17-dimensional
    token and the common 15-dimensional day state.  One head predicts whether
    the patient's issued amount is positive; a second head regresses
    ``log1p(Y_i)`` conditional on a positive issue.  Unlike the controlled DGP
    baseline, real issued amounts are not capped by the application feature.

    A separate day-only network predicts the Normal location of aggregate
    demand from patients not visible in the morning set, with one global scale.
    The returned Bernoulli probabilities, positive amounts, and Normal new-
    demand component can subsequently be convolved by the experiment runner.
    """

    def __init__(
        self,
        scale_floor: float,
        *,
        initial_new_location: float | None = None,
        initial_new_sigma: float = 1.0,
    ) -> None:
        super().__init__()
        if not math.isfinite(float(scale_floor)) or float(scale_floor) <= 0:
            raise ValueError("scale_floor must be finite and positive")
        if not math.isfinite(float(initial_new_sigma)) or float(initial_new_sigma) <= 0:
            raise ValueError("initial_new_sigma must be finite and positive")
        self.scale_floor = float(scale_floor)
        self.patient_encoder = _embedding_mlp(DAY_DIM + PATIENT_DIM)
        self.positive_head = nn.Linear(WIDTH, 1)
        self.log_amount_head = nn.Linear(WIDTH, 1)
        self.new_demand_encoder = _embedding_mlp(DAY_DIM)
        self.new_location_head = nn.Linear(WIDTH, 1)
        self.log_new_sigma = nn.Parameter(torch.tensor(math.log(float(initial_new_sigma))))
        if initial_new_location is not None:
            if not math.isfinite(float(initial_new_location)):
                raise ValueError("initial_new_location must be finite")
            nn.init.zeros_(self.new_location_head.weight)
            nn.init.constant_(self.new_location_head.bias, float(initial_new_location))

    @property
    def new_sigma(self) -> Tensor:
        return self.log_new_sigma.exp().clamp_min(self.scale_floor)

    def forward(
        self,
        day: Tensor,
        tokens: Tensor | None,
        mask: Tensor | None,
    ) -> tuple[Tensor, Tensor, Tensor]:
        _check_matrix(day, name="day", width=DAY_DIM)
        tokens, mask = _check_patients(tokens, mask, batch=day.shape[0])
        common = day[:, None, :].expand(-1, tokens.shape[1], -1)
        hidden = self.patient_encoder(torch.cat((common, tokens), dim=-1))
        positive_logits = self.positive_head(hidden).squeeze(-1)
        # log1p(Y_i) is nonnegative for nonnegative issue amounts.  Softplus
        # respects that support without imposing the controlled-DGP request cap.
        positive_log_amount = F.softplus(self.log_amount_head(hidden).squeeze(-1))
        positive_logits = positive_logits.masked_fill(~mask, 0.0)
        positive_log_amount = positive_log_amount.masked_fill(~mask, 0.0)
        new_hidden = self.new_demand_encoder(day)
        new_location = self.new_location_head(new_hidden).squeeze(-1)
        return positive_logits, positive_log_amount, new_location


def flat_pto_loss(
    model: FlatPTO,
    positive_logits: Tensor,
    positive_log_amount: Tensor,
    new_location: Tensor,
    patient_demand: Tensor,
    patient_mask: Tensor,
    new_demand: Tensor,
    *,
    positive_threshold: float = 1e-8,
    return_components: bool = False,
) -> Tensor | dict[str, Tensor]:
    """Return the registered hurdle + positive-amount + new-demand loss."""

    if not isinstance(model, FlatPTO):
        raise TypeError("model must be a FlatPTO")
    if positive_logits.shape != positive_log_amount.shape or positive_logits.shape != patient_demand.shape:
        raise ValueError("patient predictions and patient_demand must have identical shapes")
    if patient_mask.shape != patient_demand.shape or patient_mask.dtype != torch.bool:
        raise ValueError("patient_mask must be boolean and match patient_demand")
    if new_location.shape != new_demand.shape or new_location.ndim != 1:
        raise ValueError("new_location and new_demand must be aligned day vectors")
    if not all(
        bool(torch.isfinite(value).all())
        for value in (positive_logits, positive_log_amount, new_location, patient_demand, new_demand)
    ):
        raise ValueError("Flat-PTO predictions and targets must be finite")
    if bool((patient_demand < 0).any()) or bool((new_demand < 0).any()):
        raise ValueError("Flat-PTO demand targets must be nonnegative")
    threshold = float(positive_threshold)
    if not math.isfinite(threshold) or threshold < 0:
        raise ValueError("positive_threshold must be finite and nonnegative")

    valid = patient_mask
    positive = valid & (patient_demand > threshold)
    event_target = positive.to(positive_logits.dtype)
    if bool(valid.any()):
        positive_bce = F.binary_cross_entropy_with_logits(
            positive_logits[valid], event_target[valid]
        )
    else:
        positive_bce = positive_logits.sum() * 0.0

    if bool(positive.any()):
        amount_mse = F.mse_loss(
            positive_log_amount[positive], torch.log1p(patient_demand[positive])
        )
    else:
        amount_mse = positive_log_amount.sum() * 0.0

    sigma = model.new_sigma
    new_demand_nll = (
        0.5 * ((new_demand - new_location) / sigma).square()
        + sigma.log()
        + 0.5 * math.log(2.0 * math.pi)
    ).mean()
    total = positive_bce + amount_mse + new_demand_nll
    if return_components:
        return {
            "total": total,
            "positive_bce": positive_bce,
            "amount_log1p_mse": amount_mse,
            "new_demand_nll": new_demand_nll,
        }
    return total


def flat_pto_components(
    model: FlatPTO,
    positive_logits: Tensor,
    positive_log_amount: Tensor,
    new_location: Tensor,
    patient_mask: Tensor,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Convert Flat-PTO outputs into components needed by convolution.

    Returns patient positive probabilities, patient positive issued amounts,
    new-demand Normal locations, and a vector containing its global scale.
    """

    if not isinstance(model, FlatPTO):
        raise TypeError("model must be a FlatPTO")
    if positive_logits.shape != positive_log_amount.shape:
        raise ValueError("patient predictions must have identical shapes")
    if patient_mask.shape != positive_logits.shape or patient_mask.dtype != torch.bool:
        raise ValueError("patient_mask must be boolean and match patient predictions")
    if new_location.ndim != 1 or new_location.shape[0] != positive_logits.shape[0]:
        raise ValueError("new_location must contain one value per day")
    probabilities = torch.sigmoid(positive_logits).masked_fill(~patient_mask, 0.0)
    amounts = torch.expm1(positive_log_amount).masked_fill(~patient_mask, 0.0)
    scales = model.new_sigma.expand_as(new_location)
    return probabilities, amounts, new_location, scales


def build_qr_model(
    kind: str,
    *,
    information: str = "L3",
    initial_quantile: float | None = None,
) -> QuantileRegressor:
    kind = str(kind).lower()
    if kind == "nn":
        if str(information).upper() not in {"L3", "FULL"}:
            raise ValueError("information levels apply only to the Set model")
        backbone: nn.Module = RealTabularBackbone()
    elif kind == "set":
        backbone = RealSetBackbone(information)
    else:
        raise ValueError("kind must be 'nn' or 'set'")
    return QuantileRegressor(backbone, initial_quantile=initial_quantile)


def build_pto_model(
    kind: str,
    family: str,
    scale_floor: float,
    *,
    information: str = "L3",
    initial_location: float | None = None,
    initial_sigma: float = 1.0,
) -> GaussianPTO:
    kind = str(kind).lower()
    if kind == "nn":
        if str(information).upper() not in {"L3", "FULL"}:
            raise ValueError("information levels apply only to the Set model")
        backbone: nn.Module = RealTabularBackbone()
    elif kind == "set":
        backbone = RealSetBackbone(information)
    else:
        raise ValueError("kind must be 'nn' or 'set'")
    return GaussianPTO(
        backbone,
        family,
        scale_floor,
        initial_location=initial_location,
        initial_sigma=initial_sigma,
    )


def pinball_loss(prediction: Tensor, target: Tensor, tau: float) -> Tensor:
    if prediction.shape != target.shape:
        raise ValueError("prediction and target must have identical shapes")
    if not 0 < float(tau) < 1:
        raise ValueError("tau must lie strictly between zero and one")
    residual = target - prediction
    return torch.maximum(float(tau) * residual, (float(tau) - 1.0) * residual).mean()


def pto_nll(
    model: GaussianPTO,
    location: Tensor,
    target: Tensor,
    reduction: str = "mean",
) -> Tensor:
    if location.shape != target.shape:
        raise ValueError("location and target must have identical shapes")
    if model.family == "lognormal":
        if bool((target < 0).any()):
            raise ValueError("lognormal demand targets must be nonnegative")
        transformed = torch.log1p(target)
        jacobian = transformed
    else:
        transformed = target
        jacobian = torch.zeros_like(target)
    sigma = model.sigma
    losses = (
        0.5 * ((transformed - location) / sigma).square()
        + sigma.log()
        + 0.5 * math.log(2.0 * math.pi)
        + jacobian
    )
    if reduction == "none":
        return losses
    if reduction == "sum":
        return losses.sum()
    if reduction == "mean":
        return losses.mean()
    raise ValueError("reduction must be 'none', 'sum', or 'mean'")


def pto_quantile(model: GaussianPTO, location: Tensor, taus: float | Iterable[float]) -> Tensor:
    if location.ndim != 1:
        raise ValueError("location must have shape [batch]")
    levels = torch.as_tensor(taus, device=location.device, dtype=location.dtype)
    if levels.ndim == 0:
        levels = levels.unsqueeze(0)
    if levels.ndim != 1 or levels.numel() == 0 or bool(((levels <= 0) | (levels >= 1)).any()):
        raise ValueError("taus must be nonempty and strictly between zero and one")
    z = math.sqrt(2.0) * torch.erfinv(2.0 * levels - 1.0)
    result = location[:, None] + model.sigma * z[None, :]
    return torch.expm1(result) if model.family == "lognormal" else result


def parameter_count(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters())


__all__ = [
    "AGGREGATE_DIM",
    "DAY_DIM",
    "GaussianPTO",
    "FlatPTO",
    "INFORMATION_LEVELS",
    "PATIENT_DIM",
    "QuantileRegressor",
    "RealSetBackbone",
    "RealTabularBackbone",
    "TABULAR_DIM",
    "WIDTH",
    "build_pto_model",
    "build_qr_model",
    "flat_pto_components",
    "flat_pto_loss",
    "parameter_count",
    "pinball_loss",
    "pto_nll",
    "pto_quantile",
]
