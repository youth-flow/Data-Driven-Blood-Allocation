"""Predict-then-optimize conditional-distribution models.

Architecture (linear, NN, Set) and distribution family (Normal, Lognormal)
are orthogonal choices.  ``FlatPTO`` is the separate patient-level hurdle
baseline and deliberately has no pooling or cross-patient interaction.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from time import perf_counter

import numpy as np
import torch
from scipy.stats import norm
from sklearn.linear_model import LinearRegression
from torch import Tensor, nn
from torch.nn import functional as F

from e2e.core import SetBackbone, TabularBackbone


FAMILIES = frozenset({"normal", "lognormal"})


def _family(value: str) -> str:
    result = str(value).lower()
    if result not in FAMILIES:
        raise ValueError("family must be 'normal' or 'lognormal'")
    return result


def transform_target(target: Tensor | np.ndarray, family: str):
    """Map observations to the location scale of a distribution family."""

    family = _family(family)
    if family == "normal":
        return target
    if isinstance(target, Tensor):
        if bool((target < 0).any()):
            raise ValueError("Lognormal observations must be nonnegative")
        return torch.log1p(target)
    array = np.asarray(target)
    if np.any(array < 0):
        raise ValueError("Lognormal observations must be nonnegative")
    return np.log1p(array)


def distribution_nll(
    location: Tensor,
    sigma: Tensor,
    target: Tensor,
    family: str,
    *,
    reduction: str = "mean",
) -> Tensor:
    """Normal/Lognormal negative log likelihood on the observation scale."""

    family = _family(family)
    if bool((sigma <= 0).any()):
        raise ValueError("sigma must be positive")
    transformed = transform_target(target, family)
    loss = 0.5 * ((transformed - location) / sigma).square() + sigma.log() + 0.5 * math.log(2.0 * math.pi)
    if family == "lognormal":
        loss = loss + torch.log1p(target)
    if reduction == "none":
        return loss
    if reduction == "sum":
        return loss.sum()
    if reduction != "mean":
        raise ValueError("reduction must be 'none', 'sum', or 'mean'")
    return loss.mean()


def distribution_quantile(location, sigma, tau: float, family: str):
    """Return the requested observation-scale conditional quantile."""

    family = _family(family)
    if not 0.0 < float(tau) < 1.0:
        raise ValueError("tau must lie strictly between zero and one")
    z = float(norm.ppf(float(tau)))
    value = location + sigma * z
    if family == "lognormal":
        if isinstance(value, Tensor):
            return torch.expm1(value)
        return np.expm1(value)
    return value


class LocationScalePTO(nn.Module):
    """Neural location model with one global conditional scale."""

    def __init__(
        self,
        backbone: nn.Module,
        family: str,
        scale_floor: float,
        *,
        initial_location: float | None = None,
        initial_sigma: float = 1.0,
    ) -> None:
        super().__init__()
        self.family = _family(family)
        output_dim = int(getattr(backbone, "output_dim", 0))
        if output_dim <= 0:
            raise ValueError("backbone must expose a positive output_dim")
        if not math.isfinite(float(scale_floor)) or float(scale_floor) <= 0.0:
            raise ValueError("scale_floor must be finite and positive")
        if not math.isfinite(float(initial_sigma)) or float(initial_sigma) <= 0.0:
            raise ValueError("initial_sigma must be finite and positive")
        self.backbone = backbone
        self.scale_floor = float(scale_floor)
        self.location_head = nn.Linear(output_dim, 1)
        self.log_sigma = nn.Parameter(torch.tensor(math.log(float(initial_sigma))))
        if initial_location is not None:
            if not math.isfinite(float(initial_location)):
                raise ValueError("initial_location must be finite")
            nn.init.zeros_(self.location_head.weight)
            nn.init.constant_(self.location_head.bias, float(initial_location))

    @property
    def sigma(self) -> Tensor:
        return self.log_sigma.exp().clamp_min(self.scale_floor)

    def forward(self, *inputs: Tensor) -> Tensor:
        return self.location_head(self.backbone(*inputs)).squeeze(-1)

    def nll(self, location: Tensor, target: Tensor) -> Tensor:
        return distribution_nll(location, self.sigma, target, self.family)

    def quantile(self, location: Tensor, tau: float) -> Tensor:
        return distribution_quantile(location, self.sigma, tau, self.family)


def build_pto_nn(
    input_dim: int,
    family: str,
    scale_floor: float,
    *,
    width: int = 32,
    initial_location: float | None = None,
    initial_sigma: float = 1.0,
) -> LocationScalePTO:
    return LocationScalePTO(
        TabularBackbone(input_dim, width),
        family,
        scale_floor,
        initial_location=initial_location,
        initial_sigma=initial_sigma,
    )


def build_pto_set(
    day_dim: int,
    patient_dim: int,
    family: str,
    scale_floor: float,
    *,
    width: int = 32,
    initial_location: float | None = None,
    initial_sigma: float = 1.0,
) -> LocationScalePTO:
    return LocationScalePTO(
        SetBackbone(day_dim, patient_dim, width),
        family,
        scale_floor,
        initial_location=initial_location,
        initial_sigma=initial_sigma,
    )


@dataclass(frozen=True)
class LinearPTO:
    """Fitted linear location plus a global residual scale."""

    coefficient: np.ndarray
    intercept: float
    sigma: float
    family: str

    def location(self, x) -> np.ndarray:
        design = np.asarray(x, dtype=np.float64)
        if design.ndim != 2 or design.shape[1] != len(self.coefficient):
            raise ValueError("invalid linear PTO design")
        return design @ self.coefficient + float(self.intercept)

    def quantile(self, x, tau: float) -> np.ndarray:
        return np.asarray(
            distribution_quantile(self.location(x), self.sigma, tau, self.family),
            dtype=np.float64,
        )


def fit_linear_pto(
    x: np.ndarray,
    target: np.ndarray,
    *,
    family: str,
    scale_floor: float = 1e-4,
) -> LinearPTO:
    """Fit the linear Normal/Lognormal PTO model by Gaussian MLE."""

    family = _family(family)
    design = np.asarray(x, dtype=np.float64)
    response = np.asarray(target, dtype=np.float64).reshape(-1)
    if design.ndim != 2 or design.shape[0] != len(response) or not len(response):
        raise ValueError("x and target must be aligned nonempty arrays")
    if not np.isfinite(design).all() or not np.isfinite(response).all():
        raise ValueError("linear PTO inputs must be finite")
    transformed = np.asarray(transform_target(response, family), dtype=np.float64)
    regression = LinearRegression().fit(design, transformed)
    residual = transformed - regression.predict(design)
    sigma = max(float(np.sqrt(np.mean(np.square(residual)))), float(scale_floor))
    return LinearPTO(
        np.asarray(regression.coef_, dtype=np.float64),
        float(regression.intercept_),
        sigma,
        family,
    )


class FlatPTO(nn.Module):
    """Independent patient hurdle plus a day-only new-demand Normal head."""

    def __init__(
        self,
        day_dim: int,
        patient_dim: int,
        scale_floor: float,
        *,
        width: int = 32,
        amount_cap_index: int | None = None,
        amount_cap_offset: float = 0.0,
        amount_cap_scale: float = 1.0,
        initial_positive_rate: float = 0.5,
        initial_amount_fraction: float = 0.5,
        initial_new_location: float = 0.0,
        initial_new_sigma: float = 1.0,
    ) -> None:
        super().__init__()
        if min(int(day_dim), int(patient_dim), int(width)) <= 0:
            raise ValueError("day_dim, patient_dim and width must be positive")
        if amount_cap_index is not None and not 0 <= int(amount_cap_index) < int(patient_dim):
            raise ValueError("amount_cap_index lies outside the patient token")
        if (
            not math.isfinite(float(amount_cap_offset))
            or not math.isfinite(float(amount_cap_scale))
            or float(amount_cap_scale) <= 0.0
        ):
            raise ValueError("amount-cap transform must be finite with positive scale")
        if float(scale_floor) <= 0.0 or float(initial_new_sigma) <= 0.0:
            raise ValueError("scales must be positive")
        self.day_dim = int(day_dim)
        self.patient_dim = int(patient_dim)
        self.width = int(width)
        self.scale_floor = float(scale_floor)
        self.amount_cap_index = None if amount_cap_index is None else int(amount_cap_index)
        self.amount_cap_offset = float(amount_cap_offset)
        self.amount_cap_scale = float(amount_cap_scale)
        self.patient_encoder = nn.Sequential(
            nn.Linear(self.day_dim + self.patient_dim, self.width),
            nn.ReLU(),
            nn.Linear(self.width, self.width),
            nn.ReLU(),
        )
        self.positive_head = nn.Linear(self.width, 1)
        self.amount_head = nn.Linear(self.width, 1)
        self.new_demand_encoder = nn.Sequential(
            nn.Linear(self.day_dim, self.width),
            nn.ReLU(),
            nn.Linear(self.width, self.width),
            nn.ReLU(),
        )
        self.new_location_head = nn.Linear(self.width, 1)
        self.log_new_sigma = nn.Parameter(torch.tensor(math.log(float(initial_new_sigma))))
        rate = min(max(float(initial_positive_rate), 1e-6), 1.0 - 1e-6)
        fraction = min(max(float(initial_amount_fraction), 1e-6), 1.0 - 1e-6)
        nn.init.zeros_(self.positive_head.weight)
        nn.init.constant_(self.positive_head.bias, math.log(rate / (1.0 - rate)))
        nn.init.zeros_(self.amount_head.weight)
        nn.init.constant_(self.amount_head.bias, math.log(fraction / (1.0 - fraction)))
        nn.init.zeros_(self.new_location_head.weight)
        nn.init.constant_(self.new_location_head.bias, float(initial_new_location))

    @property
    def new_sigma(self) -> Tensor:
        return self.log_new_sigma.exp().clamp_min(self.scale_floor)

    def forward(self, day: Tensor, patients: Tensor, mask: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        if day.ndim != 2 or day.shape[-1] != self.day_dim:
            raise ValueError(f"day must have shape [batch, {self.day_dim}]")
        if patients.ndim != 3 or patients.shape[-1] != self.patient_dim:
            raise ValueError(f"patients must have shape [batch, patients, {self.patient_dim}]")
        if patients.shape[0] != day.shape[0] or mask.shape != patients.shape[:2]:
            raise ValueError("day, patients, and mask are not aligned")
        expanded_day = day[:, None, :].expand(-1, patients.shape[1], -1)
        hidden = self.patient_encoder(torch.cat((expanded_day, patients), dim=-1))
        logits = self.positive_head(hidden).squeeze(-1)
        raw_amount = self.amount_head(hidden).squeeze(-1)
        if self.amount_cap_index is None:
            amount = F.softplus(raw_amount)
        else:
            cap = (self.amount_cap_offset + self.amount_cap_scale * patients[..., self.amount_cap_index]).clamp_min(0.0)
            amount = torch.sigmoid(raw_amount) * cap
        logits = logits.masked_fill(~mask, 0.0)
        amount = amount.masked_fill(~mask, 0.0)
        new_location = self.new_location_head(self.new_demand_encoder(day)).squeeze(-1)
        return logits, amount, new_location

    def positive_amount(self, amount: Tensor) -> Tensor:
        return amount.clamp_min(0.0)


def flat_pto_loss(
    model: FlatPTO,
    logits: Tensor,
    amount: Tensor,
    new_location: Tensor,
    patient_demand: Tensor,
    observed: Tensor,
    new_demand: Tensor,
) -> Tensor:
    if logits.shape != amount.shape or amount.shape != patient_demand.shape:
        raise ValueError("Flat patient outputs and targets must have identical shapes")
    positive = observed & (patient_demand > 1e-8)
    event = positive.to(logits.dtype)
    bce = (
        F.binary_cross_entropy_with_logits(logits[observed], event[observed])
        if bool(observed.any())
        else logits.sum() * 0.0
    )
    amount_loss = (
        F.mse_loss(torch.log1p(amount[positive]), torch.log1p(patient_demand[positive]))
        if bool(positive.any())
        else amount.sum() * 0.0
    )
    sigma = model.new_sigma
    new_nll = (
        0.5 * ((new_demand - new_location) / sigma).square() + sigma.log() + 0.5 * math.log(2.0 * math.pi)
    ).mean()
    return bce + amount_loss + new_nll


def flat_convolution_quantile(
    probabilities: np.ndarray,
    amounts: np.ndarray,
    new_location: np.ndarray,
    new_scale: np.ndarray,
    *,
    tau: float = 0.9,
    draws: int = 16_384,
    seed: int = 2026120304,
    batch_size: int = 64,
    device: str | torch.device = "cuda",
) -> tuple[np.ndarray, dict[str, float | int | str]]:
    """Convolve independent patient hurdles and a new-demand Normal law.

    A fixed scrambled Sobol rule supplies common quasi-random draws.  The
    empirical quantile uses the inverse-CDF (``higher``) convention.
    """

    probability = np.asarray(probabilities, dtype=np.float32)
    positive = np.asarray(amounts, dtype=np.float32)
    location = np.asarray(new_location, dtype=np.float32).reshape(-1)
    scale = np.asarray(new_scale, dtype=np.float32).reshape(-1)
    if probability.ndim != 2 or positive.shape != probability.shape:
        raise ValueError("probabilities and amounts must be aligned matrices")
    if location.shape != (len(probability),) or scale.shape != (len(probability),):
        raise ValueError("new-demand parameters must align with days")
    if not all(np.isfinite(value).all() for value in (probability, positive, location, scale)):
        raise ValueError("Flat-PTO convolution inputs must be finite")
    if np.any(probability < 0.0) or np.any(probability > 1.0) or np.any(positive < 0.0) or np.any(scale <= 0.0):
        raise ValueError("Flat-PTO convolution inputs violate their support")
    draws, batch_size = int(draws), int(batch_size)
    if not 0.0 < float(tau) < 1.0 or draws <= 0 or draws & (draws - 1) or batch_size <= 0:
        raise ValueError("Flat-PTO QMC settings are invalid")
    target = torch.device(device)
    if target.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested for Flat-PTO convolution but is unavailable")
    started = perf_counter()
    engine = torch.quasirandom.SobolEngine(
        dimension=probability.shape[1] + 1,
        scramble=True,
        seed=int(seed),
    )
    uniforms = engine.draw(draws, dtype=torch.float32).to(target)
    eps = torch.finfo(uniforms.dtype).eps
    normal_uniform = uniforms[:, -1].clamp(eps, 1.0 - eps)
    normal_draw = math.sqrt(2.0) * torch.erfinv(2.0 * normal_uniform - 1.0)
    bernoulli_uniform = uniforms[:, :-1]
    kth = int(math.ceil(float(tau) * draws))
    output = np.empty(len(probability), dtype=np.float32)
    with torch.inference_mode():
        for left in range(0, len(probability), batch_size):
            right = min(left + batch_size, len(probability))
            local_probability = torch.as_tensor(probability[left:right], device=target)
            local_amount = torch.as_tensor(positive[left:right], device=target)
            visible = (bernoulli_uniform.unsqueeze(0) < local_probability.unsqueeze(1)).to(local_amount.dtype)
            samples = (visible * local_amount.unsqueeze(1)).sum(dim=-1)
            samples.add_(torch.as_tensor(location[left:right], device=target).unsqueeze(1))
            samples.add_(torch.as_tensor(scale[left:right], device=target).unsqueeze(1) * normal_draw.unsqueeze(0))
            output[left:right] = samples.kthvalue(kth, dim=1).values.cpu().numpy()
    diagnostics: dict[str, float | int | str] = {
        "method": "scrambled_sobol_qmc",
        "draws": draws,
        "seed": int(seed),
        "batch_size": batch_size,
        "patients": int(probability.shape[1]),
        "seconds": float(perf_counter() - started),
        "quantile_convention": "higher",
    }
    return output, diagnostics


__all__ = [
    "FAMILIES",
    "FlatPTO",
    "LinearPTO",
    "LocationScalePTO",
    "build_pto_nn",
    "build_pto_set",
    "distribution_nll",
    "distribution_quantile",
    "fit_linear_pto",
    "flat_convolution_quantile",
    "flat_pto_loss",
    "transform_target",
]
