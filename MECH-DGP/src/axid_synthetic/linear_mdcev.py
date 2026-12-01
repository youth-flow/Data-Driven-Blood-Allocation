"""Linear-outside-good MDCEV used by the current real-data study.

The hospital allocation layer is

    max R + sum_i gamma_i * phi_i * log(1 + Y_i / gamma_i)
    s.t. R + sum_i Y_i = I, R >= 0, Y_i >= 0.

``gamma`` depends on patient features only.  The systematic part of
``log(phi)`` contains patient effects, operational-day effects excluding
opening inventory, and a low-rank patient-by-day interaction.  A centred
Gumbel disturbance is patient specific and a mean-zero Normal disturbance is
shared by all patients on a day.

Every currently eligible training day has positive observed remainder.  The
KKT multiplier is therefore one in the likelihood, and the patient Gumbel
terms admit an exact daily aggregation.  Only the one-dimensional Normal
random effect is integrated numerically.  Fixed Gauss-Hermite quadrature is
used deliberately: after daily aggregation 61--121 nodes are inexpensive,
its autodifferentiated objective is deterministic, and node-doubling gives a
direct accuracy check.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F


PATIENT_DIM = 17
DAY_DIM_WITHOUT_INVENTORY = 22
DEFAULT_RANK = 2
DEFAULT_QUADRATURE_NODES = 61
GUMBEL_MEAN = float(np.euler_gamma)
MIN_GUMBEL_SCALE = 1e-4
MIN_DAY_SHOCK_SCALE = 1e-6
FIXED_GAMMA_INTERCEPT_MODE = "fixed_validation_selected_anchor"
# Version-1/early version-2 artifacts called every fixed anchor "empirical",
# even when the value was selected by held-out decision cost.  Keep that
# spelling readable, but never emit it for a newly fitted model.
LEGACY_FIXED_GAMMA_INTERCEPT_MODE = "fixed_empirical_anchor"
FIXED_GAMMA_INTERCEPT_MODES = {
    FIXED_GAMMA_INTERCEPT_MODE,
    LEGACY_FIXED_GAMMA_INTERCEPT_MODE,
}


def effective_parameter_count(
    rank: int,
    patient_dim: int = PATIENT_DIM,
    day_dim: int = DAY_DIM_WITHOUT_INVENTORY,
) -> int:
    """Identified degrees of freedom for the rank-constrained model."""

    rank = int(rank)
    patient_dim = int(patient_dim)
    day_dim = int(day_dim)
    if rank < 0 or rank > min(patient_dim, day_dim):
        raise ValueError("Interaction rank is outside the feature dimensions")
    gamma = 1 + patient_dim
    phi_main = 1 + patient_dim + day_dim
    interaction = rank * (patient_dim + day_dim - rank)
    return gamma + phi_main + interaction + 2


@dataclass(frozen=True)
class PackedLinearMDCEVData:
    """Variable-cardinality patient-day observations in CSR-like form."""

    patient: torch.Tensor
    day: torch.Tensor
    y: torch.Tensor
    inventory: torch.Tensor
    offsets: torch.Tensor

    @classmethod
    def from_arrays(
        cls,
        patient,
        day,
        y,
        inventory,
        offsets,
        *,
        dtype: torch.dtype = torch.float64,
        device: str | torch.device = "cpu",
    ) -> "PackedLinearMDCEVData":
        return cls(
            patient=torch.as_tensor(patient, dtype=dtype, device=device),
            day=torch.as_tensor(day, dtype=dtype, device=device),
            y=torch.as_tensor(y, dtype=dtype, device=device),
            inventory=torch.as_tensor(inventory, dtype=dtype, device=device),
            offsets=torch.as_tensor(offsets, dtype=torch.long, device=device),
        ).validated()

    @property
    def n_days(self) -> int:
        return int(self.day.shape[0])

    @property
    def n_patients(self) -> int:
        return int(self.patient.shape[0])

    def validated(self, *, require_slack: bool = True, tolerance: float = 1e-8) -> "PackedLinearMDCEVData":
        if self.patient.ndim != 2 or self.day.ndim != 2:
            raise ValueError("Patient and day features must be matrices")
        if self.y.shape != (self.n_patients,):
            raise ValueError("One allocation is required per patient row")
        if self.inventory.shape != (self.n_days,):
            raise ValueError("One raw inventory value is required per day")
        if self.offsets.shape != (self.n_days + 1,):
            raise ValueError("Offsets must have length n_days + 1")
        if int(self.offsets[0]) != 0 or int(self.offsets[-1]) != self.n_patients:
            raise ValueError("Offsets do not span the patient rows")
        if bool((self.offsets[1:] < self.offsets[:-1]).any()):
            raise ValueError("Offsets must be nondecreasing")
        for value in (self.patient, self.day, self.y, self.inventory):
            if not bool(torch.isfinite(value).all()):
                raise ValueError("Linear MDCEV data contain a non-finite value")
        if bool((self.y < -float(tolerance)).any()):
            raise ValueError("Observed allocations must be nonnegative")
        if bool((self.inventory <= 0).any()):
            raise ValueError("Opening inventory must be positive")
        if require_slack:
            daily = _segment_sum(self.y, self.day_index(), self.n_days)
            if bool((daily >= self.inventory - float(tolerance)).any()):
                raise ValueError("Slack likelihood requires sum(Y) < inventory on every day")
        return self

    def day_index(self) -> torch.Tensor:
        counts = self.offsets[1:] - self.offsets[:-1]
        return torch.repeat_interleave(torch.arange(self.n_days, device=self.patient.device), counts)

    def to(self, device: str | torch.device) -> "PackedLinearMDCEVData":
        return PackedLinearMDCEVData(
            patient=self.patient.to(device),
            day=self.day.to(device),
            y=self.y.to(device),
            inventory=self.inventory.to(device),
            offsets=self.offsets.to(device),
        )


def _segment_sum(values: torch.Tensor, index: torch.Tensor, count: int) -> torch.Tensor:
    result = values.new_zeros(count)
    if values.numel():
        result.scatter_add_(0, index, values)
    return result


def _segment_logsumexp(values: torch.Tensor, index: torch.Tensor, count: int) -> torch.Tensor:
    maximum = values.new_full((count,), -torch.inf)
    if not values.numel():
        return maximum
    maximum.scatter_reduce_(0, index, values, reduce="amax", include_self=True)
    safe_maximum = torch.where(torch.isfinite(maximum), maximum, torch.zeros_like(maximum))
    shifted = torch.exp(values - safe_maximum[index])
    total = _segment_sum(shifted, index, count)
    return torch.where(total > 0, safe_maximum + torch.log(total), maximum)


def _segment_sum_rows(values: torch.Tensor, index: torch.Tensor, count: int) -> torch.Tensor:
    if values.ndim != 2:
        raise ValueError("Row-segment sum requires a matrix")
    result = values.new_zeros((values.shape[0], count))
    if values.numel():
        result.scatter_add_(1, index.unsqueeze(0).expand(values.shape[0], -1), values)
    return result


def _inverse_softplus(value: float) -> float:
    value = float(value)
    if value <= 0 or not math.isfinite(value):
        raise ValueError("Softplus target must be finite and positive")
    if value > 30:
        return value
    return math.log(math.expm1(value))


def _negligible_tail_exp(log_value: torch.Tensor) -> torch.Tensor:
    """Exponentiate a log term without producing inf*0 gradient failures.

    Values above 80 already make the corresponding quadrature contribution
    smaller than machine precision because the term enters as ``-exp(.)``.
    Saturating only that numerically irrelevant tail keeps logsumexp and its
    gradients finite.
    """

    return torch.exp(torch.clamp(log_value, max=80.0))


class LinearOutsideMDCEV(nn.Module):
    """M1 linear-outside MDCEV with a low-rank contextual interaction."""

    def __init__(
        self,
        patient_dim: int = PATIENT_DIM,
        day_dim: int = DAY_DIM_WITHOUT_INVENTORY,
        rank: int = DEFAULT_RANK,
        *,
        dtype: torch.dtype = torch.float64,
    ) -> None:
        super().__init__()
        self.patient_dim = int(patient_dim)
        self.day_dim = int(day_dim)
        self.rank = int(rank)
        effective_parameter_count(self.rank, self.patient_dim, self.day_dim)

        self.gamma_intercept = nn.Parameter(torch.zeros((), dtype=dtype))
        self.gamma_patient = nn.Parameter(torch.zeros(self.patient_dim, dtype=dtype))
        self.phi_intercept = nn.Parameter(torch.tensor(-1.5, dtype=dtype))
        self.phi_patient = nn.Parameter(torch.zeros(self.patient_dim, dtype=dtype))
        self.phi_day = nn.Parameter(torch.zeros(self.day_dim, dtype=dtype))
        self.raw_gumbel_scale = nn.Parameter(torch.tensor(_inverse_softplus(1.0), dtype=dtype))
        self.raw_day_shock_scale = nn.Parameter(torch.tensor(_inverse_softplus(0.25), dtype=dtype))
        if self.rank:
            self.interaction_patient = nn.Parameter(torch.zeros(self.patient_dim, self.rank, dtype=dtype))
            self.interaction_day = nn.Parameter(torch.zeros(self.day_dim, self.rank, dtype=dtype))
        else:
            self.register_parameter("interaction_patient", None)
            self.register_parameter("interaction_day", None)

    @property
    def gumbel_scale(self) -> torch.Tensor:
        return MIN_GUMBEL_SCALE + F.softplus(self.raw_gumbel_scale)

    @property
    def day_shock_scale(self) -> torch.Tensor:
        return MIN_DAY_SHOCK_SCALE + F.softplus(self.raw_day_shock_scale)

    @property
    def bic_parameter_count(self) -> int:
        return effective_parameter_count(self.rank, self.patient_dim, self.day_dim)

    @property
    def allocated_parameter_count(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters())

    @torch.no_grad()
    def set_gumbel_scale(self, value: float) -> None:
        adjusted = float(value) - MIN_GUMBEL_SCALE
        self.raw_gumbel_scale.fill_(_inverse_softplus(adjusted))

    @torch.no_grad()
    def set_day_shock_scale(self, value: float) -> None:
        adjusted = float(value) - MIN_DAY_SHOCK_SCALE
        self.raw_day_shock_scale.fill_(_inverse_softplus(adjusted))

    def reset_parameters(self, seed: int = 0, scale: float = 0.02) -> None:
        generator = torch.Generator(device=self.gamma_patient.device)
        generator.manual_seed(int(seed))
        with torch.no_grad():
            for parameter in self.parameters():
                parameter.normal_(0.0, float(scale), generator=generator)
            self.gamma_intercept.zero_()
            self.phi_intercept.fill_(-1.5)
            self.set_gumbel_scale(1.0)
            self.set_day_shock_scale(0.25)
            if self.rank:
                self.interaction_patient.normal_(0.0, 0.01, generator=generator)
                self.interaction_day.normal_(0.0, 0.01, generator=generator)

    def interaction_matrix(self) -> torch.Tensor:
        if not self.rank:
            return self.gamma_patient.new_zeros(self.patient_dim, self.day_dim)
        return self.interaction_patient @ self.interaction_day.T

    @torch.no_grad()
    def balance_interaction_factors(self) -> None:
        if not self.rank:
            return
        matrix = self.interaction_matrix()
        left, singular, right_h = torch.linalg.svd(matrix, full_matrices=False)
        singular = singular[: self.rank].clamp_min(0.0)
        root = torch.sqrt(singular)
        self.interaction_patient.copy_(left[:, : self.rank] * root)
        self.interaction_day.copy_(right_h[: self.rank].T * root)

    def log_parameters(
        self,
        patient: torch.Tensor,
        operational_day: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if patient.ndim != 2 or patient.shape[1] != self.patient_dim:
            raise ValueError("Unexpected patient feature dimension")
        if operational_day.ndim == 1:
            if operational_day.shape != (self.day_dim,):
                raise ValueError("Unexpected operational-day feature dimension")
            day_main = operational_day @ self.phi_day
            day_channel = operational_day @ self.interaction_day if self.rank else None
        elif operational_day.ndim == 2 and operational_day.shape == (len(patient), self.day_dim):
            day_main = operational_day @ self.phi_day
            day_channel = operational_day @ self.interaction_day if self.rank else None
        else:
            raise ValueError("Operational-day features must be shared or patient aligned")
        log_gamma = self.gamma_intercept + patient @ self.gamma_patient
        v = self.phi_intercept + patient @ self.phi_patient + day_main
        if self.rank:
            v = v + ((patient @ self.interaction_patient) * day_channel).sum(dim=-1)
        return log_gamma, v

    def _patient_parameters(self, data: PackedLinearMDCEVData) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        day_index = data.day_index()
        log_gamma = self.gamma_intercept + data.patient @ self.gamma_patient
        v = self.phi_intercept + data.patient @ self.phi_patient + (data.day @ self.phi_day)[day_index]
        if self.rank:
            v = v + (
                (data.patient @ self.interaction_patient)
                * (data.day @ self.interaction_day)[day_index]
            ).sum(dim=-1)
        return log_gamma, v, day_index

    def daily_sufficient_statistics(
        self,
        data: PackedLinearMDCEVData,
        *,
        tolerance: float = 1e-12,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return ``(A_t, log(C_t), m_t)`` for the exact slack likelihood."""

        data = data.validated(require_slack=True, tolerance=tolerance)
        if data.patient.shape[1] != self.patient_dim or data.day.shape[1] != self.day_dim:
            raise ValueError("Packed feature dimensions do not match the model")
        log_gamma, v, day_index = self._patient_parameters(data)
        positive = data.y > float(tolerance)
        log_y = torch.where(positive, torch.log(data.y.clamp_min(torch.finfo(data.y.dtype).tiny)), -torch.inf)
        log_gamma_plus_y = torch.logaddexp(log_gamma, log_y)
        log_one_plus_y_over_gamma = log_gamma_plus_y - log_gamma
        scale = self.gumbel_scale

        m = _segment_sum(positive.to(data.y.dtype), day_index, data.n_days)
        positive_l_minus_v = _segment_sum(
            torch.where(positive, log_one_plus_y_over_gamma - v, 0.0),
            day_index,
            data.n_days,
        )
        positive_log_jacobian = _segment_sum(
            torch.where(positive, log_gamma_plus_y, 0.0),
            day_index,
            data.n_days,
        )
        a = (
            -positive_l_minus_v / scale
            - m * GUMBEL_MEAN
            - m * torch.log(scale)
            - positive_log_jacobian
        )
        log_c = -GUMBEL_MEAN + _segment_logsumexp(
            (v - log_one_plus_y_over_gamma) / scale,
            day_index,
            data.n_days,
        )
        return a, log_c, m

    def conditional_daily_log_likelihood(
        self,
        data: PackedLinearMDCEVData,
        day_shock: torch.Tensor | float,
        *,
        tolerance: float = 1e-12,
    ) -> torch.Tensor:
        """Daily log likelihood conditional on scalar or node-by-day shocks."""

        a, log_c, m = self.daily_sufficient_statistics(data, tolerance=tolerance)
        shock = torch.as_tensor(day_shock, dtype=a.dtype, device=a.device)
        scale = self.gumbel_scale
        if shock.ndim == 0:
            shock = shock.expand(data.n_days)
        if shock.shape == (data.n_days,):
            return a + m * shock / scale - _negligible_tail_exp(log_c + shock / scale)
        if shock.ndim == 2 and shock.shape[1] == data.n_days:
            return (
                a.unsqueeze(0)
                + m.unsqueeze(0) * shock / scale
                - _negligible_tail_exp(log_c.unsqueeze(0) + shock / scale)
            )
        raise ValueError("Day shock must be scalar, one per day, or nodes by days")

    def grouped_conditional_daily_log_likelihood(
        self,
        data: PackedLinearMDCEVData,
        day_shock: torch.Tensor | float,
        *,
        bin_width: float = 0.5,
        tolerance: float = 1e-12,
        node_chunk: int = 16,
    ) -> torch.Tensor:
        """Grouped likelihood for blood quantities recorded on a fixed grid.

        The structural MDCEV corner at zero is retained exactly.  The first
        positive grid value represents latent ``Y*`` in
        ``(0, y+bin_width/2)``; later values use midpoint intervals
        ``[y-bin_width/2, y+bin_width/2)``.  Thus the zero atom and all positive
        categories partition the support without dropping latent amounts in
        ``(0, bin_width/2)``.  This matches the locked zero-versus-positive
        mechanism while acknowledging the empirical 0.5 U bag grid.
        """

        data = data.validated(require_slack=True, tolerance=tolerance)
        bin_width = float(bin_width)
        node_chunk = int(node_chunk)
        if not math.isfinite(bin_width) or bin_width <= 0 or node_chunk <= 0:
            raise ValueError("Grouped likelihood requires a positive bin width and chunk size")
        log_gamma, v, day_index = self._patient_parameters(data)
        scale = self.gumbel_scale
        half = 0.5 * bin_width
        positive = data.y > float(tolerance)
        upper = torch.where(positive, data.y + half, torch.zeros_like(data.y))
        lower = torch.where(
            positive & (data.y <= bin_width + float(tolerance)),
            torch.zeros_like(data.y),
            torch.clamp(data.y - half, min=0.0),
        )
        log_upper = torch.where(positive, torch.log(upper), -torch.inf)
        log_l_upper = torch.logaddexp(log_gamma, log_upper) - log_gamma
        log_q_upper = (v - log_l_upper) / scale - GUMBEL_MEAN

        # Zero observations retain the exact structural corner F_Y(0 | eta).
        zero_log_mass = _segment_logsumexp(
            torch.where(~positive, log_q_upper, -torch.inf),
            day_index,
            data.n_days,
        )

        positive_index = torch.nonzero(positive, as_tuple=False).squeeze(1)
        positive_day = day_index[positive_index]
        if positive_index.numel():
            positive_lower = lower[positive_index]
            log_lower = torch.where(positive_lower > 0, torch.log(positive_lower), -torch.inf)
            log_l_lower = torch.logaddexp(log_gamma[positive_index], log_lower) - log_gamma[positive_index]
            log_q_lower = (v[positive_index] - log_l_lower) / scale - GUMBEL_MEAN
            log_q_upper_positive = log_q_upper[positive_index]
            # log(q_lower - q_upper), evaluated without subtractive cancellation.
            ratio_log = torch.clamp(log_q_upper_positive - log_q_lower, max=-torch.finfo(v.dtype).eps)
            log_delta_q = log_q_lower + torch.log(-torch.expm1(ratio_log))
        else:
            log_q_upper_positive = v.new_empty(0)
            log_delta_q = v.new_empty(0)

        shock = torch.as_tensor(day_shock, dtype=v.dtype, device=v.device)
        scalar = shock.ndim == 0
        if scalar:
            shock = shock.expand(1, data.n_days)
        elif shock.shape == (data.n_days,):
            shock = shock.unsqueeze(0)
        elif shock.ndim != 2 or shock.shape[1] != data.n_days:
            raise ValueError("Day shock must be scalar, one per day, or nodes by days")

        pieces = []
        for left in range(0, shock.shape[0], node_chunk):
            current = shock[left : left + node_chunk]
            day_shift = current / scale
            zero_term = -_negligible_tail_exp(zero_log_mass.unsqueeze(0) + day_shift)
            if positive_index.numel():
                patient_shift = day_shift[:, positive_day]
                upper_q = _negligible_tail_exp(log_q_upper_positive.unsqueeze(0) + patient_shift)
                delta_q = _negligible_tail_exp(log_delta_q.unsqueeze(0) + patient_shift)
                interval_log_probability = -upper_q + torch.log(-torch.expm1(-delta_q))
                positive_term = _segment_sum_rows(interval_log_probability, positive_day, data.n_days)
                pieces.append(zero_term + positive_term)
            else:
                pieces.append(zero_term)
        result = torch.cat(pieces, dim=0)
        if scalar:
            return result.squeeze(0)
        return result

    def log_likelihood(
        self,
        data: PackedLinearMDCEVData,
        *,
        quadrature_nodes: int = DEFAULT_QUADRATURE_NODES,
        tolerance: float = 1e-12,
        observation_bin_width: float | None = None,
        reduction: str = "sum",
    ) -> torch.Tensor:
        """Marginal log likelihood after exact patient-level aggregation."""

        quadrature_nodes = int(quadrature_nodes)
        if quadrature_nodes < 3:
            raise ValueError("At least three Gauss-Hermite nodes are required")
        nodes_np, weights_np = np.polynomial.hermite.hermgauss(quadrature_nodes)
        nodes = torch.as_tensor(nodes_np, dtype=data.patient.dtype, device=data.patient.device)
        log_weights = torch.as_tensor(
            np.log(weights_np) - 0.5 * math.log(math.pi),
            dtype=data.patient.dtype,
            device=data.patient.device,
        )
        shocks = (
            math.sqrt(2.0)
            * self.day_shock_scale
            * nodes.unsqueeze(1)
            * torch.ones((1, data.n_days), dtype=data.patient.dtype, device=data.patient.device)
        )
        if observation_bin_width is None:
            conditional = self.conditional_daily_log_likelihood(data, shocks, tolerance=tolerance)
        else:
            conditional = self.grouped_conditional_daily_log_likelihood(
                data,
                shocks,
                bin_width=float(observation_bin_width),
                tolerance=tolerance,
            )
        daily = torch.logsumexp(conditional + log_weights.unsqueeze(1), dim=0)
        if reduction == "none":
            return daily
        if reduction == "sum":
            return daily.sum()
        if reduction == "mean":
            return daily.mean()
        raise ValueError("reduction must be 'none', 'sum', or 'mean'")


def draw_centered_gumbel(
    rng: np.random.Generator,
    size: int | tuple[int, ...],
    scale: float,
) -> np.ndarray:
    scale = float(scale)
    if scale <= 0 or not math.isfinite(scale):
        raise ValueError("Gumbel scale must be finite and positive")
    return rng.gumbel(-GUMBEL_MEAN * scale, scale, size=size)


def allocate_linear_mdcev(
    gamma,
    phi,
    inventory: float,
    *,
    iterations: int = 80,
) -> tuple[np.ndarray, float, float]:
    """Return ``(Y, R, lambda)`` for the no-cap linear-outside KKT system."""

    gamma = np.asarray(gamma, dtype=float)
    phi = np.asarray(phi, dtype=float)
    inventory = float(inventory)
    if gamma.ndim != 1 or phi.shape != gamma.shape:
        raise ValueError("gamma and phi must be aligned vectors")
    if inventory < 0 or iterations <= 0:
        raise ValueError("Inventory must be nonnegative and iterations positive")
    if (
        not np.isfinite(gamma).all()
        or not np.isfinite(phi).all()
        or (gamma <= 0).any()
        or (phi <= 0).any()
    ):
        raise ValueError("gamma and phi must be finite and positive")
    if not len(gamma):
        return np.empty(0, dtype=float), inventory, 1.0

    unconstrained = gamma * np.maximum(phi - 1.0, 0.0)
    if float(unconstrained.sum()) <= inventory:
        return unconstrained, inventory - float(unconstrained.sum()), 1.0
    if inventory == 0:
        return np.zeros_like(gamma), 0.0, max(1.0, float(phi.max()))

    low = 1.0
    high = max(1.0, float(phi.max()))
    for _ in range(int(iterations)):
        middle = 0.5 * (low + high)
        demand = float((gamma * np.maximum(phi / middle - 1.0, 0.0)).sum())
        if demand > inventory:
            low = middle
        else:
            high = middle
    multiplier = 0.5 * (low + high)
    y = gamma * np.maximum(phi / multiplier - 1.0, 0.0)
    if abs(float(y.sum()) - inventory) > 1e-9 * max(1.0, inventory):
        raise RuntimeError("Linear MDCEV resource equation did not converge")
    return y, 0.0, multiplier


@dataclass(frozen=True)
class LinearRankFit:
    rank: int
    log_likelihood: float
    bic: float
    effective_parameters: int
    allocated_parameters: int
    gumbel_scale: float
    gumbel_scale_mode: str
    day_shock_scale: float
    gradient_inf: float
    quadrature_error_per_day: float
    observation_bin_width: float | None
    state_dict: dict[str, torch.Tensor]
    converged: bool
    gamma_intercept_mode: str = "estimated_mle"
    gamma_intercept_anchor: float | None = None

    def build_model(self) -> LinearOutsideMDCEV:
        model = LinearOutsideMDCEV(
            patient_dim=int(self.state_dict["gamma_patient"].shape[0]),
            day_dim=int(self.state_dict["phi_day"].shape[0]),
            rank=self.rank,
        )
        model.load_state_dict(self.state_dict)
        return model


LINEAR_ARTIFACT_NAME = "MECH-DGP linear-outside MDCEV"
LINEAR_ARTIFACT_VERSION = 2


@dataclass(frozen=True)
class LinearMDCEVFit:
    """Privacy-safe serializable fit artifact for the linear hospital layer."""

    selected_rank: int
    state: dict[str, np.ndarray]
    diagnostics: list[dict]
    calibration_fingerprint: str
    gumbel_scale: float
    day_shock_scale: float
    gumbel_scale_mode: str = "fixed_identification_normalization"
    quadrature_nodes: int = DEFAULT_QUADRATURE_NODES
    observation_bin_width: float | None = 0.5
    gamma_intercept_mode: str = "estimated_mle"
    gamma_intercept_anchor: float | None = None

    @property
    def patient_dimension(self) -> int:
        return int(np.asarray(self.state["gamma_patient"]).shape[0])

    @property
    def phi_day_dimension(self) -> int:
        return int(np.asarray(self.state["phi_day"]).shape[0])

    @property
    def outside_good(self) -> str:
        return "linear"

    @property
    def inventory_enters_phi(self) -> bool:
        return False

    @property
    def patient_allocation_cap(self) -> None:
        return None

    @property
    def hospital_target_inventory(self) -> None:
        return None

    @property
    def target(self) -> None:
        """Legacy alias: the linear hospital layer has no target inventory."""

        return None

    @property
    def cap(self) -> None:
        """Legacy alias: patient allocations have no structural upper cap."""

        return None

    @property
    def day_shock_scale_mode(self) -> str:
        return "normal_estimated_mle"

    @property
    def day_shock_variance(self) -> float:
        return float(self.day_shock_scale) ** 2

    @classmethod
    def from_rank_fit(cls, fitted: LinearRankFit, calibration_fingerprint: str) -> "LinearMDCEVFit":
        diagnostics = [
            {
                "rank": int(fitted.rank),
                "log_likelihood": float(fitted.log_likelihood),
                "bic": float(fitted.bic),
                "effective_parameters": int(fitted.effective_parameters),
                "allocated_parameters": int(fitted.allocated_parameters),
                "gradient_inf": float(fitted.gradient_inf),
                "gumbel_scale": float(fitted.gumbel_scale),
                "gamma_intercept_mode": fitted.gamma_intercept_mode,
                "gamma_intercept_anchor": fitted.gamma_intercept_anchor,
                "day_shock_scale": float(fitted.day_shock_scale),
                "quadrature_error_per_day": float(fitted.quadrature_error_per_day),
                "converged": bool(fitted.converged),
            }
        ]
        return cls(
            selected_rank=int(fitted.rank),
            state={name: value.detach().cpu().numpy() for name, value in fitted.state_dict.items()},
            diagnostics=diagnostics,
            calibration_fingerprint=str(calibration_fingerprint),
            gumbel_scale=float(fitted.gumbel_scale),
            day_shock_scale=float(fitted.day_shock_scale),
            gumbel_scale_mode=fitted.gumbel_scale_mode,
            observation_bin_width=fitted.observation_bin_width,
            gamma_intercept_mode=fitted.gamma_intercept_mode,
            gamma_intercept_anchor=fitted.gamma_intercept_anchor,
        )

    def build_model(self, dtype: torch.dtype = torch.float64) -> LinearOutsideMDCEV:
        model = LinearOutsideMDCEV(
            patient_dim=self.patient_dimension,
            day_dim=self.phi_day_dimension,
            rank=int(self.selected_rank),
            dtype=dtype,
        )
        current = model.state_dict()
        state = {name: torch.as_tensor(value, dtype=dtype) for name, value in self.state.items()}
        if set(state) != set(current):
            raise ValueError(
                f"Linear MDCEV state mismatch: missing={sorted(set(current)-set(state))}, "
                f"unexpected={sorted(set(state)-set(current))}"
            )
        model.load_state_dict(state)
        model.eval()
        fitted_sigma = float(model.gumbel_scale.detach().cpu())
        fitted_tau = float(model.day_shock_scale.detach().cpu())
        if not np.isclose(fitted_sigma, self.gumbel_scale, rtol=1e-10, atol=1e-12):
            raise ValueError("Linear MDCEV sigma metadata and state disagree")
        if not np.isclose(fitted_tau, self.day_shock_scale, rtol=1e-10, atol=1e-12):
            raise ValueError("Linear MDCEV tau metadata and state disagree")
        return model

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        if len(self.calibration_fingerprint) != 64:
            raise ValueError("Linear MDCEV artifact requires a calibration SHA-256 fingerprint")
        if self.patient_dimension != PATIENT_DIM or self.phi_day_dimension != DAY_DIM_WITHOUT_INVENTORY:
            raise ValueError("Linear MDCEV artifact has an unexpected feature dimension")
        if self.gumbel_scale_mode not in {"fixed_identification_normalization", "estimated_mle"}:
            raise ValueError("Unknown linear MDCEV Gumbel scale mode")
        if self.gumbel_scale_mode == "fixed_identification_normalization" and not np.isclose(
            self.gumbel_scale, 1.0, rtol=0.0, atol=1e-12
        ):
            raise ValueError("Identification-normalized Gumbel scale must equal one")
        model = self.build_model()
        if self.gamma_intercept_mode == "estimated_mle":
            if self.gamma_intercept_anchor is not None:
                raise ValueError("Estimated gamma intercept cannot carry a fixed anchor")
        elif self.gamma_intercept_mode in FIXED_GAMMA_INTERCEPT_MODES:
            anchor = self.gamma_intercept_anchor
            fitted_anchor = math.exp(float(model.gamma_intercept.detach().cpu()))
            if (
                anchor is None
                or not math.isfinite(float(anchor))
                or float(anchor) <= 0
                or not np.isclose(fitted_anchor, float(anchor), rtol=1e-10, atol=1e-12)
            ):
                raise ValueError("Fixed gamma anchor metadata and model state disagree")
        else:
            raise ValueError("Unknown gamma intercept mode")
        metadata = {
            "artifact_name": LINEAR_ARTIFACT_NAME,
            "artifact_version": LINEAR_ARTIFACT_VERSION,
            "outside_good": "linear",
            "selected_rank": int(self.selected_rank),
            "patient_dimension": self.patient_dimension,
            "phi_day_dimension": self.phi_day_dimension,
            "inventory_enters_phi": False,
            "patient_allocation_cap": None,
            "hospital_target_inventory": None,
            "gumbel_distribution": "centered_type1_maximum",
            "gumbel_scale": float(self.gumbel_scale),
            "gumbel_scale_mode": self.gumbel_scale_mode,
            "gamma_intercept_mode": self.gamma_intercept_mode,
            "gamma_intercept_anchor": self.gamma_intercept_anchor,
            "day_shock_distribution": "normal_mean_zero",
            "day_shock_scale": float(self.day_shock_scale),
            "quadrature_method": (
                "fixed_gauss_hermite_grouped_daily_likelihood"
                if self.observation_bin_width is not None
                else "fixed_gauss_hermite_continuous_daily_likelihood"
            ),
            "quadrature_nodes": int(self.quadrature_nodes),
            "observation_model": "grouped_nearest_grid" if self.observation_bin_width is not None else "continuous",
            "observation_bin_width": self.observation_bin_width,
            "calibration_fingerprint": self.calibration_fingerprint,
            "diagnostics": self.diagnostics,
        }
        arrays = {f"state__{name}": np.asarray(value) for name, value in self.state.items()}
        arrays["metadata"] = np.asarray(json.dumps(metadata, ensure_ascii=False, separators=(",", ":")))
        temporary = path.with_name(path.name + ".tmp")
        with temporary.open("wb") as stream:
            np.savez_compressed(stream, **arrays)
        temporary.replace(path)

    @classmethod
    def load(cls, path: str | Path) -> "LinearMDCEVFit":
        with np.load(path, allow_pickle=False) as archive:
            metadata = json.loads(str(archive["metadata"]))
            state = {
                name.removeprefix("state__"): archive[name].copy()
                for name in archive.files
                if name.startswith("state__")
            }
        if metadata.get("artifact_version") not in {1, LINEAR_ARTIFACT_VERSION}:
            raise ValueError("Incompatible linear MDCEV metadata for artifact_version")
        required = {
            "artifact_name": LINEAR_ARTIFACT_NAME,
            "outside_good": "linear",
            "patient_dimension": PATIENT_DIM,
            "phi_day_dimension": DAY_DIM_WITHOUT_INVENTORY,
            "inventory_enters_phi": False,
            "patient_allocation_cap": None,
            "hospital_target_inventory": None,
        }
        for key, expected in required.items():
            if metadata.get(key) != expected:
                raise ValueError(f"Incompatible linear MDCEV metadata for {key}")
        fingerprint = metadata.get("calibration_fingerprint")
        if not isinstance(fingerprint, str) or len(fingerprint) != 64:
            raise ValueError("Linear MDCEV artifact has no valid calibration fingerprint")
        fitted = cls(
            selected_rank=int(metadata["selected_rank"]),
            state=state,
            diagnostics=list(metadata["diagnostics"]),
            calibration_fingerprint=fingerprint,
            gumbel_scale=float(metadata["gumbel_scale"]),
            day_shock_scale=float(metadata["day_shock_scale"]),
            gumbel_scale_mode=str(metadata["gumbel_scale_mode"]),
            quadrature_nodes=int(metadata["quadrature_nodes"]),
            observation_bin_width=(
                None
                if metadata.get("observation_bin_width") is None
                else float(metadata["observation_bin_width"])
            ),
            gamma_intercept_mode=str(metadata.get("gamma_intercept_mode", "estimated_mle")),
            gamma_intercept_anchor=(
                None
                if metadata.get("gamma_intercept_anchor") is None
                else float(metadata["gamma_intercept_anchor"])
            ),
        )
        if fitted.gumbel_scale_mode not in {"fixed_identification_normalization", "estimated_mle"}:
            raise ValueError("Invalid Gumbel scale mode in linear MDCEV artifact")
        if fitted.gumbel_scale_mode == "fixed_identification_normalization" and not np.isclose(
            fitted.gumbel_scale, 1.0, rtol=0.0, atol=1e-12
        ):
            raise ValueError("Identification-normalized artifact must store sigma=1")
        model = fitted.build_model()
        if fitted.gamma_intercept_mode == "estimated_mle":
            if fitted.gamma_intercept_anchor is not None:
                raise ValueError("Estimated gamma intercept cannot carry a fixed anchor")
        elif fitted.gamma_intercept_mode in FIXED_GAMMA_INTERCEPT_MODES:
            anchor = fitted.gamma_intercept_anchor
            state_anchor = math.exp(float(model.gamma_intercept.detach().cpu()))
            if (
                anchor is None
                or not math.isfinite(float(anchor))
                or float(anchor) <= 0
                or not np.isclose(state_anchor, float(anchor), rtol=1e-10, atol=1e-12)
            ):
                raise ValueError("Fixed gamma anchor metadata and model state disagree")
        else:
            raise ValueError("Invalid gamma intercept mode in linear MDCEV artifact")
        return fitted


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def packed_linear_mdcev_training_data(
    processed: str | Path,
    calibration,
    train_end: str | pd.Timestamp | None = None,
) -> PackedLinearMDCEVData:
    """Build the full uncapped ``A- union A+`` MLE panel from derived data.

    The helper reads only privacy-safe processed tables.  It validates the
    exact 17/22 feature schema, uses the calibration's training-only scalers,
    requires patient quantities to aggregate exactly to daily demand, and
    keeps raw opening inventory solely for the resource constraint.  An
    optional inclusive ``train_end`` cutoff is applied in memory.  When it is
    omitted, the calibration's recorded training endpoint is used, preventing
    a cutoff calibration from accidentally receiving later rows.
    """

    from .mech_calibration import DAY_OPERATIONAL_FEATURES, PATIENT_FEATURES

    processed = Path(processed)
    schema_path = processed / "data_feature_schema.json"
    manifest_path = processed / "manifest.json"
    if not schema_path.exists() or not manifest_path.exists():
        raise FileNotFoundError("Processed fold is missing schema or manifest")
    expected_manifest = calibration.metadata.get("processed_manifest_sha256")
    if expected_manifest is not None and expected_manifest != _sha256_file(manifest_path):
        raise ValueError("Calibration and processed fold identities do not match")
    schema = json.loads(schema_path.read_text(encoding="utf-8-sig"))
    if schema.get("order_num_cols") != PATIENT_FEATURES or schema.get("order_cat_cols") not in ([], None):
        raise ValueError("Processed fold does not provide the exact 17 patient features")
    if schema.get("day_feature_cols") != DAY_OPERATIONAL_FEATURES:
        raise ValueError("Processed fold does not provide the exact 22 inventory-free day features")
    table_name = schema.get("mdcev_patient_day_table", "mdcev_patient_days.csv")
    daily = pd.read_csv(
        processed / schema.get("daily_table", "daily_features.csv"),
        parse_dates=["decision_day"],
    )
    rows = pd.read_csv(processed / table_name, parse_dates=["decision_day"])
    daily = daily.loc[daily["split"].eq("train") & daily["supervised_eligible"].astype(bool)].copy()
    rows = rows.loc[rows["split"].eq("train") & rows["supervised_eligible"].astype(bool)].copy()
    if "order_label_observed" in rows:
        rows = rows.loc[rows["order_label_observed"].astype(bool)].copy()
    effective_train_end = train_end
    if effective_train_end is None:
        effective_train_end = calibration.metadata.get("train_end")
    if effective_train_end is not None:
        try:
            cutoff = pd.Timestamp(effective_train_end).normalize()
        except (TypeError, ValueError) as error:
            raise ValueError("train_end must be a valid date") from error
        if cutoff.tzinfo is not None:
            cutoff = cutoff.tz_localize(None)
        daily = daily.loc[daily["decision_day"] <= cutoff].copy()
        rows = rows.loc[rows["decision_day"] <= cutoff].copy()
    daily = daily.sort_values("decision_day", kind="stable").reset_index(drop=True)
    allowed_days = set(daily["decision_day"])
    order_columns = ["decision_day"] + (["order_key"] if "order_key" in rows else [])
    rows = rows.loc[rows["decision_day"].isin(allowed_days)].sort_values(order_columns, kind="stable")
    if daily["decision_day"].duplicated().any() or not len(daily):
        raise ValueError("Training daily table must have one row per nonempty date set")
    counts = rows.groupby("decision_day", sort=False).size().reindex(daily["decision_day"], fill_value=0).to_numpy()
    offsets = np.r_[0, np.cumsum(counts, dtype=np.int64)]
    if int(offsets[-1]) != len(rows):
        raise RuntimeError("Full patient-day table is not aligned with daily dates")
    patient_values = rows[PATIENT_FEATURES].to_numpy(float)
    day_values = daily[DAY_OPERATIONAL_FEATURES].to_numpy(float)
    y = rows["real_demand"].to_numpy(float)
    inventory = daily["It"].to_numpy(float)
    if not all(np.isfinite(value).all() for value in (patient_values, day_values, y, inventory)):
        raise ValueError("MLE table contains a missing or infinite value")
    patient_standardized = calibration.standardize_patients(patient_values)
    day_standardized = calibration.standardize_day_operational(day_values)
    daily_from_patients = np.add.reduceat(y, offsets[:-1]) if np.all(counts > 0) else np.asarray(
        [y[offsets[j] : offsets[j + 1]].sum() for j in range(len(daily))]
    )
    if not np.allclose(daily_from_patients, daily["D"].to_numpy(float), rtol=0.0, atol=1e-8):
        raise ValueError("Patient allocations do not aggregate exactly to daily demand")
    return PackedLinearMDCEVData.from_arrays(
        patient_standardized,
        day_standardized,
        y,
        inventory,
        offsets,
    )


def _clone_state(model: nn.Module) -> dict[str, torch.Tensor]:
    return {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}


def _load_nested_warm_start(model: LinearOutsideMDCEV, warm_start: LinearRankFit) -> None:
    current = model.state_dict()
    for name, source in warm_start.state_dict.items():
        if name not in current:
            continue
        source = source.to(dtype=current[name].dtype, device=current[name].device)
        if current[name].shape == source.shape:
            current[name] = source
        elif name in {"interaction_patient", "interaction_day"}:
            if current[name].ndim != 2 or source.ndim != 2 or current[name].shape[0] != source.shape[0]:
                raise ValueError(f"Incompatible warm start for {name}")
            width = min(current[name].shape[1], source.shape[1])
            # Preserve the freshly randomized extra columns.  Setting both
            # factors' new columns to zero would give the bilinear rank
            # channel exactly zero gradient and prevent rank expansion.
            current[name][:, :width] = source[:, :width]
    model.load_state_dict(current)


def fit_linear_mdcev_rank(
    data: PackedLinearMDCEVData,
    rank: int = DEFAULT_RANK,
    *,
    warm_start: LinearRankFit | None = None,
    starts: int = 3,
    adam_steps: int = 300,
    adam_learning_rate: float = 0.015,
    lbfgs_steps: int = 100,
    seed: int = 20261201,
    gradient_tolerance: float = 1e-4,
    quadrature_nodes: int = DEFAULT_QUADRATURE_NODES,
    validation_nodes: int = 101,
    observation_bin_width: float | None = 0.5,
    fixed_gamma_intercept: float | None = None,
    estimate_gumbel_scale: bool = False,
    device: str | torch.device = "cpu",
) -> LinearRankFit:
    """Fit one fixed interaction rank by deterministic marginal MLE."""

    if starts <= 0 or adam_steps < 0 or lbfgs_steps < 0:
        raise ValueError("Invalid optimization budget")
    data = data.to(device).validated(require_slack=True)
    objective_scale = max(1, data.n_days)
    best: tuple[bool, float, float, LinearOutsideMDCEV, float] | None = None

    for start in range(int(starts)):
        model = LinearOutsideMDCEV(
            patient_dim=data.patient.shape[1],
            day_dim=data.day.shape[1],
            rank=rank,
            dtype=data.patient.dtype,
        ).to(device)
        model.reset_parameters(seed=int(seed) + 1009 * start)
        if not estimate_gumbel_scale:
            model.set_gumbel_scale(1.0)
            model.raw_gumbel_scale.requires_grad_(False)
        if fixed_gamma_intercept is not None:
            with torch.no_grad():
                model.gamma_intercept.fill_(float(fixed_gamma_intercept))
            model.gamma_intercept.requires_grad_(False)
        if warm_start is not None and start == 0:
            _load_nested_warm_start(model, warm_start)
            if not estimate_gumbel_scale:
                model.set_gumbel_scale(1.0)
            if fixed_gamma_intercept is not None:
                previous_gamma_intercept = float(warm_start.state_dict["gamma_intercept"])
                profile_ratio = math.exp(-(float(fixed_gamma_intercept) - previous_gamma_intercept))
                with torch.no_grad():
                    model.phi_intercept.mul_(profile_ratio)
                    model.phi_patient.mul_(profile_ratio)
                    model.phi_day.mul_(profile_ratio)
                    if model.rank:
                        factor_ratio = math.sqrt(profile_ratio)
                        model.interaction_patient.mul_(factor_ratio)
                        model.interaction_day.mul_(factor_ratio)
                    if estimate_gumbel_scale:
                        model.set_gumbel_scale(
                            max(MIN_GUMBEL_SCALE * 1.01, warm_start.gumbel_scale * profile_ratio)
                        )
                    else:
                        model.set_gumbel_scale(1.0)
                    model.set_day_shock_scale(
                        max(MIN_DAY_SHOCK_SCALE * 1.01, warm_start.day_shock_scale * profile_ratio)
                    )
                with torch.no_grad():
                    model.gamma_intercept.fill_(float(fixed_gamma_intercept))
        else:
            if estimate_gumbel_scale:
                model.set_gumbel_scale((0.5, 1.0, 1.5)[start % 3])
            model.set_day_shock_scale((0.10, 0.30, 0.60)[start % 3])

        finite = True
        optimizer = torch.optim.Adam(model.parameters(), lr=float(adam_learning_rate))
        for _ in range(int(adam_steps)):
            optimizer.zero_grad(set_to_none=True)
            objective = -model.log_likelihood(
                data,
                quadrature_nodes=quadrature_nodes,
                observation_bin_width=observation_bin_width,
            ) / objective_scale
            if not bool(torch.isfinite(objective)):
                finite = False
                break
            objective.backward()
            if not all(p.grad is None or bool(torch.isfinite(p.grad).all()) for p in model.parameters()):
                finite = False
                break
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=100.0)
            optimizer.step()
            model.balance_interaction_factors()

        if finite and lbfgs_steps:
            try:
                optimizer_lbfgs = torch.optim.LBFGS(
                    model.parameters(),
                    lr=0.5,
                    max_iter=int(lbfgs_steps),
                    tolerance_grad=float(gradient_tolerance),
                    tolerance_change=1e-12,
                    line_search_fn="strong_wolfe",
                )

                def closure() -> torch.Tensor:
                    optimizer_lbfgs.zero_grad(set_to_none=True)
                    value = -model.log_likelihood(
                        data,
                        quadrature_nodes=quadrature_nodes,
                        observation_bin_width=observation_bin_width,
                    ) / objective_scale
                    value.backward()
                    return value

                optimizer_lbfgs.step(closure)
            except (RuntimeError, ValueError):
                finite = False

        model.zero_grad(set_to_none=True)
        objective = -model.log_likelihood(
            data,
            quadrature_nodes=quadrature_nodes,
            observation_bin_width=observation_bin_width,
        ) / objective_scale
        if finite and bool(torch.isfinite(objective)):
            objective.backward()
            gradient_inf = max(
                float(p.grad.detach().abs().max().cpu())
                for p in model.parameters()
                if p.grad is not None
            )
            log_likelihood = -float(objective.detach().cpu()) * objective_scale
            converged = math.isfinite(gradient_inf) and gradient_inf <= float(gradient_tolerance)
            with torch.no_grad():
                validation_ll = float(
                    model.log_likelihood(
                        data,
                        quadrature_nodes=validation_nodes,
                        observation_bin_width=observation_bin_width,
                    ).detach().cpu()
                )
            quadrature_error = abs(validation_ll - log_likelihood) / objective_scale
        else:
            gradient_inf = math.inf
            log_likelihood = -math.inf
            quadrature_error = math.inf
            converged = False

        candidate = (converged, log_likelihood, -gradient_inf, model, quadrature_error)
        if best is None or candidate[:3] > best[:3]:
            best = candidate

    if best is None or not math.isfinite(best[1]):
        raise RuntimeError(f"All linear MDCEV rank-{rank} fits failed")
    converged, log_likelihood, negative_gradient, model, quadrature_error = best
    parameters = (
        model.bic_parameter_count
        - (0 if estimate_gumbel_scale else 1)
        - (0 if fixed_gamma_intercept is None else 1)
    )
    return LinearRankFit(
        rank=int(rank),
        log_likelihood=float(log_likelihood),
        bic=float(-2.0 * log_likelihood + parameters * math.log(max(1, data.n_days))),
        effective_parameters=parameters,
        allocated_parameters=model.allocated_parameter_count,
        gumbel_scale=float(model.gumbel_scale.detach().cpu()),
        gumbel_scale_mode=("estimated_mle" if estimate_gumbel_scale else "fixed_identification_normalization"),
        day_shock_scale=float(model.day_shock_scale.detach().cpu()),
        gradient_inf=float(-negative_gradient),
        quadrature_error_per_day=float(quadrature_error),
        observation_bin_width=observation_bin_width,
        state_dict=_clone_state(model),
        converged=bool(converged),
        gamma_intercept_mode=(
            "estimated_mle" if fixed_gamma_intercept is None else FIXED_GAMMA_INTERCEPT_MODE
        ),
        gamma_intercept_anchor=(
            None if fixed_gamma_intercept is None else math.exp(float(fixed_gamma_intercept))
        ),
    )


def quadrature_convergence(
    model: LinearOutsideMDCEV,
    data: PackedLinearMDCEVData,
    nodes: Iterable[int] = (21, 41, 61, 81, 101),
    *,
    observation_bin_width: float | None = 0.5,
) -> dict[int, float]:
    """Evaluate the fitted log likelihood over a node-refinement sequence."""

    with torch.no_grad():
        return {
            int(node): float(
                model.log_likelihood(
                    data,
                    quadrature_nodes=int(node),
                    observation_bin_width=observation_bin_width,
                ).detach().cpu()
            )
            for node in nodes
        }


__all__ = [
    "PATIENT_DIM",
    "DAY_DIM_WITHOUT_INVENTORY",
    "DEFAULT_RANK",
    "DEFAULT_QUADRATURE_NODES",
    "PackedLinearMDCEVData",
    "LinearOutsideMDCEV",
    "LinearRankFit",
    "LinearMDCEVFit",
    "effective_parameter_count",
    "draw_centered_gumbel",
    "allocate_linear_mdcev",
    "packed_linear_mdcev_training_data",
    "fit_linear_mdcev_rank",
    "quadrature_convergence",
]
