"""Bounded-MDCEV allocation and likelihood for the MECH-DGP.

This module implements the terminal structural layer of the MDCEV-Based Empirically
Calibrated Hierarchical DGP:

* 17 standardized patient covariates in ``log(gamma)``;
* 17 patient and 22 operational-day covariates in ``log(phi)``;
* a rank-2 patient-by-day interaction in the current study protocol;
* a centred Gumbel disturbance with an estimated positive scale;
* a mean-zero Normal shock shared by every patient on a day; and
* the common inventory target ``G=280`` and patient allocation bound ``20 U``.

The outside good has no random disturbance.  Consequently, observed daily
allocations identify the shadow price as ``lambda=G/(I-sum(Y))``.  Conditional
on the shared day shock the bounded-MDCEV likelihood is closed form; the day
shock is integrated by 101-node Gauss-Hermite quadrature.  Estimation therefore
does not solve the allocation problem inside each optimizer iteration.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence

import numpy as np
import torch
from torch import nn


PATIENT_DIM = 17
OPERATIONAL_DAY_DIM = 22
COMMON_TARGET = 280.0
PATIENT_CAP = 20.0
GUMBEL_LOCATION = -float(np.euler_gamma)
GUMBEL_SCALE_LOWER = 0.05
GUMBEL_SCALE_UPPER = 2.0
DAY_SHOCK_SCALE_LOWER = 1e-4
DAY_SHOCK_SCALE_UPPER = 2.0
GAUSS_HERMITE_NODES = 101
_GH_NODES, _GH_WEIGHTS = np.polynomial.hermite.hermgauss(GAUSS_HERMITE_NODES)
_GH_LOG_WEIGHTS = np.log(_GH_WEIGHTS) - 0.5 * math.log(math.pi)


def effective_parameter_count(
    rank: int,
    patient_dim: int = PATIENT_DIM,
    day_dim: int = OPERATIONAL_DAY_DIM,
) -> int:
    """Return the identified degrees of freedom used in BIC.

    A rank-``r`` ``p x q`` matrix has ``r(p+q-r)`` degrees of freedom even
    though its factorized representation allocates ``r(p+q)`` coordinates.
    The final two degrees of freedom are the estimated patient-level Gumbel
    scale and shared day-shock scale.  Thus the default rank-0/1/2 models
    have 60/98/134 effective parameters.
    """

    rank, patient_dim, day_dim = int(rank), int(patient_dim), int(day_dim)
    if rank < 0 or rank > min(patient_dim, day_dim):
        raise ValueError("Interaction rank is outside the matrix dimensions")
    gamma = 1 + patient_dim
    phi_main = 1 + patient_dim + day_dim
    interaction = rank * (patient_dim + day_dim - rank)
    disturbance_scales = 2
    return gamma + phi_main + interaction + disturbance_scales


@dataclass(frozen=True)
class PackedMDCEVData:
    """Daily variable-cardinality observations in CSR-like form.

    ``patient`` and ``y`` are concatenated by day.  ``offsets`` has length
    ``T+1`` and identifies each day's half-open patient interval.  ``day``
    excludes inventory: its 22 coordinates are the operational covariates
    allowed to enter phi; inventory enters only the resource
    constraint.
    """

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
    ) -> "PackedMDCEVData":
        return cls(
            patient=torch.tensor(patient, dtype=dtype, device=device),
            day=torch.tensor(day, dtype=dtype, device=device),
            y=torch.tensor(y, dtype=dtype, device=device),
            inventory=torch.tensor(inventory, dtype=dtype, device=device),
            offsets=torch.tensor(offsets, dtype=torch.long, device=device),
        ).validated()

    @property
    def n_days(self) -> int:
        return int(self.day.shape[0])

    @property
    def n_patients(self) -> int:
        return int(self.patient.shape[0])

    def validated(self) -> "PackedMDCEVData":
        if self.patient.ndim != 2 or self.day.ndim != 2:
            raise ValueError("Patient and day features must be two-dimensional")
        if self.y.shape != (len(self.patient),):
            raise ValueError("One observed allocation is required per patient")
        if self.inventory.shape != (len(self.day),):
            raise ValueError("One inventory observation is required per day")
        if self.offsets.shape != (len(self.day) + 1,):
            raise ValueError("Offsets must contain one boundary more than days")
        if int(self.offsets[0]) != 0 or int(self.offsets[-1]) != len(self.patient):
            raise ValueError("Offsets do not span the concatenated patient rows")
        if bool((self.offsets[1:] < self.offsets[:-1]).any()):
            raise ValueError("Offsets must be nondecreasing")
        for tensor in (self.patient, self.day, self.y, self.inventory):
            if not bool(torch.isfinite(tensor).all()):
                raise ValueError("MDCEV data contain a missing or infinite value")
        return self

    def to(self, device: str | torch.device) -> "PackedMDCEVData":
        return PackedMDCEVData(
            self.patient.to(device),
            self.day.to(device),
            self.y.to(device),
            self.inventory.to(device),
            self.offsets.to(device),
        )


def _segment_sum(values: torch.Tensor, index: torch.Tensor, count: int) -> torch.Tensor:
    result = values.new_zeros(count)
    if values.numel():
        result.scatter_add_(0, index, values)
    return result


def _segment_sum_rows(values: torch.Tensor, index: torch.Tensor, count: int) -> torch.Tensor:
    """Segment each row of a two-dimensional tensor by the same index."""

    if values.ndim != 2:
        raise ValueError("Row-wise segment sums require a two-dimensional tensor")
    result = values.new_zeros((values.shape[0], count))
    if values.numel():
        expanded = index.unsqueeze(0).expand(values.shape[0], -1)
        result.scatter_add_(1, expanded, values)
    return result


def _segment_logsumexp(values: torch.Tensor, index: torch.Tensor, count: int) -> torch.Tensor:
    """Segmented log-sum-exp, returning ``-inf`` for empty segments."""
    maximum = values.new_full((count,), -torch.inf)
    if values.numel():
        maximum.scatter_reduce_(0, index, values, reduce="amax", include_self=True)
        safe_maximum = torch.where(torch.isfinite(maximum), maximum, torch.zeros_like(maximum))
        shifted = torch.where(torch.isfinite(values), torch.exp(values - safe_maximum[index]), 0.0)
        total = _segment_sum(shifted, index, count)
        log_total = torch.log(total.clamp_min(torch.finfo(total.dtype).tiny))
        return torch.where(total > 0, safe_maximum + log_total, maximum)
    return maximum


def _log_gumbel_survival(z: torch.Tensor) -> torch.Tensor:
    """Stable ``log(1-exp(-exp(-z)))`` for a centred Gumbel.

    For large positive ``z`` the survival probability is asymptotic to
    ``exp(-z)``.  Evaluating that branch explicitly avoids cancellation in
    ``expm1`` and keeps both the value and its gradient finite.
    """

    result = torch.empty_like(z)
    near_one = z < -20.0
    result[near_one] = 0.0
    asymptotic = z > 20.0
    result[asymptotic] = -z[asymptotic]
    regular = ~(near_one | asymptotic)
    if bool(regular.any()):
        tail_argument = torch.exp(-z[regular])
        result[regular] = torch.log(-torch.expm1(-tail_argument))
    return result


class BoundedMDCEV(nn.Module):
    """Parametric bounded-MDCEV layer with a low-rank interaction."""

    def __init__(
        self,
        patient_dim: int = PATIENT_DIM,
        day_dim: int = OPERATIONAL_DAY_DIM,
        rank: int = 0,
        *,
        dtype: torch.dtype = torch.float64,
    ):
        super().__init__()
        self.patient_dim = int(patient_dim)
        self.day_dim = int(day_dim)
        self.rank = int(rank)
        if self.rank not in {0, 1, 2}:
            raise ValueError("MECH-DGP restricts the patient-by-day interaction rank to 0, 1, or 2")
        effective_parameter_count(self.rank, self.patient_dim, self.day_dim)

        self.gamma_intercept = nn.Parameter(torch.zeros((), dtype=dtype))
        self.gamma_patient = nn.Parameter(torch.zeros(self.patient_dim, dtype=dtype))
        self.phi_intercept = nn.Parameter(torch.zeros((), dtype=dtype))
        self.phi_patient = nn.Parameter(torch.zeros(self.patient_dim, dtype=dtype))
        self.phi_day = nn.Parameter(torch.zeros(self.day_dim, dtype=dtype))
        unit_probability = (1.0 - GUMBEL_SCALE_LOWER) / (GUMBEL_SCALE_UPPER - GUMBEL_SCALE_LOWER)
        unit_logit = math.log(unit_probability / (1.0 - unit_probability))
        self.gumbel_scale_logit = nn.Parameter(torch.tensor(unit_logit, dtype=dtype))
        day_probability = (0.25 - DAY_SHOCK_SCALE_LOWER) / (DAY_SHOCK_SCALE_UPPER - DAY_SHOCK_SCALE_LOWER)
        day_logit = math.log(day_probability / (1.0 - day_probability))
        self.day_shock_scale_logit = nn.Parameter(torch.tensor(day_logit, dtype=dtype))
        if self.rank:
            self.interaction_patient = nn.Parameter(torch.zeros(self.patient_dim, self.rank, dtype=dtype))
            self.interaction_day = nn.Parameter(torch.zeros(self.day_dim, self.rank, dtype=dtype))
        else:
            self.register_parameter("interaction_patient", None)
            self.register_parameter("interaction_day", None)

    @property
    def bic_parameter_count(self) -> int:
        return effective_parameter_count(self.rank, self.patient_dim, self.day_dim)

    @property
    def gumbel_scale(self) -> torch.Tensor:
        """Estimated scale, smoothly constrained to the prespecified range."""

        span = GUMBEL_SCALE_UPPER - GUMBEL_SCALE_LOWER
        return GUMBEL_SCALE_LOWER + span * torch.sigmoid(self.gumbel_scale_logit)

    @torch.no_grad()
    def set_gumbel_scale(self, value: float) -> None:
        """Set a valid deterministic optimizer starting value."""

        value = float(value)
        if not GUMBEL_SCALE_LOWER < value < GUMBEL_SCALE_UPPER:
            raise ValueError("Initial Gumbel scale must lie inside its bounds")
        probability = (value - GUMBEL_SCALE_LOWER) / (GUMBEL_SCALE_UPPER - GUMBEL_SCALE_LOWER)
        self.gumbel_scale_logit.fill_(math.log(probability / (1.0 - probability)))

    @property
    def day_shock_scale(self) -> torch.Tensor:
        """Estimated standard deviation of the mean-zero shared day shock."""

        span = DAY_SHOCK_SCALE_UPPER - DAY_SHOCK_SCALE_LOWER
        return DAY_SHOCK_SCALE_LOWER + span * torch.sigmoid(self.day_shock_scale_logit)

    @torch.no_grad()
    def set_day_shock_scale(self, value: float) -> None:
        """Set a valid deterministic optimizer starting value."""

        value = float(value)
        if not DAY_SHOCK_SCALE_LOWER < value < DAY_SHOCK_SCALE_UPPER:
            raise ValueError("Initial day-shock scale must lie inside its bounds")
        probability = (value - DAY_SHOCK_SCALE_LOWER) / (DAY_SHOCK_SCALE_UPPER - DAY_SHOCK_SCALE_LOWER)
        self.day_shock_scale_logit.fill_(math.log(probability / (1.0 - probability)))

    @property
    def allocated_parameter_count(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters())

    def reset_parameters(self, seed: int = 0, scale: float = 0.02) -> None:
        """Deterministic small initialization for both disturbance scales."""

        generator = torch.Generator(device=self.gamma_patient.device)
        generator.manual_seed(int(seed))
        with torch.no_grad():
            for parameter in self.parameters():
                parameter.normal_(0.0, float(scale), generator=generator)
            # gamma=1 and phi=1 are a stable common starting scale.
            self.gamma_intercept.zero_()
            self.phi_intercept.zero_()
            self.set_gumbel_scale(1.0)
            self.set_day_shock_scale(0.25)

    def interaction_matrix(self) -> torch.Tensor:
        if not self.rank:
            return self.gamma_patient.new_zeros(self.patient_dim, self.day_dim)
        return self.interaction_patient @ self.interaction_day.T

    @torch.no_grad()
    def balance_interaction_factors(self) -> None:
        """Remove pure column-scale drift without changing the interaction matrix."""
        if not self.rank:
            return
        patient_norm = torch.linalg.vector_norm(self.interaction_patient, dim=0).clamp_min(1e-12)
        day_norm = torch.linalg.vector_norm(self.interaction_day, dim=0).clamp_min(1e-12)
        scale = torch.sqrt(day_norm / patient_norm)
        self.interaction_patient.mul_(scale)
        self.interaction_day.div_(scale)

    def log_parameters(
        self,
        patient: torch.Tensor,
        operational_day: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``log(gamma)`` and deterministic ``log(phi)`` mean ``v``.

        ``operational_day`` may be one vector shared by all patients or one
        row per patient.  It must not include inventory.
        """

        if patient.ndim != 2 or patient.shape[1] != self.patient_dim:
            raise ValueError("Unexpected patient feature dimension")
        if operational_day.ndim == 1:
            if operational_day.shape[0] != self.day_dim:
                raise ValueError("Unexpected operational-day feature dimension")
            day_main = operational_day @ self.phi_day
            interaction_day = operational_day @ self.interaction_day if self.rank else None
        elif operational_day.ndim == 2 and operational_day.shape == (
            len(patient),
            self.day_dim,
        ):
            day_main = operational_day @ self.phi_day
            interaction_day = operational_day @ self.interaction_day if self.rank else None
        else:
            raise ValueError("Operational-day features must be shared or row aligned")

        log_gamma = self.gamma_intercept + patient @ self.gamma_patient
        v = self.phi_intercept + patient @ self.phi_patient + day_main
        if self.rank:
            patient_channel = patient @ self.interaction_patient
            v = v + (patient_channel * interaction_day).sum(dim=-1)
        return log_gamma, v

    def positive_parameters(
        self,
        patient: torch.Tensor,
        operational_day: torch.Tensor,
        epsilon: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        log_gamma, v = self.log_parameters(patient, operational_day)
        if epsilon is not None:
            if epsilon.shape != v.shape:
                raise ValueError("One Gumbel disturbance is required per patient")
            v = v + epsilon
        return torch.exp(log_gamma), torch.exp(v)

    def daily_log_likelihood(
        self,
        patient: torch.Tensor,
        operational_day: torch.Tensor,
        y: torch.Tensor,
        inventory: torch.Tensor | float,
        *,
        target: float = COMMON_TARGET,
        cap: float = PATIENT_CAP,
        tolerance: float = 1e-8,
    ) -> torch.Tensor:
        """Marginal likelihood contribution for one observed day."""

        if y.shape != (len(patient),):
            raise ValueError("Observed allocations are not aligned with patients")
        inventory = torch.as_tensor(inventory, dtype=patient.dtype, device=patient.device)
        data = PackedMDCEVData(
            patient=patient,
            day=operational_day.reshape(1, -1),
            y=y,
            inventory=inventory.reshape(1),
            offsets=torch.tensor([0, len(patient)], dtype=torch.long, device=patient.device),
        ).validated()
        return self.log_likelihood(
            data,
            target=target,
            cap=cap,
            tolerance=tolerance,
            reduction="sum",
        )

    def _conditional_daily_log_likelihood(
        self,
        data: PackedMDCEVData,
        shock_nodes: torch.Tensor,
        *,
        target: float = COMMON_TARGET,
        cap: float = PATIENT_CAP,
        tolerance: float = 1e-8,
    ) -> torch.Tensor:
        """Daily joint likelihood conditional on each common-shock node.

        Rows index common shock values and columns index days.  The zero,
        interior and upper-bound contributions retain the closed-form MDCEV
        likelihood; the daily Jacobian is independent of the shared shock.
        """

        data = data.validated()
        shock_nodes = torch.as_tensor(shock_nodes, dtype=data.patient.dtype, device=data.patient.device).reshape(-1)
        if not len(shock_nodes) or not bool(torch.isfinite(shock_nodes).all()):
            raise ValueError("At least one finite common day-shock node is required")
        if data.patient.shape[1] != self.patient_dim or data.day.shape[1] != self.day_dim:
            raise ValueError("Packed data dimensions do not match this model")
        if target <= 0 or cap <= 0 or tolerance < 0:
            raise ValueError("Target, cap, and tolerance must define a valid model")
        if bool((data.y < -tolerance).any()) or bool((data.y > cap + tolerance).any()):
            raise ValueError("Observed patient allocation is outside [0, cap]")

        counts = data.offsets[1:] - data.offsets[:-1]
        day_index = torch.repeat_interleave(torch.arange(data.n_days, device=data.patient.device), counts)
        daily_demand = _segment_sum(data.y, day_index, data.n_days)
        remainder = data.inventory - daily_demand
        if bool((remainder <= 0).any()) or bool((data.inventory <= 0).any()):
            raise ValueError("Observed allocations require positive inventory remainder")
        shadow_price = float(target) / remainder

        if not data.n_patients:
            return data.inventory.new_zeros((len(shock_nodes), data.n_days))

        row_day = data.day[day_index]
        log_gamma, v = self.log_parameters(data.patient, row_day)
        log_y = torch.where(data.y > 0, torch.log(data.y), -torch.inf)
        log_gamma_plus_y = torch.logaddexp(log_gamma, log_y)
        e = torch.log(shadow_price[day_index]) + log_gamma_plus_y - log_gamma - v
        scale = self.gumbel_scale
        log_scale = torch.log(scale)
        z = (e.unsqueeze(0) - shock_nodes.unsqueeze(1)) / scale + float(np.euler_gamma)
        at_cap = data.y >= cap - tolerance
        zero = data.y <= tolerance
        interior = ~(zero | at_cap)

        row_contribution = torch.empty_like(z)
        not_cap = ~at_cap
        if bool(not_cap.any()):
            ordinary_z = z[:, not_cap]
            is_interior = interior[not_cap].to(z.dtype).unsqueeze(0)
            row_contribution[:, not_cap] = (
                -torch.exp(-ordinary_z) - is_interior * ordinary_z - is_interior * log_scale
            )
        if bool(at_cap.any()):
            row_contribution[:, at_cap] = _log_gumbel_survival(z[:, at_cap])
        daily_rows = _segment_sum_rows(row_contribution, day_index, data.n_days)

        interior_log_scale = torch.where(interior, log_gamma_plus_y, -torch.inf)
        jacobian_negative = _segment_sum(torch.where(interior, log_gamma_plus_y, 0.0), day_index, data.n_days)
        jacobian_log_scale = _segment_logsumexp(interior_log_scale, day_index, data.n_days)
        log_jacobian = -jacobian_negative + torch.nn.functional.softplus(jacobian_log_scale - torch.log(remainder))
        return daily_rows + log_jacobian.unsqueeze(0)

    def conditional_log_likelihood(
        self,
        data: PackedMDCEVData,
        *,
        day_shock: float | torch.Tensor = 0.0,
        target: float = COMMON_TARGET,
        cap: float = PATIENT_CAP,
        tolerance: float = 1e-8,
        reduction: str = "sum",
    ) -> torch.Tensor:
        """Closed-form likelihood conditional on one fixed shared shock."""

        shock = torch.as_tensor(day_shock, dtype=data.patient.dtype, device=data.patient.device)
        if shock.numel() != 1:
            raise ValueError("conditional_log_likelihood accepts one scalar day shock")
        daily = self._conditional_daily_log_likelihood(
            data,
            shock.reshape(1),
            target=target,
            cap=cap,
            tolerance=tolerance,
        ).squeeze(0)
        if reduction == "none":
            return daily
        if reduction == "sum":
            return daily.sum()
        if reduction == "mean":
            return daily.mean()
        raise ValueError("reduction must be 'none', 'sum', or 'mean'")

    def log_likelihood(
        self,
        data: PackedMDCEVData,
        *,
        target: float = COMMON_TARGET,
        cap: float = PATIENT_CAP,
        tolerance: float = 1e-8,
        reduction: str = "sum",
        quadrature_nodes: int = GAUSS_HERMITE_NODES,
    ) -> torch.Tensor:
        """Marginal likelihood after integrating the shared Normal shock."""

        quadrature_nodes = int(quadrature_nodes)
        if quadrature_nodes < 3:
            raise ValueError("At least three Gauss-Hermite nodes are required")
        if quadrature_nodes == GAUSS_HERMITE_NODES:
            nodes_array, log_weights_array = _GH_NODES, _GH_LOG_WEIGHTS
        else:
            nodes_array, weights_array = np.polynomial.hermite.hermgauss(quadrature_nodes)
            log_weights_array = np.log(weights_array) - 0.5 * math.log(math.pi)
        nodes = torch.as_tensor(nodes_array, dtype=data.patient.dtype, device=data.patient.device)
        log_weights = torch.as_tensor(log_weights_array, dtype=data.patient.dtype, device=data.patient.device)
        shock_nodes = math.sqrt(2.0) * self.day_shock_scale * nodes
        conditional = self._conditional_daily_log_likelihood(
            data,
            shock_nodes,
            target=target,
            cap=cap,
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
    scale: float = 1.0,
) -> np.ndarray:
    """Draw a mean-zero Gumbel disturbance at the requested scale."""

    scale = float(scale)
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError("Gumbel scale must be finite and positive")
    return rng.gumbel(GUMBEL_LOCATION * scale, scale, size=size)


def draw_day_shock(
    rng: np.random.Generator,
    size: int | tuple[int, ...],
    scale: float,
) -> np.ndarray:
    """Draw independent mean-zero Normal shocks, one per simulated day."""

    scale = float(scale)
    if not math.isfinite(scale) or scale < 0:
        raise ValueError("Day-shock scale must be finite and nonnegative")
    return rng.normal(0.0, scale, size=size)


def allocate_bounded_mdcev(
    gamma,
    phi,
    inventory: float,
    *,
    target: float = COMMON_TARGET,
    cap: float | np.ndarray = PATIENT_CAP,
    iterations: int = 80,
) -> tuple[np.ndarray, float, float]:
    """Solve the bounded allocation through the scalar KKT multiplier.

    Returns ``(Y, R, lambda)``.  The function also handles an empty patient
    set, which is important for unconditional MECH-DGP simulation.
    """

    gamma = np.asarray(gamma, dtype=float)
    phi = np.asarray(phi, dtype=float)
    inventory, target = float(inventory), float(target)
    if gamma.ndim != 1 or phi.shape != gamma.shape:
        raise ValueError("gamma and phi must be matching one-dimensional arrays")
    if inventory <= 0 or target <= 0 or iterations <= 0:
        raise ValueError("Inventory, target, and iterations must be positive")
    if not len(gamma):
        return np.empty(0, dtype=float), inventory, target / inventory
    caps = np.broadcast_to(np.asarray(cap, dtype=float), gamma.shape)
    if (
        not np.isfinite(gamma).all()
        or not np.isfinite(phi).all()
        or not np.isfinite(caps).all()
        or (gamma <= 0).any()
        or (phi <= 0).any()
        or (caps <= 0).any()
    ):
        raise ValueError("MDCEV scales and bounds must be finite and positive")

    def allocations(multiplier: float) -> np.ndarray:
        return np.minimum(caps, gamma * np.maximum(phi / multiplier - 1.0, 0.0))

    def resource_gap(multiplier: float) -> float:
        return target / multiplier + float(allocations(multiplier).sum()) - inventory

    low = target / (inventory + float(caps.sum()))
    high = max(target / inventory, float(phi.max())) * (1.0 + 1e-12)
    if resource_gap(low) < -1e-10 or resource_gap(high) > 1e-10:
        raise RuntimeError("Failed to bracket the bounded-MDCEV shadow price")
    for _ in range(int(iterations)):
        middle = 0.5 * (low + high)
        if resource_gap(middle) > 0:
            low = middle
        else:
            high = middle
    multiplier = 0.5 * (low + high)
    y = allocations(multiplier)
    remainder = target / multiplier
    if abs(remainder + float(y.sum()) - inventory) > 1e-9 * max(1.0, inventory):
        raise RuntimeError("Bounded-MDCEV resource equation did not converge")
    return y, remainder, multiplier


@dataclass(frozen=True)
class RankFit:
    rank: int
    log_likelihood: float
    bic: float
    effective_parameters: int
    allocated_parameters: int
    gumbel_scale: float
    gumbel_scale_near_boundary: bool
    day_shock_scale: float
    day_shock_scale_near_zero: bool
    day_shock_scale_near_upper_boundary: bool
    gradient_inf: float
    state_dict: dict[str, torch.Tensor]
    converged: bool

    def build_model(
        self,
        patient_dim: int = PATIENT_DIM,
        day_dim: int = OPERATIONAL_DAY_DIM,
    ) -> BoundedMDCEV:
        model = BoundedMDCEV(patient_dim, day_dim, self.rank)
        model.load_state_dict(self.state_dict)
        return model


def _clone_state(model: nn.Module) -> dict[str, torch.Tensor]:
    return {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}


def fit_bounded_mdcev_rank(
    data: PackedMDCEVData,
    rank: int,
    *,
    warm_start: RankFit | None = None,
    starts: int = 3,
    adam_steps: int = 400,
    adam_learning_rate: float = 0.02,
    lbfgs_steps: int = 80,
    seed: int = 20261130,
    gradient_tolerance: float = 1e-3,
    device: str | torch.device = "cpu",
    target: float = COMMON_TARGET,
    cap: float = PATIENT_CAP,
) -> RankFit:
    """Fit one interaction rank by direct maximum likelihood.

    Adam supplies a robust basin search and L-BFGS performs the final
    full-batch refinement.  Multiple deterministic starts address the
    factorized interaction's non-convexity.  No Monte Carlo or allocation
    solve occurs inside this routine.
    """

    if starts <= 0 or adam_steps < 0 or lbfgs_steps < 0 or adam_learning_rate <= 0:
        raise ValueError("Invalid optimizer budget")
    data = data.to(device).validated()
    best_model: BoundedMDCEV | None = None
    best_log_likelihood = -math.inf
    any_converged = False
    best_gradient_inf = math.inf

    for start in range(int(starts)):
        model = BoundedMDCEV(data.patient.shape[1], data.day.shape[1], rank, dtype=data.patient.dtype).to(device)
        model.reset_parameters(seed=int(seed) + 1009 * start)
        if warm_start is not None:
            current = model.state_dict()
            for name, source in warm_start.state_dict.items():
                source = source.to(device=device, dtype=data.patient.dtype)
                if name not in current:
                    continue
                if current[name].shape == source.shape:
                    current[name] = source
                elif (
                    name in {"interaction_patient", "interaction_day"}
                    and current[name].ndim == source.ndim == 2
                    and current[name].shape[0] == source.shape[0]
                    and current[name].shape[1] > source.shape[1]
                ):
                    current[name][:, : source.shape[1]] = source
            model.load_state_dict(current)
        initial_gumbel_scales = (0.25, 0.5, 1.0)
        initial_day_scales = (0.10, 0.35, 0.75)
        model.set_gumbel_scale(initial_gumbel_scales[start % len(initial_gumbel_scales)])
        model.set_day_shock_scale(initial_day_scales[start % len(initial_day_scales)])
        optimizer = torch.optim.Adam(model.parameters(), lr=float(adam_learning_rate))
        converged = True
        for _ in range(int(adam_steps)):
            optimizer.zero_grad(set_to_none=True)
            objective = -model.log_likelihood(data, target=target, cap=cap)
            if not bool(torch.isfinite(objective)):
                converged = False
                break
            objective.backward()
            if not all(
                parameter.grad is None or bool(torch.isfinite(parameter.grad).all()) for parameter in model.parameters()
            ):
                converged = False
                break
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=100.0)
            optimizer.step()
            model.balance_interaction_factors()

        if converged and lbfgs_steps:
            optimizer_lbfgs = torch.optim.LBFGS(
                model.parameters(),
                lr=0.5,
                max_iter=int(lbfgs_steps),
                line_search_fn="strong_wolfe",
            )

            def closure():
                optimizer_lbfgs.zero_grad(set_to_none=True)
                value = -model.log_likelihood(data, target=target, cap=cap)
                value.backward()
                return value

            try:
                optimizer_lbfgs.step(closure)
                model.balance_interaction_factors()
            except (RuntimeError, ValueError):
                converged = False

        model.zero_grad(set_to_none=True)
        mean_objective = -model.log_likelihood(data, target=target, cap=cap) / max(1, data.n_days)
        if bool(torch.isfinite(mean_objective)):
            mean_objective.backward()
            gradient_inf = max(
                float(parameter.grad.detach().abs().max().cpu())
                for parameter in model.parameters()
                if parameter.grad is not None
            )
        else:
            gradient_inf = math.inf
        converged = converged and math.isfinite(gradient_inf) and gradient_inf <= float(gradient_tolerance)
        with torch.no_grad():
            value = model.log_likelihood(data, target=target, cap=cap)
        log_likelihood = float(value.detach().cpu()) if bool(torch.isfinite(value)) else -math.inf
        if (
            best_model is None
            or (converged and not any_converged)
            or (converged == any_converged and log_likelihood > best_log_likelihood)
        ):
            best_log_likelihood = log_likelihood
            best_model = model
            any_converged = converged
            best_gradient_inf = gradient_inf

    if best_model is None or not math.isfinite(best_log_likelihood):
        raise RuntimeError(f"All bounded-MDCEV rank-{rank} fits failed")
    parameters = best_model.bic_parameter_count
    bic = -2.0 * best_log_likelihood + parameters * math.log(max(1, data.n_days))
    fitted_scale = float(best_model.gumbel_scale.detach().cpu())
    scale_span = GUMBEL_SCALE_UPPER - GUMBEL_SCALE_LOWER
    near_boundary = fitted_scale <= GUMBEL_SCALE_LOWER + 0.01 * scale_span or fitted_scale >= (
        GUMBEL_SCALE_UPPER - 0.05 * scale_span
    )
    fitted_day_scale = float(best_model.day_shock_scale.detach().cpu())
    day_boundary_margin = 0.05 * (DAY_SHOCK_SCALE_UPPER - DAY_SHOCK_SCALE_LOWER)
    day_near_zero = fitted_day_scale <= DAY_SHOCK_SCALE_LOWER + day_boundary_margin
    day_near_upper_boundary = fitted_day_scale >= DAY_SHOCK_SCALE_UPPER - day_boundary_margin
    return RankFit(
        rank=int(rank),
        log_likelihood=best_log_likelihood,
        bic=float(bic),
        effective_parameters=parameters,
        allocated_parameters=best_model.allocated_parameter_count,
        gumbel_scale=fitted_scale,
        gumbel_scale_near_boundary=near_boundary,
        day_shock_scale=fitted_day_scale,
        day_shock_scale_near_zero=day_near_zero,
        day_shock_scale_near_upper_boundary=day_near_upper_boundary,
        gradient_inf=best_gradient_inf,
        state_dict=_clone_state(best_model),
        converged=any_converged,
    )


def fit_bounded_mdcev_candidates(
    data: PackedMDCEVData,
    ranks: Sequence[int] = (0, 1, 2),
    *,
    require_convergence: bool = True,
    **fit_options,
) -> tuple[RankFit, list[RankFit]]:
    """Fit candidate ranks and choose the smallest daily-sample BIC."""

    ranks = tuple(dict.fromkeys(int(rank) for rank in ranks))
    if not ranks:
        raise ValueError("At least one interaction rank is required")
    fits = []
    warm_start = None
    for rank in sorted(ranks):
        fitted = fit_bounded_mdcev_rank(data, rank, warm_start=warm_start, **fit_options)
        fits.append(fitted)
        warm_start = fitted
    eligible = [fit for fit in fits if fit.converged]
    if require_convergence and not eligible:
        gradients = {fit.rank: fit.gradient_inf for fit in fits}
        raise RuntimeError(
            f"No MDCEV rank met the gradient convergence tolerance; increase the optimizer budget: {gradients}"
        )
    return min(eligible or fits, key=lambda fit: fit.bic), fits


__all__ = [
    "PATIENT_DIM",
    "OPERATIONAL_DAY_DIM",
    "COMMON_TARGET",
    "PATIENT_CAP",
    "GUMBEL_LOCATION",
    "GUMBEL_SCALE_LOWER",
    "GUMBEL_SCALE_UPPER",
    "DAY_SHOCK_SCALE_LOWER",
    "DAY_SHOCK_SCALE_UPPER",
    "GAUSS_HERMITE_NODES",
    "PackedMDCEVData",
    "BoundedMDCEV",
    "RankFit",
    "effective_parameter_count",
    "draw_centered_gumbel",
    "draw_day_shock",
    "allocate_bounded_mdcev",
    "fit_bounded_mdcev_rank",
    "fit_bounded_mdcev_candidates",
]
