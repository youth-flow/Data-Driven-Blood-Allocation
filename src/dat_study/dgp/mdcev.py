"""Frozen controlled MDCEV data-generating process for performance experiments.

This module is intentionally independent of the empirically calibrated EC-MoPE-DGP.
It generates the small, fully specified ``(u, r, s)`` patient model agreed for
the controlled performance study and exposes only the information available at
the replenishment decision time.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
import tempfile
from typing import Any, Mapping

import numpy as np


PROTOCOL_VERSION = "controlled_mdcev_performance_v1"
MAX_VISIBLE_PATIENTS = 25
MAX_NEW_PATIENTS = 12
MAX_TOTAL_PATIENTS = MAX_VISIBLE_PATIENTS + MAX_NEW_PATIENTS
PATIENT_FEATURES = ("u", "r", "s")
SUMMARY_FEATURES = ("c", "I", "N_minus", "sum_u_minus", "sum_r_minus", "sum_s_minus")

U_VALUES = np.asarray((0.5, 1.0, 2.0, 3.0, 4.0, 6.0), dtype=np.float64)
U_PROBABILITIES = np.asarray((0.10, 0.20, 0.30, 0.20, 0.15, 0.05), dtype=np.float64)
U_MEAN = 2.35
U_SD = math.sqrt(1.9025)
RS_MEAN = 0.4
RS_SD = 0.2
C_MEAN = 0.5
C_SD = math.sqrt(0.05)

LOG_GAMMA_INTERCEPT = math.log(1.5)
LOG_GAMMA_U = 0.50
LOG_PHI_INTERCEPT = -2.80
LOG_PHI_R = 0.40
LOG_PHI_S = 0.55
LOG_PHI_C = 0.30
LOG_PHI_R_C = 0.10
LOG_PHI_S_C = 0.20
DAY_SHOCK_SD = 0.15
GUMBEL_SCALE = 0.30
GUMBEL_LOCATION = -float(np.euler_gamma) * GUMBEL_SCALE

DEFAULT_BISECTION_ITERATIONS = 80


GROUND_TRUTH: dict[str, Any] = {
    "protocol_version": PROTOCOL_VERSION,
    "marginals": {
        "c": {"family": "Beta", "alpha": 2.0, "beta": 2.0},
        "I": {"family": "shifted_scaled_Beta", "lower": 10.0, "range": 60.0, "alpha": 2.0, "beta": 2.0},
        "N_minus": {"offset": 5, "trials": 20, "probability": "0.30 + 0.40*c"},
        "N_plus": {"trials": 12, "probability": "0.15 + 0.45*c"},
        "u": {"values": U_VALUES.tolist(), "probabilities": U_PROBABILITIES.tolist()},
        "r": {"family": "Beta", "alpha": 2.0, "beta": 3.0},
        "s": {"family": "Beta", "alpha": 2.0, "beta": 3.0},
    },
    "log_gamma": {"intercept": LOG_GAMMA_INTERCEPT, "u_tilde": LOG_GAMMA_U},
    "log_phi": {
        "intercept": LOG_PHI_INTERCEPT,
        "r_tilde": LOG_PHI_R,
        "s_tilde": LOG_PHI_S,
        "c_tilde": LOG_PHI_C,
        "r_tilde_x_c_tilde": LOG_PHI_R_C,
        "s_tilde_x_c_tilde": LOG_PHI_S_C,
    },
    "shocks": {
        "day_normal_sd": DAY_SHOCK_SD,
        "patient_gumbel_location": GUMBEL_LOCATION,
        "patient_gumbel_scale": GUMBEL_SCALE,
    },
    "utility": "log(R) + sum_i gamma_i*phi_i*log(1 + Y_i/gamma_i)",
    "constraints": "R + sum_i Y_i = I; R > 0; 0 <= Y_i <= u_i",
    "information_boundary": "Only c, I, and A-minus are visible; A-plus and both shocks are hidden.",
}


def _as_float_matrix(value: Any, name: str) -> np.ndarray:
    result = np.asarray(value, dtype=np.float64)
    if result.ndim != 2 or not np.isfinite(result).all():
        raise ValueError(f"{name} must be a finite two-dimensional array")
    return result


def solve_mdcev_batch(
    gamma: Any,
    phi: Any,
    cap: Any,
    inventory: Any,
    valid_mask: Any | None = None,
    *,
    iterations: int = DEFAULT_BISECTION_ITERATIONS,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Solve the frozen log-outside-good MDCEV for a padded batch.

    The scalar equation is solved directly in the remainder ``R``:

    ``R + sum_i min(u_i, gamma_i * (phi_i * R - 1)_+) = I``.

    Returns ``(allocations, remainder, shadow_price)``.  Padded goods are
    excluded by ``valid_mask``.  The outside-good coefficient is fixed to one.
    """

    gamma = _as_float_matrix(gamma, "gamma")
    phi = _as_float_matrix(phi, "phi")
    cap = np.asarray(cap, dtype=np.float64)
    inventory = np.asarray(inventory, dtype=np.float64).reshape(-1)
    if phi.shape != gamma.shape or cap.shape != gamma.shape:
        raise ValueError("gamma, phi, and cap must have the same shape")
    if inventory.shape != (gamma.shape[0],):
        raise ValueError("inventory must contain one value per batch row")
    if valid_mask is None:
        mask = np.ones(gamma.shape, dtype=bool)
    else:
        mask = np.asarray(valid_mask, dtype=bool)
        if mask.shape != gamma.shape:
            raise ValueError("valid_mask must match the MDCEV arrays")
    if int(iterations) <= 0:
        raise ValueError("iterations must be positive")
    if (
        not np.isfinite(cap).all()
        or not np.isfinite(inventory).all()
        or (gamma[mask] <= 0).any()
        or (phi[mask] <= 0).any()
        or (cap[mask] <= 0).any()
        or (inventory <= 0).any()
    ):
        raise ValueError("Valid MDCEV parameters and inventories must be finite and positive")

    def allocate(remainder: np.ndarray) -> np.ndarray:
        raw = gamma * np.maximum(phi * remainder[:, None] - 1.0, 0.0)
        return np.where(mask, np.minimum(cap, raw), 0.0)

    low = np.zeros_like(inventory)
    high = inventory.copy()
    for _ in range(int(iterations)):
        middle = 0.5 * (low + high)
        gap = middle + allocate(middle).sum(axis=1) - inventory
        high = np.where(gap > 0.0, middle, high)
        low = np.where(gap > 0.0, low, middle)

    remainder = 0.5 * (low + high)
    allocations = allocate(remainder)
    residual = remainder + allocations.sum(axis=1) - inventory
    tolerance = 2e-10 * np.maximum(1.0, inventory)
    if np.any(np.abs(residual) > tolerance):
        raise RuntimeError("Controlled MDCEV resource equation did not converge")
    if (remainder <= 0).any():
        raise RuntimeError("Controlled MDCEV produced a nonpositive outside good")
    return allocations, remainder, 1.0 / remainder


@dataclass(frozen=True)
class ControlledMDCEVSample:
    """One reproducible collection of controlled MDCEV days.

    ``visible_tokens`` and ``summary`` are the exact model-facing normalized
    inputs.  The remaining arrays are raw audit fields and must not be added to
    a model input view.
    """

    visible_tokens: np.ndarray
    visible_mask: np.ndarray
    visible_allocations: np.ndarray
    summary: np.ndarray
    inventory: np.ndarray
    demand: np.ndarray
    clinical_pressure: np.ndarray
    n_minus: np.ndarray
    n_plus: np.ndarray
    remainder: np.ndarray
    shadow_price: np.ndarray
    demand_minus: np.ndarray
    demand_plus: np.ndarray
    seed: int
    chunk_days: int
    bisection_iterations: int

    @property
    def days(self) -> int:
        return int(len(self.inventory))

    def raw_visible_tokens(self) -> np.ndarray:
        """Invert the fixed support normalization for audit use."""

        raw = np.empty_like(np.asarray(self.visible_tokens, dtype=np.float64))
        raw[..., 0] = self.visible_tokens[..., 0] * 5.5 + 0.5
        raw[..., 1] = self.visible_tokens[..., 1]
        raw[..., 2] = self.visible_tokens[..., 2]
        raw[~self.visible_mask] = 0.0
        return raw

    def validated(self) -> "ControlledMDCEVSample":
        n = self.days
        if self.visible_tokens.shape != (n, MAX_VISIBLE_PATIENTS, len(PATIENT_FEATURES)):
            raise ValueError("visible_tokens has an invalid shape")
        if self.visible_mask.shape != (n, MAX_VISIBLE_PATIENTS) or self.visible_mask.dtype != np.bool_:
            raise ValueError("visible_mask has an invalid shape or dtype")
        if self.visible_allocations.shape != (n, MAX_VISIBLE_PATIENTS):
            raise ValueError("visible_allocations has an invalid shape")
        if self.summary.shape != (n, len(SUMMARY_FEATURES)):
            raise ValueError("summary has an invalid shape")
        for name in (
            "inventory",
            "demand",
            "clinical_pressure",
            "n_minus",
            "n_plus",
            "remainder",
            "shadow_price",
            "demand_minus",
            "demand_plus",
        ):
            if np.asarray(getattr(self, name)).shape != (n,):
                raise ValueError(f"{name} must contain one value per day")
        if not all(
            np.isfinite(np.asarray(value)).all()
            for value in (
                self.visible_tokens,
                self.visible_allocations,
                self.summary,
                self.inventory,
                self.demand,
                self.clinical_pressure,
                self.remainder,
                self.shadow_price,
                self.demand_minus,
                self.demand_plus,
            )
        ):
            raise ValueError("Controlled MDCEV arrays contain nonfinite values")
        if np.any((self.visible_tokens < -1e-7) | (self.visible_tokens > 1.0 + 1e-7)):
            raise ValueError("Normalized visible tokens must lie in [0, 1]")
        if np.any((self.summary < -1e-7) | (self.summary > 1.0 + 1e-7)):
            raise ValueError("Normalized summaries must lie in [0, 1]")
        expected_mask = np.arange(MAX_VISIBLE_PATIENTS)[None, :] < self.n_minus[:, None]
        if not np.array_equal(self.visible_mask, expected_mask):
            raise ValueError("visible_mask does not match N-minus")
        if np.any(np.abs(self.visible_tokens[~self.visible_mask]) > 0.0):
            raise ValueError("Padded patient tokens must be exactly zero")
        if np.any(self.visible_allocations < -1e-10):
            raise ValueError("Visible allocations must be nonnegative")
        if np.any(np.abs(self.visible_allocations[~self.visible_mask]) > 0.0):
            raise ValueError("Padded patient allocations must be exactly zero")
        if (
            np.any((self.n_minus < 5) | (self.n_minus > MAX_VISIBLE_PATIENTS))
            or np.any((self.n_plus < 0) | (self.n_plus > MAX_NEW_PATIENTS))
            or np.any(self.n_minus + self.n_plus > MAX_TOTAL_PATIENTS)
        ):
            raise ValueError("Patient counts are outside the frozen support")
        if np.any(self.inventory < 10.0) or np.any(self.inventory > 70.0):
            raise ValueError("Inventory is outside the frozen support")
        if np.any(self.demand < -1e-10) or np.any(self.demand >= self.inventory):
            raise ValueError("Demand must satisfy 0 <= D < I")
        if np.max(np.abs(self.demand + self.remainder - self.inventory), initial=0.0) > 2e-9:
            raise ValueError("Demand and outside good do not reconstruct inventory")
        if np.max(np.abs(self.demand_minus + self.demand_plus - self.demand), initial=0.0) > 2e-9:
            raise ValueError("Visible and new-patient demand do not reconstruct total demand")
        if not np.allclose(self.shadow_price, 1.0 / self.remainder, rtol=2e-12, atol=2e-12):
            raise ValueError("Shadow prices do not match the outside-good KKT condition")

        raw = self.raw_visible_tokens()
        if np.any(self.visible_allocations[self.visible_mask] > raw[..., 0][self.visible_mask] + 1e-9):
            raise ValueError("Visible allocations cannot exceed application amounts")
        if not np.allclose(
            self.visible_allocations.sum(axis=1),
            self.demand_minus,
            rtol=0.0,
            atol=2e-9,
        ):
            raise ValueError("Visible patient allocations do not reconstruct demand-minus")
        reconstructed = np.column_stack(
            [
                self.clinical_pressure,
                (self.inventory - 10.0) / 60.0,
                self.n_minus / MAX_VISIBLE_PATIENTS,
                raw[..., 0].sum(axis=1) / 150.0,
                raw[..., 1].sum(axis=1) / 25.0,
                raw[..., 2].sum(axis=1) / 25.0,
            ]
        )
        if not np.allclose(self.summary, reconstructed, rtol=0.0, atol=2e-6):
            raise ValueError("Normalized summaries do not match the visible patient set")
        if int(self.chunk_days) <= 0 or int(self.bisection_iterations) <= 0:
            raise ValueError("Generation chunk and bisection iterations must be positive")
        return self

    def audit(self) -> dict[str, Any]:
        self.validated()
        fraction = self.demand / self.inventory
        count_correlation = None
        if self.days > 1 and self.n_minus.std() > 0 and self.n_plus.std() > 0:
            count_correlation = float(np.corrcoef(self.n_minus, self.n_plus)[0, 1])
        return {
            "protocol_version": PROTOCOL_VERSION,
            "days": self.days,
            "seed": int(self.seed),
            "chunk_days": int(self.chunk_days),
            "bisection_iterations": int(self.bisection_iterations),
            "N_minus_mean": float(self.n_minus.mean()),
            "N_minus_sd": float(self.n_minus.std()),
            "N_plus_mean": float(self.n_plus.mean()),
            "N_plus_sd": float(self.n_plus.std()),
            "N_minus_N_plus_correlation": count_correlation,
            "inventory_mean": float(self.inventory.mean()),
            "inventory_sd": float(self.inventory.std()),
            "demand_mean": float(self.demand.mean()),
            "demand_sd": float(self.demand.std()),
            "demand_quantiles": {
                str(level): float(value)
                for level, value in zip((0.1, 0.5, 0.9, 0.99), np.quantile(self.demand, (0.1, 0.5, 0.9, 0.99)))
            },
            "demand_fraction_mean": float(fraction.mean()),
            "demand_fraction_max": float(fraction.max()),
            "zero_demand_rate": float(np.mean(self.demand <= 1e-12)),
            "resource_residual_max": float(np.max(np.abs(self.demand + self.remainder - self.inventory))),
            "visible_share_of_demand_mean": float(
                np.mean(
                    np.divide(self.demand_minus, self.demand, out=np.zeros_like(self.demand), where=self.demand > 0)
                )
            ),
        }

    def save(self, path: str | Path, *, overwrite: bool = False) -> Path:
        """Atomically save a compressed, pickle-free NPZ artifact."""

        self.validated()
        output = Path(path).resolve()
        if output.exists() and not overwrite:
            raise FileExistsError(f"Controlled MDCEV artifact already exists: {output}")
        output.parent.mkdir(parents=True, exist_ok=True)
        metadata = {
            "protocol_version": PROTOCOL_VERSION,
            "seed": int(self.seed),
            "chunk_days": int(self.chunk_days),
            "bisection_iterations": int(self.bisection_iterations),
            "patient_features": list(PATIENT_FEATURES),
            "summary_features": list(SUMMARY_FEATURES),
            "ground_truth": GROUND_TRUTH,
        }
        with tempfile.NamedTemporaryFile(
            dir=output.parent, prefix=f".{output.name}.", suffix=".tmp", delete=False
        ) as handle:
            temporary = Path(handle.name)
            np.savez_compressed(
                handle,
                tokens=self.visible_tokens,
                mask=self.visible_mask,
                visible_allocations=self.visible_allocations,
                summary=self.summary,
                inventory=self.inventory,
                demand=self.demand,
                clinical_pressure=self.clinical_pressure,
                n_minus=self.n_minus,
                n_plus=self.n_plus,
                remainder=self.remainder,
                shadow_price=self.shadow_price,
                demand_minus=self.demand_minus,
                demand_plus=self.demand_plus,
                metadata_json=np.asarray(json.dumps(metadata, sort_keys=True, allow_nan=False)),
                audit_json=np.asarray(json.dumps(self.audit(), sort_keys=True, allow_nan=False)),
            )
        if output.exists():
            output.unlink()
        temporary.replace(output)
        return output

    @classmethod
    def load(cls, path: str | Path) -> "ControlledMDCEVSample":
        with np.load(Path(path), allow_pickle=False) as archive:
            metadata = json.loads(str(archive["metadata_json"]))
            if metadata.get("protocol_version") != PROTOCOL_VERSION:
                raise ValueError("Unsupported controlled MDCEV artifact")
            sample = cls(
                visible_tokens=np.asarray(archive["tokens"]),
                visible_mask=np.asarray(archive["mask"]),
                visible_allocations=np.asarray(archive["visible_allocations"]),
                summary=np.asarray(archive["summary"]),
                inventory=np.asarray(archive["inventory"]),
                demand=np.asarray(archive["demand"]),
                clinical_pressure=np.asarray(archive["clinical_pressure"]),
                n_minus=np.asarray(archive["n_minus"]),
                n_plus=np.asarray(archive["n_plus"]),
                remainder=np.asarray(archive["remainder"]),
                shadow_price=np.asarray(archive["shadow_price"]),
                demand_minus=np.asarray(archive["demand_minus"]),
                demand_plus=np.asarray(archive["demand_plus"]),
                seed=int(metadata["seed"]),
                chunk_days=int(metadata["chunk_days"]),
                bisection_iterations=int(metadata["bisection_iterations"]),
            )
        return sample.validated()


def _seed_generators(seed: int) -> Mapping[str, np.random.Generator]:
    names = ("c", "inventory", "n_minus", "n_plus", "u", "r", "s", "day_shock", "patient_shock")
    children = np.random.SeedSequence(int(seed)).spawn(len(names))
    return {name: np.random.default_rng(child) for name, child in zip(names, children)}


def sample_controlled_mdcev(
    days: int,
    *,
    seed: int,
    chunk_days: int = 4096,
    bisection_iterations: int = DEFAULT_BISECTION_ITERATIONS,
) -> ControlledMDCEVSample:
    """Generate a reproducible controlled-MDCEV sample.

    Patient random streams draw a fixed 37 candidate slots per day.  Unused
    slots are discarded.  This makes the realized sample invariant to
    ``chunk_days`` while retaining bounded working memory for the KKT solve.
    """

    days, chunk_days, bisection_iterations = int(days), int(chunk_days), int(bisection_iterations)
    if days <= 0 or chunk_days <= 0 or bisection_iterations <= 0:
        raise ValueError("days, chunk_days, and bisection_iterations must be positive")
    rng = _seed_generators(seed)
    c = rng["c"].beta(2.0, 2.0, size=days)
    inventory = 10.0 + 60.0 * rng["inventory"].beta(2.0, 2.0, size=days)
    n_minus = 5 + rng["n_minus"].binomial(20, 0.30 + 0.40 * c)
    n_plus = rng["n_plus"].binomial(12, 0.15 + 0.45 * c)

    visible_tokens = np.zeros((days, MAX_VISIBLE_PATIENTS, 3), dtype=np.float32)
    visible_mask = np.arange(MAX_VISIBLE_PATIENTS)[None, :] < n_minus[:, None]
    visible_allocations = np.zeros((days, MAX_VISIBLE_PATIENTS), dtype=np.float64)
    summary = np.empty((days, len(SUMMARY_FEATURES)), dtype=np.float32)
    demand = np.empty(days, dtype=np.float64)
    remainder = np.empty(days, dtype=np.float64)
    shadow_price = np.empty(days, dtype=np.float64)
    demand_minus = np.empty(days, dtype=np.float64)
    demand_plus = np.empty(days, dtype=np.float64)
    slots = np.arange(MAX_TOTAL_PATIENTS)[None, :]

    for left in range(0, days, chunk_days):
        right = min(days, left + chunk_days)
        size = right - left
        shape = (size, MAX_TOTAL_PATIENTS)
        u = rng["u"].choice(U_VALUES, size=shape, p=U_PROBABILITIES)
        r = rng["r"].beta(2.0, 3.0, size=shape)
        s = rng["s"].beta(2.0, 3.0, size=shape)
        eta = rng["day_shock"].normal(0.0, DAY_SHOCK_SD, size=size)
        epsilon = rng["patient_shock"].gumbel(GUMBEL_LOCATION, GUMBEL_SCALE, size=shape)

        count_minus = n_minus[left:right]
        count_plus = n_plus[left:right]
        total_count = count_minus + count_plus
        total_mask = slots < total_count[:, None]
        minus_mask = slots < count_minus[:, None]
        plus_mask = (slots >= count_minus[:, None]) & total_mask

        u_tilde = (u - U_MEAN) / U_SD
        r_tilde = (r - RS_MEAN) / RS_SD
        s_tilde = (s - RS_MEAN) / RS_SD
        c_tilde = (c[left:right] - C_MEAN) / C_SD
        gamma = np.exp(LOG_GAMMA_INTERCEPT + LOG_GAMMA_U * u_tilde)
        log_phi = (
            LOG_PHI_INTERCEPT
            + LOG_PHI_R * r_tilde
            + LOG_PHI_S * s_tilde
            + LOG_PHI_C * c_tilde[:, None]
            + LOG_PHI_R_C * r_tilde * c_tilde[:, None]
            + LOG_PHI_S_C * s_tilde * c_tilde[:, None]
            + eta[:, None]
            + epsilon
        )
        phi = np.exp(log_phi)
        allocations, chunk_remainder, chunk_shadow = solve_mdcev_batch(
            gamma,
            phi,
            u,
            inventory[left:right],
            total_mask,
            iterations=bisection_iterations,
        )

        raw_visible = np.stack(
            (u[:, :MAX_VISIBLE_PATIENTS], r[:, :MAX_VISIBLE_PATIENTS], s[:, :MAX_VISIBLE_PATIENTS]), axis=-1
        )
        normalized = raw_visible.copy()
        normalized[..., 0] = (normalized[..., 0] - 0.5) / 5.5
        normalized[~visible_mask[left:right]] = 0.0
        visible_tokens[left:right] = normalized.astype(np.float32)
        visible_allocations[left:right] = np.where(
            minus_mask[:, :MAX_VISIBLE_PATIENTS],
            allocations[:, :MAX_VISIBLE_PATIENTS],
            0.0,
        )

        visible_u = np.where(minus_mask, u, 0.0).sum(axis=1)
        visible_r = np.where(minus_mask, r, 0.0).sum(axis=1)
        visible_s = np.where(minus_mask, s, 0.0).sum(axis=1)
        summary[left:right] = np.column_stack(
            (
                c[left:right],
                (inventory[left:right] - 10.0) / 60.0,
                count_minus / MAX_VISIBLE_PATIENTS,
                visible_u / 150.0,
                visible_r / 25.0,
                visible_s / 25.0,
            )
        ).astype(np.float32)
        demand_minus[left:right] = np.where(minus_mask, allocations, 0.0).sum(axis=1)
        demand_plus[left:right] = np.where(plus_mask, allocations, 0.0).sum(axis=1)
        demand[left:right] = allocations.sum(axis=1)
        remainder[left:right] = chunk_remainder
        shadow_price[left:right] = chunk_shadow

    sample = ControlledMDCEVSample(
        visible_tokens=visible_tokens,
        visible_mask=visible_mask.astype(bool, copy=False),
        visible_allocations=visible_allocations,
        summary=summary,
        inventory=inventory,
        demand=demand,
        clinical_pressure=c,
        n_minus=n_minus.astype(np.int16),
        n_plus=n_plus.astype(np.int16),
        remainder=remainder,
        shadow_price=shadow_price,
        demand_minus=demand_minus,
        demand_plus=demand_plus,
        seed=int(seed),
        chunk_days=chunk_days,
        bisection_iterations=bisection_iterations,
    )
    return sample.validated()


def generate_controlled_mdcev_npz(
    path: str | Path,
    days: int,
    *,
    seed: int,
    chunk_days: int = 4096,
    bisection_iterations: int = DEFAULT_BISECTION_ITERATIONS,
    overwrite: bool = False,
) -> Path:
    """Generate and save one frozen controlled-MDCEV NPZ artifact."""

    sample = sample_controlled_mdcev(
        days,
        seed=seed,
        chunk_days=chunk_days,
        bisection_iterations=bisection_iterations,
    )
    return sample.save(path, overwrite=overwrite)


def generate_split(
    days: int,
    seed: int,
    chunk_days: int = 4096,
    bisection_steps: int = DEFAULT_BISECTION_ITERATIONS,
) -> dict[str, np.ndarray]:
    """Return the runner-facing array contract for one independent split."""

    sample = sample_controlled_mdcev(
        days,
        seed=seed,
        chunk_days=chunk_days,
        bisection_iterations=bisection_steps,
    )
    return {
        "summary": sample.summary,
        "tokens": sample.visible_tokens,
        "mask": sample.visible_mask,
        "visible_allocations": sample.visible_allocations,
        "inventory": sample.inventory,
        "demand": sample.demand,
        "n_minus": sample.n_minus,
        "n_plus": sample.n_plus,
        "c": sample.clinical_pressure,
        "remainder": sample.remainder,
        "shadow_price": sample.shadow_price,
        "demand_minus": sample.demand_minus,
        "demand_plus": sample.demand_plus,
    }


def _validate_split_arrays(data: Mapping[str, Any]) -> dict[str, np.ndarray]:
    required = {"summary", "tokens", "mask", "inventory", "demand", "n_minus", "n_plus"}
    missing = required - set(data)
    if missing:
        raise ValueError(f"Controlled MDCEV split is missing arrays: {sorted(missing)}")
    arrays = {str(name): np.asarray(value) for name, value in data.items()}
    days = len(arrays["inventory"])
    if arrays["summary"].shape != (days, len(SUMMARY_FEATURES)):
        raise ValueError("summary has an invalid runner shape")
    if arrays["tokens"].shape != (days, MAX_VISIBLE_PATIENTS, len(PATIENT_FEATURES)):
        raise ValueError("tokens has an invalid runner shape")
    if arrays["mask"].shape != (days, MAX_VISIBLE_PATIENTS):
        raise ValueError("mask has an invalid runner shape")
    if "visible_allocations" in arrays:
        allocations = arrays["visible_allocations"]
        mask = arrays["mask"].astype(bool, copy=False)
        if allocations.shape != (days, MAX_VISIBLE_PATIENTS):
            raise ValueError("visible_allocations has an invalid runner shape")
        if np.any(allocations < -1e-10) or np.any(np.abs(allocations[~mask]) > 0.0):
            raise ValueError("visible_allocations must be nonnegative and zero on padding")
        if "demand_minus" in arrays and not np.allclose(
            allocations.sum(axis=1), arrays["demand_minus"], rtol=0.0, atol=2e-9
        ):
            raise ValueError("visible_allocations do not reconstruct demand_minus")
    for name in ("inventory", "demand", "n_minus", "n_plus"):
        if arrays[name].shape != (days,):
            raise ValueError(f"{name} must contain one value per day")
    if any(array.dtype == object for array in arrays.values()):
        raise ValueError("Controlled MDCEV split cannot contain object arrays")
    if any(np.issubdtype(array.dtype, np.number) and not np.isfinite(array).all() for array in arrays.values()):
        raise ValueError("Controlled MDCEV split cannot contain nonfinite values")
    return arrays


def save_split(
    path: str | Path,
    data: Mapping[str, Any],
    metadata: Mapping[str, Any] | None = None,
    *,
    overwrite: bool = False,
) -> Path:
    """Atomically save runner arrays and JSON metadata without pickle."""

    arrays = _validate_split_arrays(data)
    output = Path(path).resolve()
    if output.exists() and not overwrite:
        raise FileExistsError(f"Controlled MDCEV split already exists: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    payload = {**dict(metadata or {}), "protocol_version": PROTOCOL_VERSION, "ground_truth": GROUND_TRUTH}
    encoded = np.asarray(json.dumps(payload, sort_keys=True, allow_nan=False))
    with tempfile.NamedTemporaryFile(
        dir=output.parent,
        prefix=f".{output.name}.",
        suffix=".tmp",
        delete=False,
    ) as handle:
        temporary = Path(handle.name)
        np.savez_compressed(handle, **arrays, metadata_json=encoded)
    if output.exists():
        output.unlink()
    temporary.replace(output)
    return output


def load_split(path: str | Path) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Load a runner split and return ``(arrays, metadata)``."""

    with np.load(Path(path), allow_pickle=False) as archive:
        metadata = json.loads(str(archive["metadata_json"]))
        if metadata.get("protocol_version") != PROTOCOL_VERSION:
            raise ValueError("Unsupported controlled MDCEV split")
        arrays = {name: np.asarray(archive[name]) for name in archive.files if name != "metadata_json"}
    return _validate_split_arrays(arrays), metadata


__all__ = [
    "ControlledMDCEVSample",
    "DEFAULT_BISECTION_ITERATIONS",
    "GROUND_TRUTH",
    "MAX_NEW_PATIENTS",
    "MAX_TOTAL_PATIENTS",
    "MAX_VISIBLE_PATIENTS",
    "PATIENT_FEATURES",
    "PROTOCOL_VERSION",
    "SUMMARY_FEATURES",
    "generate_controlled_mdcev_npz",
    "generate_split",
    "load_split",
    "save_split",
    "sample_controlled_mdcev",
    "solve_mdcev_batch",
]
