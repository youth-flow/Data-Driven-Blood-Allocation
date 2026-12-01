"""End-to-end calibration and simulation for the MECH-DGP.

MECH-DGP is the short name for the
``MDCEV-Based Empirically Calibrated Hierarchical DGP``.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import tempfile
from typing import Any, Sequence

import numpy as np
import pandas as pd
from .mech_calibration import (
    CALENDAR_FEATURES,
    DAY_FEATURES,
    DAY_OPERATIONAL_FEATURES,
    HISTORY_FEATURES,
    NAME,
    PATIENT_FEATURES,
    SHORT_NAME,
    MECHCalibration,
    calendar_draw,
    visible_summaries,
)
import torch

from .mdcev_ech import (
    BoundedMDCEV,
    COMMON_TARGET,
    GAUSS_HERMITE_NODES,
    GUMBEL_SCALE_LOWER,
    GUMBEL_SCALE_UPPER,
    PATIENT_CAP,
    PackedMDCEVData,
    RankFit,
    draw_centered_gumbel,
    draw_day_shock,
    fit_bounded_mdcev_rank,
    fit_bounded_mdcev_candidates,
)


SCHEMA = "synthetic_mech_dgp_v1"
COMPACT_FORMAT = "mech_dgp_csr_v1"


def _json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _atomic_json(path: Path, value: Any) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


@dataclass
class MECHMDCEVFit:
    selected_rank: int
    state: dict[str, np.ndarray]
    diagnostics: list[dict[str, Any]]
    calibration_fingerprint: str
    target: float = COMMON_TARGET
    cap: float = PATIENT_CAP
    gumbel_scale: float = 1.0
    gumbel_scale_mode: str = "fixed_unit"
    day_shock_scale: float = 0.0
    day_shock_scale_mode: str = "fixed_zero"

    @property
    def phi_day_dimension(self) -> int:
        value = self.state.get("phi_day")
        if value is None or np.asarray(value).ndim != 1:
            raise ValueError("MDCEV artifact has no valid phi-day coefficient vector")
        return int(np.asarray(value).shape[0])

    @classmethod
    def from_rank_fits(cls, selected, fits, calibration_fingerprint: str) -> "MECHMDCEVFit":
        scales = {fit.rank: float(fit.gumbel_scale) for fit in fits}
        day_scales = {fit.rank: float(fit.day_shock_scale) for fit in fits}
        return cls(
            selected.rank,
            {name: tensor.detach().cpu().numpy() for name, tensor in selected.state_dict.items()},
            [
                {
                    "rank": fit.rank,
                    "log_likelihood": fit.log_likelihood,
                    "bic": fit.bic,
                    "effective_parameters": fit.effective_parameters,
                    "allocated_parameters": fit.allocated_parameters,
                    "gradient_inf": fit.gradient_inf,
                    "gumbel_scale": scales[fit.rank],
                    "gumbel_scale_near_boundary": bool(fit.gumbel_scale_near_boundary),
                    "day_shock_scale": day_scales[fit.rank],
                    "day_shock_variance": day_scales[fit.rank] ** 2,
                    "day_shock_scale_near_zero": bool(fit.day_shock_scale_near_zero),
                    "day_shock_scale_near_upper_boundary": bool(fit.day_shock_scale_near_upper_boundary),
                    "converged": fit.converged,
                }
                for fit in fits
            ],
            calibration_fingerprint,
            gumbel_scale=scales[selected.rank],
            gumbel_scale_mode="estimated_mle",
            day_shock_scale=day_scales[selected.rank],
            day_shock_scale_mode="normal_estimated_mle",
        )

    def build_model(self, dtype: torch.dtype = torch.float64) -> BoundedMDCEV:
        model = BoundedMDCEV(len(PATIENT_FEATURES), self.phi_day_dimension, self.selected_rank, dtype=dtype)
        state = {name: torch.as_tensor(value, dtype=dtype) for name, value in self.state.items()}
        current = model.state_dict()
        unexpected = set(state) - set(current)
        missing = set(current) - set(state)
        # Earlier artifacts may omit one or both disturbance coordinates.
        if unexpected or missing - {"gumbel_scale_logit", "day_shock_scale_logit"}:
            raise ValueError(f"MDCEV state mismatch: missing={sorted(missing)}, unexpected={sorted(unexpected)}")
        current.update(state)
        model.load_state_dict(current)
        model.eval()
        return model

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        fitted_scale = float(self.build_model().gumbel_scale.detach().cpu())
        if (
            not np.isfinite(self.gumbel_scale)
            or self.gumbel_scale <= 0
            or not np.isclose(fitted_scale, self.gumbel_scale, rtol=1e-10, atol=1e-12)
        ):
            raise ValueError("MDCEV Gumbel scale metadata and model state disagree")
        if self.gumbel_scale_mode not in {"fixed_unit", "estimated_mle"}:
            raise ValueError("Unknown MDCEV Gumbel scale mode")
        fitted_day_scale = float(self.build_model().day_shock_scale.detach().cpu())
        if self.day_shock_scale_mode == "normal_estimated_mle":
            if (
                not np.isfinite(self.day_shock_scale)
                or self.day_shock_scale <= 0
                or not np.isclose(fitted_day_scale, self.day_shock_scale, rtol=1e-10, atol=1e-12)
            ):
                raise ValueError("MDCEV day-shock scale metadata and model state disagree")
        elif self.day_shock_scale_mode != "fixed_zero" or self.day_shock_scale != 0:
            raise ValueError("Unknown or inconsistent MDCEV day-shock mode")
        arrays = {f"state__{name}": value for name, value in self.state.items()}
        arrays["metadata"] = np.asarray(
            json.dumps(
                {
                    "name": NAME,
                    "short_name": SHORT_NAME,
                    "selected_rank": self.selected_rank,
                    "diagnostics": self.diagnostics,
                    "calibration_fingerprint": self.calibration_fingerprint,
                    "target": self.target,
                    "cap": self.cap,
                    "patient_dimension": len(PATIENT_FEATURES),
                    "phi_day_dimension": self.phi_day_dimension,
                    "inventory_enters_phi": self.phi_day_dimension == len(DAY_FEATURES),
                    "gumbel_scale": fitted_scale,
                    "gumbel_scale_bounds": [GUMBEL_SCALE_LOWER, GUMBEL_SCALE_UPPER],
                    "gumbel_scale_mode": self.gumbel_scale_mode,
                    "day_shock_distribution": "normal_mean_zero",
                    "day_shock_scale": self.day_shock_scale,
                    "day_shock_variance": self.day_shock_scale**2,
                    "day_shock_scale_mode": self.day_shock_scale_mode,
                    "gauss_hermite_nodes": GAUSS_HERMITE_NODES,
                    "artifact_version": 4,
                },
                separators=(",", ":"),
            )
        )
        temporary = path.with_name(path.name + ".tmp")
        with temporary.open("wb") as stream:
            np.savez_compressed(stream, **arrays)
        temporary.replace(path)

    @classmethod
    def load(cls, path: str | Path) -> "MECHMDCEVFit":
        with np.load(path, allow_pickle=False) as archive:
            metadata = json.loads(str(archive["metadata"]))
            state = {
                name.removeprefix("state__"): archive[name].copy()
                for name in archive.files
                if name.startswith("state__")
            }
        if metadata.get("name") != NAME:
            raise ValueError("Not a compatible MECH-DGP bounded-MDCEV fit")
        fingerprint = metadata.get("calibration_fingerprint")
        if not isinstance(fingerprint, str) or len(fingerprint) != 64:
            raise ValueError("MDCEV fit is not bound to a calibration artifact")
        scale = float(metadata.get("gumbel_scale", 1.0))
        mode = str(metadata.get("gumbel_scale_mode", "fixed_unit"))
        if not np.isfinite(scale) or scale <= 0 or mode not in {"fixed_unit", "estimated_mle"}:
            raise ValueError("Invalid MDCEV Gumbel scale metadata")
        day_scale = float(metadata.get("day_shock_scale", 0.0))
        day_mode = str(metadata.get("day_shock_scale_mode", "fixed_zero"))
        if not np.isfinite(day_scale) or day_scale < 0:
            raise ValueError("Invalid MDCEV day-shock scale metadata")
        if day_mode == "normal_estimated_mle" and day_scale <= 0:
            raise ValueError("Estimated MDCEV day-shock scale must be positive")
        quadrature_nodes = int(metadata.get("gauss_hermite_nodes", -1))
        if day_mode == "normal_estimated_mle" and quadrature_nodes not in {101, GAUSS_HERMITE_NODES}:
            raise ValueError("MDCEV artifact uses an incompatible Gauss-Hermite rule")
        if day_mode == "fixed_zero" and day_scale != 0:
            raise ValueError("Fixed-zero MDCEV day shock must have zero scale")
        if day_mode not in {"fixed_zero", "normal_estimated_mle"}:
            raise ValueError("Invalid MDCEV day-shock mode")
        state_day_dimension = int(np.asarray(state.get("phi_day", np.empty(0))).shape[0])
        metadata_day_dimension = int(metadata.get("phi_day_dimension", metadata.get("operational_day_dimension", 0)))
        if state_day_dimension not in {len(DAY_OPERATIONAL_FEATURES), len(DAY_FEATURES)}:
            raise ValueError("MDCEV artifact has an unsupported phi-day dimension")
        if metadata_day_dimension != state_day_dimension:
            raise ValueError("MDCEV phi-day metadata and model state disagree")
        if "gumbel_scale_logit" in state and mode == "estimated_mle":
            probability = (scale - GUMBEL_SCALE_LOWER) / (GUMBEL_SCALE_UPPER - GUMBEL_SCALE_LOWER)
            if not 0.0 < probability < 1.0:
                raise ValueError("Stored MDCEV Gumbel scale is outside the active estimation bounds")
            state["gumbel_scale_logit"] = np.asarray(
                np.log(probability / (1.0 - probability)),
                dtype=state["gumbel_scale_logit"].dtype,
            )
        fitted = cls(
            selected_rank=int(metadata["selected_rank"]),
            state=state,
            diagnostics=list(metadata["diagnostics"]),
            calibration_fingerprint=fingerprint,
            target=float(metadata["target"]),
            cap=float(metadata["cap"]),
            gumbel_scale=scale,
            gumbel_scale_mode=mode,
            day_shock_scale=day_scale,
            day_shock_scale_mode=day_mode,
        )
        state_scale = float(fitted.build_model().gumbel_scale.detach().cpu())
        if not np.isclose(state_scale, scale, rtol=1e-10, atol=1e-12):
            raise ValueError("MDCEV Gumbel scale metadata and model state disagree")
        if day_mode == "normal_estimated_mle":
            state_day_scale = float(fitted.build_model().day_shock_scale.detach().cpu())
            if not np.isclose(state_day_scale, day_scale, rtol=1e-10, atol=1e-12):
                raise ValueError("MDCEV day-shock scale metadata and model state disagree")
        return fitted


def packed_mdcev_training_data(processed: str | Path, calibration: MECHCalibration) -> PackedMDCEVData:
    """Read only the privacy-safe derived tables and form the full training panel."""
    processed = Path(processed)
    if calibration.metadata.get("processed_manifest_sha256") != _sha256(processed / "manifest.json"):
        raise ValueError("Calibration and processed fold identities do not match")
    schema = _json(processed / "data_feature_schema.json")
    if schema.get("order_num_cols") != PATIENT_FEATURES or schema.get("day_feature_cols") != DAY_OPERATIONAL_FEATURES:
        raise ValueError("Processed feature contract does not match MECH-DGP")
    daily = pd.read_csv(processed / "daily_features.csv", parse_dates=["decision_day"])
    daily = daily.loc[daily["split"].eq("train") & daily["supervised_eligible"].astype(bool)].copy()
    daily = daily.sort_values("decision_day", kind="stable").reset_index(drop=True)
    table = processed / schema.get("mdcev_patient_day_table", "mdcev_patient_days.csv")
    columns = [
        "decision_day",
        "order_key",
        "real_demand",
        "order_label_observed",
        "split",
        "supervised_eligible",
        *PATIENT_FEATURES,
    ]
    rows = pd.read_csv(table, usecols=columns, parse_dates=["decision_day"])
    rows = rows.loc[
        rows["split"].eq("train")
        & rows["supervised_eligible"].astype(bool)
        & rows["order_label_observed"].astype(bool)
        & rows["decision_day"].isin(daily["decision_day"])
    ].copy()
    rows = rows.sort_values(["decision_day", "order_key"], kind="stable").reset_index(drop=True)
    counts = (
        rows.groupby("decision_day", sort=True).size().reindex(daily["decision_day"], fill_value=0).to_numpy(np.int64)
    )
    offsets = np.r_[0, np.cumsum(counts)]
    demand = rows.groupby("decision_day")["real_demand"].sum().reindex(daily["decision_day"], fill_value=0.0)
    if not np.allclose(demand.to_numpy(float), daily["D"].to_numpy(float), atol=1e-8):
        raise ValueError("Full patient-day allocations do not sum to daily demand")
    if np.any(daily["It"].to_numpy(float) - daily["D"].to_numpy(float) <= 0):
        raise ValueError("Bounded-MDCEV likelihood requires positive observed remainder I-D")
    patient = calibration.standardize_patients(rows[PATIENT_FEATURES].to_numpy(float))
    day = calibration.standardize_mdcev_day(
        daily[DAY_OPERATIONAL_FEATURES].to_numpy(float),
        daily["It"].to_numpy(float),
    )
    return PackedMDCEVData.from_arrays(
        patient,
        day,
        rows["real_demand"].to_numpy(float),
        daily["It"].to_numpy(float),
        offsets,
    )


def fit_mdcev_from_processed(
    processed: str | Path,
    calibration: MECHCalibration,
    ranks: Sequence[int] = (2,),
    warm_start_fit: MECHMDCEVFit | None = None,
    **fit_options,
) -> MECHMDCEVFit:
    if tuple(ranks) != (2,):
        raise ValueError("The current MECH-DGP protocol fixes the MDCEV interaction rank at two")
    data = packed_mdcev_training_data(processed, calibration)
    if warm_start_fit is None:
        selected, fits = fit_bounded_mdcev_candidates(data, ranks=ranks, **fit_options)
        return MECHMDCEVFit.from_rank_fits(selected, fits, calibration.fingerprint())

    if warm_start_fit.selected_rank != 2 or warm_start_fit.calibration_fingerprint != calibration.fingerprint():
        raise ValueError("Warm-start MDCEV artifact is incompatible with the requested fit")
    if warm_start_fit.phi_day_dimension not in {len(DAY_OPERATIONAL_FEATURES), len(DAY_FEATURES)}:
        raise ValueError("Warm-start MDCEV artifact has an unsupported day dimension")
    state = {name: np.asarray(value).copy() for name, value in warm_start_fit.state.items()}
    if warm_start_fit.phi_day_dimension == len(DAY_OPERATIONAL_FEATURES):
        state["phi_day"] = np.concatenate([state["phi_day"], np.zeros(1, dtype=state["phi_day"].dtype)])
        state["interaction_day"] = np.vstack(
            [state["interaction_day"], np.zeros((1, state["interaction_day"].shape[1]), dtype=state["interaction_day"].dtype)]
        )
    warm_state = {name: torch.as_tensor(value, dtype=data.patient.dtype) for name, value in state.items()}
    warm = RankFit(
        rank=2,
        log_likelihood=float("nan"),
        bic=float("nan"),
        effective_parameters=0,
        allocated_parameters=sum(value.numel() for value in warm_state.values()),
        gumbel_scale=warm_start_fit.gumbel_scale,
        gumbel_scale_near_boundary=False,
        day_shock_scale=warm_start_fit.day_shock_scale,
        day_shock_scale_near_zero=False,
        day_shock_scale_near_upper_boundary=False,
        gradient_inf=float("nan"),
        state_dict=warm_state,
        converged=True,
    )
    require_convergence = bool(fit_options.pop("require_convergence", True))
    with torch.no_grad():
        nested_log_likelihood = float(
            warm.build_model(day_dim=len(DAY_FEATURES)).log_likelihood(
                data,
                target=float(fit_options.get("target", COMMON_TARGET)),
                cap=float(fit_options.get("cap", PATIENT_CAP)),
            )
        )
    selected = fit_bounded_mdcev_rank(data, 2, warm_start=warm, **fit_options)
    if require_convergence and not selected.converged:
        raise RuntimeError(f"Inventory-augmented MDCEV refinement did not converge: {selected.gradient_inf}")
    if selected.log_likelihood + 1e-6 < nested_log_likelihood:
        raise RuntimeError("Inventory-augmented MDCEV refinement reduced the nested log likelihood")
    fitted = MECHMDCEVFit.from_rank_fits(selected, [selected], calibration.fingerprint())
    fitted.diagnostics[0].update(
        warm_start_phi_day_dimension=warm_start_fit.phi_day_dimension,
        warm_start_nested_log_likelihood=nested_log_likelihood,
        log_likelihood_improvement=selected.log_likelihood - nested_log_likelihood,
    )
    return fitted


@dataclass(frozen=True)
class SyntheticDay:
    calendar: np.ndarray
    history: np.ndarray
    summary: np.ndarray
    inventory: float
    day_operational: np.ndarray
    existing_patients: np.ndarray
    new_patients: np.ndarray
    allocations: np.ndarray
    remainder: float
    shadow_price: float

    @property
    def all_patients(self) -> np.ndarray:
        return np.vstack([self.existing_patients, self.new_patients])

    @property
    def demand(self) -> float:
        return float(self.allocations.sum())


def _allocate_bounded_batch(
    gamma: np.ndarray,
    phi: np.ndarray,
    counts: np.ndarray,
    inventory: np.ndarray,
    *,
    target: float,
    cap: float,
    iterations: int = 64,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized one-dimensional KKT solve for a variable-cardinality chunk."""
    counts = np.asarray(counts, dtype=np.int64)
    inventory = np.asarray(inventory, dtype=float)
    offsets = np.r_[0, np.cumsum(counts)]
    if gamma.shape != phi.shape or gamma.shape != (int(offsets[-1]),):
        raise ValueError("Flat MDCEV parameters do not match chunk patient counts")
    width = max(1, int(counts.max(initial=0)))
    gamma_pad = np.ones((len(counts), width), dtype=float)
    phi_pad = np.zeros((len(counts), width), dtype=float)
    valid = np.zeros((len(counts), width), dtype=bool)
    if offsets[-1]:
        day_index = np.repeat(np.arange(len(counts)), counts)
        within_day = np.arange(offsets[-1]) - np.repeat(offsets[:-1], counts)
        gamma_pad[day_index, within_day] = gamma
        phi_pad[day_index, within_day] = phi
        valid[day_index, within_day] = True
    low = float(target) / (inventory + float(cap) * counts)
    high = np.maximum(float(target) / inventory, phi_pad.max(axis=1)) * (1.0 + 1e-12)

    def dose(multiplier: np.ndarray) -> np.ndarray:
        raw = gamma_pad * np.maximum(phi_pad / multiplier[:, None] - 1.0, 0.0)
        return np.where(valid, np.minimum(float(cap), raw), 0.0)

    for _ in range(int(iterations)):
        middle = 0.5 * (low + high)
        gap = float(target) / middle + dose(middle).sum(axis=1) - inventory
        move_low = gap > 0
        low = np.where(move_low, middle, low)
        high = np.where(move_low, high, middle)
    shadow = 0.5 * (low + high)
    padded = dose(shadow)
    remainder = float(target) / shadow
    if np.max(np.abs(remainder + padded.sum(axis=1) - inventory), initial=0.0) > 1e-7:
        raise RuntimeError("Batched bounded-MDCEV resource equation did not converge")
    allocation = np.concatenate([padded[j, :count] for j, count in enumerate(counts)]) if offsets[-1] else np.empty(0)
    return allocation, remainder, shadow


class MECHDGP:
    """Hierarchical simulator ending in a fitted bounded-MDCEV allocation."""

    def __init__(self, calibration: MECHCalibration, mdcev_fit: MECHMDCEVFit):
        if mdcev_fit.calibration_fingerprint != calibration.fingerprint():
            raise ValueError("Bounded-MDCEV fit was estimated with a different calibration artifact")
        if mdcev_fit.phi_day_dimension != len(DAY_FEATURES):
            raise ValueError("MECH-DGP simulation requires inventory in the 23-dimensional phi day state")
        self.calibration = calibration
        self.mdcev_fit = mdcev_fit
        self.mdcev = mdcev_fit.build_model()

    def _sample_chunk(self, rng: np.random.Generator, size: int) -> list[SyntheticDay]:
        size = int(size)
        if size <= 0:
            return []
        calendar, _, _ = calendar_draw(rng, size)
        history = self.calibration.lag.sample(rng, calendar)
        existing_count, new_count, delta_counts = self.calibration.counts.sample(rng, calendar, history)
        existing_offsets = np.r_[0, np.cumsum(existing_count)]
        new_offsets = np.r_[0, np.cumsum(new_count)]
        deltas = np.concatenate([np.repeat(np.arange(1, 4), delta_counts[j]) for j in range(size)]).astype(float)
        existing_all = self.calibration.patients.sample(rng, int(existing_offsets[-1]), deltas)
        new_all = self.calibration.patients.sample(
            rng, int(new_offsets[-1]), np.zeros(int(new_offsets[-1]), dtype=float)
        )
        existing = [existing_all[existing_offsets[j] : existing_offsets[j + 1]] for j in range(size)]
        new = [new_all[new_offsets[j] : new_offsets[j + 1]] for j in range(size)]
        summaries = np.vstack([visible_summaries(values) for values in existing])
        inventory = self.calibration.inventory.sample(rng, size)
        day_operational = np.column_stack([calendar, summaries, history])
        all_by_day = [np.vstack([existing[j], new[j]]) for j in range(size)]
        all_counts = existing_count + new_count
        all_offsets = np.r_[0, np.cumsum(all_counts)]
        all_patients = np.vstack(all_by_day) if all_offsets[-1] else np.empty((0, len(PATIENT_FEATURES)), dtype=float)
        if len(all_patients):
            standardized_patient = self.calibration.standardize_patients(all_patients)
            standardized_day = self.calibration.standardize_mdcev_day(day_operational, inventory)
            row_day = np.repeat(standardized_day, all_counts, axis=0)
            with torch.no_grad():
                log_gamma, deterministic_log_phi = self.mdcev.log_parameters(
                    torch.as_tensor(standardized_patient, dtype=torch.float64),
                    torch.as_tensor(row_day, dtype=torch.float64),
                )
            epsilon = draw_centered_gumbel(rng, len(all_patients), scale=self.mdcev_fit.gumbel_scale)
            day_shock = (
                draw_day_shock(rng, size, self.mdcev_fit.day_shock_scale)
                if self.mdcev_fit.day_shock_scale_mode == "normal_estimated_mle"
                else np.zeros(size, dtype=float)
            )
            gamma = np.exp(log_gamma.numpy())
            phi = np.exp(deterministic_log_phi.numpy() + np.repeat(day_shock, all_counts) + epsilon)
            if not np.isfinite(gamma).all() or not np.isfinite(phi).all():
                raise RuntimeError("Fitted MDCEV parameters generated a non-finite scale")
        else:
            gamma = np.empty(0)
            phi = np.empty(0)
        allocation, remainder, shadow = _allocate_bounded_batch(
            gamma,
            phi,
            all_counts,
            inventory,
            target=self.mdcev_fit.target,
            cap=self.mdcev_fit.cap,
        )
        return [
            SyntheticDay(
                calendar[j],
                history[j],
                summaries[j],
                float(inventory[j]),
                day_operational[j],
                existing[j],
                new[j],
                allocation[all_offsets[j] : all_offsets[j + 1]],
                float(remainder[j]),
                float(shadow[j]),
            )
            for j in range(size)
        ]

    def sample_day(self, rng: np.random.Generator) -> SyntheticDay:
        return self._sample_chunk(rng, 1)[0]

    def sample(self, days: int, seed: int, chunk_days: int = 2048) -> list[SyntheticDay]:
        """Return days in memory; formal large generation uses ``generate_compact``."""
        rng = np.random.default_rng(seed)
        result = []
        for start in range(0, int(days), int(chunk_days)):
            result.extend(self._sample_chunk(rng, min(int(chunk_days), int(days) - start)))
        return result

    def simulate_conditional_demand(
        self,
        existing_patients: np.ndarray,
        day_operational: np.ndarray,
        inventory: float,
        *,
        draws: int,
        seed: int,
        chunk_paths: int = 256,
    ) -> np.ndarray:
        """Monte Carlo demand conditional on the blood centre's morning information."""
        existing_patients = np.asarray(existing_patients, float)
        day_operational = np.asarray(day_operational, float)
        if existing_patients.ndim != 2 or existing_patients.shape[1] != len(PATIENT_FEATURES):
            raise ValueError("Conditional simulation requires the visible n x 17 patient set")
        if day_operational.shape != (len(DAY_OPERATIONAL_FEATURES),) or not inventory > 0:
            raise ValueError("Conditional simulation requires one 22-dimensional day state and positive inventory")
        if min(int(draws), int(chunk_paths)) <= 0:
            raise ValueError("Positive conditional path counts are required")
        rng = np.random.default_rng(seed)
        result = np.empty(int(draws), dtype=float)
        calendar = day_operational[: len(CALENDAR_FEATURES)]
        history = day_operational[-len(HISTORY_FEATURES) :]
        for start in range(0, int(draws), int(chunk_paths)):
            paths = min(int(chunk_paths), int(draws) - start)
            design = self.calibration.counts.design(
                np.repeat(calendar[None, :], paths, axis=0),
                np.repeat(history[None, :], paths, axis=0),
            )
            new_count = np.clip(
                self.calibration.counts.new.sample(rng, design),
                0,
                self.calibration.counts.new_upper,
            )
            new_offsets = np.r_[0, np.cumsum(new_count)]
            new_all = self.calibration.patients.sample(
                rng, int(new_offsets[-1]), np.zeros(int(new_offsets[-1]), dtype=float)
            )
            all_by_path = [
                np.vstack([existing_patients, new_all[new_offsets[j] : new_offsets[j + 1]]]) for j in range(paths)
            ]
            counts = np.asarray([len(values) for values in all_by_path], dtype=np.int64)
            all_patients = np.vstack(all_by_path) if counts.sum() else np.empty((0, len(PATIENT_FEATURES)))
            standardized_patient = self.calibration.standardize_patients(all_patients)
            standardized_day = self.calibration.standardize_mdcev_day(day_operational, float(inventory))
            # Every conditional path shares the same observed morning state;
            # repeat that one state once for each patient in the packed paths.
            row_day = np.repeat(standardized_day[None, :], int(counts.sum()), axis=0)
            with torch.no_grad():
                log_gamma, deterministic_log_phi = self.mdcev.log_parameters(
                    torch.as_tensor(standardized_patient, dtype=torch.float64),
                    torch.as_tensor(row_day, dtype=torch.float64),
                )
            gamma = np.exp(log_gamma.numpy())
            day_shock = (
                draw_day_shock(rng, paths, self.mdcev_fit.day_shock_scale)
                if self.mdcev_fit.day_shock_scale_mode == "normal_estimated_mle"
                else np.zeros(paths, dtype=float)
            )
            phi = np.exp(
                deterministic_log_phi.numpy()
                + np.repeat(day_shock, counts)
                + draw_centered_gumbel(rng, len(all_patients), scale=self.mdcev_fit.gumbel_scale)
            )
            _, remainder, _ = _allocate_bounded_batch(
                gamma,
                phi,
                counts,
                np.full(paths, float(inventory)),
                target=self.mdcev_fit.target,
                cap=self.mdcev_fit.cap,
            )
            # At the exact no-demand corner the KKT root is G / I.  Finite
            # bisection can leave the reconstructed demand a few ulps below
            # zero, so project only that numerical residue back to the
            # model's physical support.
            result[start : start + paths] = np.clip(float(inventory) - remainder, 0.0, float(inventory))
        return result

    def generate_compact(
        self,
        output: str | Path,
        *,
        n_train: int,
        n_test: int,
        train_seed: int,
        test_seed: int,
        chunk_days: int = 2048,
    ) -> Path:
        """Stream a compatible CSR fold without retaining the formal sample in RAM."""
        output = Path(output).resolve()
        if output.exists():
            raise ValueError("Output already exists; MECH-DGP never overwrites an artifact")
        if min(int(n_train), int(n_test), int(chunk_days)) <= 0:
            raise ValueError("Positive train/test sizes and generation chunk are required")
        output.parent.mkdir(parents=True, exist_ok=True)
        folder = Path(tempfile.mkdtemp(prefix=f".{output.name}.", dir=output.parent))
        _atomic_json(folder / "manifest.json", {"complete": False})
        total_days = int(n_train) + int(n_test)
        split = np.r_[np.zeros(n_train, dtype=np.int8), np.ones(n_test, dtype=np.int8)]
        counts = np.empty(total_days, dtype=np.int64)
        offsets = np.zeros(total_days + 1, dtype=np.int64)
        daily_demand = np.empty(total_days, dtype=np.float32)
        daily_inventory = np.empty(total_days, dtype=np.float32)
        daily_remainder = np.empty(total_days, dtype=np.float32)
        daily_shadow = np.empty(total_days, dtype=np.float32)
        daily_new = np.empty(total_days, dtype=np.int32)
        operational = np.empty((total_days, len(DAY_OPERATIONAL_FEATURES)), dtype=np.float32)
        raw_patient_path = folder / "patients.raw"
        raw_label_path = folder / "patient_labels.raw"
        position = 0
        with raw_patient_path.open("wb") as patient_stream, raw_label_path.open("wb") as label_stream:
            for fold_days, seed in ((int(n_train), int(train_seed)), (int(n_test), int(test_seed))):
                rng = np.random.default_rng(seed)
                for fold_start in range(0, fold_days, int(chunk_days)):
                    chunk = self._sample_chunk(rng, min(int(chunk_days), fold_days - fold_start))
                    visible = [day.existing_patients.astype(np.float32) for day in chunk]
                    labels = [day.allocations[: len(day.existing_patients)].astype(np.float32) for day in chunk]
                    chunk_counts = np.asarray([len(values) for values in visible], dtype=np.int64)
                    if chunk_counts.sum():
                        np.vstack(visible).tofile(patient_stream)
                        np.concatenate(labels).tofile(label_stream)
                    stop = position + len(chunk)
                    counts[position:stop] = chunk_counts
                    offsets[position + 1 : stop + 1] = offsets[position] + np.cumsum(chunk_counts)
                    daily_demand[position:stop] = [day.demand for day in chunk]
                    daily_inventory[position:stop] = [day.inventory for day in chunk]
                    daily_remainder[position:stop] = [day.remainder for day in chunk]
                    daily_shadow[position:stop] = [day.shadow_price for day in chunk]
                    daily_new[position:stop] = [len(day.new_patients) for day in chunk]
                    operational[position:stop] = np.vstack([day.day_operational for day in chunk])
                    position = stop
        total_patients = int(offsets[-1])

        def convert_raw(raw_path: Path, npy_path: Path, shape: tuple[int, ...]) -> None:
            target = np.lib.format.open_memmap(npy_path, mode="w+", dtype=np.float32, shape=shape)
            if total_patients:
                source = np.memmap(raw_path, mode="r", dtype=np.float32, shape=shape)
                rows_per_block = max(1, 1_000_000 // max(1, int(np.prod(shape[1:]))))
                for left in range(0, shape[0], rows_per_block):
                    target[left : left + rows_per_block] = source[left : left + rows_per_block]
                del source
            target.flush()
            del target
            raw_path.unlink()

        convert_raw(raw_patient_path, folder / "patients.npy", (total_patients, len(PATIENT_FEATURES)))
        convert_raw(raw_label_path, folder / "patient_labels.npy", (total_patients,))
        np.save(folder / "patient_offsets.npy", offsets, allow_pickle=False)
        daily_arrays: dict[str, np.ndarray] = {
            "decision_day": np.arange(total_days, dtype=np.int64),
            "D": daily_demand,
            "It": daily_inventory,
            "R": daily_remainder,
            "lambda": daily_shadow,
            "n_orders": counts.astype(np.int32),
            "n_new": daily_new,
            "split": split,
            "supervised_eligible": np.ones(total_days, bool),
            "demand_observed": np.ones(total_days, bool),
            "inventory_observed": np.ones(total_days, bool),
        }
        for j, name in enumerate(DAY_OPERATIONAL_FEATURES):
            daily_arrays[name] = operational[:, j].astype(np.float32)
        np.savez_compressed(folder / "daily.npz", **daily_arrays)
        state = {
            "feature_fit_start": self.calibration.metadata["train_start"],
            "feature_fit_end": self.calibration.metadata["train_end"],
            "numeric_scalers": {
                "order": {
                    name: {
                        "mean": float(self.calibration.visible_patient_mean[j]),
                        "std": float(self.calibration.visible_patient_std[j]),
                    }
                    for j, name in enumerate(PATIENT_FEATURES)
                },
                "day": {
                    name: {"mean": float(self.calibration.day_mean[j]), "std": float(self.calibration.day_std[j])}
                    for j, name in enumerate(DAY_OPERATIONAL_FEATURES)
                },
                "inventory": {"It": {"mean": self.calibration.inventory.mean, "std": self.calibration.inventory.sd}},
            },
            "scalers_applied_to_exports": False,
        }
        schema = {
            "schema_version": SCHEMA,
            "generator_version": 1,
            "generator_name": NAME,
            "compact_format": COMPACT_FORMAT,
            "compact_files": {
                "daily": "daily.npz",
                "patients": "patients.npy",
                "patient_labels": "patient_labels.npy",
                "patient_offsets": "patient_offsets.npy",
            },
            "integer_decision_day": True,
            "target_col": "D",
            "inventory_col": "It",
            "demand_support_upper": float(self.calibration.inventory.upper),
            "demand_grid_step": None,
            "patient_dose_cap": float(self.mdcev_fit.cap),
            "order_num_cols": PATIENT_FEATURES,
            "order_cat_cols": [],
            "day_feature_cols": DAY_OPERATIONAL_FEATURES,
            "excluded_from_model_inputs": ["D", "R", "lambda", "n_new", "real_demand", "tag"],
            "information_boundary": "Patient tokens and summaries contain A- only; D includes A- union A+.",
        }
        split_manifest = {
            "train_start": "0",
            "train_end": str(n_train - 1),
            "evaluation_start": str(n_train),
            "evaluation_end": str(n_train + n_test - 1),
            "evaluation_role": "test",
            "evaluation_is_retrospective": False,
            "split_key": "decision_day",
            "independent_seeds": {"train": int(train_seed), "test": int(test_seed)},
        }
        _atomic_json(folder / "data_feature_schema.json", schema)
        _atomic_json(folder / "preprocessing_state.json", state)
        _atomic_json(folder / "split_manifest.json", split_manifest)
        _atomic_json(
            folder / "generation.json",
            {
                "name": NAME,
                "short_name": SHORT_NAME,
                "n_train": int(n_train),
                "n_test": int(n_test),
                "mdcev_rank": self.mdcev_fit.selected_rank,
                "phi_day_dimension": self.mdcev_fit.phi_day_dimension,
                "phi_day_dim": self.mdcev_fit.phi_day_dimension,
                "inventory_enters_phi": True,
                "gumbel_scale": self.mdcev_fit.gumbel_scale,
                "gumbel_scale_mode": self.mdcev_fit.gumbel_scale_mode,
                "day_shock_distribution": "normal_mean_zero",
                "day_shock_scale": self.mdcev_fit.day_shock_scale,
                "day_shock_variance": self.mdcev_fit.day_shock_scale**2,
                "day_shock_scale_mode": self.mdcev_fit.day_shock_scale_mode,
                "gauss_hermite_nodes": GAUSS_HERMITE_NODES,
                "G": self.mdcev_fit.target,
                "patient_cap": self.mdcev_fit.cap,
                "patient_count_support": "training_max_top_code",
                "patient_dimension": len(PATIENT_FEATURES),
                "day_dimension": len(DAY_FEATURES),
                "chunk_days": int(chunk_days),
                "calibration_fingerprint": self.calibration.fingerprint(),
            },
        )
        artifacts = {
            path.name: _sha256(path) for path in folder.iterdir() if path.is_file() and path.name != "manifest.json"
        }
        _atomic_json(folder / "manifest.json", {"complete": True, "artifacts": artifacts})
        if output.exists():
            raise ValueError("Output appeared during generation; refusing to overwrite it")
        folder.rename(output)
        return output


__all__ = [
    "SCHEMA",
    "COMPACT_FORMAT",
    "MECHMDCEVFit",
    "SyntheticDay",
    "MECHDGP",
    "packed_mdcev_training_data",
    "fit_mdcev_from_processed",
]
