"""Streaming EC-MoPE feature and demand generation for DAT pretraining."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import tempfile
from typing import Any, Mapping

import numpy as np
import pandas as pd
from scipy.stats import nbinom, norm, rankdata
import torch

from axid_synthetic.mech_calibration import (
    CALENDAR_FEATURES,
    DAY_OPERATIONAL_FEATURES,
    HISTORY_FEATURES,
    PATIENT_FEATURES,
    MECHCalibration,
    calendar_draw,
    visible_summaries,
)

from .data import FoldData
from .ec_mope import _selected_config, _trusted_artifact
from .io import save_json, sha256
from .real_study import _path
from .registry import backend as model_backend


SCHEMA_VERSION = "synthetic_ec_mope_v1"
COMPACT_FORMAT = "mech_dgp_csr_v1"
DEMAND_UNIT = 0.5
VARIANT_COLUMNS = {"EC-MoPE-MLE": "D_mle", "EC-MoPE-EW": "D_ew"}
COMPONENT_LABELS = (
    "L-PTO",
    "NN-PTO/20261130",
    "NN-PTO/20261131",
    "NN-PTO/20261132",
    "NN-PTO/20261133",
    "NN-PTO/20261134",
    "Set-PTO/20261130",
    "Set-PTO/20261131",
    "Set-PTO/20261132",
    "Set-PTO/20261133",
    "Set-PTO/20261134",
)


def _fingerprint(value: Any) -> str:
    payload = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _safe_covariance(residual: np.ndarray) -> np.ndarray:
    empirical = np.cov(np.asarray(residual, float), rowvar=False, ddof=1)
    covariance = 0.95 * empirical + 0.05 * np.diag(np.diag(empirical))
    covariance = 0.5 * (covariance + covariance.T)
    minimum = float(np.linalg.eigvalsh(covariance).min())
    if minimum <= 1e-8:
        covariance += np.eye(covariance.shape[0]) * (1e-8 - minimum + 1e-10)
    return covariance


@dataclass(frozen=True)
class ContextCopula:
    """Calendar-conditional empirical copula for eight histories and inventory."""

    coefficient: np.ndarray
    covariance: np.ndarray
    empirical_sorted: tuple[np.ndarray, ...]
    fit_start: str
    fit_end: str

    @classmethod
    def fit(cls, processed: str | Path, train_end: str | pd.Timestamp) -> "ContextCopula":
        daily = pd.read_csv(Path(processed) / "daily_features.csv", parse_dates=["decision_day"])
        cutoff = pd.Timestamp(train_end).normalize()
        selected = daily.loc[
            daily["split"].eq("train")
            & daily["supervised_eligible"].astype(bool)
            & daily["decision_day"].le(cutoff)
        ].copy()
        columns = [*HISTORY_FEATURES, "It"]
        calendar = selected[CALENDAR_FEATURES].to_numpy(float)
        values = selected[columns].to_numpy(float)
        if len(selected) < 2 or not np.isfinite(calendar).all() or not np.isfinite(values).all():
            raise ValueError("EC-MoPE context copula requires finite training-only daily rows")
        scores = np.empty_like(values)
        margins: list[np.ndarray] = []
        for index in range(values.shape[1]):
            margins.append(np.sort(values[:, index]))
            ranks = rankdata(values[:, index], method="average")
            scores[:, index] = norm.ppf((ranks - 0.5) / len(ranks))
        design = np.column_stack([np.ones(len(calendar)), calendar])
        coefficient = np.linalg.lstsq(design, scores, rcond=None)[0]
        return cls(
            coefficient=coefficient,
            covariance=_safe_covariance(scores - design @ coefficient),
            empirical_sorted=tuple(margins),
            fit_start=selected["decision_day"].min().date().isoformat(),
            fit_end=selected["decision_day"].max().date().isoformat(),
        )

    def sample(self, rng: np.random.Generator, calendar: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        calendar = np.atleast_2d(np.asarray(calendar, float))
        design = np.column_stack([np.ones(len(calendar)), calendar])
        latent = design @ self.coefficient + rng.multivariate_normal(
            np.zeros(len(HISTORY_FEATURES) + 1), self.covariance, size=len(calendar)
        )
        probabilities = np.clip(norm.cdf(latent), 1e-8, 1.0 - 1e-8)
        values = np.column_stack(
            [
                np.quantile(margin, probabilities[:, index], method="linear")
                for index, margin in enumerate(self.empirical_sorted)
            ]
        )
        history = np.maximum(values[:, :-1], 0.0)
        history[:, [0, 3, 4]] = np.round(history[:, [0, 3, 4]] * 2.0) / 2.0
        history[:, [1, 5]] = np.round(history[:, [1, 5]] * 14.0) / 14.0
        history[:, 6] = np.round(history[:, 6])
        history[:, 7] = np.round(history[:, 7] * 7.0) / 7.0
        inventory = np.round(np.maximum(values[:, -1], 0.0) * 2.0) / 2.0
        return history, inventory

    def to_dict(self) -> dict[str, Any]:
        return {
            "feature_order": [*HISTORY_FEATURES, "It"],
            "calendar_conditioning": list(CALENDAR_FEATURES),
            "shrinkage": {"empirical": 0.95, "diagonal": 0.05},
            "coefficient": self.coefficient.tolist(),
            "covariance": self.covariance.tolist(),
            "empirical_sorted": [values.tolist() for values in self.empirical_sorted],
            "fit_start": self.fit_start,
            "fit_end": self.fit_end,
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "ContextCopula":
        if value.get("feature_order") != [*HISTORY_FEATURES, "It"]:
            raise ValueError("EC-MoPE context feature order is incompatible")
        return cls(
            coefficient=np.asarray(value["coefficient"], float),
            covariance=np.asarray(value["covariance"], float),
            empirical_sorted=tuple(np.asarray(values, float) for values in value["empirical_sorted"]),
            fit_start=str(value["fit_start"]),
            fit_end=str(value["fit_end"]),
        )

    def fingerprint(self) -> str:
        return _fingerprint(self.to_dict())


@dataclass(frozen=True)
class ECMoPEFeatureCalibration:
    """Training-only aggregate calibration shared by both EC-MoPE variants."""

    base: MECHCalibration
    context: ContextCopula

    @classmethod
    def fit(cls, processed: str | Path, train_end: str | pd.Timestamp) -> "ECMoPEFeatureCalibration":
        base = MECHCalibration.fit(processed, train_end=train_end)
        context = ContextCopula.fit(processed, train_end=train_end)
        if context.fit_start != base.metadata["train_start"] or context.fit_end != base.metadata["train_end"]:
            raise ValueError("EC-MoPE feature calibration windows disagree")
        return cls(base, context)

    def to_dict(self) -> dict[str, Any]:
        return {
            "protocol_version": "ec_mope_feature_calibration_v1",
            "base": self.base.to_dict(),
            "context": self.context.to_dict(),
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "ECMoPEFeatureCalibration":
        if value.get("protocol_version") != "ec_mope_feature_calibration_v1":
            raise ValueError("Not an EC-MoPE feature calibration artifact")
        return cls(MECHCalibration.from_dict(value["base"]), ContextCopula.from_dict(value["context"]))

    def fingerprint(self) -> str:
        return _fingerprint(self.to_dict())

    def save(self, path: str | Path) -> Path:
        save_json(path, self.to_dict())
        return Path(path)

    @classmethod
    def load(cls, path: str | Path) -> "ECMoPEFeatureCalibration":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


def calibrate_ec_mope_features(processed: str | Path, output: str | Path, train_end) -> Path:
    """Fit and atomically save the training-only EC-MoPE feature calibration."""

    output = Path(output)
    if output.exists():
        raise FileExistsError(f"EC-MoPE feature calibration already exists: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    return ECMoPEFeatureCalibration.fit(processed, train_end).save(output)


def component_weights(outer_weights) -> np.ndarray:
    """Expand three family weights to the fitted eleven-component mixture."""

    outer = np.asarray(outer_weights, dtype=np.float64)
    if (
        outer.shape != (3,)
        or not np.isfinite(outer).all()
        or (outer < 0).any()
        or not np.isclose(outer.sum(), 1.0, rtol=0.0, atol=1e-10)
    ):
        raise ValueError("EC-MoPE family weights must lie on the three-family simplex")
    return np.r_[outer[0], np.full(5, outer[1] / 5.0), np.full(5, outer[2] / 5.0)]


def select_component_indices(outer_weights, family_uniform, seed_uniform) -> tuple[np.ndarray, np.ndarray]:
    """Select family and within-family seed using explicit common random numbers."""

    outer = np.asarray(outer_weights, dtype=np.float64)
    component_weights(outer)
    family_u = np.asarray(family_uniform, dtype=np.float64).reshape(-1)
    seed_u = np.asarray(seed_uniform, dtype=np.float64).reshape(-1)
    if family_u.shape != seed_u.shape or not np.all((family_u >= 0) & (family_u < 1)) or not np.all(
        (seed_u >= 0) & (seed_u < 1)
    ):
        raise ValueError("EC-MoPE common uniforms must align and lie in [0,1)")
    family = np.searchsorted(np.cumsum(outer), family_u, side="right").clip(0, 2)
    seed = np.minimum((seed_u * 5).astype(np.int64), 4)
    component = np.where(family == 0, 0, np.where(family == 1, 1 + seed, 6 + seed))
    return family.astype(np.int8), component.astype(np.int8)


def sample_predictive_mixture(
    means: np.ndarray,
    dispersions: np.ndarray,
    outer_weights,
    family_uniform,
    seed_uniform,
    count_uniform,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Draw half-unit NB2 demand from a family/seed probability mixture."""

    means = np.asarray(means, dtype=np.float64)
    dispersions = np.asarray(dispersions, dtype=np.float64)
    if means.ndim != 2 or means.shape != dispersions.shape or means.shape[1] != len(COMPONENT_LABELS):
        raise ValueError("EC-MoPE parameters must be an aligned day-by-eleven matrix")
    if not np.isfinite(means).all() or not np.isfinite(dispersions).all() or (means <= 0).any() or (
        dispersions <= 0
    ).any():
        raise ValueError("EC-MoPE NB2 parameters must be finite and positive")
    family, component = select_component_indices(outer_weights, family_uniform, seed_uniform)
    rows = np.arange(len(means))
    mean = means[rows, component]
    dispersion = dispersions[rows, component]
    probability = dispersion / (dispersion + mean)
    uniform = np.asarray(count_uniform, dtype=np.float64).reshape(-1)
    if uniform.shape != (len(means),) or not np.all((uniform >= 0) & (uniform < 1)):
        raise ValueError("EC-MoPE count uniforms must align and lie in [0,1)")
    uniform = np.clip(uniform, np.nextafter(0.0, 1.0), np.nextafter(1.0, 0.0))
    count = nbinom.ppf(uniform, dispersion, probability)
    if not np.isfinite(count).all() or (count < 0).any():
        raise RuntimeError("EC-MoPE inverse-CDF sampling failed")
    return count.astype(np.float64) * DEMAND_UNIT, family, component


def mixture_quantile(means, dispersions, outer_weights, tau: float = 0.9) -> np.ndarray:
    """Compute the exact discrete quantile of the eleven-component NB2 mixture."""

    mean = np.asarray(means, dtype=np.float64)
    dispersion = np.asarray(dispersions, dtype=np.float64)
    weights = component_weights(outer_weights)
    if mean.ndim != 2 or mean.shape != dispersion.shape or mean.shape[1] != len(weights):
        raise ValueError("EC-MoPE mixture parameters do not align")
    if not 0.0 < float(tau) < 1.0:
        raise ValueError("Quantile level must lie strictly between zero and one")
    probability = dispersion / (dispersion + mean)

    def cdf(count: np.ndarray) -> np.ndarray:
        return np.sum(weights[None, :] * nbinom.cdf(count[:, None], dispersion, probability), axis=1)

    low = np.full(len(mean), -1, dtype=np.int64)
    high = np.maximum(1, np.ceil(np.max(mean, axis=1)).astype(np.int64))
    incomplete = cdf(high) < float(tau)
    while incomplete.any():
        high[incomplete] = 2 * high[incomplete] + 1
        if int(high.max(initial=0)) > 1_000_000:
            raise RuntimeError("EC-MoPE quantile search exceeded its numerical guard")
        incomplete = cdf(high) < float(tau)
    while np.any(low + 1 < high):
        middle = (low + high) // 2
        below = cdf(middle) < float(tau)
        low = np.where(below, middle, low)
        high = np.where(below, high, middle)
    return high.astype(np.float64) * DEMAND_UNIT


class ExpertEnsemble:
    """Frozen L/NN/Set PTO experts evaluated in GPU-friendly day batches."""

    def __init__(self, config: Mapping[str, Any], data: FoldData, device: str | torch.device = "auto"):
        requested = str(device)
        if requested == "auto":
            requested = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(requested)
        section = config.get("ec_mope_pretraining", {})
        iid_root = _path(
            section.get(
                "expert_artifact_root",
                _path(config["output"]["root"]) / "real" / "iid-seven",
            )
        )
        manifest_path = iid_root / "manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if not manifest.get("complete") or manifest.get("data_identity") != data.identity:
            raise ValueError("EC-MoPE expert artifacts do not match the processed training fold")
        seeds = [int(seed) for seed in config["dat"]["seeds"]]
        if len(seeds) != 5:
            raise ValueError("EC-MoPE requires the frozen five NN/Set expert seeds")

        l_seed = int(config["seed"])
        l_path = iid_root / "fits" / "L-PTO" / str(l_seed) / "artifact.pt"
        l_state = _trusted_artifact(l_path, iid_root, manifest)
        self.linear = model_backend("L-PTO", "model").LinearNB2.from_state(l_state)
        if not math.isclose(float(self.linear.demand_unit), DEMAND_UNIT, abs_tol=1e-12):
            raise ValueError("L-PTO uses an incompatible demand grid")

        nn_module = model_backend("NN-PTO", "training")
        set_module = model_backend("Set-PTO", "training")
        self.nn_models = []
        self.set_models = []
        artifacts = {"L-PTO": {str(l_seed): sha256(l_path)}, "NN-PTO": {}, "Set-PTO": {}}
        for seed in seeds:
            path = iid_root / "fits" / "NN-PTO" / str(seed) / "artifact.pt"
            state = _trusted_artifact(path, iid_root, manifest)
            selected = _selected_config("NN-PTO", config, data, seed)
            selected["training"]["device"] = str(self.device)
            model = nn_module._new_model(data, selected)
            model.load_state_dict(state["model_state"], strict=True)
            self.nn_models.append(model.eval())
            artifacts["NN-PTO"][str(seed)] = sha256(path)

            path = iid_root / "fits" / "Set-PTO" / str(seed) / "artifact.pt"
            state = _trusted_artifact(path, iid_root, manifest)
            selected = _selected_config("Set-PTO", config, data, seed)
            selected["training"]["device"] = str(self.device)
            model = set_module.new_model(data, selected)
            model.load_state_dict(state["model_state"], strict=True)
            self.set_models.append(model.eval())
            artifacts["Set-PTO"][str(seed)] = sha256(path)
        self.artifacts = artifacts
        self.manifest_sha256 = sha256(manifest_path)

    @torch.inference_mode()
    def parameters(
        self,
        standardized_patients: np.ndarray,
        offsets: np.ndarray,
        standardized_days: np.ndarray,
        batch_size: int = 512,
    ) -> tuple[np.ndarray, np.ndarray]:
        patients = np.asarray(standardized_patients, dtype=np.float32)
        offsets = np.asarray(offsets, dtype=np.int64)
        days = np.asarray(standardized_days, dtype=np.float32)
        if offsets.shape != (len(days) + 1,) or int(offsets[-1]) != len(patients):
            raise ValueError("EC-MoPE patient offsets do not align with generated days")
        if min(int(batch_size), len(days)) <= 0:
            raise ValueError("EC-MoPE expert batch size and day count must be positive")
        means = np.empty((len(days), len(COMPONENT_LABELS)), dtype=np.float64)
        dispersions = np.empty_like(means)
        means[:, 0] = self.linear.mean(days)
        dispersions[:, 0] = float(self.linear.dispersion)

        for left in range(0, len(days), int(batch_size)):
            right = min(left + int(batch_size), len(days))
            day_tensor = torch.as_tensor(days[left:right], device=self.device)
            for seed_index, model in enumerate(self.nn_models):
                mean, dispersion = model(day_tensor)
                means[left:right, 1 + seed_index] = mean.detach().cpu().numpy()
                dispersions[left:right, 1 + seed_index] = float(dispersion.detach().cpu())

            local_counts = np.diff(offsets[left : right + 1])
            maximum = max(1, int(local_counts.max(initial=0)))
            numeric = torch.zeros(right - left, maximum, len(PATIENT_FEATURES), device=self.device)
            mask = torch.zeros(right - left, maximum, dtype=torch.bool, device=self.device)
            for row, count in enumerate(local_counts):
                count = int(count)
                if count:
                    start = int(offsets[left + row])
                    numeric[row, :count] = torch.as_tensor(patients[start : start + count], device=self.device)
                    mask[row, :count] = True
            batch = {
                "order_num": numeric,
                "order_cat": torch.empty(right - left, maximum, 0, dtype=torch.long, device=self.device),
                "order_mask": mask,
                "day_features": day_tensor,
            }
            for seed_index, model in enumerate(self.set_models):
                parameters = model(batch)
                means[left:right, 6 + seed_index] = parameters["mean_count"].detach().cpu().numpy()
                dispersions[left:right, 6 + seed_index] = parameters["dispersion"].detach().cpu().numpy()
        if not np.isfinite(means).all() or not np.isfinite(dispersions).all():
            raise RuntimeError("EC-MoPE experts produced nonfinite distribution parameters")
        return means, dispersions


def _load_weights(config: Mapping[str, Any], data: FoldData, path: str | Path | None) -> tuple[dict, Path]:
    section = config.get("ec_mope_pretraining", {})
    weights_path = (
        Path(path)
        if path is not None
        else Path(section.get("weights_artifact", _path(config["output"]["root"]) / "real" / "ec-mope" / "weights.json"))
    )
    payload = json.loads(weights_path.read_text(encoding="utf-8"))
    if not payload.get("complete") or payload.get("data_identity") != data.identity:
        raise ValueError("EC-MoPE weights do not match the processed training fold")
    if payload.get("protocol_version") != "ec_mope_weight_fit_v1":
        raise ValueError("EC-MoPE weights use an incompatible protocol")
    if payload.get("families") != ["L-PTO", "NN-PTO", "Set-PTO"]:
        raise ValueError("EC-MoPE weights use an incompatible expert family order")
    if not math.isclose(float(payload.get("demand_unit", float("nan"))), DEMAND_UNIT, abs_tol=1e-12):
        raise ValueError("EC-MoPE weights use an incompatible demand grid")
    variants = payload.get("variants", {})
    if set(variants) != set(VARIANT_COLUMNS):
        raise ValueError("EC-MoPE weights omit the MLE or equal-weight variant")
    for variant in VARIANT_COLUMNS:
        component_weights(variants[variant]["weights"])
    return payload, weights_path


def _validate_weights_provenance(payload: Mapping[str, Any], ensemble: ExpertEnsemble) -> None:
    """Require the fitted mixture weights to reference the experts actually loaded."""

    provenance = payload.get("provenance")
    if not isinstance(provenance, Mapping):
        raise ValueError("EC-MoPE weights omit expert provenance")
    if provenance.get("source_manifest_sha256") != ensemble.manifest_sha256:
        raise ValueError("EC-MoPE weights were fitted from a different expert manifest")
    recorded_families = provenance.get("families")
    if not isinstance(recorded_families, Mapping) or set(recorded_families) != set(ensemble.artifacts):
        raise ValueError("EC-MoPE weights omit expert-family provenance")
    for family, actual_artifacts in ensemble.artifacts.items():
        record = recorded_families.get(family)
        if not isinstance(record, Mapping):
            raise ValueError(f"EC-MoPE weights omit {family} provenance")
        recorded_artifacts = record.get("artifacts")
        if not isinstance(recorded_artifacts, Mapping):
            raise ValueError(f"EC-MoPE weights omit {family} artifact hashes")
        normalized = {str(seed): str(digest) for seed, digest in recorded_artifacts.items()}
        if normalized != actual_artifacts:
            raise ValueError(f"EC-MoPE weights were fitted from different {family} artifacts")
        try:
            recorded_seeds = [str(int(seed)) for seed in record.get("seeds", [])]
        except (TypeError, ValueError) as exc:
            raise ValueError(f"EC-MoPE weights contain invalid {family} seeds") from exc
        if recorded_seeds != list(actual_artifacts):
            raise ValueError(f"EC-MoPE weights use a different {family} seed set")
        if family != "L-PTO" and record.get("within_family_aggregation") != "equal_probability_mixture":
            raise ValueError(f"EC-MoPE weights use an incompatible {family} aggregation")


def _feature_chunk(
    calibration: ECMoPEFeatureCalibration,
    rng: np.random.Generator,
    size: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    base = calibration.base
    calendar, _, _ = calendar_draw(rng, int(size))
    history, inventory = calibration.context.sample(rng, calendar)
    design = base.counts.design(calendar, history)
    counts = np.clip(base.counts.existing.sample(rng, design), 0, base.counts.existing_upper).astype(np.int64)
    delta_counts = np.vstack([rng.multinomial(int(count), base.counts.delta_probability) for count in counts])
    offsets = np.r_[0, np.cumsum(counts)]
    deltas = np.concatenate([np.repeat(np.arange(1, 4), row) for row in delta_counts]).astype(float)
    patients = base.patients.sample(rng, int(offsets[-1]), deltas)
    summaries = np.vstack(
        [visible_summaries(patients[offsets[index] : offsets[index + 1]]) for index in range(len(counts))]
    )
    operational = np.column_stack([calendar, summaries, history])
    return patients, offsets, operational, inventory


def _write_npy_from_raw(raw_path: Path, output: Path, shape: tuple[int, ...]) -> None:
    target = np.lib.format.open_memmap(output, mode="w+", dtype=np.float32, shape=shape)
    if shape[0]:
        source = np.memmap(raw_path, mode="r", dtype=np.float32, shape=shape)
        rows = max(1, 1_000_000 // max(1, int(np.prod(shape[1:]))))
        for left in range(0, shape[0], rows):
            target[left : left + rows] = source[left : left + rows]
        del source
    target.flush()
    del target
    raw_path.unlink()


def generate_ec_mope_compact(
    config: Mapping[str, Any],
    output: str | Path,
    *,
    n_train: int,
    n_test: int,
    train_seed: int,
    test_seed: int,
    chunk_days: int = 2048,
    expert_batch: int = 512,
    device: str = "auto",
    weights_path: str | Path | None = None,
    feature_calibration_path: str | Path | None = None,
    output_upper_bound: float = 70.0,
) -> Path:
    """Generate one shared compact fold with MLE and equal-weight demand columns."""

    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError(f"EC-MoPE output already exists: {output}")
    if min(int(n_train), int(n_test), int(chunk_days), int(expert_batch)) <= 0:
        raise ValueError("EC-MoPE generation sizes and batches must be positive")
    if float(output_upper_bound) <= 0:
        raise ValueError("DAT output support must be positive")
    section = config.get("ec_mope_pretraining", {})
    processed = _path(config["data"]["processed_root"]) / str(config["data"]["fold"])
    data = FoldData(processed)
    calibration_path = Path(
        feature_calibration_path
        if feature_calibration_path is not None
        else section["feature_calibration_artifact"]
    )
    calibration = ECMoPEFeatureCalibration.load(calibration_path)
    if calibration.context.fit_end != str(config["data"]["train_end"]):
        raise ValueError("EC-MoPE feature calibration does not use the frozen training endpoint")
    weights, resolved_weights_path = _load_weights(config, data, weights_path)
    ensemble = ExpertEnsemble(config, data, device=device)
    _validate_weights_provenance(weights, ensemble)

    output.parent.mkdir(parents=True, exist_ok=True)
    folder = Path(tempfile.mkdtemp(prefix=f".{output.name}.", dir=output.parent))
    save_json(folder / "manifest.json", {"complete": False})
    total_days = int(n_train) + int(n_test)
    split = np.r_[np.zeros(n_train, dtype=np.int8), np.ones(n_test, dtype=np.int8)]
    offsets = np.zeros(total_days + 1, dtype=np.int64)
    operational = np.empty((total_days, len(DAY_OPERATIONAL_FEATURES)), dtype=np.float32)
    inventory = np.empty(total_days, dtype=np.float32)
    counts = np.empty(total_days, dtype=np.int32)
    demand = {column: np.empty(total_days, dtype=np.float32) for column in VARIANT_COLUMNS.values()}
    oracle = {
        "oracle_q_mle": np.full(total_days, np.nan, dtype=np.float32),
        "oracle_q_ew": np.full(total_days, np.nan, dtype=np.float32),
    }
    family_counts = {
        split_name: {variant: np.zeros(3, dtype=np.int64) for variant in VARIANT_COLUMNS}
        for split_name in ("train", "diagnostic")
    }
    raw_path = folder / "patients.raw"
    position = 0
    with raw_path.open("wb") as patient_stream:
        for split_name, days, seed in (
            ("train", int(n_train), int(train_seed)),
            ("diagnostic", int(n_test), int(test_seed)),
        ):
            feature_seed, label_seed = np.random.SeedSequence(int(seed)).spawn(2)
            feature_rng = np.random.default_rng(feature_seed)
            label_rng = np.random.default_rng(label_seed)
            for split_start in range(0, days, int(chunk_days)):
                size = min(int(chunk_days), days - split_start)
                patients, local_offsets, day_operational, day_inventory = _feature_chunk(
                    calibration, feature_rng, size
                )
                standardized_patients = (
                    (patients - data.order_scaler.mean) / data.order_scaler.scale
                ).astype(np.float32)
                standardized_days = np.column_stack(
                    [
                        (day_operational - data.day_scaler.mean) / data.day_scaler.scale,
                        (day_inventory - data.inventory_scaler.mean[0]) / data.inventory_scaler.scale[0],
                    ]
                ).astype(np.float32)
                means, dispersions = ensemble.parameters(
                    standardized_patients, local_offsets, standardized_days, batch_size=int(expert_batch)
                )
                family_uniform = label_rng.random(size)
                seed_uniform = label_rng.random(size)
                count_uniform = label_rng.random(size)
                stop = position + size
                for variant, column in VARIANT_COLUMNS.items():
                    values, families, _components = sample_predictive_mixture(
                        means,
                        dispersions,
                        weights["variants"][variant]["weights"],
                        family_uniform,
                        seed_uniform,
                        count_uniform,
                    )
                    demand[column][position:stop] = values.astype(np.float32)
                    family_counts[split_name][variant] += np.bincount(families, minlength=3)
                if split_name == "diagnostic":
                    oracle["oracle_q_mle"][position:stop] = mixture_quantile(
                        means, dispersions, weights["variants"]["EC-MoPE-MLE"]["weights"]
                    ).astype(np.float32)
                    oracle["oracle_q_ew"][position:stop] = mixture_quantile(
                        means, dispersions, weights["variants"]["EC-MoPE-EW"]["weights"]
                    ).astype(np.float32)
                patients.astype(np.float32).tofile(patient_stream)
                chunk_counts = np.diff(local_offsets).astype(np.int32)
                counts[position:stop] = chunk_counts
                offsets[position + 1 : stop + 1] = offsets[position] + np.cumsum(chunk_counts, dtype=np.int64)
                operational[position:stop] = day_operational.astype(np.float32)
                inventory[position:stop] = day_inventory.astype(np.float32)
                position = stop
    total_patients = int(offsets[-1])
    _write_npy_from_raw(raw_path, folder / "patients.npy", (total_patients, len(PATIENT_FEATURES)))
    labels = np.lib.format.open_memmap(
        folder / "patient_labels.npy", mode="w+", dtype=np.float32, shape=(total_patients,)
    )
    labels[:] = 0.0
    labels.flush()
    del labels
    np.save(folder / "patient_offsets.npy", offsets, allow_pickle=False)

    daily_arrays: dict[str, np.ndarray] = {
        "decision_day": np.arange(total_days, dtype=np.int64),
        "D": demand["D_mle"],
        "D_mle": demand["D_mle"],
        "D_ew": demand["D_ew"],
        **oracle,
        "It": inventory,
        "n_orders": counts,
        "split": split,
        "supervised_eligible": np.ones(total_days, bool),
        "demand_observed": np.ones(total_days, bool),
        "inventory_observed": np.ones(total_days, bool),
    }
    for index, name in enumerate(DAY_OPERATIONAL_FEATURES):
        daily_arrays[name] = operational[:, index]
    np.savez_compressed(folder / "daily.npz", **daily_arrays)

    base = calibration.base
    preprocessing = {
        "feature_fit_start": data.state["feature_fit_start"],
        "feature_fit_end": data.state["feature_fit_end"],
        "numeric_scalers": {
            "order": {
                name: {
                    "mean": float(data.order_scaler.mean[index]),
                    "std": float(data.order_scaler.scale[index]),
                }
                for index, name in enumerate(PATIENT_FEATURES)
            },
            "day": {
                name: {"mean": float(data.day_scaler.mean[index]), "std": float(data.day_scaler.scale[index])}
                for index, name in enumerate(DAY_OPERATIONAL_FEATURES)
            },
            "inventory": {
                "It": {
                    "mean": float(data.inventory_scaler.mean[0]),
                    "std": float(data.inventory_scaler.scale[0]),
                }
            },
        },
        "scalers_applied_to_exports": False,
    }
    schema = {
        "schema_version": SCHEMA_VERSION,
        "generator_version": 1,
        "generator_name": "EC-MoPE",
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
        "demand_support_upper": float(output_upper_bound),
        "demand_grid_step": DEMAND_UNIT,
        "order_num_cols": list(PATIENT_FEATURES),
        "order_cat_cols": [],
        "day_feature_cols": list(DAY_OPERATIONAL_FEATURES),
        "excluded_from_model_inputs": [
            "D",
            "D_mle",
            "D_ew",
            "oracle_q_mle",
            "oracle_q_ew",
            "real_demand",
            "tag",
        ],
        "information_boundary": "Patient tokens contain A-minus only; EC-MoPE predicts total day demand.",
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
    save_json(folder / "data_feature_schema.json", schema)
    save_json(folder / "preprocessing_state.json", preprocessing)
    save_json(folder / "split_manifest.json", split_manifest)
    generation = {
        "name": "Empirically Calibrated Mixture of Predictive Experts",
        "short_name": "EC-MoPE",
        "protocol_version": "ec_mope_dgp_v1",
        "n_train": int(n_train),
        "n_test": int(n_test),
        "feature_seed": int(train_seed),
        "diagnostic_seed": int(test_seed),
        "patient_dimension": len(PATIENT_FEATURES),
        "day_dimension": len(DAY_OPERATIONAL_FEATURES) + 1,
        "patient_count_upper": int(base.counts.existing_upper),
        "demand_unit": DEMAND_UNIT,
        "default_target": "D_mle",
        "target_columns": list(VARIANT_COLUMNS.values()),
        "variants": list(VARIANT_COLUMNS),
        "common_random_numbers": True,
        "chunk_days": int(chunk_days),
        "expert_batch_size": int(expert_batch),
        "expert_device": str(ensemble.device),
        "weights": {variant: weights["variants"][variant]["weights"] for variant in VARIANT_COLUMNS},
        "family_sampling_counts": {
            split_name: {
                variant: values.astype(int).tolist() for variant, values in variants.items()
            }
            for split_name, variants in family_counts.items()
        },
        "component_labels": list(COMPONENT_LABELS),
        "feature_calibration_fingerprint": calibration.fingerprint(),
        "feature_calibration_sha256": sha256(calibration_path),
        "weights_artifact_sha256": sha256(resolved_weights_path),
        "expert_manifest_sha256": ensemble.manifest_sha256,
        "expert_artifacts": ensemble.artifacts,
        "processed_manifest_sha256": sha256(processed / "manifest.json"),
    }
    save_json(folder / "generation.json", generation)
    artifacts = {
        path.name: sha256(path)
        for path in folder.iterdir()
        if path.is_file() and path.name != "manifest.json"
    }
    save_json(folder / "manifest.json", {"complete": True, "artifacts": artifacts})
    if output.exists():
        raise FileExistsError("EC-MoPE output appeared during generation; refusing to overwrite")
    folder.rename(output)
    return output


__all__ = [
    "COMPACT_FORMAT",
    "COMPONENT_LABELS",
    "ContextCopula",
    "DEMAND_UNIT",
    "ECMoPEFeatureCalibration",
    "ExpertEnsemble",
    "SCHEMA_VERSION",
    "VARIANT_COLUMNS",
    "calibrate_ec_mope_features",
    "component_weights",
    "generate_ec_mope_compact",
    "mixture_quantile",
    "sample_predictive_mixture",
    "select_component_indices",
]
