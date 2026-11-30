"""Controlled simulations used only to check the DAT theory.

This module deliberately has no operational baselines, information treatments,
or synthetic performance tables.  It supplies an analytically known conditional
quantile and three separate experiments:

* estimation error for a constant quantile;
* approximation error against noiseless oracle labels; and
* joint consistency with noisy pinball-risk training.

The real-data P1/P2/P3 experiments live elsewhere.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
import json
import math
import random
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
import torch

from datransformer.losses import pinball_loss
from datransformer.model import DecisionAwareTransformer


@dataclass(frozen=True)
class EstimationDesign:
    sample_sizes: tuple[int, ...] = (250, 500, 1_000, 2_000, 4_000, 8_000, 16_000)
    replications: int = 200


@dataclass(frozen=True)
class ApproximationDesign:
    widths: tuple[int, ...] = (4, 8, 16, 32, 64)
    train_states: int = 50_000
    test_states: int = 100_000
    seeds: tuple[int, ...] = tuple(range(10))
    epochs: int = 80
    batch_size: int = 256
    learning_rate: float = 2e-3


@dataclass(frozen=True)
class ConsistencyDesign:
    sample_sizes: tuple[int, ...] = (500, 1_000, 2_000, 4_000, 8_000, 16_000, 32_000)
    replications: int = 30
    test_states: int = 100_000
    epochs: int = 80
    batch_size: int = 256
    learning_rate: float = 2e-3


@dataclass(frozen=True)
class ControlledTheoryConfig:
    tau: float = 0.9
    seed: int = 20261130
    max_patients: int = 8
    output_upper_bound: float = 32.0
    device: str = "cpu"
    estimation: EstimationDesign = field(default_factory=EstimationDesign)
    approximation: ApproximationDesign = field(default_factory=ApproximationDesign)
    consistency: ConsistencyDesign = field(default_factory=ConsistencyDesign)

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any] | None) -> "ControlledTheoryConfig":
        value = dict(value or {})
        estimation = _design_from_mapping(EstimationDesign, value.pop("estimation", None))
        approximation = _design_from_mapping(ApproximationDesign, value.pop("approximation", None))
        consistency = _design_from_mapping(ConsistencyDesign, value.pop("consistency", None))
        config = cls(estimation=estimation, approximation=approximation, consistency=consistency, **value)
        config.validated()
        return config

    def validated(self) -> "ControlledTheoryConfig":
        if not 0 < self.tau < 1:
            raise ValueError("tau must lie strictly between zero and one")
        if self.max_patients < 2 or self.output_upper_bound <= 0:
            raise ValueError("Controlled DGP support is invalid")
        for sizes in (self.estimation.sample_sizes, self.consistency.sample_sizes):
            if not sizes or any(int(size) <= 1 for size in sizes):
                raise ValueError("Theory sample sizes must exceed one")
        if not self.approximation.widths or any(int(width) <= 0 for width in self.approximation.widths):
            raise ValueError("Approximation widths must be positive")
        if self.estimation.replications <= 0 or self.consistency.replications <= 0:
            raise ValueError("Replication counts must be positive")
        return self


@dataclass(frozen=True)
class TheorySample:
    patients: np.ndarray
    mask: np.ndarray
    day: np.ndarray
    inventory_proxy: np.ndarray
    oracle_quantile: np.ndarray
    demand: np.ndarray

    def permuted(self, seed: int) -> "TheorySample":
        rng = np.random.default_rng(seed)
        patients = self.patients.copy()
        mask = self.mask.copy()
        for row in range(len(patients)):
            order = rng.permutation(patients.shape[1])
            patients[row] = patients[row, order]
            mask[row] = mask[row, order]
        return TheorySample(patients, mask, self.day, self.inventory_proxy, self.oracle_quantile, self.demand)


def _design_from_mapping(kind, value):
    value = dict(value or {})
    for name in ("sample_sizes", "widths", "seeds"):
        if name in value:
            value[name] = tuple(int(item) for item in value[name])
    return kind(**value)


def _seed_everything(seed: int) -> None:
    random.seed(int(seed))
    np.random.seed(int(seed))
    torch.manual_seed(int(seed))


def sample_controlled_dgp(
    size: int,
    *,
    seed: int,
    tau: float = 0.9,
    max_patients: int = 8,
    noisy: bool = True,
) -> TheorySample:
    """Draw states from a simple DGP with an analytic conditional quantile."""

    if size <= 0 or max_patients < 2 or not 0 < tau < 1:
        raise ValueError("Invalid controlled-DGP request")
    rng = np.random.default_rng(int(seed))
    counts = rng.integers(1, max_patients + 1, size=int(size))
    mask = np.arange(max_patients)[None, :] < counts[:, None]
    patients = rng.uniform(-1.0, 1.0, size=(size, max_patients, 2))
    patients *= mask[..., None]
    day = rng.uniform(-1.0, 1.0, size=(size, 2))
    n = counts.astype(np.float64)

    a1, a2 = patients[..., 0], patients[..., 1]
    individual = 0.8 * a1 + 0.5 * a2**2
    individual = individual.sum(axis=1) / n
    pair_numerator = a1.sum(axis=1) ** 2 - (a1**2).sum(axis=1)
    pair = np.where(counts > 1, 0.4 * pair_numerator / (n * np.maximum(n - 1.0, 1.0)), 0.0)
    state_patient = 0.6 * day[:, 0] * (a2.sum(axis=1) / n)
    oracle = 10.0 + 0.4 * n + 0.6 * day[:, 0] - 0.3 * day[:, 1] ** 2 + individual + pair + state_patient

    if noisy:
        lower = rng.random(size) < tau
        noise = np.empty(size, dtype=np.float64)
        noise[lower] = rng.uniform(-1.0, 0.0, size=int(lower.sum()))
        noise[~lower] = rng.uniform(0.0, 1.0, size=int((~lower).sum()))
    else:
        noise = np.zeros(size, dtype=np.float64)
    return TheorySample(
        patients=patients.astype(np.float32),
        mask=mask,
        day=day.astype(np.float32),
        inventory_proxy=(n / max_patients).astype(np.float32),
        oracle_quantile=oracle.astype(np.float32),
        demand=(oracle + noise).astype(np.float32),
    )


def oracle_permutation_gap(sample: TheorySample, seed: int = 0) -> float:
    permuted = sample.permuted(seed)
    recomputed = _oracle_from_arrays(permuted.patients, permuted.mask, permuted.day)
    return float(np.max(np.abs(recomputed - sample.oracle_quantile)))


def _oracle_from_arrays(patients: np.ndarray, mask: np.ndarray, day: np.ndarray) -> np.ndarray:
    counts = mask.sum(axis=1).astype(np.float64)
    a1 = patients[..., 0] * mask
    a2 = patients[..., 1] * mask
    individual = (0.8 * a1 + 0.5 * a2**2).sum(axis=1) / counts
    pair_numerator = a1.sum(axis=1) ** 2 - (a1**2).sum(axis=1)
    pair = np.where(counts > 1, 0.4 * pair_numerator / (counts * np.maximum(counts - 1.0, 1.0)), 0.0)
    return (
        10.0
        + 0.4 * counts
        + 0.6 * day[:, 0]
        - 0.3 * day[:, 1] ** 2
        + individual
        + pair
        + 0.6 * day[:, 0] * (a2.sum(axis=1) / counts)
    )


def _mixture_noise(size: int, tau: float, rng: np.random.Generator) -> np.ndarray:
    lower = rng.random(size) < tau
    noise = np.empty(size, dtype=np.float64)
    noise[lower] = rng.uniform(-1.0, 0.0, size=int(lower.sum()))
    noise[~lower] = rng.uniform(0.0, 1.0, size=int((~lower).sum()))
    return noise


def _uniform_check_risk(delta: np.ndarray, a: float, b: float, tau: float) -> np.ndarray:
    delta = np.asarray(delta, dtype=np.float64)
    positive = ((np.maximum(b - delta, 0.0) ** 2) - (np.maximum(a - delta, 0.0) ** 2)) / (2 * (b - a))
    negative = ((np.maximum(delta - a, 0.0) ** 2) - (np.maximum(delta - b, 0.0) ** 2)) / (2 * (b - a))
    return tau * positive + (1.0 - tau) * negative


def constant_quantile_excess_risk(delta: np.ndarray | float, tau: float) -> np.ndarray:
    """Exact excess pinball risk when the true conditional quantile is zero."""

    delta = np.asarray(delta, dtype=np.float64)
    risk = tau * _uniform_check_risk(delta, -1.0, 0.0, tau)
    risk += (1.0 - tau) * _uniform_check_risk(delta, 0.0, 1.0, tau)
    optimum = tau * _uniform_check_risk(np.array(0.0), -1.0, 0.0, tau)
    optimum += (1.0 - tau) * _uniform_check_risk(np.array(0.0), 0.0, 1.0, tau)
    return risk - optimum


def run_estimation_error(config: ControlledTheoryConfig) -> list[dict[str, Any]]:
    """Exact empirical-quantile experiment, free of neural optimization error."""

    rows: list[dict[str, Any]] = []
    for size in config.estimation.sample_sizes:
        for replication in range(config.estimation.replications):
            seed = config.seed + 1_000_003 * int(size) + replication
            rng = np.random.default_rng(seed)
            noise = _mixture_noise(int(size), config.tau, rng)
            estimate = float(np.quantile(noise, config.tau, method="higher"))
            rows.append(
                {
                    "experiment": "estimation",
                    "sample_size": int(size),
                    "capacity": 1,
                    "replication": replication,
                    "seed": seed,
                    "quantile_error": abs(estimate),
                    "excess_pinball": float(constant_quantile_excess_risk(estimate, config.tau)),
                }
            )
    return rows


def _model_config(width: int, tau: float, upper: float) -> dict[str, Any]:
    return {
        "model": {
            "d_model": int(width),
            "layer_norm_eps": 1e-5,
            "patient_encoder": {"hidden_dims": [int(width)], "dropout": 0.0},
            "day_encoder": {"hidden_dims": [], "dropout": 0.0},
            "self_attention": {"num_layers": 1, "num_heads": 1, "dropout": 0.0},
            "cross_attention": {"num_layers": 1, "num_heads": 1, "ff_dim": max(4, 2 * int(width)), "dropout": 0.0},
            "head": {
                "hidden_dims": [],
                "output_lower_bound": 0.0,
                "output_upper_bound": float(upper),
                "initial_quantile": 10.0,
            },
        },
        "loss": {"taus": [float(tau)]},
        "ablation": "full",
    }


def _build_model(width: int, config: ControlledTheoryConfig) -> DecisionAwareTransformer:
    return DecisionAwareTransformer(
        order_num_dim=2,
        order_cat_cardinalities=[],
        day_num_dim=2,
        config=_model_config(width, config.tau, config.output_upper_bound),
        inventory_mean=0.0,
        inventory_std=1.0,
        inventory_position="end",
    )


def _batch(sample: TheorySample, index: np.ndarray | slice, device: torch.device) -> dict[str, torch.Tensor]:
    patients = torch.as_tensor(sample.patients[index], dtype=torch.float32, device=device)
    count = patients.shape[0]
    return {
        "order_num": patients,
        "order_cat": torch.empty((count, patients.shape[1], 0), dtype=torch.long, device=device),
        "order_mask": torch.as_tensor(sample.mask[index], dtype=torch.bool, device=device),
        "day_num": torch.as_tensor(sample.day[index], dtype=torch.float32, device=device),
        "inventory": torch.as_tensor(sample.inventory_proxy[index], dtype=torch.float32, device=device),
    }


def _fit_dat(
    train: TheorySample,
    *,
    width: int,
    config: ControlledTheoryConfig,
    seed: int,
    epochs: int,
    batch_size: int,
    learning_rate: float,
    oracle_labels: bool,
) -> DecisionAwareTransformer:
    _seed_everything(seed)
    device = torch.device(config.device)
    model = _build_model(width, config).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=float(learning_rate))
    target = train.oracle_quantile if oracle_labels else train.demand
    rng = np.random.default_rng(seed + 17)
    model.train()
    for _ in range(int(epochs)):
        order = rng.permutation(len(target))
        for start in range(0, len(order), int(batch_size)):
            index = order[start : start + int(batch_size)]
            prediction = model(_batch(train, index, device))["quantile"]
            truth = torch.as_tensor(target[index], dtype=torch.float32, device=device)
            loss = (
                torch.nn.functional.mse_loss(prediction, truth)
                if oracle_labels
                else pinball_loss(prediction, truth, config.tau)
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
    return model


@torch.no_grad()
def _predict(model: DecisionAwareTransformer, sample: TheorySample, batch_size: int) -> np.ndarray:
    device = next(model.parameters()).device
    output = []
    model.eval()
    for start in range(0, len(sample.demand), int(batch_size)):
        index = slice(start, min(start + int(batch_size), len(sample.demand)))
        output.append(model(_batch(sample, index, device))["quantile"].cpu().numpy())
    return np.concatenate(output)


def permutation_invariance_gap(
    model: DecisionAwareTransformer,
    sample: TheorySample,
    *,
    batch_size: int = 256,
    seed: int = 0,
) -> float:
    """Maximum prediction change after independently permuting every patient set."""

    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    original = _predict(model, sample, batch_size)
    permuted = _predict(model, sample.permuted(seed), batch_size)
    return float(np.max(np.abs(original - permuted)))


def run_approximation_error(config: ControlledTheoryConfig) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    train = sample_controlled_dgp(
        config.approximation.train_states,
        seed=config.seed + 101,
        tau=config.tau,
        max_patients=config.max_patients,
        noisy=False,
    )
    test = sample_controlled_dgp(
        config.approximation.test_states,
        seed=config.seed + 102,
        tau=config.tau,
        max_patients=config.max_patients,
        noisy=False,
    )
    for width in config.approximation.widths:
        for replication, offset in enumerate(config.approximation.seeds):
            seed = config.seed + 10_000 * int(width) + int(offset)
            model = _fit_dat(
                train,
                width=int(width),
                config=config,
                seed=seed,
                epochs=config.approximation.epochs,
                batch_size=config.approximation.batch_size,
                learning_rate=config.approximation.learning_rate,
                oracle_labels=True,
            )
            prediction = _predict(model, test, config.approximation.batch_size)
            error = prediction - test.oracle_quantile
            rows.append(
                {
                    "experiment": "approximation",
                    "sample_size": config.approximation.train_states,
                    "capacity": int(width),
                    "replication": replication,
                    "seed": seed,
                    "mse_quantile": float(np.mean(error**2)),
                    "q95_abs_error": float(np.quantile(np.abs(error), 0.95)),
                    "max_abs_error": float(np.max(np.abs(error))),
                    "permutation_gap": permutation_invariance_gap(
                        model, test, batch_size=config.approximation.batch_size, seed=seed + 1
                    ),
                }
            )
    return rows


def consistency_width(sample_size: int) -> int:
    return int(4 * math.ceil(2 * (int(sample_size) / 500.0) ** 0.25))


def _pinball_numpy(prediction: np.ndarray, demand: np.ndarray, tau: float) -> np.ndarray:
    residual = demand - prediction
    return np.maximum(tau * residual, (tau - 1.0) * residual)


def run_consistency(config: ControlledTheoryConfig) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    test = sample_controlled_dgp(
        config.consistency.test_states,
        seed=config.seed + 201,
        tau=config.tau,
        max_patients=config.max_patients,
        noisy=True,
    )
    oracle_risk = _pinball_numpy(test.oracle_quantile, test.demand, config.tau).mean()
    for size in config.consistency.sample_sizes:
        width = consistency_width(int(size))
        for replication in range(config.consistency.replications):
            seed = config.seed + 1_000_000 + 10_000 * int(size) + replication
            train = sample_controlled_dgp(
                int(size), seed=seed, tau=config.tau, max_patients=config.max_patients, noisy=True
            )
            model = _fit_dat(
                train,
                width=width,
                config=config,
                seed=seed + 1,
                epochs=config.consistency.epochs,
                batch_size=config.consistency.batch_size,
                learning_rate=config.consistency.learning_rate,
                oracle_labels=False,
            )
            prediction = _predict(model, test, config.consistency.batch_size)
            parameter_count = sum(parameter.numel() for parameter in model.parameters())
            rows.append(
                {
                    "experiment": "consistency",
                    "sample_size": int(size),
                    "capacity": width,
                    "replication": replication,
                    "seed": seed,
                    "mse_quantile": float(np.mean((prediction - test.oracle_quantile) ** 2)),
                    "excess_pinball": float(_pinball_numpy(prediction, test.demand, config.tau).mean() - oracle_risk),
                    "parameters": parameter_count,
                    "complexity_ratio": float(parameter_count * math.log(int(size)) / int(size)),
                    "permutation_gap": permutation_invariance_gap(
                        model, test, batch_size=config.consistency.batch_size, seed=seed + 2
                    ),
                }
            )
    return rows


def _summary(records: pd.DataFrame) -> pd.DataFrame:
    keys = ["experiment", "sample_size", "capacity"]
    metrics = [
        column
        for column in (
            "quantile_error",
            "excess_pinball",
            "mse_quantile",
            "q95_abs_error",
            "max_abs_error",
            "permutation_gap",
            "parameters",
            "complexity_ratio",
        )
        if column in records
    ]
    groups = records.groupby(keys, dropna=False)
    rows = []
    for key, frame in groups:
        row = dict(zip(keys, key))
        row["replications"] = len(frame)
        for metric in metrics:
            values = frame[metric].dropna().to_numpy()
            if values.size:
                row[f"{metric}_mean"] = float(np.mean(values))
                row[f"{metric}_median"] = float(np.median(values))
                row[f"{metric}_p90"] = float(np.quantile(values, 0.9))
        rows.append(row)
    return pd.DataFrame(rows).sort_values(keys).reset_index(drop=True)


def run_controlled_theory(
    config: ControlledTheoryConfig | Mapping[str, Any] | None,
    output_dir: str | Path,
    *,
    experiments: Sequence[str] = ("estimation", "approximation", "consistency"),
) -> dict[str, Any]:
    """Run requested theory checks and write a stable machine-readable bundle."""

    if not isinstance(config, ControlledTheoryConfig):
        config = ControlledTheoryConfig.from_mapping(config)
    config.validated()
    experiments = tuple(dict.fromkeys(str(name) for name in experiments))
    unknown = set(experiments) - {"estimation", "approximation", "consistency"}
    if unknown:
        raise ValueError(f"Unknown theory experiments: {sorted(unknown)}")

    rows: list[dict[str, Any]] = []
    if "estimation" in experiments:
        rows.extend(run_estimation_error(config))
    if "approximation" in experiments:
        rows.extend(run_approximation_error(config))
    if "consistency" in experiments:
        rows.extend(run_consistency(config))
    records = pd.DataFrame(rows)
    summary = _summary(records)

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    records_path = output_dir / "theory_records.csv"
    summary_path = output_dir / "theory_summary.csv"
    manifest_path = output_dir / "theory_manifest.json"
    records.to_csv(records_path, index=False)
    summary.to_csv(summary_path, index=False)
    manifest = {
        "schema_version": 1,
        "scope": "controlled_theory_only",
        "experiments": list(experiments),
        "embedded_checks": ["permutation_invariance"],
        "config": json.loads(json.dumps(asdict(config))),
        "records": str(records_path.name),
        "summary": str(summary_path.name),
        "record_count": len(records),
        "forbidden_performance_groups": ["comparison", "ablation", "information"],
    }
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest


__all__ = [
    "ApproximationDesign",
    "ConsistencyDesign",
    "ControlledTheoryConfig",
    "EstimationDesign",
    "TheorySample",
    "consistency_width",
    "constant_quantile_excess_risk",
    "oracle_permutation_gap",
    "permutation_invariance_gap",
    "run_approximation_error",
    "run_consistency",
    "run_controlled_theory",
    "run_estimation_error",
    "sample_controlled_dgp",
]
