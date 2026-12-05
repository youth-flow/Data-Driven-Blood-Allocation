"""Composition of the empirical marginal, frozen experts and fitted gate."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np

from .experts import PredictiveExpert
from .gate import ConstantGateFit, fit_constant_softmax_gate
from .marginal import FeatureBatch, HierarchicalEmpiricalMarginal


@dataclass(frozen=True)
class GeneratedSample:
    features: FeatureBatch
    demand: np.ndarray
    expert_index: np.ndarray

    def save(self, path: str | Path) -> Path:
        destination = Path(path)
        if destination.exists():
            raise FileExistsError(f"Refusing to overwrite {destination}")
        destination.parent.mkdir(parents=True, exist_ok=True)
        with destination.open("wb") as handle:
            np.savez_compressed(
                handle,
                day=self.features.day,
                summaries=self.features.summaries,
                aggregate=self.features.aggregate,
                patients=self.features.patients,
                mask=self.features.mask,
                demand=self.demand,
                expert_index=self.expert_index,
            )
        return destination


def _validate_experts(experts: Sequence[PredictiveExpert], labels: tuple[str, ...]) -> tuple[PredictiveExpert, ...]:
    result = tuple(experts)
    names = tuple(str(expert.name) for expert in result)
    if names != labels or len({str(expert.fingerprint) for expert in result}) != len(result):
        raise ValueError("Frozen experts must align with gate labels and have unique fingerprints")
    return result


def fit_gate_from_training_data(
    experts: Sequence[PredictiveExpert],
    features: FeatureBatch,
    demand,
) -> ConstantGateFit:
    target = np.asarray(demand, dtype=np.float64).reshape(-1)
    if len(target) != len(features.day):
        raise ValueError("Training demand and features are misaligned")
    labels = tuple(str(expert.name) for expert in experts)
    log_densities = np.column_stack([expert.log_density(features, target) for expert in experts])
    return fit_constant_softmax_gate(log_densities, labels)


class ECMoPEDGP:
    def __init__(
        self,
        marginal: HierarchicalEmpiricalMarginal,
        experts: Sequence[PredictiveExpert],
        gate: ConstantGateFit,
    ) -> None:
        self.marginal = marginal
        self.gate = gate
        self.experts = _validate_experts(experts, gate.labels)

    def sample(self, days: int, seed: int) -> GeneratedSample:
        rng = np.random.default_rng(int(seed))
        features = self.marginal.sample(int(days), rng)
        expert_index = rng.choice(len(self.experts), size=int(days), p=self.gate.weights)
        demand = np.empty(int(days), dtype=np.float64)
        for index, expert in enumerate(self.experts):
            selected = np.flatnonzero(expert_index == index)
            if len(selected):
                demand[selected] = expert.sample(features.take(selected), rng)
        if not np.isfinite(demand).all() or (demand < 0).any():
            raise RuntimeError("EC-MoPE generated invalid demand")
        return GeneratedSample(features, demand, expert_index.astype(np.int8))


__all__ = ["ECMoPEDGP", "GeneratedSample", "fit_gate_from_training_data"]
