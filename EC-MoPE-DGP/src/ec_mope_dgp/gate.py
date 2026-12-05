"""Maximum-likelihood constant Softmax gate for frozen experts."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp


DEFAULT_EXPERTS = ("L-PTO", "NN-PTO", "Set-PTO")


def _log_densities(value) -> np.ndarray:
    result = np.asarray(value, dtype=np.float64)
    if result.ndim != 2 or result.shape[0] < 1 or result.shape[1] < 2:
        raise ValueError("log_densities must be a nonempty days-by-experts matrix")
    if not np.isfinite(result).all():
        raise ValueError("log_densities must be finite")
    return result


def _weights(logits: np.ndarray) -> np.ndarray:
    augmented = np.r_[np.asarray(logits, dtype=np.float64), 0.0]
    shifted = augmented - augmented.max()
    weights = np.exp(shifted)
    return weights / weights.sum()


@dataclass(frozen=True)
class ConstantGateFit:
    """Identified gate with the last expert fixed as the zero-logit reference."""

    labels: tuple[str, ...]
    weights: np.ndarray
    logits: np.ndarray
    mean_negative_log_likelihood: float
    observations: int
    converged: bool

    def __post_init__(self) -> None:
        labels = tuple(map(str, self.labels))
        weights = np.asarray(self.weights, dtype=np.float64)
        logits = np.asarray(self.logits, dtype=np.float64)
        if len(labels) < 2 or len(set(labels)) != len(labels):
            raise ValueError("Gate labels must be unique")
        if weights.shape != (len(labels),) or logits.shape != (len(labels) - 1,):
            raise ValueError("Gate parameter dimensions are inconsistent")
        if not np.isfinite(weights).all() or (weights < 0).any() or not np.isclose(weights.sum(), 1.0):
            raise ValueError("Gate weights must lie on the probability simplex")
        object.__setattr__(self, "labels", labels)
        object.__setattr__(self, "weights", weights)
        object.__setattr__(self, "logits", logits)

    @property
    def free_parameters(self) -> int:
        return len(self.labels) - 1

    def to_dict(self) -> dict:
        return {
            "protocol": "constant_softmax_gate_v1",
            "labels": list(self.labels),
            "reference_expert": self.labels[-1],
            "weights": self.weights.tolist(),
            "logits": self.logits.tolist(),
            "free_parameters": self.free_parameters,
            "observations": int(self.observations),
            "mean_negative_log_likelihood": float(self.mean_negative_log_likelihood),
            "converged": bool(self.converged),
        }


def fit_constant_softmax_gate(
    log_densities,
    labels: Sequence[str] = DEFAULT_EXPERTS,
) -> ConstantGateFit:
    """Fit only the gate; expert densities are treated as fixed inputs."""

    values = _log_densities(log_densities)
    names = tuple(map(str, labels))
    if len(names) != values.shape[1] or len(set(names)) != len(names):
        raise ValueError("labels must identify every expert exactly once")

    def objective_gradient(logits):
        weights = _weights(logits)
        log_weights = np.log(weights)
        log_joint = values + log_weights[None, :]
        log_normalizer = logsumexp(log_joint, axis=1)
        responsibilities = np.exp(log_joint - log_normalizer[:, None])
        objective = -float(log_normalizer.mean())
        gradient = weights[:-1] - responsibilities[:, :-1].mean(axis=0)
        return objective, gradient

    result = minimize(
        lambda logits: objective_gradient(logits),
        np.zeros(values.shape[1] - 1, dtype=np.float64),
        method="L-BFGS-B",
        jac=True,
        options={"ftol": 1e-13, "gtol": 1e-10, "maxiter": 1000},
    )
    objective, gradient = objective_gradient(result.x)
    converged = bool(result.success or np.linalg.norm(gradient, ord=np.inf) <= 1e-8)
    if not converged or not np.isfinite(objective):
        raise RuntimeError("Constant Softmax gate MLE did not converge")
    return ConstantGateFit(
        labels=names,
        weights=_weights(result.x),
        logits=np.asarray(result.x, dtype=np.float64),
        mean_negative_log_likelihood=objective,
        observations=len(values),
        converged=True,
    )


def equal_weight_gate(labels: Sequence[str] = DEFAULT_EXPERTS) -> ConstantGateFit:
    names = tuple(map(str, labels))
    if len(names) < 2 or len(set(names)) != len(names):
        raise ValueError("labels must contain at least two unique experts")
    return ConstantGateFit(
        labels=names,
        weights=np.full(len(names), 1.0 / len(names)),
        logits=np.zeros(len(names) - 1),
        mean_negative_log_likelihood=np.nan,
        observations=0,
        converged=True,
    )


__all__ = ["ConstantGateFit", "DEFAULT_EXPERTS", "equal_weight_gate", "fit_constant_softmax_gate"]
