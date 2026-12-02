"""Maximum-likelihood weights for three fixed predictive densities."""

from __future__ import annotations

import math

import numpy as np
import torch
from scipy.special import logsumexp


DEFAULT_LABELS = ("L-PTO", "NN-PTO", "Set-PTO")


def validate_log_densities(log_densities) -> np.ndarray:
    """Return a validated ``days x 3`` matrix, allowing structural ``-inf``."""

    values = np.asarray(log_densities, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] != 3 or not len(values):
        raise ValueError("Mixture MLE requires a nonempty days-by-three log-density matrix")
    if np.isnan(values).any() or np.isposinf(values).any() or not np.isfinite(values).any(axis=1).all():
        raise ValueError("Every day must have at least one finite component log-density")
    return values


def family_logmeanexp(seed_log_densities, axis=0) -> np.ndarray:
    """Average predictive densities across seeds while remaining in log space."""

    values = np.asarray(seed_log_densities, dtype=np.float64)
    if values.ndim < 1 or values.shape[axis] <= 0 or np.isnan(values).any() or np.isposinf(values).any():
        raise ValueError("Seed log densities must be nonempty and contain no NaN or +inf")
    return logsumexp(values, axis=axis) - math.log(values.shape[axis])


def _scaled_densities(log_densities) -> tuple[np.ndarray, np.ndarray]:
    values = validate_log_densities(log_densities)
    shift = np.max(values, axis=1)
    return shift, np.exp(values - shift[:, None])


def _weights_from_direct(parameters) -> np.ndarray:
    u, v = np.asarray(parameters, dtype=np.float64)
    return np.array([u, v, 1.0 - u - v], dtype=np.float64)


def _weights_from_logits(logits) -> np.ndarray:
    augmented = np.array([float(logits[0]), float(logits[1]), 0.0], dtype=np.float64)
    augmented -= augmented.max()
    weights = np.exp(augmented)
    return weights / weights.sum()


def mean_negative_log_likelihood(weights, log_densities) -> float:
    """Return the mean negative log likelihood of one probability mixture."""

    values = validate_log_densities(log_densities)
    weights = np.asarray(weights, dtype=np.float64).reshape(-1)
    if weights.shape != (3,) or not np.isfinite(weights).all() or (weights < 0).any():
        raise ValueError("Mixture weights must be three finite nonnegative values")
    if not np.isclose(weights.sum(), 1.0, rtol=0.0, atol=1e-10):
        raise ValueError("Mixture weights must sum to one")
    log_weights = np.full(3, -np.inf, dtype=np.float64)
    positive = weights > 0
    log_weights[positive] = np.log(weights[positive])
    mixture = logsumexp(values + log_weights[None, :], axis=1)
    return -float(mixture.mean()) if np.isfinite(mixture).all() else math.inf


def _direct_objective_gradient(parameters, log_densities) -> tuple[float, np.ndarray]:
    shift, scaled = _scaled_densities(log_densities)
    weights = _weights_from_direct(parameters)
    if (weights < 0).any() or not np.isfinite(weights).all():
        return math.inf, np.zeros(2, dtype=np.float64)
    denominator = scaled @ weights
    if (denominator <= 0).any() or not np.isfinite(denominator).all():
        return math.inf, np.zeros(2, dtype=np.float64)
    objective = -float(np.mean(shift + np.log(denominator)))
    gradient = -np.mean(
        np.column_stack(
            [
                (scaled[:, 0] - scaled[:, 2]) / denominator,
                (scaled[:, 1] - scaled[:, 2]) / denominator,
            ]
        ),
        axis=0,
    )
    return objective, gradient


def _softmax_objective_gradient(logits, log_densities) -> tuple[float, np.ndarray]:
    values = validate_log_densities(log_densities)
    weights = _weights_from_logits(logits)
    log_joint = values + np.log(weights)[None, :]
    log_mixture = logsumexp(log_joint, axis=1)
    responsibilities = np.exp(log_joint - log_mixture[:, None])
    objective = -float(log_mixture.mean())
    gradient = weights[:2] - responsibilities[:, :2].mean(axis=0)
    return objective, gradient


def _weight_diagnostics(weights, log_densities, *, tolerance=1e-8) -> dict:
    weights = np.asarray(weights, dtype=np.float64)
    _shift, scaled = _scaled_densities(log_densities)
    denominator = scaled @ weights
    scores = np.mean(scaled / denominator[:, None], axis=0)
    active = weights > float(tolerance)
    active_error = float(np.max(np.abs(scores[active] - 1.0))) if active.any() else math.inf
    inactive_violation = (
        float(np.max(np.maximum(scores[~active] - 1.0, 0.0))) if (~active).any() else 0.0
    )
    positive = weights > 0
    entropy = -float(np.sum(weights[positive] * np.log(weights[positive])))
    return {
        "boundary": bool((weights <= float(tolerance)).any()),
        "entropy": entropy,
        "effective_components": float(math.exp(entropy)),
        "kkt_scores": scores.tolist(),
        "max_active_score_error": active_error,
        "max_inactive_kkt_violation": inactive_violation,
    }


def _result(parameterization, weights, objective, log_densities, **extra) -> dict:
    values = validate_log_densities(log_densities)
    return {
        "parameterization": parameterization,
        "weights": np.asarray(weights, dtype=np.float64).tolist(),
        "mean_log_likelihood": -float(objective),
        "total_log_likelihood": -float(objective) * len(values),
        "mean_negative_log_likelihood": float(objective),
        **_weight_diagnostics(weights, values),
        **extra,
    }


def fit_direct_simplex(log_densities) -> dict:
    """Fit weights directly on the simplex by the finite-mixture EM updates."""

    values = validate_log_densities(log_densities)
    weights = np.full(3, 1.0 / 3.0, dtype=np.float64)
    converged = False
    iterations = 0
    for iterations in range(1, 100_001):
        log_weights = np.full(3, -np.inf, dtype=np.float64)
        positive = weights > 0
        log_weights[positive] = np.log(weights[positive])
        log_joint = values + log_weights[None, :]
        responsibilities = np.exp(log_joint - logsumexp(log_joint, axis=1)[:, None])
        updated = responsibilities.mean(axis=0)
        if np.max(np.abs(updated - weights)) <= 1e-14:
            weights = updated
            converged = True
            break
        weights = updated
    if not converged:
        raise RuntimeError("Direct-simplex EM did not converge")
    weights[weights < 1e-12] = 0.0
    weights /= weights.sum()
    objective = mean_negative_log_likelihood(weights, values)
    active = np.flatnonzero(weights > 0)
    source = "interior" if len(active) == 3 else "edge_" + "_".join(map(str, active))
    return _result(
        "direct_simplex",
        weights,
        objective,
        values,
        optimizer="expectation_maximization",
        optimizer_success=True,
        optimizer_message="EM converged on the probability simplex",
        optimizer_iterations=int(iterations),
        selected_face=source,
    )


def fit_softmax(log_densities, direct_weights=None) -> dict:
    """Fit two unconstrained logits with PyTorch L-BFGS."""

    values = validate_log_densities(log_densities)
    starts = [np.zeros(2, dtype=np.float64)]
    if direct_weights is not None:
        weights = np.asarray(direct_weights, dtype=np.float64)
        if weights.shape != (3,) or (weights < 0).any() or not np.isclose(weights.sum(), 1.0):
            raise ValueError("Direct weights are invalid")
        clipped = np.maximum(weights, 1e-12)
        clipped /= clipped.sum()
        starts.append(np.log(clipped[:2] / clipped[2]))
    tensor = torch.as_tensor(values, dtype=torch.float64)
    candidates = []
    for start in starts:
        logits = torch.tensor(np.clip(start, -40.0, 40.0), dtype=torch.float64, requires_grad=True)
        optimizer = torch.optim.LBFGS(
            [logits],
            lr=1.0,
            max_iter=1000,
            tolerance_grad=1e-10,
            tolerance_change=1e-15,
            history_size=20,
            line_search_fn="strong_wolfe",
        )
        evaluations = 0

        def closure():
            nonlocal evaluations
            optimizer.zero_grad(set_to_none=True)
            augmented = torch.cat([logits, logits.new_zeros(1)])
            log_weights = torch.log_softmax(augmented, dim=0)
            loss = -torch.logsumexp(tensor + log_weights[None, :], dim=1).mean()
            loss.backward()
            evaluations += 1
            return loss

        optimizer.step(closure)
        with torch.no_grad():
            candidate_logits = logits.detach().cpu().numpy().copy()
        objective, gradient = _softmax_objective_gradient(candidate_logits, values)
        if np.isfinite(objective) and np.isfinite(candidate_logits).all():
            candidates.append((objective, candidate_logits, gradient, evaluations))
    if not candidates:
        raise RuntimeError("Softmax mixture MLE failed")
    objective, logits, gradient, evaluations = min(candidates, key=lambda result: result[0])
    weights = _weights_from_logits(logits)
    return _result(
        "softmax_logits",
        weights,
        float(objective),
        values,
        logits=np.asarray(logits, dtype=np.float64).tolist(),
        optimizer="torch_lbfgs",
        optimizer_success=bool(np.linalg.norm(gradient, ord=np.inf) <= 1e-8),
        optimizer_message="PyTorch L-BFGS completed",
        optimizer_function_evaluations=int(evaluations),
        gradient_inf_norm=float(np.linalg.norm(gradient, ord=np.inf)),
    )


def fit_three_component_mixture(log_densities, labels=DEFAULT_LABELS) -> dict:
    """Fit and compare direct-simplex and softmax parameterizations."""

    values = validate_log_densities(log_densities)
    names = tuple(str(name) for name in labels)
    if len(names) != 3 or len(set(names)) != 3:
        raise ValueError("Exactly three unique labels are required")
    direct = fit_direct_simplex(values)
    softmax = fit_softmax(values, direct["weights"])
    direct_weights = np.asarray(direct["weights"], dtype=np.float64)
    softmax_weights = np.asarray(softmax["weights"], dtype=np.float64)
    likelihood_gap = abs(direct["mean_negative_log_likelihood"] - softmax["mean_negative_log_likelihood"])
    interior = bool((direct_weights > 1e-7).all())
    if interior:
        weights_equivalent = bool(np.max(np.abs(direct_weights - softmax_weights)) <= 1e-6)
    else:
        inactive = direct_weights <= 1e-7
        weights_equivalent = bool((softmax_weights[inactive] < 1e-8).all())
    component_mean_log_likelihood = {
        name: float(np.mean(values[:, index])) for index, name in enumerate(names)
    }
    equal_mean_log_likelihood = -mean_negative_log_likelihood(np.full(3, 1.0 / 3.0), values)
    return {
        "labels": list(names),
        "n_observations": int(len(values)),
        "direct": direct,
        "softmax": softmax,
        "equivalence": {
            "direct_solution_is_interior": interior,
            "max_abs_weight_difference": float(np.max(np.abs(direct_weights - softmax_weights))),
            "mean_nll_difference": float(likelihood_gap),
            "likelihood_equivalent": bool(likelihood_gap <= 1e-10),
            "weights_equivalent": weights_equivalent,
        },
        "component_mean_log_likelihood": component_mean_log_likelihood,
        "equal_weight_mean_log_likelihood": float(equal_mean_log_likelihood),
        "direct_gain_over_equal_weight": float(direct["mean_log_likelihood"] - equal_mean_log_likelihood),
    }


fit_mixture_weights = fit_three_component_mixture


__all__ = [
    "DEFAULT_LABELS",
    "family_logmeanexp",
    "fit_direct_simplex",
    "fit_mixture_weights",
    "fit_softmax",
    "fit_three_component_mixture",
    "mean_negative_log_likelihood",
    "validate_log_densities",
]
