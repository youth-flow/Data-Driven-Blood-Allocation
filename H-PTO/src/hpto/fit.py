"""Staged maximum-likelihood estimation for H-PTO."""

from __future__ import annotations

from copy import deepcopy
import math

import numpy as np
import torch
from torch.nn import functional as F

from .artifact import HPTOMLEFit
from .likelihood import marginal_log_likelihood
from .model import HierarchicalHurdleNB


def _torch_data(data, device):
    return (
        torch.as_tensor(data.features, dtype=torch.float64, device=device),
        torch.as_tensor(data.day_index, dtype=torch.long, device=device),
        torch.as_tensor(data.positive, dtype=torch.bool, device=device),
        torch.as_tensor(data.shifted_counts, dtype=torch.float64, device=device),
        data.n_days,
    )


def _moment_starts(data):
    positive_rate = float(data.positive.mean())
    counts = data.shifted_counts[data.positive]
    mean = max(float(counts.mean()), 1e-3)
    variance = float(counts.var(ddof=1)) if len(counts) > 1 else mean
    dispersion = mean * mean / max(variance - mean, mean * 1e-3)
    return positive_rate, mean, max(dispersion, 1e-3)


def _lbfgs(parameters, closure, max_iter):
    optimizer = torch.optim.LBFGS(
        list(parameters),
        lr=1.0,
        max_iter=int(max_iter),
        tolerance_grad=1e-9,
        tolerance_change=1e-12,
        line_search_fn="strong_wolfe",
    )

    def wrapped():
        optimizer.zero_grad(set_to_none=True)
        loss = closure()
        if not torch.isfinite(loss):
            raise RuntimeError("Nonfinite H-PTO initialization likelihood")
        loss.backward()
        return loss

    optimizer.step(wrapped)


def _initialize_fixed_effects(model, tensors, fixed_steps):
    features, _, positive, shifted_counts, _ = tensors

    def hurdle_loss():
        logits = model.hurdle(features).squeeze(-1)
        return F.binary_cross_entropy_with_logits(logits, positive.to(features.dtype))

    _lbfgs(model.hurdle.parameters(), hurdle_loss, fixed_steps)
    positive_index = torch.nonzero(positive, as_tuple=False).squeeze(-1)

    def amount_loss():
        log_mean = model.amount(features[positive_index]).squeeze(-1)
        dispersion = F.softplus(model.raw_dispersion) + model.minimum_parameter
        count = shifted_counts[positive_index]
        log_r = torch.log(dispersion)
        log_denominator = torch.logaddexp(log_mean, log_r)
        log_probability = (
            torch.lgamma(count + dispersion)
            - torch.lgamma(dispersion)
            - torch.lgamma(count + 1.0)
            + dispersion * (log_r - log_denominator)
            + count * (log_mean - log_denominator)
        )
        return -log_probability.mean()

    _lbfgs([*model.amount.parameters(), model.raw_dispersion], amount_loss, fixed_steps)


def fit_hpto(
    data,
    *,
    nodes=11,
    validation_nodes=15,
    fixed_steps=75,
    adam_steps=250,
    adam_learning_rate=0.02,
    lbfgs_steps=100,
    gradient_tolerance=1e-4,
    quadrature_tolerance_per_day=1e-4,
    seed=20261201,
    device=None,
):
    """Fit one deterministic H-PTO MLE from a staged, data-driven start."""

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))
    tensors = _torch_data(data, device)
    positive_rate, count_mean, dispersion = _moment_starts(data)
    model = HierarchicalHurdleNB(
        data.input_dim,
        initial_positive_rate=positive_rate,
        initial_count_mean=count_mean,
        initial_dispersion=dispersion,
    ).to(device=device, dtype=torch.float64)
    _initialize_fixed_effects(model, tensors, fixed_steps)
    initial_state = deepcopy(model.state_dict())

    def objective():
        return -marginal_log_likelihood(model, tensors, nodes=nodes) / data.n_observations

    optimizer = torch.optim.Adam(model.parameters(), lr=float(adam_learning_rate))
    history = []
    best_loss, best_state = math.inf, None
    for step in range(int(adam_steps)):
        optimizer.zero_grad(set_to_none=True)
        loss = objective()
        if not torch.isfinite(loss):
            model.load_state_dict(initial_state)
            raise RuntimeError("Nonfinite H-PTO marginal likelihood")
        # Keep the objective value and state from exactly the same point in
        # parameter space.  Saving after ``optimizer.step`` would associate a
        # pre-update loss with a post-update state and could restore a model
        # that was never actually the best evaluated iterate.
        value = float(loss.detach())
        if value < best_loss:
            best_loss, best_state = value, deepcopy(model.state_dict())
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 100.0)
        optimizer.step()
        if step == 0 or (step + 1) % 25 == 0 or step + 1 == int(adam_steps):
            history.append({"step": step + 1, "mean_nll": value})
    # The final Adam update has not yet served as the starting point of a
    # subsequent iteration, so evaluate it once before restoring the best.
    with torch.no_grad():
        final_adam_loss = float(objective())
    if np.isfinite(final_adam_loss) and final_adam_loss < best_loss:
        best_loss, best_state = final_adam_loss, deepcopy(model.state_dict())
    if best_state is not None:
        model.load_state_dict(best_state)

    pre_lbfgs_state = deepcopy(model.state_dict())
    pre_lbfgs_loss = float(objective().detach())
    lbfgs = torch.optim.LBFGS(
        model.parameters(),
        lr=1.0,
        max_iter=int(lbfgs_steps),
        tolerance_grad=1e-9,
        tolerance_change=1e-12,
        line_search_fn="strong_wolfe",
    )

    def joint_closure():
        lbfgs.zero_grad(set_to_none=True)
        loss = objective()
        if not torch.isfinite(loss):
            raise RuntimeError("Nonfinite H-PTO joint likelihood")
        loss.backward()
        return loss

    lbfgs.step(joint_closure)
    post_lbfgs_loss = float(objective().detach())
    lbfgs_accepted = bool(
        np.isfinite(post_lbfgs_loss) and post_lbfgs_loss <= pre_lbfgs_loss + 1e-10
    )
    if not lbfgs_accepted:
        model.load_state_dict(pre_lbfgs_state)
    model.zero_grad(set_to_none=True)
    final_loss = objective()
    final_loss.backward()
    gradient_inf = max(float(parameter.grad.detach().abs().max()) for parameter in model.parameters())
    with torch.no_grad():
        log_likelihood = float(marginal_log_likelihood(model, tensors, nodes=nodes).cpu())
        validation_log_likelihood = float(
            marginal_log_likelihood(model, tensors, nodes=validation_nodes).cpu()
        )
        dispersion, sigma_hurdle, sigma_amount, correlation = model.distribution_parameters()
    quadrature_error = abs(validation_log_likelihood - log_likelihood) / data.n_days
    diagnostics = {
        "log_likelihood": log_likelihood,
        "validation_log_likelihood": validation_log_likelihood,
        "mean_nll": float(final_loss.detach()),
        "gradient_inf": gradient_inf,
        "quadrature_error_per_day": quadrature_error,
        "objective_normalization": "per_observation",
        "pre_lbfgs_mean_nll": pre_lbfgs_loss,
        "post_lbfgs_mean_nll": post_lbfgs_loss if np.isfinite(post_lbfgs_loss) else None,
        "lbfgs_accepted": lbfgs_accepted,
        "converged": bool(
            np.isfinite(log_likelihood)
            and gradient_inf <= float(gradient_tolerance)
            and quadrature_error <= float(quadrature_tolerance_per_day)
        ),
        "nodes": int(nodes),
        "validation_nodes": int(validation_nodes),
        "n_observations": data.n_observations,
        "n_positive": data.n_positive,
        "n_days": data.n_days,
        "input_dim": data.input_dim,
        "dispersion": float(dispersion.cpu()),
        "sigma_hurdle": float(sigma_hurdle.cpu()),
        "sigma_amount": float(sigma_amount.cpu()),
        "correlation": float(correlation.cpu()),
        "history": history,
    }
    return HPTOMLEFit.from_model(
        model,
        diagnostics,
        data.feature_names,
        data.demand_unit,
        data.feature_center,
        data.feature_scale,
        data.provenance,
    )
