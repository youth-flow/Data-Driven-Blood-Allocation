"""Vectorized two-dimensional Gauss--Hermite marginal likelihood."""

from __future__ import annotations

import math

from scipy.special import roots_hermite
import torch
from torch.nn import functional as F


def gauss_hermite(nodes: int, *, device, dtype=torch.float64):
    nodes = int(nodes)
    if nodes < 3:
        raise ValueError("H-PTO requires at least three Gauss--Hermite nodes")
    # Unlike numpy.polynomial.hermgauss, this does not trigger a duplicate
    # OpenMP runtime abort after PyTorch is loaded in the target environment.
    points, weights = roots_hermite(nodes)
    return (
        torch.as_tensor(points, dtype=dtype, device=device),
        torch.as_tensor(weights, dtype=dtype, device=device),
    )


def _day_sum(values, day_index, n_days):
    result = values.new_zeros((int(n_days), *values.shape[1:]))
    return result.index_add(0, day_index, values)


def marginal_day_log_likelihood(
    model,
    features,
    day_index,
    positive,
    shifted_counts,
    n_days,
    nodes=11,
):
    """Return one integrated log-likelihood contribution per day."""

    base_hurdle, base_amount = model.fixed_predictors(features)
    dispersion, sigma_hurdle, sigma_amount, correlation = model.distribution_parameters()
    points, weights = gauss_hermite(nodes, device=features.device, dtype=features.dtype)
    standard = math.sqrt(2.0) * points
    u = sigma_hurdle * standard
    v = sigma_amount * (
        correlation * standard[:, None]
        + torch.sqrt(
            torch.clamp(1.0 - correlation.square(), min=model.minimum_parameter)
        )
        * standard[None, :]
    )

    hurdle_logits = base_hurdle[:, None] + u[None, :]
    hurdle_rows = torch.where(
        positive[:, None],
        -F.softplus(-hurdle_logits),
        -F.softplus(hurdle_logits),
    )
    hurdle_days = _day_sum(hurdle_rows, day_index, n_days)

    positive_index = torch.nonzero(positive, as_tuple=False).squeeze(-1)
    log_mean = base_amount[positive_index, None, None] + v[None, :, :]
    count = shifted_counts[positive_index, None, None]
    log_r = torch.log(dispersion)
    log_denominator = torch.logaddexp(log_mean, log_r)
    amount_rows = (
        torch.lgamma(count + dispersion)
        - torch.lgamma(dispersion)
        - torch.lgamma(count + 1.0)
        + dispersion * (log_r - log_denominator)
        + count * (log_mean - log_denominator)
    )
    amount_days = _day_sum(amount_rows, day_index[positive_index], n_days)

    log_weights = torch.log(weights)
    node_log_likelihood = (
        hurdle_days[:, :, None]
        + amount_days
        + log_weights[None, :, None]
        + log_weights[None, None, :]
        - math.log(math.pi)
    )
    return torch.logsumexp(node_log_likelihood.flatten(1), dim=1)


def marginal_log_likelihood(model, packed_tensors, nodes=11):
    return marginal_day_log_likelihood(model, *packed_tensors, nodes=nodes).sum()
