"""One decision and evaluation contract for every method."""

import numpy as np


def higher_quantile(values, tau):
    return float(np.quantile(np.asarray(values, float), tau, method="higher"))


def decision(quantile, inventory, target):
    return np.maximum(np.asarray(quantile) + target - np.asarray(inventory), 0.0)


def cost(quantile, demand, inventory, tau, target):
    ending_deviation = inventory + decision(quantile, inventory, target) - demand - target
    return tau * np.maximum(-ending_deviation, 0) + (1 - tau) * np.maximum(ending_deviation, 0)


def daily_decision_metrics(quantile, demand, inventory, tau, target, saa_quantile=None):
    """Return paired day-level quantities used by all real-data summaries."""
    p, d, inv = (np.asarray(value, dtype=float).reshape(-1) for value in (quantile, demand, inventory))
    if not (p.shape == d.shape == inv.shape) or not len(d):
        raise ValueError("Daily metric arrays must be nonempty and aligned")
    if not all(np.isfinite(value).all() for value in (p, d, inv)) or (p < 0).any() or (d < 0).any():
        raise ValueError("Daily metrics require finite nonnegative demand and predictions")
    allocation = decision(p, inv, target)
    ending = inv + allocation - d
    residual = d - p
    result = {
        "MeanCost": cost(p, d, inv, tau, target),
        "Coverage": (d <= p).astype(float),
        "SL": (ending >= target).astype(float),
        "Pinball": np.maximum(tau * residual, (tau - 1) * residual),
        "Allocation": allocation,
    }
    if saa_quantile is not None:
        result["SAA_Cost"] = cost(float(saa_quantile), d, inv, tau, target)
    return result


def circular_moving_block_indices(n_days, block_days, replicates, seed):
    """Draw circular moving-block samples while preserving paired method days."""
    n_days, block_days, replicates = int(n_days), int(block_days), int(replicates)
    if n_days <= 0 or block_days <= 0 or block_days > n_days or replicates <= 0:
        raise ValueError("Invalid moving-block bootstrap dimensions")
    rng = np.random.default_rng(int(seed))
    blocks = (n_days + block_days - 1) // block_days
    starts = rng.integers(0, n_days, size=(replicates, blocks))
    offsets = np.arange(block_days)
    return ((starts[..., None] + offsets) % n_days).reshape(replicates, -1)[:, :n_days]


def paired_moving_block_bootstrap(
    predictions,
    reference,
    demand,
    inventory,
    training_demand,
    tau,
    target,
    *,
    replicates=2000,
    block_days=7,
    seed=20261130,
):
    """Paired real-data inference for cost and both service rates.

    Every method is resampled with the same calendar-day indices.  Differences
    are candidate minus reference, except P_vs_SAA where larger is better by
    definition.  The conditional-oracle P is deliberately absent because it is
    not identified in the real 2020 test set.
    """
    if reference not in predictions:
        raise ValueError("Bootstrap reference is missing")
    arrays = {}
    for name, value in predictions.items():
        array = np.asarray(value, float)
        if array.ndim == 1:
            array = array[None, :]
        if array.ndim != 2:
            raise ValueError("Each method must supply days or seed-by-day predictions")
        arrays[name] = array
    lengths = {value.shape[1] for value in arrays.values()}
    d, inv = np.asarray(demand, float).reshape(-1), np.asarray(inventory, float).reshape(-1)
    if lengths != {len(d)} or inv.shape != d.shape:
        raise ValueError("All predictions must align to the same test days")
    saa = higher_quantile(training_demand, tau)
    daily = {}
    for name, values in arrays.items():
        seed_metrics = [daily_decision_metrics(value, d, inv, tau, target, saa) for value in values]
        daily[name] = {
            metric: np.mean(np.vstack([row[metric] for row in seed_metrics]), axis=0) for metric in seed_metrics[0]
        }
    indices = circular_moving_block_indices(len(d), block_days, replicates, seed)
    rows = []
    for candidate in arrays:
        if candidate == reference:
            continue
        for metric in ("MeanCost", "Coverage", "SL", "Pinball"):
            paired = daily[candidate][metric] - daily[reference][metric]
            draws = paired[indices].mean(axis=1)
            estimate = float(paired.mean())
            rows.append(_bootstrap_row(candidate, reference, metric, estimate, draws, block_days))
        reference_cost = daily[reference]["MeanCost"]
        candidate_cost = daily[candidate]["MeanCost"]
        baseline_cost = daily[candidate]["SAA_Cost"]
        denominator = baseline_cost[indices].mean(axis=1)
        if np.any(denominator <= 0):
            raise ValueError("SAA bootstrap cost must be positive")
        draws = (reference_cost[indices].mean(axis=1) - candidate_cost[indices].mean(axis=1)) / denominator
        estimate = float((reference_cost.mean() - candidate_cost.mean()) / baseline_cost.mean())
        rows.append(_bootstrap_row(candidate, reference, "P_vs_SAA", estimate, draws, block_days))
    return holm_adjust(rows)


def _bootstrap_row(candidate, reference, metric, estimate, draws, block_days):
    draws = np.asarray(draws, float)
    left, right = np.quantile(draws, [0.025, 0.975])
    below = (np.count_nonzero(draws <= 0) + 1) / (len(draws) + 1)
    above = (np.count_nonzero(draws >= 0) + 1) / (len(draws) + 1)
    return {
        "candidate": candidate,
        "reference": reference,
        "metric": metric,
        "difference": float(estimate),
        "better_if": "negative" if metric in {"MeanCost", "Pinball"} else "positive",
        "bootstrap_se": float(draws.std(ddof=1)),
        "ci_2.5": float(left),
        "ci_97.5": float(right),
        "p_value": float(min(1.0, 2 * min(below, above))),
        "block_days": int(block_days),
        "replicates": int(len(draws)),
    }


def holm_adjust(rows):
    """Add Holm-adjusted p-values within each reported metric family."""
    result = [dict(row) for row in rows]
    for metric in {row["metric"] for row in result}:
        positions = [i for i, row in enumerate(result) if row["metric"] == metric]
        ordered = sorted(positions, key=lambda i: result[i]["p_value"])
        running = 0.0
        count = len(ordered)
        for rank, position in enumerate(ordered):
            adjusted = min(1.0, (count - rank) * result[position]["p_value"])
            running = max(running, adjusted)
            result[position]["p_value_holm"] = float(running)
    return result


def evaluate(predictions, demand, inventory, training_demand, taus, targets):
    p, d, inventory = (np.asarray(v, dtype=float) for v in (predictions, demand, inventory))
    if p.shape != (len(d), len(taus)) or inventory.shape != d.shape or not len(d):
        raise ValueError("Invalid daily evaluation dimensions")
    if not all(np.isfinite(v).all() for v in (p, d, inventory)) or (p < 0).any() or (d < 0).any():
        raise ValueError("Evaluation requires finite nonnegative demand and quantiles")
    crossing_share = float((np.diff(p, axis=1) < -1e-5).any(axis=1).mean()) if len(taus) > 1 else 0.0
    saa = np.array([higher_quantile(training_demand, t) for t in taus])
    rows = []
    for k, tau in enumerate(taus):
        residual = d - p[:, k]
        pinball = np.maximum(tau * residual, (tau - 1) * residual).mean()
        for target in targets:
            baseline = cost(saa[k], d, inventory, tau, target).mean()
            value = cost(p[:, k], d, inventory, tau, target).mean()
            allocation = decision(p[:, k], inventory, target)
            ending = inventory + allocation - d
            saa_allocation = decision(saa[k], inventory, target)
            saa_ending = inventory + saa_allocation - d
            rows.append(
                {
                    "tau": float(tau),
                    "target": float(target),
                    "days": len(d),
                    "n_test": len(d),
                    "MeanCost": float(value),
                    "SL_G": float((ending >= target).mean()),
                    "saa_MeanCost": float(baseline),
                    "saa_SL_G": float((saa_ending >= target).mean()),
                    "P": float(1 - value / baseline) if baseline > 0 else None,
                    "P_defined": bool(baseline > 0),
                    "pinball": float(pinball),
                    "coverage": float((d <= p[:, k]).mean()),
                    "crossing_share": crossing_share,
                    "mean_q": float(allocation.mean()),
                    "binding_share": float((allocation == 0).mean()),
                }
            )
    return rows


def selection_score(rows):
    valid = [r["P"] for r in rows if r["P_defined"]]
    if not valid:
        raise ValueError("Every SAA reference cost is zero; cannot select by P")
    return float(np.mean(valid))


def evaluate_allocations(allocations, demand, inventory, training_demand, taus, targets):
    """Evaluate observed actions directly; they are not demand quantile forecasts."""
    q, d, inventory = (np.asarray(v, float) for v in (allocations, demand, inventory))
    if q.shape != (len(d), len(taus)) or inventory.shape != d.shape or not len(d):
        raise ValueError("Invalid allocation evaluation dimensions")
    if not all(np.isfinite(v).all() for v in (q, d, inventory)) or (q < 0).any() or (d < 0).any():
        raise ValueError("Invalid observed allocation or demand")
    rows = []
    for j, tau in enumerate(taus):
        reference = higher_quantile(training_demand, tau)
        for target in targets:
            deviation = inventory + q[:, j] - d - target
            value = float((tau * np.maximum(-deviation, 0) + (1 - tau) * np.maximum(deviation, 0)).mean())
            baseline = float(cost(reference, d, inventory, tau, target).mean())
            ending = inventory + q[:, j] - d
            rows.append(
                {
                    "tau": float(tau),
                    "target": float(target),
                    "days": len(d),
                    "n_test": len(d),
                    "MeanCost": value,
                    "SL_G": float((ending >= target).mean()),
                    "saa_MeanCost": baseline,
                    "P": 1 - value / baseline if baseline > 0 else None,
                    "P_defined": baseline > 0,
                    "pinball": None,
                    "coverage": None,
                    "mean_q": float(q[:, j].mean()),
                    "binding_share": float((q[:, j] == 0).mean()),
                    "output_kind": "allocation",
                }
            )
    return rows
