"""Maximum-likelihood training for the fixed-state NB baseline."""

from __future__ import annotations

from math import cos, pi

import torch

from dat_study.runtime import cpu_state, device_for, prepare_fit
from dat_study.tabular import PsiFeatures

from .model import (
    NegativeBinomialMLP,
    demand_counts,
    distribution_quantiles,
    moment_initialization,
    negative_log_likelihood,
)


def _new_model(data, config):
    unit = float(config["nb"]["demand_unit"])
    counts = demand_counts(data.daily_split("train").D.to_numpy(float), unit)
    initial_mean, initial_dispersion = moment_initialization(counts)
    return NegativeBinomialMLP(
        int(config["nb"]["input_dimension"]), config, initial_mean, initial_dispersion
    ).to(device_for(config))


@torch.no_grad()
def predict(model, features, config):
    model.eval()
    device = device_for(config)
    mean, dispersion = model(torch.as_tensor(features, dtype=torch.float32, device=device))
    return distribution_quantiles(
        mean.detach().cpu().numpy(),
        float(dispersion.detach().cpu()),
        config["taus"],
        float(config["nb"]["demand_unit"]),
    )


def fit_predict(data, config, recipe=None):
    training, evaluation, _validation, epochs = prepare_fit(data, config, recipe)
    features = PsiFeatures().fit(data)
    train_x = features.transform(data, training.daily)
    evaluation_x = features.transform(data, evaluation.daily)
    unit = float(config["nb"]["demand_unit"])
    train_counts = demand_counts(training.daily.D.to_numpy(float), unit)
    model = _new_model(data, config)
    settings = config["training"]
    decay_parameters, no_decay_parameters = [], []
    for parameter in model.parameters():
        (decay_parameters if parameter.ndim > 1 else no_decay_parameters).append(parameter)
    optimizer = torch.optim.AdamW(
        [
            {"params": decay_parameters, "weight_decay": float(settings["weight_decay"])},
            {"params": no_decay_parameters, "weight_decay": 0.0},
        ],
        lr=float(settings["learning_rate"]),
    )
    maximum_steps = settings.get("max_steps")
    maximum_steps = int(maximum_steps) if maximum_steps is not None else None
    batch_size = int(settings["batch_size"])
    peak_lr = float(settings["learning_rate"])
    minimum_lr = float(settings.get("minimum_lr", peak_lr))
    warmup_steps = min(int(settings.get("warmup_steps", 0)), maximum_steps or 0)
    warmup_start = float(settings.get("warmup_start_lr", peak_lr))

    def learning_rate(step):
        if maximum_steps is None:
            return peak_lr
        if warmup_steps and step < warmup_steps:
            return warmup_start + (peak_lr - warmup_start) * step / warmup_steps
        denominator = max(1, maximum_steps - warmup_steps - 1)
        progress = min(1.0, max(0.0, (step - warmup_steps) / denominator))
        return minimum_lr + 0.5 * (peak_lr - minimum_lr) * (1.0 + cos(pi * progress))

    device = device_for(config)
    x = torch.as_tensor(train_x, dtype=torch.float32, device=device)
    z = torch.as_tensor(train_counts, dtype=torch.float32, device=device)
    steps, history = 0, []
    for epoch in range(int(epochs)):
        generator = torch.Generator().manual_seed(int(config["seed"]) + epoch)
        permutation = torch.randperm(len(x), generator=generator)
        epoch_loss, epoch_rows = 0.0, 0
        model.train()
        for start in range(0, len(x), batch_size):
            if maximum_steps is not None and steps >= maximum_steps:
                break
            indices = permutation[start : start + batch_size].to(device)
            for group in optimizer.param_groups:
                group["lr"] = learning_rate(steps)
            optimizer.zero_grad(set_to_none=True)
            mean, dispersion = model(x[indices])
            loss = negative_log_likelihood(mean, dispersion, z[indices])
            if not torch.isfinite(loss):
                raise RuntimeError("Nonfinite NB likelihood")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), float(settings["gradient_clip"]))
            optimizer.step()
            rows = len(indices)
            epoch_loss += float(loss.detach()) * rows
            epoch_rows += rows
            steps += 1
        history.append(
            {
                "epoch": epoch + 1,
                "training_nll": epoch_loss / max(1, epoch_rows),
                "optimizer_steps": steps,
                "learning_rate": learning_rate(max(0, steps - 1)),
            }
        )
        if maximum_steps is not None and steps >= maximum_steps:
            break
    if maximum_steps is not None and steps != maximum_steps:
        raise RuntimeError(f"NB produced {steps} optimizer steps; expected {maximum_steps}")
    with torch.no_grad():
        _, fitted_dispersion = model(x[:1])
    prediction = predict(model, evaluation_x, config)
    result = {
        "epochs": len(history),
        "optimizer_steps": steps,
        "history": history,
        "distribution": "negative_binomial_nb2",
        "demand_unit": unit,
        "dispersion": float(fitted_dispersion.detach().cpu()),
    }
    artifact = {
        "model_state": cpu_state(model),
        "distribution": "negative_binomial_nb2",
        "demand_unit": unit,
        "input_dimension": int(config["nb"]["input_dimension"]),
        "inventory_enters_model": False,
        "dispersion": float(fitted_dispersion.detach().cpu()),
    }
    return prediction, result, artifact
