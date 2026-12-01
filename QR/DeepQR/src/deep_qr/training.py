"""Fixed-budget training for the 23-dimensional DeepQR baseline."""

from __future__ import annotations

from math import cos, pi

import numpy as np
import torch

from dat_study.runtime import cpu_state, device_for, prepare_fit
from dat_study.tabular import PsiFeatures

from .model import FixedQuantileMLP, quantile_loss


def _initial_quantiles(data, config):
    values = np.quantile(data.daily_split("train").D, config["taus"], method="higher")
    return np.maximum.accumulate(np.maximum(np.asarray(values, dtype=float), 1e-3))


def new_model(data, config):
    return FixedQuantileMLP(23, config, _initial_quantiles(data, config)).to(device_for(config))


@torch.no_grad()
def predict(model, features, config):
    model.eval()
    tensor = torch.as_tensor(features, dtype=torch.float32, device=device_for(config))
    return model(tensor).cpu().numpy()


def _pinball(prediction, demand, taus):
    residual = np.asarray(demand, dtype=float)[:, None] - np.asarray(prediction, dtype=float)
    levels = np.asarray(taus, dtype=float)[None, :]
    return float(np.maximum(levels * residual, (levels - 1.0) * residual).mean())


def fit_predict(data, config, recipe=None):
    training, evaluation, validation, epochs = prepare_fit(data, config, recipe)
    features = PsiFeatures().fit(data)
    train_x = features.transform(data, training.daily)
    evaluation_x = features.transform(data, evaluation.daily)
    validation_x = None if validation is None else features.transform(data, validation.daily)
    model = new_model(data, config)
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
    maximum_steps = int(settings["max_steps"])
    warmup_steps = min(int(settings["warmup_steps"]), maximum_steps)
    peak_lr = float(settings["learning_rate"])
    minimum_lr = float(settings["minimum_lr"])
    warmup_start = float(settings["warmup_start_lr"])

    def learning_rate(step):
        if warmup_steps and step < warmup_steps:
            return warmup_start + (peak_lr - warmup_start) * step / warmup_steps
        denominator = max(1, maximum_steps - warmup_steps - 1)
        progress = min(1.0, max(0.0, (step - warmup_steps) / denominator))
        return minimum_lr + 0.5 * (peak_lr - minimum_lr) * (1.0 + cos(pi * progress))

    device = device_for(config)
    x = torch.as_tensor(train_x, dtype=torch.float32, device=device)
    y = torch.as_tensor(training.daily.D.to_numpy(float), dtype=torch.float32, device=device)
    batch_size = int(settings["batch_size"])
    steps, history = 0, []
    for epoch in range(int(epochs)):
        generator = torch.Generator().manual_seed(int(config["seed"]) + epoch)
        permutation = torch.randperm(len(x), generator=generator)
        epoch_loss, epoch_rows = 0.0, 0
        model.train()
        for start in range(0, len(x), batch_size):
            if steps >= maximum_steps:
                break
            indices = permutation[start : start + batch_size].to(device)
            for group in optimizer.param_groups:
                group["lr"] = learning_rate(steps)
            optimizer.zero_grad(set_to_none=True)
            loss = quantile_loss(model(x[indices]), y[indices], config)
            if not torch.isfinite(loss):
                raise RuntimeError("Nonfinite DeepQR pinball loss")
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
                "training_pinball": epoch_loss / max(1, epoch_rows),
                "optimizer_steps": steps,
                "learning_rate": learning_rate(max(0, steps - 1)),
            }
        )
        if steps >= maximum_steps:
            break
    if steps != maximum_steps:
        raise RuntimeError(f"DeepQR produced {steps} optimizer steps; expected {maximum_steps}")
    validation_pinball = None
    if validation is not None:
        validation_pinball = _pinball(
            predict(model, validation_x, config), validation.daily.D.to_numpy(float), config["taus"]
        )
    result = {
        "epochs": len(history),
        "optimizer_steps": steps,
        "history": history,
        "validation_pinball": validation_pinball,
        "input_dimension": 23,
        "architecture": [23, 64, 32, len(config["taus"])],
    }
    artifact = {"model_state": cpu_state(model), "input_dimension": 23}
    return predict(model, evaluation_x, config), result, artifact
