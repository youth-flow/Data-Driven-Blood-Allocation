"""Fixed-budget training for Set-QR."""

from __future__ import annotations

from math import cos, pi

import numpy as np
import torch

from dat_study.runtime import cpu_state, device_for, loader, prepare_fit, to_device

from .model import SetQuantileNet, quantile_loss


def _initial_quantiles(data, config):
    values = np.quantile(data.daily_split("train").D, config["taus"], method="higher")
    return np.maximum.accumulate(np.maximum(np.asarray(values, dtype=float), 1e-3))


def new_model(data, config):
    return SetQuantileNet(data.metadata(), config, _initial_quantiles(data, config)).to(device_for(config))


@torch.no_grad()
def predict(model, dataset, config):
    model.eval()
    values = [model(to_device(batch, device_for(config))).cpu().numpy() for batch in loader(dataset, config)]
    return np.concatenate(values) if values else np.empty((0, len(config["taus"])), dtype=float)


def _pinball(prediction, demand, taus):
    residual = np.asarray(demand, dtype=float)[:, None] - np.asarray(prediction, dtype=float)
    levels = np.asarray(taus, dtype=float)[None, :]
    return float(np.maximum(levels * residual, (levels - 1.0) * residual).mean())


def fit_predict(data, config, recipe=None):
    training, evaluation, validation, epochs = prepare_fit(data, config, recipe)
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

    steps, history = 0, []
    for epoch in range(int(epochs)):
        model.train()
        epoch_loss, epoch_rows = 0.0, 0
        for raw in loader(training, config, True, epoch):
            if steps >= maximum_steps:
                break
            batch = to_device(raw, device_for(config))
            for group in optimizer.param_groups:
                group["lr"] = learning_rate(steps)
            optimizer.zero_grad(set_to_none=True)
            loss = quantile_loss(model(batch), batch["demand"], config)
            if not torch.isfinite(loss):
                raise RuntimeError("Nonfinite Set-QR pinball loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), float(settings["gradient_clip"]))
            optimizer.step()
            rows = len(batch["demand"])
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
        raise RuntimeError(f"Set-QR produced {steps} optimizer steps; expected {maximum_steps}")
    validation_pinball = None
    if validation is not None:
        validation_pinball = _pinball(
            predict(model, validation, config), validation.daily.D.to_numpy(float), config["taus"]
        )
    result = {
        "epochs": len(history),
        "optimizer_steps": steps,
        "history": history,
        "validation_pinball": validation_pinball,
        "architecture": "DeepSets-mean-17+23",
    }
    artifact = {"model_state": cpu_state(model), "architecture": "DeepSets-mean-17+23"}
    return predict(model, evaluation, config), result, artifact
