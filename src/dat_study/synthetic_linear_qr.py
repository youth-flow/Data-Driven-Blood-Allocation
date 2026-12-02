"""Mini-batch linear quantile regression for the EC-MoPE experiment.

The real-data LQR keeps its exact full-sample solver.  This synthetic-only
variant uses the same optimizer exposure as NN-QR, Set-QR, and DAT while
retaining a strictly affine conditional quantile.
"""

from __future__ import annotations

from math import cos, pi

import numpy as np
import torch
from torch import nn

from .runtime import cpu_state, device_for, seed_everything
from .tabular import PsiFeatures


PROTOCOL_VERSION = "synthetic_linear_qr_sgd_v1"


class LinearQuantile(nn.Module):
    """One affine conditional quantile with no hidden layer or link."""

    def __init__(self, input_dim: int, initial_quantile: float):
        super().__init__()
        if int(input_dim) != 23:
            raise ValueError("Synthetic LQR requires the frozen 23-dimensional state")
        self.head = nn.Linear(int(input_dim), 1)
        nn.init.zeros_(self.head.weight)
        nn.init.constant_(self.head.bias, float(initial_quantile))

    def forward(self, features):
        return self.head(features)


def pinball_loss(prediction, demand, tau: float):
    residual = demand - prediction.squeeze(-1)
    return torch.maximum(float(tau) * residual, (float(tau) - 1.0) * residual).mean()


def _learning_rate(settings, step: int) -> float:
    maximum = int(settings["max_steps"])
    warmup = min(int(settings.get("warmup_steps", 0)), maximum)
    peak = float(settings["learning_rate"])
    minimum = float(settings.get("minimum_lr", peak))
    start = float(settings.get("warmup_start_lr", peak))
    if warmup and step < warmup:
        return start + (peak - start) * step / warmup
    denominator = max(1, maximum - warmup - 1)
    progress = min(1.0, max(0.0, (step - warmup) / denominator))
    return minimum + 0.5 * (peak - minimum) * (1.0 + cos(pi * progress))


def _validate_config(config) -> tuple[float, int, int]:
    taus = [float(value) for value in config["taus"]]
    if len(taus) != 1 or not 0 < taus[0] < 1:
        raise ValueError("Synthetic LQR requires one quantile level")
    settings = config["training"]
    batch_size = int(settings["batch_size"])
    maximum_steps = int(settings["max_steps"])
    if batch_size <= 0 or maximum_steps <= 0 or int(settings["epochs"]) <= 0:
        raise ValueError("Synthetic LQR training budget must be positive")
    return taus[0], batch_size, maximum_steps


def fit_predict(data, config):
    """Fit one seeded linear quantile model and predict the diagnostic fold."""

    tau, batch_size, maximum_steps = _validate_config(config)
    seed_everything(int(config["seed"]))
    torch.set_num_threads(int(config["training"]["threads"]))
    features = PsiFeatures().fit(data)
    train = data.daily_split("train")
    evaluation = data.daily_split("eval")
    train_x = features.transform(data, train)
    evaluation_x = features.transform(data, evaluation)
    device = device_for(config)
    x = torch.as_tensor(train_x, dtype=torch.float32, device=device)
    demand = torch.as_tensor(train.D.to_numpy(float), dtype=torch.float32, device=device)
    initial = float(np.quantile(train.D.to_numpy(float), tau, method="higher"))
    model = LinearQuantile(23, initial).to(device)

    settings = config["training"]
    optimizer = torch.optim.AdamW(
        [
            {"params": [model.head.weight], "weight_decay": float(settings["weight_decay"])},
            {"params": [model.head.bias], "weight_decay": 0.0},
        ],
        lr=float(settings["learning_rate"]),
    )
    steps, history = 0, []
    for epoch in range(int(settings["epochs"])):
        generator = torch.Generator().manual_seed(int(config["seed"]) + epoch)
        permutation = torch.randperm(len(x), generator=generator)
        epoch_loss, epoch_rows = 0.0, 0
        model.train()
        for start in range(0, len(x), batch_size):
            if steps >= maximum_steps:
                break
            indices = permutation[start : start + batch_size].to(device)
            for group in optimizer.param_groups:
                group["lr"] = _learning_rate(settings, steps)
            optimizer.zero_grad(set_to_none=True)
            loss = pinball_loss(model(x[indices]), demand[indices], tau)
            if not torch.isfinite(loss):
                raise RuntimeError("Nonfinite synthetic LQR pinball loss")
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
                "learning_rate": _learning_rate(settings, max(0, steps - 1)),
            }
        )
        if steps >= maximum_steps:
            break
    if steps != maximum_steps:
        raise RuntimeError(f"LQR produced {steps} optimizer steps; expected {maximum_steps}")

    prediction = _predict(model, evaluation_x, device)
    result = {
        "protocol_version": PROTOCOL_VERSION,
        "method": "LQR",
        "training_mode": "mini_batch_adamw",
        "architecture": [23, 1],
        "epochs": len(history),
        "optimizer_steps": steps,
        "history": history,
        "distribution": "linear_quantile",
    }
    artifact = {
        "protocol_version": PROTOCOL_VERSION,
        "method": "LQR",
        "model_state": cpu_state(model),
        "input_dimension": 23,
        "tau": tau,
    }
    return prediction, result, artifact


@torch.no_grad()
def _predict(model, features, device):
    model.eval()
    values = torch.as_tensor(features, dtype=torch.float32, device=device)
    return model(values).cpu().numpy()


def predict_artifact(artifact, data, config):
    """Replay a saved synthetic LQR artifact on the current eval role."""

    if artifact.get("protocol_version") != PROTOCOL_VERSION or artifact.get("method") != "LQR":
        raise ValueError("Incompatible synthetic LQR artifact")
    tau, _batch_size, _maximum_steps = _validate_config(config)
    if not np.isclose(float(artifact["tau"]), tau):
        raise ValueError("Synthetic LQR artifact quantile does not match the config")
    device = device_for(config)
    model = LinearQuantile(23, 1.0).to(device)
    model.load_state_dict(artifact["model_state"], strict=True)
    features = PsiFeatures().fit(data).transform(data, data.daily_split("eval"))
    return _predict(model, features, device)


__all__ = [
    "LinearQuantile",
    "PROTOCOL_VERSION",
    "fit_predict",
    "pinball_loss",
    "predict_artifact",
]
