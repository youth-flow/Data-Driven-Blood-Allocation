"""Matched synthetic-pretraining to real-data transfer for neural baselines.

The four supported baselines are initialized from their seed-matched
EC-MoPE-MLE synthetic fit, fully fine-tuned on 2013--2018, selected by the
common 2019 operational validation score, and evaluated only on 2020.
"""

from __future__ import annotations

from math import cos, pi
from pathlib import Path
from typing import Mapping
import json

import torch

from .io import sha256
from .registry import backend
from .runtime import (
    cpu_state,
    device_for,
    loader,
    prepare_fit,
    score_prediction,
    to_device,
)
from .tabular import PsiFeatures


SUPPORTED_METHODS = frozenset(("NN-PTO", "Set-PTO", "NN-QR", "Set-QR"))


def _synthetic_performance_root(config) -> Path:
    if "output_root" in config:
        output_root = config["output_root"]
    else:
        output_root = config["output"]["root"]
    return Path(output_root).resolve() / "synthetic" / "mle-performance"


def synthetic_checkpoint(config, method: str, seed: int) -> Path:
    """Return one verified seed-matched EC-MoPE-MLE pretraining artifact."""

    if method not in SUPPORTED_METHODS:
        raise ValueError(f"Unsupported neural baseline transfer method: {method}")
    root = _synthetic_performance_root(config)
    fit_dir = root / "fits" / method / str(int(seed))
    artifact, record = fit_dir / "artifact.pt", fit_dir / "fit.json"
    if not artifact.is_file() or not record.is_file():
        raise FileNotFoundError(f"Missing seed-matched synthetic pretraining fit: {fit_dir}")
    payload = json.loads(record.read_text(encoding="utf-8"))
    expected = {
        "complete": True,
        "method": method,
        "seed": int(seed),
        "target_column": "D_mle",
        "artifact_sha256": sha256(artifact),
    }
    mismatches = [key for key, value in expected.items() if payload.get(key) != value]
    if mismatches:
        raise ValueError(f"Synthetic pretraining provenance mismatch for {method}: {mismatches}")
    return artifact


def dat_synthetic_checkpoint(config, seed: int) -> Path:
    """Return one verified seed-matched full-DAT synthetic checkpoint."""

    root = _synthetic_performance_root(config)
    fit_dir = root / "fits" / "DAT" / str(int(seed))
    record = fit_dir / "fit.json"
    if not record.is_file():
        raise FileNotFoundError(f"Missing seed-matched DAT pretraining record: {fit_dir}")
    payload = json.loads(record.read_text(encoding="utf-8"))
    artifact_value = payload.get("artifact")
    artifact = Path(artifact_value).resolve() if artifact_value else fit_dir / "artifact.pt"
    expected = {
        "complete": True,
        "method": "DAT",
        "seed": int(seed),
        "target_column": "D_mle",
        "artifact_sha256": sha256(artifact) if artifact.is_file() else None,
    }
    mismatches = [key for key, value in expected.items() if payload.get(key) != value]
    if not artifact.is_file() or mismatches:
        raise ValueError(f"Synthetic DAT pretraining provenance mismatch: {mismatches}")
    return artifact


def _load_payload(checkpoint: str | Path | Mapping) -> tuple[Mapping, str | None]:
    if isinstance(checkpoint, Mapping):
        payload, source = checkpoint, None
    else:
        path = Path(checkpoint).resolve()
        payload, source = torch.load(path, map_location="cpu", weights_only=False), str(path)
    if not isinstance(payload, Mapping) or not isinstance(payload.get("model_state"), Mapping):
        raise ValueError("Neural baseline checkpoint must contain model_state")
    return payload, source


def _optimizer(model, settings):
    decay_parameters, no_decay_parameters = [], []
    for parameter in model.parameters():
        (decay_parameters if parameter.ndim > 1 else no_decay_parameters).append(parameter)
    return torch.optim.AdamW(
        [
            {"params": decay_parameters, "weight_decay": float(settings["weight_decay"])},
            {"params": no_decay_parameters, "weight_decay": 0.0},
        ],
        lr=float(settings["learning_rate"]),
    )


def _learning_rate(settings):
    maximum_steps = int(settings["max_steps"])
    warmup_steps = min(int(settings.get("warmup_steps", 0)), maximum_steps)
    peak = float(settings["learning_rate"])
    minimum = float(settings.get("minimum_lr", peak))
    start = float(settings.get("warmup_start_lr", peak))

    def value(step):
        if warmup_steps and step < warmup_steps:
            return start + (peak - start) * step / warmup_steps
        denominator = max(1, maximum_steps - warmup_steps - 1)
        progress = min(1.0, max(0.0, (step - warmup_steps) / denominator))
        return minimum + 0.5 * (peak - minimum) * (1.0 + cos(pi * progress))

    return value


def _validation_record(epoch, steps, score, config, learning_rate):
    """Return one common validation row, including the untouched epoch-0 base."""

    row = {
        "epoch": int(epoch),
        "optimizer_steps": int(steps),
        "learning_rate": float(learning_rate),
        "validation_score": float(score),
    }
    metric = config.get("selection_metric", "pinball")
    if metric == "MeanCost":
        row["validation_MeanCost"] = -float(score)
    elif metric == "pinball":
        row["validation_pinball"] = -float(score)
    return row


def _fixed_tabular_transfer(method, data, config, state):
    module = backend(method, "training")
    training, evaluation, validation, epochs = prepare_fit(data, config)
    if validation is None:
        raise ValueError("Neural baseline transfer requires the independent 2019 validation split")
    features = PsiFeatures().fit(data)
    train_x = features.transform(data, training.daily)
    evaluation_x = features.transform(data, evaluation.daily)
    validation_x = features.transform(data, validation.daily)
    if method == "NN-PTO":
        model = module._new_model(data, config)
        unit = float(config["nb"]["demand_unit"])
        train_y = module.demand_counts(training.daily.D.to_numpy(float), unit)

        def loss_function(prediction, target):
            return module.negative_log_likelihood(*prediction, target)

        def forward(value):
            return model(value)

        def predict(value):
            return module.predict(model, value, config)

        loss_name = "training_nll"
    else:
        model = module.new_model(data, config)
        train_y = training.daily.D.to_numpy(float)

        def loss_function(prediction, target):
            return module.quantile_loss(prediction, target, config)

        def forward(value):
            return model(value)

        def predict(value):
            return module.predict(model, value, config)

        loss_name = "training_pinball"
    model.load_state_dict(state, strict=True)
    device = device_for(config)
    x = torch.as_tensor(train_x, dtype=torch.float32, device=device)
    y = torch.as_tensor(train_y, dtype=torch.float32, device=device)
    settings = config["training"]
    optimizer = _optimizer(model, settings)
    schedule = _learning_rate(settings)
    batch_size, maximum_steps = int(settings["batch_size"]), int(settings["max_steps"])
    initial_score = score_prediction(predict(validation_x), validation, data, config)
    best, best_epoch, best_state = initial_score, 0, cpu_state(model)
    history = [_validation_record(0, 0, initial_score, config, schedule(0))]
    steps = 0
    for epoch in range(int(epochs)):
        generator = torch.Generator().manual_seed(int(config["seed"]) + epoch)
        permutation = torch.randperm(len(x), generator=generator)
        total, count = 0.0, 0
        model.train()
        for start in range(0, len(x), batch_size):
            if steps >= maximum_steps:
                break
            indices = permutation[start : start + batch_size].to(device)
            for group in optimizer.param_groups:
                group["lr"] = schedule(steps)
            optimizer.zero_grad(set_to_none=True)
            loss = loss_function(forward(x[indices]), y[indices])
            if not torch.isfinite(loss):
                raise RuntimeError(f"Nonfinite {method} transfer loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), float(settings["gradient_clip"]))
            optimizer.step()
            rows = len(indices)
            total += float(loss.detach()) * rows
            count += rows
            steps += 1
        validation_prediction = predict(validation_x)
        validation_score = score_prediction(validation_prediction, validation, data, config)
        row = _validation_record(
            epoch + 1,
            steps,
            validation_score,
            config,
            schedule(max(0, steps - 1)),
        )
        row[loss_name] = total / max(1, count)
        history.append(row)
        if validation_score > best:
            best, best_epoch, best_state = validation_score, epoch + 1, cpu_state(model)
        if steps >= maximum_steps:
            break
    if steps != maximum_steps or best_state is None:
        raise RuntimeError(f"{method} transfer produced {steps} optimizer steps; expected {maximum_steps}")
    model.load_state_dict(best_state)
    return predict(evaluation_x), model, {
        "epochs": best_epoch,
        "optimizer_steps": steps,
        "history": history,
        "validation_score": float(best),
    }


def _set_transfer(method, data, config, state):
    module = backend(method, "training")
    training, evaluation, validation, epochs = prepare_fit(data, config)
    if validation is None:
        raise ValueError("Neural baseline transfer requires the independent 2019 validation split")
    model = module.new_model(data, config)
    model.load_state_dict(state, strict=True)
    settings = config["training"]
    optimizer = _optimizer(model, settings)
    schedule = _learning_rate(settings)
    maximum_steps = int(settings["max_steps"])
    if method == "Set-PTO":
        initial_prediction = module.predict(model, method, validation, data, config)
    else:
        initial_prediction = module.predict(model, validation, config)
    initial_score = score_prediction(initial_prediction, validation, data, config)
    best, best_epoch, best_state = initial_score, 0, cpu_state(model)
    history = [_validation_record(0, 0, initial_score, config, schedule(0))]
    steps = 0
    for epoch in range(int(epochs)):
        total, count = 0.0, 0
        model.train()
        for raw in loader(training, config, True, epoch):
            if steps >= maximum_steps:
                break
            batch = to_device(raw, device_for(config))
            for group in optimizer.param_groups:
                group["lr"] = schedule(steps)
            optimizer.zero_grad(set_to_none=True)
            if method == "Set-PTO":
                prediction = model(module.set_context(batch, data))
                loss = module.distribution_nll(config["set_eto"]["distribution"], prediction, batch["demand"])
                loss_name = "training_nll"
            else:
                loss = module.quantile_loss(model(batch), batch["demand"], config)
                loss_name = "training_pinball"
            if not torch.isfinite(loss):
                raise RuntimeError(f"Nonfinite {method} transfer loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), float(settings["gradient_clip"]))
            optimizer.step()
            rows = len(batch["demand"])
            total += float(loss.detach()) * rows
            count += rows
            steps += 1
        if method == "Set-PTO":
            validation_prediction = module.predict(model, method, validation, data, config)
        else:
            validation_prediction = module.predict(model, validation, config)
        validation_score = score_prediction(validation_prediction, validation, data, config)
        row = _validation_record(
            epoch + 1,
            steps,
            validation_score,
            config,
            schedule(max(0, steps - 1)),
        )
        row[loss_name] = total / max(1, count)
        history.append(row)
        if validation_score > best:
            best, best_epoch, best_state = validation_score, epoch + 1, cpu_state(model)
        if steps >= maximum_steps:
            break
    if steps != maximum_steps or best_state is None:
        raise RuntimeError(f"{method} transfer produced {steps} optimizer steps; expected {maximum_steps}")
    model.load_state_dict(best_state)
    if method == "Set-PTO":
        prediction = module.predict(model, method, evaluation, data, config)
    else:
        prediction = module.predict(model, evaluation, config)
    return prediction, model, {
        "epochs": best_epoch,
        "optimizer_steps": steps,
        "history": history,
        "validation_score": float(best),
    }


def fit_transfer_predict(method: str, data, config, checkpoint):
    """Fully fine-tune one verified pretrained neural baseline."""

    if method not in SUPPORTED_METHODS:
        raise ValueError(f"Unsupported neural baseline transfer method: {method}")
    payload, source = _load_payload(checkpoint)
    if method in {"NN-PTO", "NN-QR"}:
        prediction, model, result = _fixed_tabular_transfer(method, data, config, payload["model_state"])
    else:
        prediction, model, result = _set_transfer(method, data, config, payload["model_state"])
    artifact = dict(payload)
    artifact["model_state"] = cpu_state(model)
    artifact["transfer_mode"] = "full_finetune"
    if method == "NN-PTO":
        with torch.no_grad():
            _, dispersion = model(
                torch.zeros((1, 23), dtype=torch.float32, device=device_for(config))
            )
        artifact["dispersion"] = float(dispersion.detach().cpu())
    elif method == "Set-PTO":
        artifact["dispersion"] = float(model.dispersion().detach().cpu())
    result.update(
        transfer_mode="full_finetune",
        pretraining_source=source,
        pretraining_sha256=None if source is None else sha256(source),
        allocated_parameters=int(sum(parameter.numel() for parameter in model.parameters())),
        trainable_parameters=int(sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)),
    )
    return prediction, result, artifact


__all__ = [
    "SUPPORTED_METHODS",
    "dat_synthetic_checkpoint",
    "fit_transfer_predict",
    "synthetic_checkpoint",
]
