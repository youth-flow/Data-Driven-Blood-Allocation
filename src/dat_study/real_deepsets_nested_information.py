"""Strictly nested patient-information experiment for the real E2E-Set.

All levels use the exact original 9,473-parameter E2E-Set architecture and
exact pinball objective. Only deterministic masks change the visible fields
of the raw patient tokens:

``L0`` = day state ``x`` only (all patient rows masked);
``L1`` = ``x`` plus ``delta, request_use, request_reserve``;
``L2`` = L1 plus ``Hb, HCT, age, ALT``;
``L3`` = ``x`` plus the complete 17-dimensional raw patient set.

The L3 predictions and checkpoints are reused read-only from the frozen formal
E2E-Set after fingerprint verification, making L3 literally identical to the
original method. No same-day summary vector enters any level.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
from pathlib import Path
from time import perf_counter
from typing import Any, Mapping

import numpy as np
import torch
from torch import Tensor
import yaml

from . import real_deepsets_final as final
from .real_deepsets_data import PATIENT_COLUMNS, RealExperimentArrays
from .real_deepsets_metrics import evaluate_methods
from .real_deepsets_models import (
    DAY_DIM,
    PATIENT_DIM,
    WIDTH,
    build_qr_model,
    parameter_count,
    pinball_loss,
)


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = ROOT / "configs" / "real_deepsets_nested_information.yaml"
PROTOCOL_VERSION = "real_deepsets_nested_information_v1"
LEVELS = ("L0", "L1", "L2", "L3")
METHODS = {level: f"P3-{level}" for level in LEVELS}
VISIBLE_WIDTH = {"L0": 0, "L1": 3, "L2": 7, "L3": PATIENT_DIM}


def _resolve(path: str | Path) -> Path:
    value = Path(path)
    return value.resolve() if value.is_absolute() else (ROOT / value).resolve()


def load_config(path: str | Path = DEFAULT_CONFIG) -> dict[str, Any]:
    source = _resolve(path)
    specification = yaml.safe_load(source.read_text(encoding="utf-8"))
    if not isinstance(specification, dict) or int(specification.get("schema_version", -1)) != 1:
        raise ValueError("Unsupported nested-information configuration")
    if str(specification.get("study_name")) != PROTOCOL_VERSION:
        raise ValueError("Unexpected nested-information protocol name")
    base = final.load_config(_resolve(specification["base_config"]))
    config = copy.deepcopy(base)
    config["output_root"] = str(_resolve(specification["output_root"]))
    config["exact_baseline_root"] = str(_resolve(specification["exact_baseline_root"]))
    information = dict(specification["information"])
    architecture = dict(specification["architecture"])
    if tuple(map(str, information["levels"])) != LEVELS:
        raise ValueError(f"information levels must be {LEVELS}")
    if tuple(map(int, information["l1_patient_indices"])) != tuple(range(3)):
        raise ValueError("L1 must expose patient fields 0:3")
    if tuple(map(int, information["l2_patient_indices"])) != tuple(range(7)):
        raise ValueError("L2 must expose patient fields 0:7")
    if tuple(map(int, information["l3_patient_indices"])) != tuple(range(PATIENT_DIM)):
        raise ValueError("L3 must expose all patient fields")
    required_architecture = {
        "day_dim": DAY_DIM,
        "patient_dim": PATIENT_DIM,
        "hidden_width": WIDTH,
        "pooling": "mean",
        "parameter_count": 9473,
    }
    if architecture != required_architecture:
        raise ValueError(f"architecture must equal {required_architecture}")
    config["information"] = information
    config["architecture"] = architecture
    config["_base_fingerprint"] = base["_fingerprint"]
    config["_nested_config_path"] = str(source)
    payload = {
        "protocol": PROTOCOL_VERSION,
        "base_fingerprint": base["_fingerprint"],
        "output_root": config["output_root"],
        "exact_baseline_root": config["exact_baseline_root"],
        "information": information,
        "architecture": architecture,
    }
    config["_fingerprint"] = final._canonical_hash(payload)
    return config


def masked_patient_inputs(tokens: Tensor, mask: Tensor, level: str) -> tuple[Tensor, Tensor]:
    """Apply the sole treatment difference in the nested experiment."""

    level = str(level).upper()
    if level not in LEVELS:
        raise ValueError(f"Unknown information level {level!r}")
    if tokens.ndim != 3 or tokens.shape[-1] != PATIENT_DIM:
        raise ValueError(f"tokens must have shape [batch, patients, {PATIENT_DIM}]")
    if not tokens.is_floating_point() or not bool(torch.isfinite(tokens).all()):
        raise ValueError("tokens must be finite floating point")
    if mask.shape != tokens.shape[:2] or mask.dtype != torch.bool or mask.device != tokens.device:
        raise ValueError("mask must be boolean, aligned with tokens, and on the same device")
    visible = VISIBLE_WIDTH[level]
    if visible == 0:
        return torch.zeros_like(tokens), torch.zeros_like(mask)
    if visible == PATIENT_DIM:
        return tokens, mask
    masked = torch.cat(
        (tokens[..., :visible], torch.zeros_like(tokens[..., visible:])), dim=-1
    )
    return masked, mask


def _prediction_path(config: Mapping[str, Any], method: str, seed: int) -> Path:
    return Path(config["output_root"]) / "predictions" / method / f"{int(seed)}.npy"


def _checkpoint_path(config: Mapping[str, Any], method: str, seed: int) -> Path:
    return Path(config["output_root"]) / "checkpoints" / method / f"{int(seed)}.pt"


def _checkpoint_matches(path: Path, config: Mapping[str, Any], method: str) -> bool:
    if not path.exists():
        return False
    try:
        payload = torch.load(path, map_location="cpu", weights_only=True)
    except (OSError, RuntimeError, ValueError, TypeError):
        return False
    return bool(
        payload.get("protocol_version") == PROTOCOL_VERSION
        and payload.get("config_fingerprint") == config["_fingerprint"]
        and payload.get("method") == method
    )


def _forward(model, data: Mapping[str, Tensor], index, level: str) -> Tensor:
    tokens, mask = masked_patient_inputs(data["tokens"][index], data["mask"][index], level)
    return model(data["day"][index], tokens, mask, None)


def _predict(model, data: Mapping[str, Tensor], *, level: str, batch_size: int) -> np.ndarray:
    model.eval()
    output = []
    with torch.inference_mode():
        for left in range(0, len(data["demand"]), int(batch_size)):
            selected = slice(left, min(left + int(batch_size), len(data["demand"])))
            output.append(_forward(model, data, selected, level).detach().cpu())
    return torch.cat(output).numpy().astype(np.float32, copy=False)


def _reuse_l3(config: Mapping[str, Any], arrays: RealExperimentArrays) -> list[dict[str, Any]]:
    records = []
    baseline = Path(config["exact_baseline_root"])
    for seed in map(int, config["training"]["estimator_seeds"]):
        source_prediction = baseline / "predictions" / "E2E-Set" / f"{seed}.npy"
        source_checkpoint = baseline / "checkpoints" / "E2E-Set" / f"{seed}.pt"
        if not final._valid_prediction(source_prediction, len(arrays.test.demand)):
            raise RuntimeError(f"Missing formal E2E-Set prediction for seed {seed}")
        try:
            checkpoint = torch.load(source_checkpoint, map_location="cpu", weights_only=True)
        except (OSError, RuntimeError, ValueError, TypeError) as error:
            raise RuntimeError(f"Invalid formal E2E-Set checkpoint for seed {seed}") from error
        if checkpoint.get("config_fingerprint") != config["_base_fingerprint"]:
            raise RuntimeError(f"Formal E2E-Set fingerprint mismatch for seed {seed}")
        if checkpoint.get("method") != "E2E-Set" or checkpoint.get("kind") != "set":
            raise RuntimeError(f"Unexpected formal E2E-Set checkpoint contract for seed {seed}")
        if int(checkpoint.get("parameter_count", -1)) != 9473:
            raise RuntimeError(f"Unexpected formal E2E-Set capacity for seed {seed}")
        final._atomic_numpy(
            _prediction_path(config, METHODS["L3"], seed),
            np.load(source_prediction, allow_pickle=False),
        )
        records.append(
            {
                "method": METHODS["L3"],
                "level": "L3",
                "seed": seed,
                "parameter_count": 9473,
                "source_prediction": str(source_prediction),
                "source_checkpoint": str(source_checkpoint),
                "source_config_fingerprint": checkpoint["config_fingerprint"],
                "reused_formal_e2e_set": True,
            }
        )
    return records


def _fit_one(
    config: Mapping[str, Any],
    train: Mapping[str, Tensor],
    test: Mapping[str, Tensor],
    *,
    level: str,
    seed: int,
) -> dict[str, Any]:
    method = METHODS[level]
    output = _prediction_path(config, method, seed)
    checkpoint = _checkpoint_path(config, method, seed)
    if final._valid_prediction(output, len(test["demand"])) and _checkpoint_matches(
        checkpoint, config, method
    ):
        return {"method": method, "level": level, "seed": seed, "reused": True}
    settings = config["training"]
    tau = float(config["decision"]["tau"])
    final._seed_torch(seed, bool(settings["deterministic"]))
    initial = float(
        np.quantile(train["demand"].detach().cpu().numpy(), tau, method="higher")
    )
    model = build_qr_model("set", information="L3", initial_quantile=initial).to(
        train["demand"].device
    )
    if parameter_count(model) != 9473:
        raise RuntimeError("Nested information model no longer matches the formal E2E-Set")
    optimizer = final._optimizer(model, settings, float(settings["qr_learning_rate"]))
    started, final_loss = perf_counter(), math.nan
    model.train()
    for step, index in final._batch_indices(
        len(train["demand"]), settings, seed, train["demand"].device
    ):
        for group in optimizer.param_groups:
            group["lr"] = final._learning_rate(step, settings, pto=False)
        optimizer.zero_grad(set_to_none=True)
        prediction = _forward(model, train, index, level)
        loss = pinball_loss(prediction, train["demand"][index], tau)
        if not torch.isfinite(loss):
            raise RuntimeError(f"Non-finite loss for {method}, seed {seed}, step {step}")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), float(settings["gradient_clip"]))
        optimizer.step()
        final_loss = float(loss.detach().cpu())
    prediction = _predict(
        model,
        test,
        level=level,
        batch_size=int(config["inference"]["prediction_batch_size"]),
    )
    final._atomic_numpy(output, prediction)
    final._atomic_torch(
        checkpoint,
        {
            "protocol_version": PROTOCOL_VERSION,
            "config_fingerprint": config["_fingerprint"],
            "method": method,
            "level": level,
            "seed": seed,
            "parameter_count": parameter_count(model),
            "model_state": {
                name: value.detach().cpu() for name, value in model.state_dict().items()
            },
        },
    )
    return {
        "method": method,
        "level": level,
        "seed": seed,
        "parameter_count": parameter_count(model),
        "final_loss": final_loss,
        "seconds": perf_counter() - started,
    }


def run_train(
    config: Mapping[str, Any],
    arrays: RealExperimentArrays | None = None,
    *,
    device_override: str | None = None,
) -> dict[str, Any]:
    arrays = final._load_data(config) if arrays is None else arrays
    records = _reuse_l3(config, arrays)
    device = final._device(config, device_override)
    train = final._tensor_split(arrays.train, device)
    test = final._tensor_split(arrays.test, device)
    for seed in map(int, config["training"]["estimator_seeds"]):
        for level in ("L0", "L1", "L2"):
            records.append(_fit_one(config, train, test, level=level, seed=seed))
    counts = {record.get("parameter_count") for record in records if "parameter_count" in record}
    if counts != {9473}:
        raise RuntimeError(f"Information levels do not share formal E2E-Set capacity: {counts}")
    diagnostics = {
        "complete": True,
        "protocol_version": PROTOCOL_VERSION,
        "config_fingerprint": config["_fingerprint"],
        "information_contract": {
            "L0": "x only; patient mask is all false",
            "L1": "x + raw patient fields delta, request_use, request_reserve",
            "L2": "L1 + Hb, HCT, age, ALT",
            "L3": "x + complete raw 17-dimensional patient set",
            "patient_order": list(PATIENT_COLUMNS),
            "same_day_summaries_used": False,
        },
        "records": records,
    }
    final._atomic_json(Path(config["output_root"]) / "diagnostics" / "training.json", diagnostics)
    return diagnostics


def _prediction_matrix(config: Mapping[str, Any], method: str, days: int) -> np.ndarray:
    rows = []
    for seed in map(int, config["training"]["estimator_seeds"]):
        path = _prediction_path(config, method, seed)
        if not final._valid_prediction(path, days):
            raise RuntimeError(f"Missing valid prediction for {method}, seed={seed}")
        rows.append(np.load(path, allow_pickle=False))
    return np.stack(rows)


def run_evaluate(
    config: Mapping[str, Any], arrays: RealExperimentArrays | None = None
) -> dict[str, Any]:
    arrays = final._load_data(config) if arrays is None else arrays
    methods = tuple(METHODS.values())
    predictions = {
        method: _prediction_matrix(config, method, len(arrays.test.demand))
        for method in methods
    }
    evaluation = evaluate_methods(
        predictions,
        arrays.test.demand,
        arrays.test.inventory,
        arrays.train.demand,
        tau=float(config["decision"]["tau"]),
        target=float(config["decision"]["target_inventory"]),
    )
    result_root = Path(config["output_root"]) / "results"
    result_root.mkdir(parents=True, exist_ok=True)
    order = [*methods, "SAA", "PerfectForesight"]
    summary = evaluation["summary"].set_index("method").loc[order].reset_index()
    summary.to_csv(result_root / "summary.csv", index=False)
    evaluation["seed_metrics"].to_csv(result_root / "seed_metrics.csv", index=False)
    comparisons = [
        ("P3-L1", "P3-L0"),
        ("P3-L2", "P3-L1"),
        ("P3-L3", "P3-L2"),
        ("P3-L3", "P3-L0"),
    ]
    for offset, block in enumerate(map(int, config["inference"]["bootstrap_block_days"])):
        intervals, pairs = final._block_inference(
            evaluation,
            block_days=block,
            replicates=int(config["inference"]["bootstrap_replicates"]),
            seed=int(config["inference"]["bootstrap_seed"]) + offset,
            comparisons=comparisons,
        )
        intervals.to_csv(result_root / f"block{block}_intervals.csv", index=False)
        pairs.to_csv(result_root / f"block{block}_pairwise.csv", index=False)
    learned = summary[summary["method"].isin(methods)].sort_values("MeanCost")
    complete = {
        "complete": True,
        "protocol_version": PROTOCOL_VERSION,
        "config_fingerprint": config["_fingerprint"],
        "winner": str(learned.iloc[0].method),
        "strictly_nested": True,
        "l3_is_formal_e2e_set": True,
        "same_day_summaries_used": False,
        "loss": "exact_pinball",
        "pretraining": False,
        "validation": False,
    }
    final._atomic_json(result_root / "complete.json", complete)
    return complete


def status(config: Mapping[str, Any]) -> dict[str, Any]:
    arrays = final._load_data(config)
    expected = [
        _prediction_path(config, method, seed)
        for method in METHODS.values()
        for seed in map(int, config["training"]["estimator_seeds"])
    ]
    return {
        "predictions": {
            "valid": int(
                sum(
                    bool(final._valid_prediction(path, len(arrays.test.demand)))
                    for path in expected
                )
            ),
            "expected": len(expected),
        },
        "results": {
            name: (Path(config["output_root"]) / "results" / name).exists()
            for name in ("summary.csv", "seed_metrics.csv", "complete.json")
        },
    }


def main(arguments: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("train", "evaluate", "all", "status"))
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--device", choices=("cuda", "cpu"))
    values = parser.parse_args(arguments)
    config = load_config(values.config)
    if values.stage == "train":
        result = run_train(config, device_override=values.device)
    elif values.stage == "evaluate":
        result = run_evaluate(config)
    elif values.stage == "all":
        arrays = final._load_data(config)
        run_train(config, arrays, device_override=values.device)
        result = run_evaluate(config, arrays)
    else:
        result = status(config)
    print(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()


__all__ = [
    "LEVELS",
    "METHODS",
    "PROTOCOL_VERSION",
    "VISIBLE_WIDTH",
    "load_config",
    "main",
    "masked_patient_inputs",
    "run_evaluate",
    "run_train",
    "status",
]
