"""Isolated smooth-pinball scratch experiment for the real E2E-Set model.

Only the loss is changed.  Data, model, initialization seeds, mini-batch
order, optimizer, learning-rate schedule, and evaluation all inherit the
frozen real-data experiment.  No controlled/synthetic module or artifact is
read.  The existing exact-pinball predictions are reused read-only after a
checkpoint fingerprint check.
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
import torch.nn.functional as F
import yaml

from . import real_deepsets_final as final
from .real_deepsets_data import RealExperimentArrays
from .real_deepsets_metrics import evaluate_methods
from .real_deepsets_models import build_qr_model, parameter_count


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = ROOT / "configs" / "real_deepsets_smooth_scratch.yaml"
PROTOCOL_VERSION = "real_deepsets_smooth_scratch_v1"
EXACT_METHOD = "E2E-Set-Exact"
SMOOTH_METHODS = {
    "qhuber": "E2E-Set-QHuber",
    "softplus": "E2E-Set-Softplus",
    "gaussian": "E2E-Set-GaussianSmooth",
}


def _resolve(path: str | Path) -> Path:
    value = Path(path)
    return value.resolve() if value.is_absolute() else (ROOT / value).resolve()


def load_config(path: str | Path = DEFAULT_CONFIG) -> dict[str, Any]:
    source = _resolve(path)
    specification = yaml.safe_load(source.read_text(encoding="utf-8"))
    if not isinstance(specification, dict) or int(specification.get("schema_version", -1)) != 1:
        raise ValueError("Unsupported smooth-loss experiment configuration")
    if str(specification.get("study_name")) != PROTOCOL_VERSION:
        raise ValueError("Unexpected smooth-loss protocol name")
    base = final.load_config(_resolve(specification["base_config"]))
    config = copy.deepcopy(base)
    config["output_root"] = str(_resolve(specification["output_root"]))
    config["exact_baseline_root"] = str(_resolve(specification["exact_baseline_root"]))
    smooth = dict(specification["smooth"])
    methods = tuple(map(str, smooth["methods"]))
    if methods != tuple(SMOOTH_METHODS):
        raise ValueError(f"smooth methods must be {tuple(SMOOTH_METHODS)}")
    if str(smooth["bandwidth_rule"]) != "robust_sd_n_minus_one_third":
        raise ValueError("Unexpected smoothing bandwidth rule")
    normalizer = float(smooth["iqr_normalizer"])
    if not math.isfinite(normalizer) or normalizer <= 0:
        raise ValueError("iqr_normalizer must be finite and positive")
    config["smooth"] = smooth
    config["_base_fingerprint"] = base["_fingerprint"]
    config["_smooth_config_path"] = str(source)
    payload = {
        "protocol": PROTOCOL_VERSION,
        "base_fingerprint": base["_fingerprint"],
        "output_root": config["output_root"],
        "exact_baseline_root": config["exact_baseline_root"],
        "smooth": smooth,
    }
    config["_fingerprint"] = final._canonical_hash(payload)
    return config


def smooth_bandwidth(training_demand: np.ndarray, normalizer: float = 1.349) -> dict[str, float]:
    values = np.asarray(training_demand, dtype=float).reshape(-1)
    if not len(values) or not np.isfinite(values).all():
        raise ValueError("training demand must be finite and nonempty")
    q25, q75 = np.quantile(values, [0.25, 0.75])
    robust_scale = float((q75 - q25) / float(normalizer))
    bandwidth = float(robust_scale * len(values) ** (-1.0 / 3.0))
    if not math.isfinite(bandwidth) or bandwidth <= 0:
        raise ValueError("training demand must have positive robust scale")
    return {
        "n_train": int(len(values)),
        "q25": float(q25),
        "q75": float(q75),
        "robust_scale": robust_scale,
        "bandwidth": bandwidth,
    }


def smooth_pinball_loss(
    prediction: Tensor,
    target: Tensor,
    tau: float,
    bandwidth: float,
    kind: str,
) -> Tensor:
    if prediction.shape != target.shape:
        raise ValueError("prediction and target must have identical shapes")
    tau, bandwidth = float(tau), float(bandwidth)
    if not 0 < tau < 1:
        raise ValueError("tau must lie strictly between zero and one")
    if not math.isfinite(bandwidth) or bandwidth <= 0:
        raise ValueError("bandwidth must be finite and positive")
    residual = target - prediction
    kind = str(kind).lower()
    if kind == "qhuber":
        magnitude = residual.abs()
        huber = torch.where(
            magnitude <= bandwidth,
            magnitude.square() / (2.0 * bandwidth),
            magnitude - 0.5 * bandwidth,
        )
        weight = torch.where(residual >= 0.0, tau, 1.0 - tau)
        losses = weight * huber
    elif kind == "softplus":
        losses = tau * residual + bandwidth * F.softplus(-residual / bandwidth)
    elif kind == "gaussian":
        standardized = residual / bandwidth
        cdf = torch.special.ndtr(standardized)
        density = torch.exp(-0.5 * standardized.square()) / math.sqrt(2.0 * math.pi)
        losses = residual * (tau - 1.0 + cdf) + bandwidth * density
    else:
        raise ValueError(f"Unknown smooth-pinball kind: {kind}")
    return losses.mean()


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


def _reuse_exact_predictions(
    config: Mapping[str, Any], arrays: RealExperimentArrays
) -> list[dict[str, Any]]:
    records = []
    baseline = Path(config["exact_baseline_root"])
    for seed in map(int, config["training"]["estimator_seeds"]):
        source_prediction = baseline / "predictions" / "E2E-Set" / f"{seed}.npy"
        source_checkpoint = baseline / "checkpoints" / "E2E-Set" / f"{seed}.pt"
        if not final._valid_prediction(source_prediction, len(arrays.test.demand)):
            raise RuntimeError(f"Missing exact E2E-Set prediction for seed {seed}")
        try:
            checkpoint = torch.load(source_checkpoint, map_location="cpu", weights_only=True)
        except (OSError, RuntimeError, ValueError, TypeError) as error:
            raise RuntimeError(f"Invalid exact E2E-Set checkpoint for seed {seed}") from error
        if checkpoint.get("config_fingerprint") != config["_base_fingerprint"]:
            raise RuntimeError(f"Exact E2E-Set checkpoint fingerprint mismatch for seed {seed}")
        target = _prediction_path(config, EXACT_METHOD, seed)
        final._atomic_numpy(target, np.load(source_prediction, allow_pickle=False))
        records.append(
            {
                "method": EXACT_METHOD,
                "seed": seed,
                "source": str(source_prediction),
                "source_config_fingerprint": checkpoint["config_fingerprint"],
            }
        )
    return records


def _fit_one(
    config: Mapping[str, Any],
    train: Mapping[str, Tensor],
    test: Mapping[str, Tensor],
    *,
    kind: str,
    method: str,
    seed: int,
    bandwidth: float,
) -> dict[str, Any]:
    output = _prediction_path(config, method, seed)
    checkpoint = _checkpoint_path(config, method, seed)
    if final._valid_prediction(output, len(test["demand"])) and _checkpoint_matches(
        checkpoint, config, method
    ):
        return {"method": method, "seed": seed, "reused": True}
    settings = config["training"]
    tau = float(config["decision"]["tau"])
    final._seed_torch(seed, bool(settings["deterministic"]))
    initial = float(
        np.quantile(train["demand"].detach().cpu().numpy(), tau, method="higher")
    )
    model = build_qr_model("set", information="L3", initial_quantile=initial).to(
        train["demand"].device
    )
    optimizer = final._optimizer(model, settings, float(settings["qr_learning_rate"]))
    started, final_loss = perf_counter(), math.nan
    model.train()
    for step, index in final._batch_indices(
        len(train["demand"]), settings, seed, train["demand"].device
    ):
        for group in optimizer.param_groups:
            group["lr"] = final._learning_rate(step, settings, pto=False)
        optimizer.zero_grad(set_to_none=True)
        prediction = final._forward(model, train, index, "set")
        loss = smooth_pinball_loss(
            prediction, train["demand"][index], tau, bandwidth, kind
        )
        if not torch.isfinite(loss):
            raise RuntimeError(f"Non-finite {kind} loss at seed {seed}, step {step}")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), float(settings["gradient_clip"]))
        optimizer.step()
        final_loss = float(loss.detach().cpu())
    prediction = final._predict_neural(
        model,
        test,
        kind="set",
        family=None,
        tau=tau,
        batch_size=int(config["inference"]["prediction_batch_size"]),
    )
    final._atomic_numpy(output, prediction)
    final._atomic_torch(
        checkpoint,
        {
            "protocol_version": PROTOCOL_VERSION,
            "config_fingerprint": config["_fingerprint"],
            "method": method,
            "loss_kind": kind,
            "bandwidth": float(bandwidth),
            "seed": seed,
            "parameter_count": parameter_count(model),
            "model_state": {
                name: value.detach().cpu() for name, value in model.state_dict().items()
            },
        },
    )
    return {
        "method": method,
        "loss_kind": kind,
        "bandwidth": float(bandwidth),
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
    bandwidth = smooth_bandwidth(
        arrays.train.demand, float(config["smooth"]["iqr_normalizer"])
    )
    records = _reuse_exact_predictions(config, arrays)
    device = final._device(config, device_override)
    train = final._tensor_split(arrays.train, device)
    test = final._tensor_split(arrays.test, device)
    for seed in map(int, config["training"]["estimator_seeds"]):
        for kind, method in SMOOTH_METHODS.items():
            records.append(
                _fit_one(
                    config,
                    train,
                    test,
                    kind=kind,
                    method=method,
                    seed=seed,
                    bandwidth=bandwidth["bandwidth"],
                )
            )
    diagnostics = {
        "complete": True,
        "protocol_version": PROTOCOL_VERSION,
        "config_fingerprint": config["_fingerprint"],
        "training_only_bandwidth": bandwidth,
        "records": records,
    }
    final._atomic_json(Path(config["output_root"]) / "diagnostics" / "training.json", diagnostics)
    return diagnostics


def _prediction_matrix(
    config: Mapping[str, Any], method: str, days: int
) -> np.ndarray:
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
    methods = (EXACT_METHOD, *SMOOTH_METHODS.values())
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
    comparisons = [(method, EXACT_METHOD) for method in SMOOTH_METHODS.values()]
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
        "bandwidth_rule": str(config["smooth"]["bandwidth_rule"]),
        "pretraining": False,
        "validation": False,
    }
    final._atomic_json(result_root / "complete.json", complete)
    return complete


def status(config: Mapping[str, Any]) -> dict[str, Any]:
    arrays = final._load_data(config)
    methods = (EXACT_METHOD, *SMOOTH_METHODS.values())
    expected = [
        _prediction_path(config, method, seed)
        for method in methods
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
    "EXACT_METHOD",
    "PROTOCOL_VERSION",
    "SMOOTH_METHODS",
    "load_config",
    "main",
    "run_evaluate",
    "run_train",
    "smooth_bandwidth",
    "smooth_pinball_loss",
    "status",
]

