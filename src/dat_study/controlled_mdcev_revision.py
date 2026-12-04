"""Retrospective performance-ladder amendment adding Day-NN.

The frozen v2 artifacts remain immutable inputs.  This revision trains only a
three-feature Day-NN and reuses every semantically unchanged prediction and
bootstrap result.  The former P3 files stay available but are explicitly
classified as exploratory.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
from time import perf_counter
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
import torch

from .controlled_mdcev_dgp import load_split
from .controlled_mdcev_final import (
    DEFAULT_CONFIG,
    DETERMINISTIC_METHODS,
    _atomic_json,
    _atomic_numpy,
    _atomic_torch,
    _batch_indices,
    _checkpoint_path,
    _learning_rate,
    _load_prediction_matrix,
    _optimizer,
    _prediction_path,
    _seed_torch,
    _valid_prediction,
    final_paths,
    load_config,
    two_way_seed_day_intervals,
    two_way_seed_day_tests,
)
from .controlled_mdcev_metrics import evaluate_methods, holm_adjust


PROTOCOL_VERSION = "controlled_mdcev_performance_revision_v1"
DAY_METHOD = "Day-NN"
AGGREGATE_METHOD = "Aggregate-NN"
REVISED_P1_METHODS = (
    DAY_METHOD,
    AGGREGATE_METHOD,
    "E2E-Set",
    "E2E-L",
    "wSAA-kNN",
    "wSAA-Kernel",
    "wSAA-RF",
    "PTO-L-Normal",
    "PTO-NN-Normal",
    "PTO-Set-Normal",
    "PTO-L-Lognormal",
    "PTO-NN-Lognormal",
    "PTO-Set-Lognormal",
    "Flat-PTO",
)
SOURCE_METHOD = {
    method: ("E2E-NN" if method == AGGREGATE_METHOD else method)
    for method in REVISED_P1_METHODS
}
REVISED_DETERMINISTIC_METHODS = frozenset(DETERMINISTIC_METHODS)


def _revision_fingerprint(config: Mapping[str, Any]) -> str:
    payload = json.dumps(
        {
            "protocol_version": PROTOCOL_VERSION,
            "source_config_fingerprint": config["_fingerprint"],
            "method": DAY_METHOD,
            "input": ["c", "I", "N_minus"],
            "architecture": [3, 32, 32, 1],
            "training": config["training"],
        },
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _atomic_csv(path: Path, frame: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    frame.to_csv(temporary, index=False)
    temporary.replace(path)


def _atomic_npz(path: Path, payload: Mapping[str, np.ndarray]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp.npz")
    np.savez_compressed(temporary, **payload)
    temporary.replace(path)


def _write_amendment(config: Mapping[str, Any], parameter_count: int | None = None) -> None:
    paths = final_paths(config)
    amendment = {
        "protocol_version": PROTOCOL_VERSION,
        "status": "user_confirmed",
        "amendment_type": "retrospective_after_review_of_completed_v2",
        "confirmed_date": "2026-12-04",
        "source_protocol": "controlled_mdcev_final_v2",
        "source_config_fingerprint": config["_fingerprint"],
        "revision_fingerprint": _revision_fingerprint(config),
        "performance_ladder": [
            {"method": DAY_METHOD, "input": ["c", "I", "N_minus"]},
            {
                "method": AGGREGATE_METHOD,
                "source_method": "E2E-NN",
                "input": ["c", "I", "N_minus", "sum_u", "sum_r", "sum_s"],
            },
            {
                "method": "E2E-Set",
                "input": ["c", "I", "N_minus", "patient_set_A_minus"],
            },
        ],
        "representation_contrasts": {
            "role": "secondary_performance_contrasts_not_information_ablation",
            "comparisons": [
                [AGGREGATE_METHOD, DAY_METHOD],
                ["E2E-Set", AGGREGATE_METHOD],
            ],
            "multiplicity_family": "independent_Holm_family",
            "hypotheses": 2,
        },
        "day_nn": {
            "architecture": [3, 32, 32, 1],
            "parameter_count": parameter_count,
            "estimator_seeds": list(map(int, config["training"]["estimator_seeds"])),
            "same_training_hyperparameters_as_aggregate_nn": True,
            "zero_fill_or_information_mask": False,
        },
        "primary_panels": ["revised_p1", "p2"],
        "exploratory_preserved_artifacts": [
            "p3_summary.csv",
            "p3_seed_metrics.csv",
            "p3_bootstrap_intervals.csv",
            "p3_two_way_tests.csv",
            "p3_daily_metrics.npz",
        ],
        "oracle": False,
        "theory_experiments": False,
    }
    _atomic_json(paths.root / "protocol_amendment_20261204.json", amendment)


def run_day_nn(
    config: Mapping[str, Any],
    *,
    device_override: str | None = None,
) -> None:
    """Train the direct three-feature Day-NN on the frozen train/test split."""

    from .controlled_mdcev_models import build_day_qr_model, parameter_count, pinball_loss

    paths = final_paths(config)
    source_complete = paths.results / "complete.json"
    if not source_complete.is_file():
        raise FileNotFoundError("The frozen v2 experiment must be complete before its amendment")
    train_arrays, _ = load_split(paths.data / "train.npz")
    test_arrays, _ = load_split(paths.data / "test.npz")
    device_name = device_override or str(config["training"]["device"])
    if device_name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("The frozen Day-NN training configuration requires CUDA")
    device = torch.device(device_name)
    torch.set_num_threads(2)
    # Pass the three registered day features directly: no zero filling or mask.
    train_x = torch.as_tensor(train_arrays["summary"][:, :3], dtype=torch.float32, device=device)
    train_y = torch.as_tensor(train_arrays["demand"], dtype=torch.float32, device=device)
    test_x = torch.as_tensor(test_arrays["summary"][:, :3], dtype=torch.float32, device=device)
    tau = float(config["decision"]["tau"])
    initial = float(np.quantile(train_arrays["demand"], tau, method="higher"))
    revision_fingerprint = _revision_fingerprint(config)
    records = []
    registered_parameters: int | None = None

    for seed in map(int, config["training"]["estimator_seeds"]):
        output = _prediction_path(paths, DAY_METHOD, seed)
        checkpoint = _checkpoint_path(paths, DAY_METHOD, seed)
        if _valid_prediction(output, len(test_x)) and checkpoint.exists():
            saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
            if saved.get("revision_fingerprint") == revision_fingerprint:
                registered_parameters = int(saved["parameter_count"])
                records.append(
                    {
                        "method": DAY_METHOD,
                        "seed": seed,
                        "parameter_count": registered_parameters,
                        "reused": True,
                    }
                )
                continue

        settings = config["training"]
        _seed_torch(seed, bool(settings["deterministic"]))
        model = build_day_qr_model(initial_quantile=initial).to(device)
        registered_parameters = parameter_count(model)
        resumed = False
        if checkpoint.exists():
            saved = torch.load(checkpoint, map_location=device, weights_only=False)
            if saved.get("revision_fingerprint") == revision_fingerprint:
                model.load_state_dict(saved["model_state"], strict=True)
                resumed = True
        started = perf_counter()
        final_loss = math.nan
        if not resumed:
            optimizer = _optimizer(model, settings, float(settings["qr_learning_rate"]))
            model.train()
            for step, index in _batch_indices(len(train_y), settings, seed, device):
                for group in optimizer.param_groups:
                    group["lr"] = _learning_rate(step, settings, pto=False)
                optimizer.zero_grad(set_to_none=True)
                prediction = model(train_x[index])
                loss = pinball_loss(prediction, train_y[index], tau)
                if not torch.isfinite(loss):
                    raise RuntimeError(f"Nonfinite Day-NN loss for seed {seed} at step {step}")
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), float(settings["gradient_clip"]))
                optimizer.step()
                final_loss = float(loss.detach().cpu())
            _atomic_torch(
                checkpoint,
                {
                    "protocol_version": PROTOCOL_VERSION,
                    "source_config_fingerprint": config["_fingerprint"],
                    "revision_fingerprint": revision_fingerprint,
                    "method": DAY_METHOD,
                    "input_features": ["c", "I", "N_minus"],
                    "seed": seed,
                    "parameter_count": registered_parameters,
                    "final_loss": final_loss,
                    "model_state": {
                        name: value.detach().cpu() for name, value in model.state_dict().items()
                    },
                },
            )
        model.eval()
        pieces = []
        with torch.inference_mode():
            for left in range(0, len(test_x), int(config["inference"]["prediction_batch_size"])):
                right = min(left + int(config["inference"]["prediction_batch_size"]), len(test_x))
                pieces.append(model(test_x[left:right]).cpu())
        _atomic_numpy(output, torch.cat(pieces).numpy())
        records.append(
            {
                "method": DAY_METHOD,
                "seed": seed,
                "parameter_count": registered_parameters,
                "final_loss": final_loss,
                "resumed_checkpoint": resumed,
                "seconds": perf_counter() - started,
            }
        )
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    _atomic_json(
        paths.diagnostics / "day_nn_revision.json",
        {
            "complete": True,
            "protocol_version": PROTOCOL_VERSION,
            "revision_fingerprint": revision_fingerprint,
            "fits": records,
        },
    )
    _write_amendment(config, registered_parameters)


def _revised_predictions(
    config: Mapping[str, Any],
    days: int,
) -> dict[str, np.ndarray]:
    paths = final_paths(config)
    seeds = list(map(int, config["training"]["estimator_seeds"]))
    predictions = {}
    for display_method in REVISED_P1_METHODS:
        source_method = SOURCE_METHOD[display_method]
        prediction_seeds = (
            None if display_method in REVISED_DETERMINISTIC_METHODS else seeds
        )
        predictions[display_method] = _load_prediction_matrix(
            paths,
            source_method,
            prediction_seeds,
            days,
        )
    return predictions


def _merge_revised_tests(old_tests: pd.DataFrame, day_test: pd.DataFrame) -> pd.DataFrame:
    old = old_tests.copy()
    for column in ("candidate", "reference"):
        old[column] = old[column].replace({"E2E-NN": AGGREGATE_METHOD})
    merged = pd.concat((old, day_test), ignore_index=True)
    if "p_value_holm" in merged:
        merged = merged.drop(columns="p_value_holm")
    return pd.DataFrame(holm_adjust(merged.to_dict(orient="records")))


def run_revised_evaluate(config: Mapping[str, Any]) -> None:
    """Create revised P1 by adding Day-NN and reusing unchanged v2 inference."""

    paths = final_paths(config)
    train, _ = load_split(paths.data / "train.npz")
    test, _ = load_split(paths.data / "test.npz")
    days = len(test["demand"])
    predictions = _revised_predictions(config, days)
    tau = float(config["decision"]["tau"])
    target = float(config["decision"]["target_inventory"])
    inference = config["inference"]
    common = dict(
        demand=test["demand"],
        inventory=test["inventory"],
        training_demand=train["demand"],
        tau=tau,
        target=target,
    )
    bootstrap = dict(
        tau=tau,
        target=target,
        replicates=int(inference["bootstrap_replicates"]),
        seed=int(inference["bootstrap_seed"]),
        chunk_size=int(inference["bootstrap_chunk"]),
    )
    evaluation = evaluate_methods(predictions, **common)

    old_intervals = pd.read_csv(paths.results / "p1_bootstrap_intervals.csv")
    old_intervals["method"] = old_intervals["method"].replace(
        {"E2E-NN": AGGREGATE_METHOD}
    )
    day_intervals = two_way_seed_day_intervals(
        {DAY_METHOD: predictions[DAY_METHOD]},
        test["demand"],
        test["inventory"],
        train["demand"],
        **bootstrap,
    )
    day_intervals = day_intervals[day_intervals["method"].eq(DAY_METHOD)]
    intervals = pd.concat((day_intervals, old_intervals), ignore_index=True)

    day_test = two_way_seed_day_tests(
        {"E2E-Set": predictions["E2E-Set"], DAY_METHOD: predictions[DAY_METHOD]},
        test["demand"],
        test["inventory"],
        [("E2E-Set", DAY_METHOD)],
        **bootstrap,
    )
    old_tests = pd.read_csv(paths.results / "p1_two_way_tests.csv")
    tests = _merge_revised_tests(old_tests, day_test)
    representation_contrasts = two_way_seed_day_tests(
        {
            DAY_METHOD: predictions[DAY_METHOD],
            AGGREGATE_METHOD: predictions[AGGREGATE_METHOD],
            "E2E-Set": predictions["E2E-Set"],
        },
        test["demand"],
        test["inventory"],
        [
            (AGGREGATE_METHOD, DAY_METHOD),
            ("E2E-Set", AGGREGATE_METHOD),
        ],
        **bootstrap,
    )

    _atomic_csv(paths.results / "revised_p1_summary.csv", evaluation["summary"])
    _atomic_csv(paths.results / "revised_p1_seed_metrics.csv", evaluation["seed_metrics"])
    _atomic_csv(paths.results / "revised_p1_bootstrap_intervals.csv", intervals)
    _atomic_csv(paths.results / "revised_p1_two_way_tests.csv", tests)
    _atomic_csv(
        paths.results / "revised_representation_contrasts.csv",
        representation_contrasts,
    )
    _atomic_npz(
        paths.results / "revised_p1_daily_metrics.npz",
        {
            f"{method}__{metric}": values
            for method, metrics in evaluation["daily"].items()
            for metric, values in metrics.items()
        },
    )
    _atomic_json(
        paths.results / "revision_complete.json",
        {
            "complete": True,
            "protocol_version": PROTOCOL_VERSION,
            "source_config_fingerprint": config["_fingerprint"],
            "revision_fingerprint": _revision_fingerprint(config),
            "primary_panels": ["revised_p1", "p2"],
            "exploratory_panel": "p3",
            "p3_status": "exploratory_only_not_primary",
            "amendment_type": "retrospective_after_review_of_completed_v2",
            "revised_p1_methods": list(REVISED_P1_METHODS),
            "bootstrap_type": "paired_seed_and_day",
            "bootstrap_replicates": int(inference["bootstrap_replicates"]),
            "holm_comparisons": len(REVISED_P1_METHODS) - 1,
            "representation_contrasts_file": "revised_representation_contrasts.csv",
            "representation_holm_comparisons": 2,
        },
    )


def status(config: Mapping[str, Any]) -> dict[str, Any]:
    paths = final_paths(config)
    test, _ = load_split(paths.data / "test.npz")
    seeds = list(map(int, config["training"]["estimator_seeds"]))
    day_predictions = [_prediction_path(paths, DAY_METHOD, seed) for seed in seeds]
    return {
        "day_nn_predictions": {
            "valid": int(sum(bool(_valid_prediction(path, len(test["demand"]))) for path in day_predictions)),
            "expected": len(day_predictions),
        },
        "amendment": (paths.root / "protocol_amendment_20261204.json").exists(),
        "revised_results": {
            name: (paths.results / name).exists()
            for name in (
                "revised_p1_summary.csv",
                "revised_p1_seed_metrics.csv",
                "revised_p1_bootstrap_intervals.csv",
                "revised_p1_two_way_tests.csv",
                "revised_representation_contrasts.csv",
                "revised_p1_daily_metrics.npz",
                "revision_complete.json",
            )
        },
    }


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("train", "evaluate", "all", "status"))
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--device", choices=("cuda", "cpu"))
    arguments = parser.parse_args(argv)
    config = load_config(arguments.config)
    if arguments.stage in {"train", "all"}:
        run_day_nn(config, device_override=arguments.device)
    if arguments.stage in {"evaluate", "all"}:
        run_revised_evaluate(config)
    if arguments.stage == "status":
        print(json.dumps(status(config), indent=2, ensure_ascii=False))


__all__ = [
    "AGGREGATE_METHOD",
    "DAY_METHOD",
    "PROTOCOL_VERSION",
    "REVISED_P1_METHODS",
    "SOURCE_METHOD",
    "main",
    "run_day_nn",
    "run_revised_evaluate",
    "status",
]
