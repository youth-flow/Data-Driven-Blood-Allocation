"""Diagnostic-only selection among parameter-matched DeepSets poolings."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
from time import perf_counter
from typing import Any, Mapping

import numpy as np
import pandas as pd
from scipy.stats import t as student_t
from scipy.stats import ttest_1samp
import torch
import yaml

from .controlled_mdcev_dgp import load_split
from .controlled_mdcev_metrics import daily_outcomes, evaluate_methods, holm_adjust
from .controlled_mdcev_models import (
    SET_POOLINGS,
    build_pooling_set_qr_model,
    parameter_count,
    pinball_loss,
)
from .controlled_mdcev_runner import (
    _batch_indices,
    _learning_rate,
    _optimizer,
    _seed_torch,
    _tensor_split,
)
from .io import save_json


ROOT = Path(__file__).resolve().parents[2]
PROTOCOL_VERSION = "controlled_mdcev_set_pooling_p2_v1"


@dataclass(frozen=True)
class PoolingPaths:
    root: Path
    data: Path

    @property
    def checkpoints(self) -> Path:
        return self.root / "checkpoints"

    @property
    def predictions(self) -> Path:
        return self.root / "predictions" / "diagnostic"

    @property
    def diagnostics(self) -> Path:
        return self.root / "diagnostics"

    @property
    def results(self) -> Path:
        return self.root / "results"


def _resolve(path: str | Path) -> Path:
    value = Path(path)
    return (value if value.is_absolute() else ROOT / value).resolve()


def _fingerprint(config: Mapping[str, Any]) -> str:
    payload = json.dumps(config, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def load_pooling_config(path: str | Path) -> dict[str, Any]:
    source = Path(path).resolve()
    config = yaml.safe_load(source.read_text(encoding="utf-8"))
    if not isinstance(config, dict) or int(config.get("schema_version", -1)) != 1:
        raise ValueError("Unsupported Set pooling P2 configuration")
    poolings = tuple(map(str, config["models"]["poolings"]))
    if len(poolings) != 3 or set(poolings) != set(SET_POOLINGS):
        raise ValueError("P2 must register exactly Sum, Sqrt, and Mean pooling")
    if str(config.get("selection_split")) != "diagnostic":
        raise ValueError("Pooling selection is permitted only on the diagnostic split")
    config["_config_path"] = str(source)
    config["_fingerprint"] = _fingerprint(
        {key: value for key, value in config.items() if not key.startswith("_")}
    )
    return config


def pooling_paths(config: Mapping[str, Any]) -> PoolingPaths:
    return PoolingPaths(
        root=_resolve(str(config["output_root"])),
        data=_resolve(str(config["data_root"])),
    )


def _method(pooling: str) -> str:
    return f"E2E-Set-{pooling.title()}"


def _checkpoint_path(paths: PoolingPaths, pooling: str, seed: int) -> Path:
    return paths.checkpoints / _method(pooling) / f"{int(seed)}.pt"


def _prediction_path(paths: PoolingPaths, pooling: str, seed: int) -> Path:
    return paths.predictions / _method(pooling) / f"{int(seed)}.npy"


def _atomic_numpy(path: Path, values: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with temporary.open("wb") as handle:
        np.save(handle, np.asarray(values, dtype=np.float32))
    temporary.replace(path)


def _atomic_torch(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    torch.save(dict(payload), temporary)
    temporary.replace(path)


def _valid_prediction(path: Path, days: int) -> bool:
    if not path.exists():
        return False
    try:
        values = np.load(path, mmap_mode="r", allow_pickle=False)
        return values.shape == (int(days),) and np.isfinite(values).all()
    except (OSError, ValueError):
        return False


def _prepare_plan(config: Mapping[str, Any], paths: PoolingPaths) -> None:
    paths.root.mkdir(parents=True, exist_ok=True)
    plan_path = paths.root / "plan.json"
    plan = {
        "protocol_version": PROTOCOL_VERSION,
        "config_fingerprint": config["_fingerprint"],
        "selection_split": "diagnostic",
        "test_split_accessed": False,
        "primary_selection_metric": "five_seed_mean_diagnostic_MeanCost",
        "numeric_tie_break_order": list(config["models"]["main_tie_break_order"]),
        "poolings": list(config["models"]["poolings"]),
        "seeds": list(config["training"]["estimator_seeds"]),
    }
    if plan_path.exists():
        existing = json.loads(plan_path.read_text(encoding="utf-8"))
        if existing.get("config_fingerprint") != config["_fingerprint"]:
            raise RuntimeError(f"Output directory belongs to another P2 plan: {paths.root}")
        return
    save_json(plan_path, plan)
    save_json(
        paths.root / "frozen_config.json",
        {key: value for key, value in config.items() if key != "_fingerprint"},
    )


def _predict(model, data: Mapping[str, torch.Tensor], batch_size: int = 8192) -> np.ndarray:
    model.eval()
    pieces = []
    with torch.inference_mode():
        for left in range(0, len(data["demand"]), int(batch_size)):
            selected = slice(left, min(left + int(batch_size), len(data["demand"])))
            prediction = model(
                data["summary"][selected],
                data["tokens"][selected],
                data["mask"][selected],
            )
            pieces.append(prediction.detach().cpu())
    return torch.cat(pieces).numpy().astype(np.float32, copy=False)


def _fit_one(
    config: Mapping[str, Any],
    paths: PoolingPaths,
    train: Mapping[str, torch.Tensor],
    diagnostic: Mapping[str, torch.Tensor],
    *,
    pooling: str,
    seed: int,
) -> dict[str, Any]:
    prediction_path = _prediction_path(paths, pooling, seed)
    checkpoint_path = _checkpoint_path(paths, pooling, seed)
    if _valid_prediction(prediction_path, len(diagnostic["demand"])) and checkpoint_path.exists():
        saved = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        if saved.get("config_fingerprint") == config["_fingerprint"]:
            print(f"[P2] reuse {_method(pooling)} seed {seed}", flush=True)
            return dict(saved["record"], resumed_checkpoint=True)

    settings = config["training"]
    tau = float(config["decision"]["tau"])
    _seed_torch(seed, bool(settings["deterministic"]))
    initial_quantile = float(
        np.quantile(train["demand"].detach().cpu().numpy(), tau, method="higher")
    )
    model = build_pooling_set_qr_model(
        pooling,
        initial_quantile=initial_quantile,
    ).to(train["summary"].device)
    optimizer = _optimizer(model, settings, float(settings["qr_learning_rate"]))
    started = perf_counter()
    final_loss = math.nan
    model.train()
    for step, index in enumerate(
        _batch_indices(
            len(train["demand"]),
            int(settings["batch_size"]),
            int(settings["steps"]),
            seed,
            train["summary"].device,
        )
    ):
        learning_rate = _learning_rate(step, settings, pto=False)
        for group in optimizer.param_groups:
            group["lr"] = learning_rate
        optimizer.zero_grad(set_to_none=True)
        prediction = model(
            train["summary"][index],
            train["tokens"][index],
            train["mask"][index],
        )
        loss = pinball_loss(prediction, train["demand"][index], tau)
        if not torch.isfinite(loss):
            raise RuntimeError(f"Nonfinite P2 loss for {pooling} seed {seed} step {step}")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), float(settings["gradient_clip"]))
        optimizer.step()
        final_loss = float(loss.detach().cpu())

    diagnostic_prediction = _predict(model, diagnostic)
    _atomic_numpy(prediction_path, diagnostic_prediction)
    record = {
        "method": _method(pooling),
        "pooling": pooling,
        "seed": int(seed),
        "parameter_count": parameter_count(model),
        "final_loss": final_loss,
        "seconds": perf_counter() - started,
        "resumed_checkpoint": False,
    }
    _atomic_torch(
        checkpoint_path,
        {
            "protocol_version": PROTOCOL_VERSION,
            "config_fingerprint": config["_fingerprint"],
            "record": record,
            "model_state": {
                name: value.detach().cpu() for name, value in model.state_dict().items()
            },
        },
    )
    print(
        f"[P2] {_method(pooling)} seed {seed}: "
        f"P={record['parameter_count']:,}, seconds={record['seconds']:.1f}",
        flush=True,
    )
    del model
    if train["summary"].device.type == "cuda":
        torch.cuda.empty_cache()
    return record


def _pairwise_seed_table(
    seed_metrics: pd.DataFrame,
    methods: tuple[str, ...],
) -> pd.DataFrame:
    costs = seed_metrics.pivot(index="seed_index", columns="method", values="MeanCost")
    rows = []
    for left, right in itertools.combinations(methods, 2):
        differences = np.asarray(costs[left] - costs[right], dtype=float)
        mean = float(differences.mean())
        sd = float(differences.std(ddof=1))
        se = sd / math.sqrt(len(differences))
        critical = float(student_t.ppf(0.975, df=len(differences) - 1))
        test = ttest_1samp(differences, 0.0)
        rows.append(
            {
                "candidate": left,
                "reference": right,
                "difference": mean,
                "better_if": "negative",
                "seed_difference_sd": sd,
                "seed_difference_se": se,
                "ci_2.5": mean - critical * se,
                "ci_97.5": mean + critical * se,
                "p_value": float(test.pvalue),
                "candidate_wins": int(np.count_nonzero(differences < 0.0)),
                "seeds": int(len(differences)),
            }
        )
    return pd.DataFrame(holm_adjust(rows, family_key="better_if"))


def _exact_sign_flip_pvalue(seed_differences: np.ndarray) -> float:
    differences = np.asarray(seed_differences, dtype=float).reshape(-1)
    observed = abs(float(differences.mean()))
    statistics = []
    for signs in itertools.product((-1.0, 1.0), repeat=len(differences)):
        statistics.append(abs(float(np.mean(differences * np.asarray(signs)))))
    return float(np.mean(np.asarray(statistics) >= observed - 1e-15))


def _pairwise_two_way_bootstrap(
    predictions: Mapping[str, np.ndarray],
    demand: np.ndarray,
    inventory: np.ndarray,
    methods: tuple[str, ...],
    config: Mapping[str, Any],
) -> pd.DataFrame:
    tau = float(config["decision"]["tau"])
    target = float(config["decision"]["target_inventory"])
    cost = {
        method: np.stack(
            [
                daily_outcomes(row, demand, inventory, tau=tau, target=target)["MeanCost"]
                for row in np.asarray(predictions[method], dtype=float)
            ]
        )
        for method in methods
    }
    rows = []
    settings = config["inference"]
    for offset, (left, right) in enumerate(itertools.combinations(methods, 2)):
        differences = cost[left] - cost[right]
        seeds, days = differences.shape
        replicates = int(settings["bootstrap_replicates"])
        chunk = int(settings["bootstrap_chunk"])
        rng = np.random.default_rng(int(settings["bootstrap_seed"]) + offset)
        draws = np.empty(replicates, dtype=np.float64)
        for start in range(0, replicates, chunk):
            width = min(chunk, replicates - start)
            day_index = rng.integers(0, days, size=(width, days))
            seed_index = rng.integers(0, seeds, size=(width, seeds))
            # First retain one paired day draw for every seed, then apply the
            # paired seed resample to those seed-specific means.
            seed_day_means = differences[:, day_index].mean(axis=2).T
            draws[start : start + width] = np.take_along_axis(
                seed_day_means, seed_index, axis=1
            ).mean(axis=1)
        estimate = float(differences.mean())
        left_ci, right_ci = np.quantile(draws, (0.025, 0.975))
        below = (np.count_nonzero(draws <= 0.0) + 1) / (len(draws) + 1)
        above = (np.count_nonzero(draws >= 0.0) + 1) / (len(draws) + 1)
        seed_differences = differences.mean(axis=1)
        rows.append(
            {
                "candidate": left,
                "reference": right,
                "difference": estimate,
                "relative_difference": estimate / float(cost[right].mean()),
                "better_if": "negative",
                "bootstrap_se": float(draws.std(ddof=1)),
                "ci_2.5": float(left_ci),
                "ci_97.5": float(right_ci),
                "p_value": float(min(1.0, 2.0 * min(below, above))),
                "exact_seed_sign_flip_p": _exact_sign_flip_pvalue(seed_differences),
                "candidate_wins": int(np.count_nonzero(seed_differences < 0.0)),
                "seeds": int(seeds),
                "days": int(days),
                "bootstrap_replicates": replicates,
                "bootstrap_type": "paired_seed_and_day",
            }
        )
    return pd.DataFrame(holm_adjust(rows))


def _select(summary: pd.DataFrame, config: Mapping[str, Any]) -> dict[str, Any]:
    candidates = summary[summary["method"].str.startswith("E2E-Set-")].copy()
    scores = {
        str(row.method): float(row.MeanCost)
        for row in candidates.itertuples(index=False)
    }
    order = [
        _method(pooling) for pooling in map(str, config["models"]["main_tie_break_order"])
    ]
    numeric_winner = min(order, key=lambda method: (scores[method], order.index(method)))
    lowest = scores[numeric_winner]
    tolerance = float(config["models"]["practical_tie_relative_cost"])
    practical_tie = [
        method
        for method in order
        if (scores[method] - lowest) / max(abs(lowest), 1e-12) <= tolerance
    ]
    return {
        "status": "awaiting_user_confirmation",
        "selection_split": "diagnostic",
        "test_split_accessed": False,
        "primary_metric": "MeanCost",
        "numeric_winner": numeric_winner,
        "scores": scores,
        "practical_tie_relative_threshold": tolerance,
        "practical_tie_methods": practical_tie,
        "canonical_recommendation_within_practical_tie": practical_tie[0],
    }


def run_pooling_selection(
    config_path: str | Path,
    *,
    device_override: str | None = None,
) -> None:
    config = load_pooling_config(config_path)
    paths = pooling_paths(config)
    _prepare_plan(config, paths)
    train_arrays, _ = load_split(paths.data / "train.npz")
    diagnostic_arrays, _ = load_split(paths.data / "diagnostic.npz")

    device_name = device_override or str(config["training"]["device"])
    if device_name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("The frozen P2 pooling study requires CUDA")
    device = torch.device(device_name)
    torch.set_num_threads(2)
    train = _tensor_split(train_arrays, device)
    diagnostic = _tensor_split(diagnostic_arrays, device)
    poolings = tuple(map(str, config["models"]["poolings"]))
    seeds = tuple(map(int, config["training"]["estimator_seeds"]))
    records = []
    for seed in seeds:
        for pooling in poolings:
            records.append(
                _fit_one(
                    config,
                    paths,
                    train,
                    diagnostic,
                    pooling=pooling,
                    seed=seed,
                )
            )

    methods = tuple(_method(pooling) for pooling in poolings)
    predictions = {
        method: np.stack(
            [
                np.load(_prediction_path(paths, pooling, seed), allow_pickle=False)
                for seed in seeds
            ]
        )
        for method, pooling in zip(methods, poolings, strict=True)
    }
    evaluation = evaluate_methods(
        predictions,
        diagnostic_arrays["demand"],
        diagnostic_arrays["inventory"],
        train_arrays["demand"],
        tau=float(config["decision"]["tau"]),
        target=float(config["decision"]["target_inventory"]),
    )
    summary = evaluation["summary"]
    seed_metrics = evaluation["seed_metrics"].copy()
    seed_lookup = dict(enumerate(seeds))
    seed_metrics["seed"] = seed_metrics["seed_index"].map(seed_lookup)
    pairwise_seed = _pairwise_seed_table(seed_metrics, methods)
    pairwise_day = _pairwise_two_way_bootstrap(
        predictions,
        diagnostic_arrays["demand"],
        diagnostic_arrays["inventory"],
        methods,
        config,
    )
    selection = _select(summary, config)

    paths.diagnostics.mkdir(parents=True, exist_ok=True)
    paths.results.mkdir(parents=True, exist_ok=True)
    save_json(paths.diagnostics / "fits.json", {"complete": True, "fits": records})
    summary.to_csv(paths.results / "summary.csv", index=False)
    seed_metrics.to_csv(paths.results / "seed_metrics.csv", index=False)
    pairwise_seed.to_csv(paths.results / "pairwise_seed.csv", index=False)
    pairwise_day.to_csv(paths.results / "pairwise_two_way_bootstrap.csv", index=False)
    save_json(paths.results / "selection.json", selection)
    save_json(
        paths.results / "complete.json",
        {
            "complete": True,
            "protocol_version": PROTOCOL_VERSION,
            "config_fingerprint": config["_fingerprint"],
            "selection_split": "diagnostic",
            "test_split_accessed": False,
            "seeds": list(seeds),
            "bootstrap_replicates": int(config["inference"]["bootstrap_replicates"]),
        },
    )
    print(summary[summary["method"].isin(methods)].to_string(index=False), flush=True)
    print(json.dumps(selection, indent=2, ensure_ascii=False), flush=True)


__all__ = [
    "PROTOCOL_VERSION",
    "load_pooling_config",
    "pooling_paths",
    "run_pooling_selection",
]
