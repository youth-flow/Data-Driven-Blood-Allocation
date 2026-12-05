"""Isolated E2E-Set hyperparameter exploration on the 2019 diagnostic split."""

from __future__ import annotations

import argparse
from copy import deepcopy
import json
from pathlib import Path
from time import perf_counter
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
import torch
import yaml

from ..data.real import load_real_dataset
from ..io import canonical_hash, save_frame, save_json, save_numpy, valid_prediction
from ..metrics import evaluate_predictions
from .real import _device, _fit_neural, _predict_neural, load_config


ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CONFIG = ROOT / "configs" / "real_e2e_set_tuning.yaml"
METHOD = "E2E-Set"
BASELINE_ID = "T00-base"
REQUIRED_FIELDS = (
    "id",
    "width",
    "peak_lr",
    "min_lr",
    "weight_decay",
    "batch_size",
    "steps",
    "warmup_steps",
)


def load_tuning_config(path: str | Path = DEFAULT_CONFIG) -> dict[str, Any]:
    source = Path(path).resolve()
    value = yaml.safe_load(source.read_text(encoding="utf-8"))
    if not isinstance(value, dict) or int(value.get("schema_version", -1)) != 1:
        raise ValueError("Unsupported E2E-Set tuning configuration")
    config = deepcopy(value)
    config["_config_path"] = str(source)
    config["base_config"] = str((source.parent / str(config["base_config"])).resolve())
    config["output_root"] = str((source.parents[0] / ".." / str(config["output_root"])).resolve())
    candidates = config.get("candidates")
    if not isinstance(candidates, list) or len(candidates) < 12:
        raise ValueError("At least twelve E2E-Set candidates are required")
    ids: list[str] = []
    for candidate in candidates:
        if not isinstance(candidate, dict) or any(field not in candidate for field in REQUIRED_FIELDS):
            raise ValueError("Every candidate must define the complete training specification")
        ids.append(str(candidate["id"]))
        if min(int(candidate["width"]), int(candidate["batch_size"]), int(candidate["steps"])) <= 0:
            raise ValueError("Width, batch size and steps must be positive")
        if not 0 <= int(candidate["warmup_steps"]) <= int(candidate["steps"]):
            raise ValueError("Warmup steps must lie between zero and total steps")
        if not 0.0 < float(candidate["min_lr"]) <= float(candidate["peak_lr"]):
            raise ValueError("Learning-rate bounds are invalid")
        if float(candidate["weight_decay"]) < 0.0:
            raise ValueError("Weight decay must be nonnegative")
        loss_family = str(candidate.get("loss_family", "pinball")).lower()
        if loss_family not in {"pinball", "huber", "softplus"}:
            raise ValueError("Unknown E2E loss family")
        smoothing = candidate.get("smoothing")
        if loss_family != "pinball" and (smoothing is None or float(smoothing) <= 0.0):
            raise ValueError("Smooth losses require a positive smoothing scale")
        widths = [candidate.get(name, candidate["width"]) for name in ("patient_width", "day_width", "fusion_width")]
        if min(map(int, widths)) <= 0:
            raise ValueError("All architecture widths must be positive")
        if not 0.0 <= float(candidate.get("dropout", 0.0)) < 1.0:
            raise ValueError("Dropout must lie in [0, 1)")
    if len(set(ids)) != len(ids) or BASELINE_ID not in ids:
        raise ValueError("Candidate identifiers must be unique and include T00-base")
    seeds = list(map(int, config["confirm_seeds"]))
    if int(config["screen_seed"]) not in seeds or len(seeds) != len(set(seeds)):
        raise ValueError("The screen seed must be one of the unique confirmation seeds")
    anchors = list(map(str, config.get("confirm_anchors", [BASELINE_ID])))
    if BASELINE_ID not in anchors or len(anchors) != len(set(anchors)) or not set(anchors) <= set(ids):
        raise ValueError("Confirmation anchors must be unique candidates and include T00-base")
    config["confirm_anchors"] = anchors
    pool = list(map(str, config.get("confirm_pool", ids)))
    if len(pool) != len(set(pool)) or not set(pool) <= set(ids) or set(pool) & set(anchors):
        raise ValueError("The confirmation pool must contain unique non-anchor candidates")
    if len(pool) < int(config["confirm_top_k"]):
        raise ValueError("The confirmation pool is smaller than confirm_top_k")
    config["confirm_pool"] = pool
    if not 1 <= int(config["confirm_top_k"]) < len(candidates):
        raise ValueError("confirm_top_k is invalid")
    return config


def _trial_config(base: Mapping[str, Any], tuning: Mapping[str, Any], candidate: Mapping[str, Any]) -> dict[str, Any]:
    config = deepcopy(base)
    config["training"] = deepcopy(base["training"])
    config["models"] = deepcopy(base["models"])
    config["training"].update(
        {
            "batch_size": int(candidate["batch_size"]),
            "steps": int(candidate["steps"]),
            "warmup_steps": int(candidate["warmup_steps"]),
            "e2e_learning_rate": float(candidate["peak_lr"]),
            "e2e_minimum_lr": float(candidate["min_lr"]),
            "weight_decay": float(candidate["weight_decay"]),
        }
    )
    config["models"]["hidden_width"] = int(candidate["width"])
    config["models"]["e2e_set"] = {
        "patient_width": int(candidate.get("patient_width", candidate["width"])),
        "day_width": int(candidate.get("day_width", candidate["width"])),
        "fusion_width": int(candidate.get("fusion_width", candidate["width"])),
        "layer_norm": bool(candidate.get("layer_norm", False)),
        "dropout": float(candidate.get("dropout", 0.0)),
    }
    config["training"]["e2e_loss"] = {
        "family": str(candidate.get("loss_family", "pinball")),
        "smoothing": candidate.get("smoothing"),
    }
    config["output_root"] = str(Path(tuning["output_root"]) / "trials" / str(candidate["id"]))
    public = {key: item for key, item in config.items() if not str(key).startswith("_")}
    config["_fingerprint"] = canonical_hash(public)
    return config


def _prediction_path(tuning: Mapping[str, Any], candidate_id: str, seed: int) -> Path:
    return Path(tuning["output_root"]) / "predictions" / candidate_id / f"{int(seed)}.npy"


def _formal_baseline_path(base: Mapping[str, Any], seed: int) -> Path:
    return Path(base["output_root"]) / "predictions" / METHOD / f"{int(seed)}.npy"


def _candidate_by_id(tuning: Mapping[str, Any], candidate_id: str) -> Mapping[str, Any]:
    return next(candidate for candidate in tuning["candidates"] if str(candidate["id"]) == str(candidate_id))


def _fit_or_load_prediction(
    base: Mapping[str, Any],
    tuning: Mapping[str, Any],
    candidate: Mapping[str, Any],
    seed: int,
    data,
    device: torch.device,
) -> tuple[np.ndarray, dict[str, object]]:
    target = _prediction_path(tuning, str(candidate["id"]), seed)
    days = len(data.test_2019.demand)
    if valid_prediction(target, days):
        return np.load(target, allow_pickle=False), {"source": "cached"}
    if str(candidate["id"]) == BASELINE_ID:
        source = _formal_baseline_path(base, seed)
        if valid_prediction(source, days):
            prediction = np.load(source, allow_pickle=False)
            save_numpy(target, prediction)
            return prediction, {"source": "formal_baseline"}
    config = _trial_config(base, tuning, candidate)
    started = perf_counter()
    model, fit = _fit_neural(METHOD, int(seed), data.train, config, device)
    prediction, _ = _predict_neural(model, METHOD, data.test_2019, config, device, int(seed))
    save_numpy(target, prediction)
    metadata = {
        "source": "trained",
        "seconds": float(perf_counter() - started),
        "final_loss": float(fit["final_loss"]),
        "resumed": bool(fit["resumed"]),
        "parameters": int(sum(parameter.numel() for parameter in model.parameters())),
    }
    save_json(target.with_suffix(".json"), metadata)
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return prediction, metadata


def _evaluate_candidate(
    base, tuning, candidate, seeds, data, device
) -> tuple[dict[str, object], list[dict[str, object]]]:
    predictions: list[np.ndarray] = []
    training_records: list[dict[str, object]] = []
    for seed in seeds:
        prediction, metadata = _fit_or_load_prediction(base, tuning, candidate, int(seed), data, device)
        predictions.append(prediction)
        training_records.append({"candidate": candidate["id"], "seed": int(seed), **metadata})
    evaluation = evaluate_predictions(
        {METHOD: np.stack(predictions)},
        data.test_2019.demand,
        data.test_2019.inventory,
        data.train.demand,
        tau=float(base["decision"]["tau"]),
        target=float(base["decision"]["target_inventory"]),
    )
    row = evaluation["summary"].loc[evaluation["summary"]["method"].eq(METHOD)].iloc[0].to_dict()
    row.update(dict(candidate))
    seed_rows = evaluation["seed_metrics"].loc[evaluation["seed_metrics"]["method"].eq(METHOD)].copy()
    seed_rows["candidate"] = str(candidate["id"])
    seed_rows["seed"] = list(map(int, seeds))
    return row, training_records + seed_rows.to_dict(orient="records")


def screen(tuning: Mapping[str, Any], *, device_override: str | None = None) -> pd.DataFrame:
    base = load_config(tuning["base_config"])
    data = load_real_dataset(base["data"]["root"])
    device = _device(base, device_override)
    seed = int(tuning["screen_seed"])
    rows: list[dict[str, object]] = []
    records: list[dict[str, object]] = []
    for index, candidate in enumerate(tuning["candidates"], start=1):
        print(f"[{index:02d}/{len(tuning['candidates']):02d}] {candidate['id']}", flush=True)
        row, local = _evaluate_candidate(base, tuning, candidate, [seed], data, device)
        rows.append(row)
        records.extend(local)
        save_frame(Path(tuning["output_root"]) / "screen.csv", pd.DataFrame(rows).sort_values("P", ascending=False))
        save_frame(Path(tuning["output_root"]) / "screen_records.csv", pd.DataFrame(records))
    return pd.DataFrame(rows).sort_values("P", ascending=False).reset_index(drop=True)


def confirm(tuning: Mapping[str, Any], *, device_override: str | None = None) -> pd.DataFrame:
    screen_path = Path(tuning["output_root"]) / "screen.csv"
    if not screen_path.is_file():
        raise FileNotFoundError("Run the screen stage before confirmation")
    screen_result = pd.read_csv(screen_path)
    anchors = list(map(str, tuning["confirm_anchors"]))
    pool = set(map(str, tuning["confirm_pool"]))
    nonbaseline = screen_result.loc[screen_result["id"].isin(pool)].nlargest(
        int(tuning["confirm_top_k"]), str(tuning["selection_metric"])
    )
    selected = [*anchors, *nonbaseline["id"].astype(str).tolist()]
    base = load_config(tuning["base_config"])
    data = load_real_dataset(base["data"]["root"])
    device = _device(base, device_override)
    seeds = list(map(int, tuning["confirm_seeds"]))
    rows: list[dict[str, object]] = []
    records: list[dict[str, object]] = []
    for index, candidate_id in enumerate(selected, start=1):
        print(f"[{index:02d}/{len(selected):02d}] confirm {candidate_id}", flush=True)
        row, local = _evaluate_candidate(base, tuning, _candidate_by_id(tuning, candidate_id), seeds, data, device)
        rows.append(row)
        records.extend(local)
        save_frame(Path(tuning["output_root"]) / "confirm.csv", pd.DataFrame(rows).sort_values("P", ascending=False))
        save_frame(Path(tuning["output_root"]) / "confirm_records.csv", pd.DataFrame(records))
    result = pd.DataFrame(rows).sort_values("P", ascending=False).reset_index(drop=True)
    save_json(
        Path(tuning["output_root"]) / "complete.json",
        {
            "complete": True,
            "study_name": tuning["study_name"],
            "screen_candidates": len(tuning["candidates"]),
            "confirmed_candidates": selected,
            "confirm_seeds": seeds,
            "formal_result": False,
        },
    )
    return result


def plan(tuning: Mapping[str, Any]) -> dict[str, object]:
    return {
        "study_name": tuning["study_name"],
        "output_root": tuning["output_root"],
        "screen_candidates": len(tuning["candidates"]),
        "screen_seed": int(tuning["screen_seed"]),
        "confirm_top_k": int(tuning["confirm_top_k"]),
        "confirm_anchors": list(map(str, tuning["confirm_anchors"])),
        "confirm_pool": list(map(str, tuning["confirm_pool"])),
        "confirm_seeds": list(map(int, tuning["confirm_seeds"])),
        "candidate_ids": [str(candidate["id"]) for candidate in tuning["candidates"]],
    }


def main(arguments: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("plan", "screen", "confirm", "all"))
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--device", choices=("cuda", "cpu"))
    args = parser.parse_args(arguments)
    tuning = load_tuning_config(args.config)
    Path(tuning["output_root"]).mkdir(parents=True, exist_ok=True)
    save_json(Path(tuning["output_root"]) / "plan.json", plan(tuning))
    if args.stage == "plan":
        print(json.dumps(plan(tuning), ensure_ascii=False, indent=2))
        return
    if args.stage in {"screen", "all"}:
        result = screen(tuning, device_override=args.device)
        print(result[["id", "P", "MeanCost", "Coverage", "Service"]].to_string(index=False))
    if args.stage in {"confirm", "all"}:
        result = confirm(tuning, device_override=args.device)
        print(result[["id", "P", "P_seed_sd", "MeanCost", "Coverage", "Service"]].to_string(index=False))


if __name__ == "__main__":
    main()


__all__ = ["BASELINE_ID", "DEFAULT_CONFIG", "confirm", "load_tuning_config", "main", "plan", "screen"]
