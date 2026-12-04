"""Final DeepSets controlled-MDCEV experiment with resumable artifact reuse.

The module deliberately keeps the final experiment separate from the earlier
DAT pilot.  Artifacts whose statistical definition is unchanged are copied
only after a SHA-256 audit; every new prediction is written atomically.  The
only selected set architecture is diagnostic-chosen mean-pooling DeepSets.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from dataclasses import dataclass
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import random
import shutil
import tempfile
from time import perf_counter
from typing import Any, Callable, Mapping, Sequence

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import pandas as pd
import torch
import yaml

from .controlled_mdcev_dgp import generate_split, load_split
from .controlled_mdcev_metrics import (
    DAILY_METRICS,
    daily_outcomes,
    evaluate_methods,
    higher_quantile,
    holm_adjust,
    perfect_improvement_ratio,
)


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = ROOT / "configs" / "controlled_mdcev_final.yaml"
PROTOCOL_VERSION = "controlled_mdcev_final_v2"
FLAT_INPUT_SPEC = "patient_only_a_v2"

P1_METHODS = (
    "E2E-L",
    "E2E-NN",
    "E2E-Set",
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
P3_SOURCE = {
    "L0": "P3-L0",
    "L1": "P3-L1",
    "L2": "P3-L2",
    "L3": "E2E-Set",
}
DETERMINISTIC_METHODS = frozenset(
    {
        "E2E-L",
        "wSAA-kNN",
        "wSAA-Kernel",
        "PTO-L-Normal",
        "PTO-L-Lognormal",
    }
)

# These definitions are mathematically identical in the pilot and final
# studies.  Set methods are intentionally absent because the final day branch
# reads (c, I, N-) only, whereas the pilot set backbone read all six summaries.
LEGACY_PREDICTION_IMPORTS = {
    "E2E-L": "LQR",
    "E2E-NN": "NN-QR",
    "wSAA-RF": "wSAA-RF",
    "PTO-L-Normal": "L-Normal-PTO",
    "PTO-NN-Normal": "NN-Normal-PTO",
    "PTO-L-Lognormal": "L-Lognormal-PTO",
    "PTO-NN-Lognormal": "NN-Lognormal-PTO",
}


@dataclass(frozen=True)
class FinalPaths:
    root: Path
    data: Path
    legacy: Path
    pooling: Path

    @property
    def predictions(self) -> Path:
        return self.root / "predictions"

    @property
    def checkpoints(self) -> Path:
        return self.root / "checkpoints"

    @property
    def diagnostics(self) -> Path:
        return self.root / "diagnostics"

    @property
    def results(self) -> Path:
        return self.root / "results"


def _canonical_hash(value: Mapping[str, Any]) -> str:
    encoded = json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        default=str,
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def sha256_file(path: str | Path, *, block_bytes: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while block := handle.read(int(block_bytes)):
            digest.update(block)
    return digest.hexdigest()


def _resolve(path: str | Path) -> Path:
    value = Path(path)
    return (value if value.is_absolute() else ROOT / value).resolve()


def load_config(path: str | Path = DEFAULT_CONFIG) -> dict[str, Any]:
    source = Path(path).resolve()
    config = yaml.safe_load(source.read_text(encoding="utf-8"))
    if not isinstance(config, dict) or int(config.get("schema_version", -1)) != 1:
        raise ValueError("Unsupported final controlled-MDCEV configuration")
    config = deepcopy(config)
    if str(config["sources"]["selected_pooling"]).lower() != "mean":
        raise ValueError("The final experiment is frozen to mean pooling")
    seeds = list(map(int, config["training"]["estimator_seeds"]))
    if len(seeds) != 5 or len(set(seeds)) != len(seeds):
        raise ValueError("The final experiment requires five distinct estimator seeds")
    if not math.isclose(float(config["decision"]["tau"]), 0.9):
        raise ValueError("The final experiment is frozen at tau=0.9")
    config["_config_path"] = str(source)
    payload = {key: value for key, value in config.items() if not key.startswith("_")}
    config["_fingerprint"] = _canonical_hash(payload)
    return config


def final_paths(config: Mapping[str, Any]) -> FinalPaths:
    sources = config["sources"]
    return FinalPaths(
        root=_resolve(config["output_root"]),
        data=_resolve(sources["data_root"]),
        legacy=_resolve(sources["legacy_root"]),
        pooling=_resolve(sources["pooling_root"]),
    )


def _atomic_json(path: Path, value: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(
        json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def _atomic_numpy(path: Path, value: np.ndarray) -> None:
    values = np.asarray(value, dtype=np.float32).reshape(-1)
    if not len(values) or not np.isfinite(values).all():
        raise ValueError(f"Prediction for {path.parent.name} must be finite and nonempty")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with temporary.open("wb") as handle:
        np.save(handle, values, allow_pickle=False)
    temporary.replace(path)


def _atomic_torch(path: Path, value: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    torch.save(dict(value), temporary)
    temporary.replace(path)


def _atomic_copy(source: Path, destination: Path) -> str:
    source_hash = sha256_file(source)
    if destination.exists() and sha256_file(destination) == source_hash:
        return source_hash
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        dir=destination.parent,
        prefix=f".{destination.name}.",
        suffix=".tmp",
        delete=False,
    ) as handle:
        temporary = Path(handle.name)
    try:
        shutil.copyfile(source, temporary)
        if sha256_file(temporary) != source_hash:
            raise OSError(f"Hash mismatch while importing {source}")
        temporary.replace(destination)
    finally:
        if temporary.exists():
            temporary.unlink()
    return source_hash


def _prediction_path(paths: FinalPaths, method: str, seed: int | None) -> Path:
    label = "deterministic" if seed is None else str(int(seed))
    return paths.predictions / method / f"{label}.npy"


def _checkpoint_path(paths: FinalPaths, method: str, seed: int) -> Path:
    return paths.checkpoints / method / f"{int(seed)}.pt"


def _valid_prediction(path: Path, days: int) -> bool:
    if not path.exists():
        return False
    try:
        value = np.load(path, mmap_mode="r", allow_pickle=False)
        return value.shape == (int(days),) and np.isfinite(value).all()
    except (OSError, ValueError):
        return False


def _flat_artifacts_current(
    config: Mapping[str, Any],
    paths: FinalPaths,
    seed: int,
    days: int,
) -> bool:
    """Return whether Flat-PTO artifacts use the registered patient-only input."""

    prediction = _prediction_path(paths, "Flat-PTO", seed)
    checkpoint = _checkpoint_path(paths, "Flat-PTO", seed)
    if not _valid_prediction(prediction, days) or not checkpoint.exists():
        return False
    try:
        saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
    except (OSError, RuntimeError, TypeError, ValueError):
        return False
    return (
        saved.get("config_fingerprint") == config["_fingerprint"]
        and saved.get("flat_input_spec") == FLAT_INPUT_SPEC
    )


def _require_flat_artifacts_current(
    config: Mapping[str, Any],
    paths: FinalPaths,
    seeds: Sequence[int],
    days: int,
) -> None:
    stale = [
        int(seed)
        for seed in seeds
        if not _flat_artifacts_current(config, paths, int(seed), days)
    ]
    if stale:
        raise RuntimeError(
            "Flat-PTO predictions are stale for the patient-only input specification; "
            f"train these seeds before evaluation: {stale}"
        )


def _read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object: {path}")
    return value


def _verify_sources(config: Mapping[str, Any], paths: FinalPaths) -> None:
    legacy = _read_json(paths.legacy / "plan.json")
    pooling = _read_json(paths.pooling / "plan.json")
    if legacy.get("config_fingerprint") != config["sources"]["legacy_config_fingerprint"]:
        raise RuntimeError("Legacy source fingerprint does not match the frozen final plan")
    if pooling.get("config_fingerprint") != config["sources"]["pooling_config_fingerprint"]:
        raise RuntimeError("Pooling source fingerprint does not match the frozen final plan")
    if pooling.get("selection_split") != "diagnostic" or pooling.get("test_split_accessed") is not False:
        raise RuntimeError("Pooling selection was not diagnostic-only")
    if list(pooling.get("seeds", ())) != list(config["training"]["estimator_seeds"]):
        raise RuntimeError("Pooling and final estimator seeds differ")
    selection = _read_json(paths.pooling / "results" / "selection.json")
    if (
        selection.get("status") != "confirmed_by_user"
        or selection.get("selected_main") != "E2E-Set-Mean"
        or selection.get("test_split_accessed") is not False
    ):
        raise RuntimeError("Mean pooling has not been confirmed under the frozen P2 protocol")
    for role in ("train",):
        if not (paths.data / f"{role}.npz").is_file():
            raise FileNotFoundError(paths.data / f"{role}.npz")


def _ensure_plan(config: Mapping[str, Any], paths: FinalPaths) -> None:
    _verify_sources(config, paths)
    paths.root.mkdir(parents=True, exist_ok=True)
    plan_path = paths.root / "plan.json"
    plan = {
        "protocol_version": PROTOCOL_VERSION,
        "study_name": config["study_name"],
        "config_fingerprint": config["_fingerprint"],
        "p1_methods": list(P1_METHODS),
        "p2": {
            "kind": "diagnostic_pooling_selection",
            "candidates": ["sum", "sqrt", "mean"],
            "selected": "mean",
            "selection_split": "diagnostic",
            "selected_by": "user_after_preregistered_P2",
        },
        "p3_source": dict(P3_SOURCE),
        "benchmarks": ["SAA", "PerfectForesight"],
        "oracle": False,
        "theory_experiments": False,
        "source_fingerprints": {
            "legacy": config["sources"]["legacy_config_fingerprint"],
            "pooling": config["sources"]["pooling_config_fingerprint"],
        },
    }
    if plan_path.exists():
        existing = _read_json(plan_path)
        if existing.get("config_fingerprint") != config["_fingerprint"]:
            raise RuntimeError(f"Output root belongs to a different final plan: {paths.root}")
        return
    _atomic_json(plan_path, plan)
    _atomic_json(
        paths.root / "frozen_config.json",
        {key: value for key, value in config.items() if not key.startswith("_")},
    )


def _manifest_entry(
    source: Path,
    *,
    role: str,
    destination: Path | None = None,
    derived: bool = False,
) -> dict[str, Any]:
    result: dict[str, Any] = {
        "role": role,
        "source": str(source.resolve()),
        "source_sha256": sha256_file(source),
        "source_bytes": int(source.stat().st_size),
        "derived": bool(derived),
    }
    if destination is not None:
        result.update(
            destination=str(destination.resolve()),
            destination_sha256=sha256_file(destination),
            destination_bytes=int(destination.stat().st_size),
        )
    return result


def _write_import_manifest(config: Mapping[str, Any], paths: FinalPaths, entries: Sequence[Mapping[str, Any]]) -> None:
    unique = {
        (str(entry["role"]), str(entry["source"]), str(entry.get("destination", ""))): dict(entry)
        for entry in entries
    }
    _atomic_json(
        paths.root / "import_manifest.json",
        {
            "protocol_version": PROTOCOL_VERSION,
            "config_fingerprint": config["_fingerprint"],
            "hash_algorithm": "sha256",
            "imports": [unique[key] for key in sorted(unique)],
        },
    )


def _load_test_arrays(paths: FinalPaths) -> dict[str, np.ndarray]:
    arrays, _ = load_split(paths.data / "test.npz")
    return arrays


def _allocation_path(paths: FinalPaths, role: str) -> Path:
    return paths.root / "prepared" / f"{role}_visible_allocations.npy"


def _load_arrays_with_allocations(paths: FinalPaths, role: str) -> dict[str, np.ndarray]:
    arrays, _ = load_split(paths.data / f"{role}.npz")
    allocation_path = _allocation_path(paths, role)
    # Patient-level allocations are training labels, never model inputs or
    # evaluation fields.  Ignore any outcome sidecar for non-training splits.
    if role == "train" and allocation_path.exists():
        arrays["visible_allocations"] = np.load(allocation_path, allow_pickle=False)
    return arrays


def run_prepare(config: Mapping[str, Any], paths: FinalPaths) -> None:
    """Replay the frozen DGP once to recover Flat-PTO patient labels."""

    _ensure_plan(config, paths)
    records = []
    # Only the training labels enter Flat-PTO's loss.  Test and diagnostic
    # allocations are outcomes and must not be prepared or consumed.
    for role in ("train",):
        source = paths.data / f"{role}.npz"
        arrays, metadata = load_split(source)
        output = _allocation_path(paths, role)
        if output.exists():
            allocations = np.load(output, mmap_mode="r", allow_pickle=False)
            if allocations.shape == arrays["tokens"].shape[:2] and np.isfinite(allocations).all():
                records.append({"role": role, "reused": True, "sha256": sha256_file(output)})
                continue
        replay = generate_split(
            len(arrays["demand"]),
            int(metadata["seed"]),
            chunk_days=8192,
            bisection_steps=40,
        )
        for name in ("summary", "tokens", "mask", "inventory", "demand", "n_minus", "n_plus", "demand_minus", "demand_plus"):
            if name not in arrays:
                continue
            exact = np.array_equal(replay[name], arrays[name])
            close = np.allclose(replay[name], arrays[name], rtol=0.0, atol=2e-9)
            if not (exact or close):
                raise RuntimeError(f"DGP replay mismatch for {role}:{name}")
        _atomic_numpy_matrix(output, replay["visible_allocations"])
        records.append({"role": role, "reused": False, "sha256": sha256_file(output)})
    _atomic_json(paths.diagnostics / "prepare_complete.json", {"complete": True, "splits": records})


def _atomic_numpy_matrix(path: Path, value: np.ndarray) -> None:
    values = np.asarray(value, dtype=np.float32)
    if values.ndim != 2 or not np.isfinite(values).all():
        raise ValueError("Prepared patient allocations must be a finite matrix")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with temporary.open("wb") as handle:
        np.save(handle, values, allow_pickle=False)
    temporary.replace(path)


def _predict_pooling_checkpoint(
    checkpoint: Path,
    arrays: Mapping[str, np.ndarray],
    *,
    device: torch.device,
    batch_size: int,
    expected_fingerprint: str,
) -> np.ndarray:
    from .controlled_mdcev_models import build_pooling_set_qr_model

    saved = torch.load(checkpoint, map_location=device, weights_only=False)
    if saved.get("config_fingerprint") != expected_fingerprint:
        raise RuntimeError(f"Unexpected pooling checkpoint fingerprint: {checkpoint}")
    try:
        model = build_pooling_set_qr_model("mean", information="L3")
    except TypeError:
        # Backward-compatible with the diagnostic P2 builder that predates the
        # final information-level keyword.
        model = build_pooling_set_qr_model("mean")
    model.load_state_dict(saved["model_state"], strict=True)
    model.to(device).eval()
    summary = torch.as_tensor(arrays["summary"], dtype=torch.float32, device=device)
    tokens = torch.as_tensor(arrays["tokens"], dtype=torch.float32, device=device)
    mask = torch.as_tensor(arrays["mask"], dtype=torch.bool, device=device)
    pieces = []
    with torch.inference_mode():
        for left in range(0, len(summary), int(batch_size)):
            selected = slice(left, min(left + int(batch_size), len(summary)))
            pieces.append(model(summary[selected], tokens[selected], mask[selected]).cpu())
    return torch.cat(pieces).numpy().astype(np.float32, copy=False)


def run_import(
    config: Mapping[str, Any],
    paths: FinalPaths,
    *,
    device_override: str | None = None,
) -> None:
    """Import unchanged pilot predictions and infer P2 Mean on final test."""

    _ensure_plan(config, paths)
    test = _load_test_arrays(paths)
    days = len(test["demand"])
    seeds = list(map(int, config["training"]["estimator_seeds"]))
    entries: list[dict[str, Any]] = []

    for role in ("train", "diagnostic", "test"):
        data_path = paths.data / f"{role}.npz"
        entries.append(_manifest_entry(data_path, role=f"data:{role}"))
    entries.extend(
        (
            _manifest_entry(paths.legacy / "plan.json", role="plan:legacy"),
            _manifest_entry(paths.pooling / "plan.json", role="plan:pooling"),
            _manifest_entry(paths.pooling / "results" / "selection.json", role="selection:P2"),
        )
    )

    for target_method, source_method in LEGACY_PREDICTION_IMPORTS.items():
        selected_seeds: list[int | None] = (
            [None] if target_method in DETERMINISTIC_METHODS else list(seeds)
        )
        for seed in selected_seeds:
            label = "deterministic" if seed is None else str(seed)
            source = paths.legacy / "predictions" / source_method / f"{label}.npy"
            destination = _prediction_path(paths, target_method, seed)
            if not _valid_prediction(source, days):
                raise FileNotFoundError(f"Missing valid reusable prediction: {source}")
            _atomic_copy(source, destination)
            entries.append(
                _manifest_entry(
                    source,
                    destination=destination,
                    role=f"prediction:{target_method}:{label}",
                )
            )

    device_name = device_override or str(config["training"]["device"])
    if device_name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is required by the frozen final configuration")
    device = torch.device(device_name)
    batch_size = int(config["inference"]["prediction_batch_size"])
    p2_fingerprint = str(config["sources"]["pooling_config_fingerprint"])
    for seed in seeds:
        source_checkpoint = paths.pooling / "checkpoints" / "E2E-Set-Mean" / f"{seed}.pt"
        final_checkpoint = _checkpoint_path(paths, "E2E-Set", seed)
        _atomic_copy(source_checkpoint, final_checkpoint)
        destination = _prediction_path(paths, "E2E-Set", seed)
        if not _valid_prediction(destination, days):
            prediction = _predict_pooling_checkpoint(
                final_checkpoint,
                test,
                device=device,
                batch_size=batch_size,
                expected_fingerprint=p2_fingerprint,
            )
            _atomic_numpy(destination, prediction)
        entries.append(
            _manifest_entry(
                source_checkpoint,
                destination=final_checkpoint,
                role=f"checkpoint:E2E-Set:{seed}",
            )
        )
        entries.append(
            _manifest_entry(
                source_checkpoint,
                destination=destination,
                role=f"derived_prediction:E2E-Set:{seed}",
                derived=True,
            )
        )
    if device.type == "cuda":
        torch.cuda.empty_cache()
    _write_import_manifest(config, paths, entries)
    _atomic_json(
        paths.diagnostics / "import_complete.json",
        {"complete": True, "test_days": days, "entries": len(entries)},
    )


def _save_method_diagnostic(paths: FinalPaths, method: str, value: Mapping[str, Any]) -> None:
    _atomic_json(paths.diagnostics / f"{method}.json", value)


def run_wsaa_neighborhood(config: Mapping[str, Any], paths: FinalPaths) -> None:
    _ensure_plan(config, paths)
    train, _ = load_split(paths.data / "train.npz")
    test, _ = load_split(paths.data / "test.npz")
    knn_output = _prediction_path(paths, "wSAA-kNN", None)
    kernel_output = _prediction_path(paths, "wSAA-Kernel", None)
    if _valid_prediction(knn_output, len(test["demand"])) and _valid_prediction(
        kernel_output, len(test["demand"])
    ):
        return
    from .controlled_mdcev_wsaa import fit_predict_neighborhood_wsaa

    settings = config["wsaa"]["neighborhood"]
    expected_k = int(math.ceil(math.sqrt(len(train["demand"]))))
    if int(settings["neighbors"]) != expected_k:
        raise RuntimeError("Neighborhood wSAA must use k=ceil(sqrt(n_train))")
    started = perf_counter()
    predictions, diagnostic = fit_predict_neighborhood_wsaa(
        train["summary"],
        train["demand"],
        test["summary"],
        tau=float(config["decision"]["tau"]),
        k=expected_k,
        query_batch_size=int(settings["query_batch_size"]),
        n_jobs=int(settings["n_jobs"]),
    )
    _atomic_numpy(knn_output, predictions["knn"])
    _atomic_numpy(kernel_output, predictions["kernel"])
    _save_method_diagnostic(
        paths,
        "wSAA-Neighborhood",
        {"complete": True, "seconds": perf_counter() - started, **dict(diagnostic)},
    )


def run_wsaa(
    config: Mapping[str, Any],
    paths: FinalPaths,
    *,
    device_override: str | None = None,
) -> None:
    del device_override
    run_wsaa_neighborhood(config, paths)


def _seed_torch(seed: int, deterministic: bool) -> None:
    random.seed(int(seed))
    np.random.seed(int(seed) % (2**32))
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))
    torch.set_float32_matmul_precision("highest")
    torch.use_deterministic_algorithms(bool(deterministic))
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def _optimizer(model: torch.nn.Module, settings: Mapping[str, Any], peak_lr: float):
    decay, no_decay = [], []
    for parameter in model.parameters():
        (decay if parameter.ndim >= 2 else no_decay).append(parameter)
    return torch.optim.AdamW(
        [
            {"params": decay, "weight_decay": float(settings["weight_decay"])},
            {"params": no_decay, "weight_decay": 0.0},
        ],
        lr=float(peak_lr),
        betas=tuple(map(float, settings["adam_betas"])),
        eps=float(settings["adam_epsilon"]),
    )


def _learning_rate(step: int, settings: Mapping[str, Any], *, pto: bool) -> float:
    peak = float(settings["pto_learning_rate"] if pto else settings["qr_learning_rate"])
    minimum = float(settings["pto_minimum_lr"] if pto else settings["qr_minimum_lr"])
    start = float(settings["warmup_start_lr"])
    warmup, total = int(settings["warmup_steps"]), int(settings["steps"])
    position = step + 1
    if warmup and position <= warmup:
        return start + (peak - start) * position / warmup
    progress = min(max((position - warmup) / max(1, total - warmup), 0.0), 1.0)
    return minimum + 0.5 * (peak - minimum) * (1.0 + math.cos(math.pi * progress))


def _batch_indices(samples: int, settings: Mapping[str, Any], seed: int, device: torch.device):
    batch_size, steps = int(settings["batch_size"]), int(settings["steps"])
    generator = torch.Generator(device=device).manual_seed(int(seed) + 314159)
    emitted = 0
    while emitted < steps:
        permutation = torch.randperm(samples, generator=generator, device=device)
        for left in range(0, samples, batch_size):
            if emitted >= steps:
                return
            index = permutation[left : left + batch_size]
            if len(index) != batch_size:
                continue
            yield emitted, index
            emitted += 1


def _tensor_inputs(arrays: Mapping[str, np.ndarray], device: torch.device) -> dict[str, torch.Tensor]:
    result = {
        "summary": torch.as_tensor(arrays["summary"], dtype=torch.float32, device=device),
        "tokens": torch.as_tensor(arrays["tokens"], dtype=torch.float32, device=device),
        "mask": torch.as_tensor(arrays["mask"], dtype=torch.bool, device=device),
        "demand": torch.as_tensor(arrays["demand"], dtype=torch.float32, device=device),
        "demand_plus": torch.as_tensor(arrays["demand_plus"], dtype=torch.float32, device=device),
    }
    for key in ("visible_allocations", "visible_demand", "patient_demand", "allocations_minus"):
        if key in arrays:
            result["visible_allocations"] = torch.as_tensor(
                arrays[key], dtype=torch.float32, device=device
            )
            break
    return result


def _predict_batches(
    model: torch.nn.Module,
    data: Mapping[str, torch.Tensor],
    transform: Callable[[torch.nn.Module, Any], torch.Tensor],
    batch_size: int,
) -> np.ndarray:
    model.eval()
    pieces = []
    with torch.inference_mode():
        for left in range(0, len(data["demand"]), int(batch_size)):
            selected = slice(left, min(left + int(batch_size), len(data["demand"])))
            raw = model(
                data["summary"][selected],
                data["tokens"][selected],
                data["mask"][selected],
            )
            pieces.append(transform(model, raw).detach().cpu())
    return torch.cat(pieces).numpy().astype(np.float32, copy=False)


def _fit_one_set_model(
    config: Mapping[str, Any],
    paths: FinalPaths,
    train: Mapping[str, torch.Tensor],
    test: Mapping[str, torch.Tensor],
    *,
    method: str,
    seed: int,
    kind: str,
    information: str = "L3",
) -> dict[str, Any]:
    from .controlled_mdcev_models import (
        build_pooling_set_pto_model,
        build_pooling_set_qr_model,
        parameter_count,
        pinball_loss,
        pto_nll,
        pto_quantile,
    )

    output = _prediction_path(paths, method, seed)
    checkpoint = _checkpoint_path(paths, method, seed)
    if _valid_prediction(output, len(test["demand"])) and checkpoint.exists():
        return {"method": method, "seed": seed, "reused": True}
    settings = config["training"]
    tau = float(config["decision"]["tau"])
    family = None if kind == "qr" else kind
    _seed_torch(seed, bool(settings["deterministic"]))
    if family is None:
        initial = float(np.quantile(train["demand"].detach().cpu().numpy(), tau, method="higher"))
        model = build_pooling_set_qr_model(
            "mean", information=information, initial_quantile=initial
        )
    else:
        transformed = train["demand"] if family == "normal" else torch.log1p(train["demand"])
        model = build_pooling_set_pto_model(
            "mean",
            family,
            float(config["models"]["pto_scale_floor"]),
            information=information,
            initial_location=float(transformed.mean().item()),
            initial_sigma=max(
                float(transformed.std(unbiased=False).item()),
                float(config["models"]["pto_scale_floor"]),
            ),
        )
    model.to(train["summary"].device)
    resumed = False
    if checkpoint.exists():
        saved = torch.load(checkpoint, map_location=train["summary"].device, weights_only=False)
        if saved.get("config_fingerprint") == config["_fingerprint"]:
            model.load_state_dict(saved["model_state"], strict=True)
            resumed = True
    started = perf_counter()
    final_loss = math.nan
    if not resumed:
        optimizer = _optimizer(
            model,
            settings,
            float(settings["pto_learning_rate"] if family else settings["qr_learning_rate"]),
        )
        model.train()
        for step, index in _batch_indices(len(train["demand"]), settings, seed, train["summary"].device):
            for group in optimizer.param_groups:
                group["lr"] = _learning_rate(step, settings, pto=family is not None)
            optimizer.zero_grad(set_to_none=True)
            raw = model(train["summary"][index], train["tokens"][index], train["mask"][index])
            loss = (
                pinball_loss(raw, train["demand"][index], tau)
                if family is None
                else pto_nll(model, raw, train["demand"][index])
            )
            if not torch.isfinite(loss):
                raise RuntimeError(f"Nonfinite loss for {method} seed {seed} step {step}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), float(settings["gradient_clip"]))
            optimizer.step()
            final_loss = float(loss.detach().cpu())
        _atomic_torch(
            checkpoint,
            {
                "protocol_version": PROTOCOL_VERSION,
                "config_fingerprint": config["_fingerprint"],
                "method": method,
                "seed": int(seed),
                "family": family,
                "information": information,
                "parameter_count": parameter_count(model),
                "model_state": {
                    name: value.detach().cpu() for name, value in model.state_dict().items()
                },
            },
        )
    transform = (
        (lambda _model, value: value)
        if family is None
        else (lambda fitted, value: pto_quantile(fitted, value, tau).squeeze(1))
    )
    prediction = _predict_batches(
        model,
        test,
        transform,
        int(config["inference"]["prediction_batch_size"]),
    )
    _atomic_numpy(output, prediction)
    record = {
        "method": method,
        "seed": int(seed),
        "information": information,
        "family": family,
        "parameter_count": parameter_count(model),
        "final_loss": final_loss,
        "resumed_checkpoint": resumed,
        "seconds": perf_counter() - started,
    }
    del model
    return record


def _fit_one_flat(
    config: Mapping[str, Any],
    paths: FinalPaths,
    train: Mapping[str, torch.Tensor],
    test: Mapping[str, torch.Tensor],
    *,
    seed: int,
) -> dict[str, Any]:
    from .controlled_mdcev_flat import flat_convolution_quantile
    from .controlled_mdcev_models import FlatPTO, flat_pto_loss, parameter_count

    if "visible_allocations" not in train:
        raise RuntimeError(
            "Flat-PTO requires one patient-level visible_demand label per padded token"
        )
    output = _prediction_path(paths, "Flat-PTO", seed)
    checkpoint = _checkpoint_path(paths, "Flat-PTO", seed)
    if _flat_artifacts_current(config, paths, seed, len(test["demand"])):
        return {"method": "Flat-PTO", "seed": seed, "reused": True}
    settings = config["training"]
    flat = config["models"]["flat"]
    _seed_torch(seed, bool(settings["deterministic"]))
    model = FlatPTO(
        scale_floor=float(config["models"]["pto_scale_floor"]),
        initial_new_location=float(train["demand_plus"].mean().item()),
        initial_new_sigma=max(
            float(train["demand_plus"].std(unbiased=False).item()),
            float(config["models"]["pto_scale_floor"]),
        ),
    ).to(train["summary"].device)
    resumed = False
    if checkpoint.exists():
        saved = torch.load(checkpoint, map_location=train["summary"].device, weights_only=False)
        if (
            saved.get("config_fingerprint") == config["_fingerprint"]
            and saved.get("flat_input_spec") == FLAT_INPUT_SPEC
        ):
            model.load_state_dict(saved["model_state"], strict=True)
            resumed = True
    started = perf_counter()
    final_loss = math.nan
    if not resumed:
        optimizer = _optimizer(model, settings, float(settings["pto_learning_rate"]))
        model.train()
        for step, index in _batch_indices(len(train["demand"]), settings, seed, train["summary"].device):
            for group in optimizer.param_groups:
                group["lr"] = _learning_rate(step, settings, pto=True)
            optimizer.zero_grad(set_to_none=True)
            positive_logits, amount, new_location = model(
                train["summary"][index], train["tokens"][index], train["mask"][index]
            )
            loss = flat_pto_loss(
                model,
                positive_logits,
                amount,
                new_location,
                train["visible_allocations"][index],
                train["tokens"][index],
                train["mask"][index],
                train["demand_plus"][index],
            )
            if not torch.isfinite(loss):
                raise RuntimeError(f"Nonfinite Flat-PTO loss seed {seed} step {step}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), float(settings["gradient_clip"]))
            optimizer.step()
            final_loss = float(loss.detach().cpu())
        _atomic_torch(
            checkpoint,
            {
                "protocol_version": PROTOCOL_VERSION,
                "config_fingerprint": config["_fingerprint"],
                "method": "Flat-PTO",
                "seed": int(seed),
                "flat_input_spec": FLAT_INPUT_SPEC,
                "parameter_count": parameter_count(model),
                "model_state": {
                    name: value.detach().cpu() for name, value in model.state_dict().items()
                },
            },
        )
    model.eval()
    probability_parts, amount_parts, location_parts = [], [], []
    batch_size = int(config["inference"]["prediction_batch_size"])
    with torch.inference_mode():
        for left in range(0, len(test["demand"]), batch_size):
            selected = slice(left, min(left + batch_size, len(test["demand"])))
            logits, amount, location = model(
                test["summary"][selected], test["tokens"][selected], test["mask"][selected]
            )
            probability_parts.append(torch.sigmoid(logits).cpu())
            amount_parts.append(amount.cpu())
            location_parts.append(location.cpu())
    probabilities = torch.cat(probability_parts).numpy()
    amounts = torch.cat(amount_parts).numpy()
    locations = torch.cat(location_parts).numpy()
    scales = np.full(len(locations), float(model.new_sigma.detach().cpu()), dtype=np.float32)
    prediction, convolution = flat_convolution_quantile(
        probabilities,
        amounts,
        locations,
        scales,
        tau=float(config["decision"]["tau"]),
        draws=int(flat["convolution_draws"]),
        seed=int(flat["convolution_seed"]),
        batch_size=int(flat["convolution_batch_size"]),
        device=train["summary"].device,
    )
    _atomic_numpy(output, prediction)
    record = {
        "method": "Flat-PTO",
        "seed": int(seed),
        "flat_input_spec": FLAT_INPUT_SPEC,
        "parameter_count": parameter_count(model),
        "final_loss": final_loss,
        "resumed_checkpoint": resumed,
        "seconds": perf_counter() - started,
        "convolution": convolution,
    }
    del model
    return record


def run_neural(
    config: Mapping[str, Any],
    paths: FinalPaths,
    *,
    device_override: str | None = None,
) -> None:
    _ensure_plan(config, paths)
    device_name = device_override or str(config["training"]["device"])
    if device_name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is required by the frozen final configuration")
    device = torch.device(device_name)
    torch.set_num_threads(2)
    train_arrays = _load_arrays_with_allocations(paths, "train")
    test_arrays = _load_arrays_with_allocations(paths, "test")
    train = _tensor_inputs(train_arrays, device)
    test = _tensor_inputs(test_arrays, device)
    records = []
    for seed in map(int, config["training"]["estimator_seeds"]):
        # L3 is the already-trained diagnostic-selected E2E-Set checkpoint.
        for level in ("L0", "L1", "L2"):
            records.append(
                _fit_one_set_model(
                    config,
                    paths,
                    train,
                    test,
                    method=f"P3-{level}",
                    seed=seed,
                    kind="qr",
                    information=level,
                )
            )
        for family in map(str, config["models"]["pto_families"]):
            records.append(
                _fit_one_set_model(
                    config,
                    paths,
                    train,
                    test,
                    method=f"PTO-Set-{family.title()}",
                    seed=seed,
                    kind=family,
                )
            )
        records.append(_fit_one_flat(config, paths, train, test, seed=seed))
        if device.type == "cuda":
            torch.cuda.empty_cache()
    _atomic_json(paths.diagnostics / "neural_complete.json", {"complete": True, "fits": records})


def _load_prediction_matrix(
    paths: FinalPaths,
    method: str,
    seeds: Sequence[int] | None,
    days: int,
) -> np.ndarray:
    selected: Sequence[int | None] = [None] if seeds is None else list(seeds)
    rows = []
    for seed in selected:
        path = _prediction_path(paths, method, seed)
        if not _valid_prediction(path, days):
            raise FileNotFoundError(f"Missing valid final prediction: {path}")
        rows.append(np.asarray(np.load(path, allow_pickle=False), dtype=np.float64))
    return np.stack(rows)


def _align_seed_matrices(left: np.ndarray, right: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    a, b = np.asarray(left, dtype=float), np.asarray(right, dtype=float)
    if a.ndim != 2 or b.ndim != 2 or a.shape[1] != b.shape[1]:
        raise ValueError("Seed matrices must have aligned day columns")
    if a.shape[0] == b.shape[0]:
        return a, b
    if a.shape[0] == 1:
        return np.repeat(a, b.shape[0], axis=0), b
    if b.shape[0] == 1:
        return a, np.repeat(b, a.shape[0], axis=0)
    raise ValueError("Non-singleton methods must use aligned estimator seeds")


def two_way_seed_day_tests(
    predictions: Mapping[str, np.ndarray],
    demand: np.ndarray,
    inventory: np.ndarray,
    pairs: Sequence[tuple[str, str]],
    *,
    tau: float,
    target: float,
    replicates: int,
    seed: int,
    chunk_size: int,
) -> pd.DataFrame:
    """Paired bootstrap over both estimator seeds and test days.

    A deterministic method is broadcast across the random method's five seeds;
    two stochastic methods retain the registered seed pairing.
    """

    cost = {
        method: np.stack(
            [
                daily_outcomes(row, demand, inventory, tau=tau, target=target)["MeanCost"]
                for row in np.asarray(matrix, dtype=float)
            ]
        )
        for method, matrix in predictions.items()
    }
    rows = []
    for offset, (candidate, reference) in enumerate(pairs):
        candidate_cost, reference_cost = _align_seed_matrices(cost[candidate], cost[reference])
        differences = candidate_cost - reference_cost
        seed_count, days = differences.shape
        rng = np.random.default_rng(int(seed) + offset)
        draws = np.empty(int(replicates), dtype=np.float64)
        for start in range(0, int(replicates), int(chunk_size)):
            width = min(int(chunk_size), int(replicates) - start)
            day_index = rng.integers(0, days, size=(width, days))
            seed_index = rng.integers(0, seed_count, size=(width, seed_count))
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
                "candidate": candidate,
                "reference": reference,
                "metric": "MeanCost",
                "difference": estimate,
                "relative_difference": estimate / max(abs(float(reference_cost.mean())), 1e-12),
                "better_if": "negative",
                "bootstrap_se": float(draws.std(ddof=1)),
                "ci_2.5": float(left_ci),
                "ci_97.5": float(right_ci),
                "p_value": float(min(1.0, 2.0 * min(below, above))),
                "exact_seed_sign_flip_p": _exact_seed_sign_flip_p(seed_differences),
                "candidate_seed_wins": int(np.count_nonzero(seed_differences < 0.0)),
                "seeds": int(seed_count),
                "days": int(days),
                "bootstrap_replicates": int(replicates),
                "bootstrap_type": "paired_seed_and_day",
            }
        )
    return pd.DataFrame(holm_adjust(rows))


def _exact_seed_sign_flip_p(differences: np.ndarray) -> float:
    values = np.asarray(differences, dtype=float).reshape(-1)
    observed = abs(float(values.mean()))
    exceed = 0
    total = 0
    for signs in itertools.product((-1.0, 1.0), repeat=len(values)):
        statistic = abs(float(np.mean(values * np.asarray(signs))))
        exceed += int(statistic >= observed - 1e-15)
        total += 1
    return float(exceed / total)


def two_way_seed_day_intervals(
    predictions: Mapping[str, np.ndarray],
    demand: np.ndarray,
    inventory: np.ndarray,
    training_demand: np.ndarray,
    *,
    tau: float,
    target: float,
    replicates: int,
    seed: int,
    chunk_size: int,
) -> pd.DataFrame:
    """95% percentile intervals with paired day and estimator-seed resampling."""

    observed = np.asarray(demand, dtype=float)
    stock = np.asarray(inventory, dtype=float)
    saa = np.full((1, len(observed)), higher_quantile(training_demand, tau), dtype=float)
    matrices = {**{name: np.asarray(value, dtype=float) for name, value in predictions.items()}}
    matrices["SAA"] = saa
    matrices["PerfectForesight"] = observed[None, :]
    outcomes = {
        method: {
            metric: np.stack(
                [daily_outcomes(row, observed, stock, tau=tau, target=target)[metric] for row in matrix]
            )
            for metric in DAILY_METRICS
        }
        for method, matrix in matrices.items()
    }
    saa_cost = outcomes["SAA"]["MeanCost"][0]
    perfect_cost = outcomes["PerfectForesight"]["MeanCost"][0]
    rows = []
    for method_offset, (method, metrics) in enumerate(outcomes.items()):
        seed_count = next(iter(metrics.values())).shape[0]
        rng = np.random.default_rng(int(seed) + 1000 + method_offset)
        draws = {
            metric: np.empty(int(replicates), dtype=np.float64)
            for metric in (*DAILY_METRICS, "P_Perfect")
        }
        for start in range(0, int(replicates), int(chunk_size)):
            width = min(int(chunk_size), int(replicates) - start)
            day_index = rng.integers(0, len(observed), size=(width, len(observed)))
            seed_index = rng.integers(0, seed_count, size=(width, seed_count))
            selected_cost = None
            for metric in DAILY_METRICS:
                seed_day_means = metrics[metric][:, day_index].mean(axis=2).T
                sampled = np.take_along_axis(seed_day_means, seed_index, axis=1).mean(axis=1)
                draws[metric][start : start + width] = sampled
                if metric == "MeanCost":
                    selected_cost = sampled
            saa_draw = saa_cost[day_index].mean(axis=1)
            perfect_draw = perfect_cost[day_index].mean(axis=1)
            draws["P_Perfect"][start : start + width] = perfect_improvement_ratio(
                selected_cost,
                saa_draw,
                perfect_draw,
            )
        point = {
            metric: float(metrics[metric].mean()) for metric in DAILY_METRICS
        }
        point["P_Perfect"] = perfect_improvement_ratio(
            point["MeanCost"], float(saa_cost.mean()), float(perfect_cost.mean())
        )
        for metric, values in draws.items():
            finite = values[np.isfinite(values)]
            left, right = np.quantile(finite, (0.025, 0.975))
            rows.append(
                {
                    "method": method,
                    "metric": metric,
                    "estimate": float(point[metric]),
                    "bootstrap_se": float(finite.std(ddof=1)),
                    "ci_2.5": float(left),
                    "ci_97.5": float(right),
                    "bootstrap_defined": int(len(finite)),
                    "seeds": int(seed_count),
                    "days": int(len(observed)),
                    "bootstrap_replicates": int(replicates),
                    "bootstrap_type": "paired_seed_and_day",
                }
            )
    return pd.DataFrame(rows)


def _save_panel(
    paths: FinalPaths,
    panel: str,
    evaluation: Mapping[str, Any],
    intervals: pd.DataFrame,
    tests: pd.DataFrame,
) -> None:
    paths.results.mkdir(parents=True, exist_ok=True)
    evaluation["summary"].to_csv(paths.results / f"{panel}_summary.csv", index=False)
    evaluation["seed_metrics"].to_csv(paths.results / f"{panel}_seed_metrics.csv", index=False)
    intervals.to_csv(paths.results / f"{panel}_bootstrap_intervals.csv", index=False)
    tests.to_csv(paths.results / f"{panel}_two_way_tests.csv", index=False)
    np.savez_compressed(
        paths.results / f"{panel}_daily_metrics.npz",
        **{
            f"{method}__{metric}": values
            for method, metrics in evaluation["daily"].items()
            for metric, values in metrics.items()
        },
    )


def _import_p2_results(paths: FinalPaths) -> None:
    mapping = {
        "summary.csv": "p2_summary.csv",
        "seed_metrics.csv": "p2_seed_metrics.csv",
        "pairwise_seed.csv": "p2_pairwise_seed.csv",
        "pairwise_two_way_bootstrap.csv": "p2_two_way_tests.csv",
        "selection.json": "p2_selection.json",
    }
    for source_name, target_name in mapping.items():
        _atomic_copy(paths.pooling / "results" / source_name, paths.results / target_name)


def run_evaluate(config: Mapping[str, Any], paths: FinalPaths) -> None:
    _ensure_plan(config, paths)
    train, _ = load_split(paths.data / "train.npz")
    test, _ = load_split(paths.data / "test.npz")
    days = len(test["demand"])
    seeds = list(map(int, config["training"]["estimator_seeds"]))
    _require_flat_artifacts_current(config, paths, seeds, days)
    p1 = {
        method: _load_prediction_matrix(
            paths,
            method,
            None if method in DETERMINISTIC_METHODS else seeds,
            days,
        )
        for method in P1_METHODS
    }
    common = dict(
        demand=test["demand"],
        inventory=test["inventory"],
        training_demand=train["demand"],
        tau=float(config["decision"]["tau"]),
        target=float(config["decision"]["target_inventory"]),
    )
    inference = config["inference"]
    bootstrap_common = dict(
        tau=common["tau"],
        target=common["target"],
        replicates=int(inference["bootstrap_replicates"]),
        seed=int(inference["bootstrap_seed"]),
        chunk_size=int(inference["bootstrap_chunk"]),
    )
    p1_evaluation = evaluate_methods(p1, **common)
    p1_pairs = [("E2E-Set", method) for method in P1_METHODS if method != "E2E-Set"]
    p1_intervals = two_way_seed_day_intervals(
        p1,
        test["demand"],
        test["inventory"],
        train["demand"],
        **bootstrap_common,
    )
    p1_tests = two_way_seed_day_tests(
        p1,
        test["demand"],
        test["inventory"],
        p1_pairs,
        **bootstrap_common,
    )
    _save_panel(paths, "p1", p1_evaluation, p1_intervals, p1_tests)

    p3 = {
        level: _load_prediction_matrix(paths, method, seeds, days)
        for level, method in P3_SOURCE.items()
    }
    p3_evaluation = evaluate_methods(p3, **common)
    p3_intervals = two_way_seed_day_intervals(
        p3,
        test["demand"],
        test["inventory"],
        train["demand"],
        **bootstrap_common,
    )
    p3_tests = two_way_seed_day_tests(
        p3,
        test["demand"],
        test["inventory"],
        [("L1", "L0"), ("L2", "L1"), ("L3", "L2")],
        **bootstrap_common,
    )
    _save_panel(paths, "p3", p3_evaluation, p3_intervals, p3_tests)
    _import_p2_results(paths)
    _atomic_json(
        paths.results / "complete.json",
        {
            "complete": True,
            "protocol_version": PROTOCOL_VERSION,
            "config_fingerprint": config["_fingerprint"],
            "panels": ["p1", "p2", "p3"],
            "main_model": "E2E-Set",
            "pooling": "mean",
            "bootstrap_type": "paired_seed_and_day",
            "bootstrap_replicates": int(inference["bootstrap_replicates"]),
            "oracle": False,
        },
    )


def _status(config: Mapping[str, Any], paths: FinalPaths) -> dict[str, Any]:
    seeds = list(map(int, config["training"]["estimator_seeds"]))
    test, _ = load_split(paths.data / "test.npz")
    days = len(test["demand"])
    predictions = []
    for method in P1_METHODS:
        selected: Sequence[int | None] = [None] if method in DETERMINISTIC_METHODS else seeds
        predictions.extend(_prediction_path(paths, method, seed) for seed in selected)
    for method in ("P3-L0", "P3-L1", "P3-L2"):
        predictions.extend(_prediction_path(paths, method, seed) for seed in seeds)
    return {
        "plan": (paths.root / "plan.json").exists(),
        "import_manifest": (paths.root / "import_manifest.json").exists(),
        "predictions": {
            "valid": int(sum(bool(_valid_prediction(path, days)) for path in predictions)),
            "expected": len(predictions),
        },
        "results": {
            name: (paths.results / name).exists()
            for name in ("p1_summary.csv", "p2_summary.csv", "p3_summary.csv", "complete.json")
        },
    }


def run_all(
    config: Mapping[str, Any],
    paths: FinalPaths,
    *,
    device_override: str | None = None,
) -> None:
    run_prepare(config, paths)
    run_import(config, paths, device_override=device_override)
    # The shared KD-tree neighborhood stage is CPU-bound and can overlap the
    # new neural fits on GPU.
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = (
            pool.submit(run_wsaa_neighborhood, config, paths),
            pool.submit(run_neural, config, paths, device_override=device_override),
        )
        for future in futures:
            future.result()
    run_evaluate(config, paths)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "stage",
        choices=("plan", "prepare", "import", "wsaa", "neural", "evaluate", "all", "status"),
    )
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--device", choices=("cuda", "cpu"))
    arguments = parser.parse_args(argv)
    config = load_config(arguments.config)
    paths = final_paths(config)
    if arguments.stage == "plan":
        _ensure_plan(config, paths)
        print(json.dumps(_read_json(paths.root / "plan.json"), indent=2, ensure_ascii=False))
    elif arguments.stage == "prepare":
        run_prepare(config, paths)
    elif arguments.stage == "import":
        run_import(config, paths, device_override=arguments.device)
    elif arguments.stage == "wsaa":
        run_wsaa(config, paths, device_override=arguments.device)
    elif arguments.stage == "neural":
        run_neural(config, paths, device_override=arguments.device)
    elif arguments.stage == "evaluate":
        run_evaluate(config, paths)
    elif arguments.stage == "all":
        run_all(config, paths, device_override=arguments.device)
    else:
        print(json.dumps(_status(config, paths), indent=2, ensure_ascii=False))


__all__ = [
    "DEFAULT_CONFIG",
    "DETERMINISTIC_METHODS",
    "LEGACY_PREDICTION_IMPORTS",
    "P1_METHODS",
    "P3_SOURCE",
    "PROTOCOL_VERSION",
    "final_paths",
    "load_config",
    "main",
    "run_all",
    "run_evaluate",
    "run_import",
    "run_neural",
    "run_prepare",
    "run_wsaa",
    "sha256_file",
    "two_way_seed_day_tests",
    "two_way_seed_day_intervals",
]
