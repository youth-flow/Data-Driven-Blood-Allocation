"""Select the MDCEV interaction rank and gamma anchor by 2019 decision cost.

The search is deliberately isolated from the frozen 2020 evaluation workflow:

* calibration and MLE use 2013--2018 only;
* model selection uses 2019 only;
* 2020 rows may be present in the unified fold but are never used for fitting
  or model selection;
* every candidate receives common random numbers;
* the winner minimizes 2019 MeanCost among formally converged MLE fits;
* only aggregate diagnostics and fitted parameters are serialized.

Patient rows, simulated paths, and day-level predictions remain in memory.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import sys
from typing import Any, Iterable

import numpy as np
import pandas as pd
import torch


ROOT = Path(__file__).resolve().parents[1]
for source in (ROOT / "src", ROOT / "MECH-DGP" / "src"):
    sys.path.insert(0, str(source))

from axid_synthetic.generator_mech import MECHDGP  # noqa: E402
from axid_synthetic.linear_mdcev import (  # noqa: E402
    LinearMDCEVFit,
    LinearRankFit,
    fit_linear_mdcev_rank,
    packed_linear_mdcev_training_data,
)
from axid_synthetic.mech_calibration import (  # noqa: E402
    DAY_OPERATIONAL_FEATURES,
    PATIENT_FEATURES,
    MECHCalibration,
)
from dat_study.data import FoldData  # noqa: E402
from dat_study.evaluation import (  # noqa: E402
    daily_decision_metrics,
    higher_quantile,
    paired_moving_block_bootstrap,
)
from dat_study.io import sha256  # noqa: E402


TRAIN_END = "2018-12-28"
VALIDATION_START = "2019-01-01"
VALIDATION_END = "2019-12-28"
TEST_START = "2020-01-01"
TEST_END = "2020-11-30"


def _atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True, default=str),
        encoding="utf-8",
    )
    temporary.replace(path)


def _atomic_csv(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    pd.DataFrame(list(rows)).to_csv(temporary, index=False)
    temporary.replace(path)


def _merge_csv_rows(
    path: Path,
    rows: Iterable[dict[str, Any]],
    *,
    key_fields: tuple[str, ...],
    sort_key=None,
) -> list[dict[str, Any]]:
    """Merge aggregate rows atomically without losing earlier search rounds."""

    merged: dict[tuple[str, ...], dict[str, Any]] = {}
    if path.exists():
        existing = pd.read_csv(path).to_dict(orient="records")
        for row in existing:
            merged[tuple(str(row[field]) for field in key_fields)] = row
    for row in rows:
        value = dict(row)
        merged[tuple(str(value[field]) for field in key_fields)] = value
    result = list(merged.values())
    if sort_key is not None:
        result.sort(key=sort_key)
    _atomic_csv(path, result)
    return result


def _cache_identity(value: Any) -> str:
    payload = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _validation_fingerprint(
    daily: pd.DataFrame,
    orders: pd.DataFrame,
    training_demand: np.ndarray,
) -> str:
    """Hash exactly the held-out inputs used by the decision-cost evaluation."""

    digest = hashlib.sha256()
    frames = (
        daily[["decision_day", "D", "It", *DAY_OPERATIONAL_FEATURES]],
        orders[["decision_day", "order_key", *PATIENT_FEATURES]],
    )
    for frame in frames:
        digest.update(str(frame.shape).encode("ascii"))
        hashed = pd.util.hash_pandas_object(frame, index=False, categorize=True).to_numpy(dtype=np.uint64)
        digest.update(hashed.tobytes())
    values = np.ascontiguousarray(np.asarray(training_demand, dtype=np.float64))
    digest.update(str(values.shape).encode("ascii"))
    digest.update(values.tobytes())
    return digest.hexdigest()


def _write_or_validate_search_contract(output: Path, contract: dict[str, Any]) -> str:
    """Bind one output directory to one immutable validation experiment."""

    identity = _cache_identity(contract)
    path = output / "search_contract.json"
    expected = {**contract, "cache_identity": identity}
    if path.exists():
        observed = json.loads(path.read_text(encoding="utf-8"))
        if observed != expected:
            raise ValueError("The search output directory belongs to a different validation experiment")
    else:
        existing = [
            item
            for item in output.iterdir()
            if item.name not in {path.name, "calibration_2013_2018.json"}
        ]
        if existing:
            raise ValueError(
                "The search output directory contains unversioned cache files; use a new --output directory"
            )
        _atomic_json(path, expected)
    return identity


def _cached_evaluation_rows(
    output: Path,
    profile: str,
    cache_identity: str | None = None,
) -> list[dict[str, Any]]:
    """Recover aggregate evaluations after an interrupted or older adaptive run."""

    recovered: dict[str, dict[str, Any]] = {}
    for path in (output / "evaluations").glob(f"*_{profile}_*.json"):
        row = json.loads(path.read_text(encoding="utf-8"))
        if row.get("profile") != profile or "candidate" not in row:
            continue
        if cache_identity is not None and row.get("cache_identity") != cache_identity:
            continue
        candidate = str(row["candidate"])
        if candidate not in recovered or int(row.get("draws", 0)) > int(recovered[candidate].get("draws", 0)):
            recovered[candidate] = row
    return list(recovered.values())


def _converged_rows(rows: Iterable[dict[str, Any]], stage: str) -> list[dict[str, Any]]:
    eligible = [row for row in rows if str(row.get("converged", False)).lower() == "true"]
    if not eligible:
        raise RuntimeError(f"No converged MDCEV candidate is available for {stage}")
    return eligible


def _validate_three_way_contract(processed: Path, train_end: str, validation_start: str, validation_end: str) -> None:
    """Reject any fold whose learned preprocessing can see validation/test data."""

    required = {
        "train_start": "2013-01-18",
        "train_end": str(train_end),
        "validation_start": str(validation_start),
        "validation_end": str(validation_end),
        "test_start": TEST_START,
        "test_end": TEST_END,
    }
    split_path = processed / "split_manifest.json"
    state_path = processed / "preprocessing_state.json"
    schema_path = processed / "data_feature_schema.json"
    if not all(path.exists() for path in (split_path, state_path, schema_path)):
        raise FileNotFoundError("The strict three-way fold is missing split, preprocessing, or schema metadata")
    split = json.loads(split_path.read_text(encoding="utf-8-sig"))
    state = json.loads(state_path.read_text(encoding="utf-8-sig"))
    schema = json.loads(schema_path.read_text(encoding="utf-8-sig"))
    if any(str(split.get(name)) != expected for name, expected in required.items()):
        raise ValueError("Search requires 2013--2018 train, 2019 validation, and untouched 2020 test windows")
    if set(split.get("evaluation_roles", [])) != {"validation", "test"}:
        raise ValueError("Search requires independent validation and test roles")
    if int(split.get("boundary_separation_days", -1)) != 3:
        raise ValueError("Search requires a three-day request-overlap gap at both boundaries")
    if str(state.get("feature_fit_end")) != str(train_end):
        raise ValueError("Preprocessing state must be fitted only through 2018")
    temporal = schema.get("temporal", {})
    if str(temporal.get("feature_fit_end")) != str(train_end) or temporal.get("fold") != "study2019_2020":
        raise ValueError("Feature construction does not belong to the strict study2019_2020 fold")


def _anchor_slug(anchor: float) -> str:
    return f"{float(anchor):.8g}".replace("-", "m").replace(".", "p")


def _candidate_name(rank: int, anchor: float) -> str:
    return f"r{int(rank)}_g{_anchor_slug(anchor)}"


def _rank_fit_from_artifact(fitted: LinearMDCEVFit) -> LinearRankFit:
    """Reconstruct a warm-start object without serializing private rows."""

    if len(fitted.diagnostics) != 1:
        raise ValueError("Each search artifact must contain exactly one rank diagnostic")
    diagnostic = fitted.diagnostics[0]
    return LinearRankFit(
        rank=int(fitted.selected_rank),
        log_likelihood=float(diagnostic["log_likelihood"]),
        bic=float(diagnostic["bic"]),
        effective_parameters=int(diagnostic["effective_parameters"]),
        allocated_parameters=int(diagnostic["allocated_parameters"]),
        gumbel_scale=float(fitted.gumbel_scale),
        gumbel_scale_mode=str(fitted.gumbel_scale_mode),
        day_shock_scale=float(fitted.day_shock_scale),
        gradient_inf=float(diagnostic["gradient_inf"]),
        quadrature_error_per_day=float(diagnostic["quadrature_error_per_day"]),
        observation_bin_width=fitted.observation_bin_width,
        state_dict={name: torch.as_tensor(value, dtype=torch.float64) for name, value in fitted.state.items()},
        converged=bool(diagnostic["converged"]),
        gamma_intercept_mode=str(fitted.gamma_intercept_mode),
        gamma_intercept_anchor=fitted.gamma_intercept_anchor,
    )


def _load_or_fit_calibration(processed: Path, output: Path, train_end: str) -> MECHCalibration:
    calibration_path = output / "calibration_2013_2018.json"
    if calibration_path.exists():
        calibration = MECHCalibration.load(calibration_path)
        if calibration.metadata.get("train_end") != train_end:
            raise ValueError("Existing search calibration has a different training cutoff")
        if calibration.metadata.get("processed_manifest_sha256") != sha256(processed / "manifest.json"):
            raise ValueError("Existing search calibration belongs to a different processed fold")
        return calibration
    calibration = MECHCalibration.fit(processed, train_end=train_end)
    if calibration.metadata.get("train_end") != train_end:
        raise RuntimeError("Calibration did not preserve the requested 2013--2018 cutoff")
    calibration.save(calibration_path)
    return calibration


def _load_validation(processed: Path, train_end: str, start: str, end: str, smoke: bool):
    """Read the immutable fold and keep validation rows only in memory."""

    fold = FoldData(processed)
    if list(fold.order_num_cols) != list(PATIENT_FEATURES):
        raise ValueError("Processed fold does not provide the fixed 17 patient features")
    if list(fold.day_cols) != list(DAY_OPERATIONAL_FEATURES):
        raise ValueError("Processed fold does not provide the fixed 22 day features")
    daily = fold.daily_split("validation")
    daily = daily.loc[daily["decision_day"].between(pd.Timestamp(start), pd.Timestamp(end))].copy()
    daily = daily.sort_values("decision_day", kind="stable").reset_index(drop=True)
    if smoke:
        daily = daily.head(16).copy()
    if daily.empty or daily["decision_day"].duplicated().any():
        raise ValueError("The 2019 validation window is empty or duplicated")
    orders = fold.order_split("validation")
    orders = orders.loc[orders["decision_day"].isin(daily["decision_day"])].copy()
    orders = orders.sort_values(["decision_day", "order_key"], kind="stable").reset_index(drop=True)
    training = fold.daily_split("train")
    training = training.loc[training["decision_day"] <= pd.Timestamp(train_end)].copy()
    if training.empty:
        raise ValueError("No 2013--2018 days are available for the SAA reference")
    return fold, daily, orders, training["D"].to_numpy(float)


def _fit_artifact(
    *,
    packed,
    calibration: MECHCalibration,
    output: Path,
    rank: int,
    anchor: float,
    warm_start: LinearRankFit | None,
    profile: str,
    args: argparse.Namespace,
) -> tuple[LinearRankFit, Path]:
    name = _candidate_name(rank, anchor)
    artifact_path = output / "models" / f"{name}_{profile}.npz"
    if artifact_path.exists() and not args.force_fit:
        artifact = LinearMDCEVFit.load(artifact_path)
        if artifact.calibration_fingerprint != calibration.fingerprint():
            raise ValueError(f"{artifact_path.name} uses a different calibration")
        if artifact.selected_rank != int(rank) or not np.isclose(
            float(artifact.gamma_intercept_anchor), float(anchor), rtol=0.0, atol=1e-12
        ):
            raise ValueError(f"{artifact_path.name} does not match its candidate name")
        return _rank_fit_from_artifact(artifact), artifact_path
    if artifact_path.exists():
        existing = LinearMDCEVFit.load(artifact_path)
        if existing.calibration_fingerprint != calibration.fingerprint():
            raise ValueError(f"{artifact_path.name} uses a different calibration")
        if existing.selected_rank != int(rank) or not np.isclose(
            float(existing.gamma_intercept_anchor), float(anchor), rtol=0.0, atol=1e-12
        ):
            raise ValueError(f"{artifact_path.name} does not match its candidate name")
        warm_start = _rank_fit_from_artifact(existing)

    if profile == "screen":
        starts = 1
        adam_steps = args.screen_adam_steps
        lbfgs_steps = args.screen_lbfgs_steps
    elif profile == "final":
        starts = args.final_starts
        adam_steps = args.final_adam_steps
        lbfgs_steps = args.final_lbfgs_steps
    else:
        raise ValueError("Unknown fit profile")
    print(
        f"FIT {profile} rank={rank} gamma_anchor={anchor:g} starts={starts} adam={adam_steps} lbfgs={lbfgs_steps}",
        flush=True,
    )
    fitted = fit_linear_mdcev_rank(
        packed,
        rank=int(rank),
        warm_start=warm_start,
        starts=int(starts),
        adam_steps=int(adam_steps),
        adam_learning_rate=float(args.learning_rate),
        lbfgs_steps=int(lbfgs_steps),
        seed=int(args.fit_seed + 100_003 * int(rank) + round(100 * float(anchor))),
        gradient_tolerance=float(args.gradient_tolerance),
        quadrature_nodes=int(args.quadrature_nodes),
        validation_nodes=int(args.validation_nodes),
        fixed_gamma_intercept=math.log(float(anchor)),
        estimate_gumbel_scale=True,
        device="cpu",
    )
    if profile == "final" and args.refine_lbfgs_steps:
        fitted = fit_linear_mdcev_rank(
            packed,
            rank=int(rank),
            warm_start=fitted,
            starts=1,
            adam_steps=0,
            adam_learning_rate=float(args.learning_rate),
            lbfgs_steps=int(args.refine_lbfgs_steps),
            seed=int(args.fit_seed + 200_003 * int(rank) + round(100 * float(anchor))),
            gradient_tolerance=float(args.gradient_tolerance),
            quadrature_nodes=int(args.quadrature_nodes),
            validation_nodes=int(args.validation_nodes),
            fixed_gamma_intercept=math.log(float(anchor)),
            estimate_gumbel_scale=True,
            device="cpu",
        )
    artifact = LinearMDCEVFit.from_rank_fit(fitted, calibration.fingerprint())
    artifact.save(artifact_path)
    return fitted, artifact_path


def _simulate_quantiles(
    calibration: MECHCalibration,
    artifact_path: Path,
    daily: pd.DataFrame,
    orders: pd.DataFrame,
    *,
    draws: int,
    tau: float,
    chunk_paths: int,
    seed: int,
) -> np.ndarray:
    artifact = LinearMDCEVFit.load(artifact_path)
    mechanism = MECHDGP(calibration, artifact)
    grouped = orders.groupby("decision_day", sort=False).indices
    quantiles = np.empty(len(daily), dtype=float)
    for position, row in enumerate(daily.itertuples(index=False)):
        indices = np.asarray(grouped.get(row.decision_day, np.empty(0, dtype=np.int64)), dtype=np.int64)
        patients = orders.iloc[indices][PATIENT_FEATURES].to_numpy(float)
        day_state = np.asarray([getattr(row, name) for name in DAY_OPERATIONAL_FEATURES], dtype=float)
        simulations = mechanism.simulate_conditional_demand(
            patients,
            day_state,
            float(row.It),
            draws=int(draws),
            chunk_paths=int(chunk_paths),
            seed=int(seed) + position,
        )
        quantiles[position] = np.quantile(simulations, float(tau), method="higher")
        if (position + 1) % 60 == 0 or position + 1 == len(daily):
            print(f"  MC {position + 1}/{len(daily)} days ({draws} paths)", flush=True)
    if not np.isfinite(quantiles).all() or (quantiles < 0).any():
        raise RuntimeError("Conditional MDCEV quantiles are invalid")
    return quantiles


def _aggregate_result(
    *,
    name: str,
    rank_fit: LinearRankFit,
    anchor: float,
    profile: str,
    artifact_path: Path,
    quantiles: np.ndarray,
    daily: pd.DataFrame,
    training_demand: np.ndarray,
    tau: float,
    target: float,
    draws: int,
    seed: int,
) -> dict[str, Any]:
    demand = daily["D"].to_numpy(float)
    inventory = daily["It"].to_numpy(float)
    saa_quantile = higher_quantile(training_demand, tau)
    metrics = daily_decision_metrics(quantiles, demand, inventory, tau, target, saa_quantile)
    mean_cost = float(metrics["MeanCost"].mean())
    saa_cost = float(metrics["SAA_Cost"].mean())
    if saa_cost <= 0:
        raise ValueError("The SAA validation cost must be positive")
    return {
        "candidate": name,
        "profile": profile,
        "rank": int(rank_fit.rank),
        "gamma_anchor": float(anchor),
        "log_likelihood": float(rank_fit.log_likelihood),
        "bic": float(rank_fit.bic),
        "effective_parameters": int(rank_fit.effective_parameters),
        "allocated_parameters": int(rank_fit.allocated_parameters),
        "converged": bool(rank_fit.converged),
        "gradient_inf": float(rank_fit.gradient_inf),
        "quadrature_error_per_day": float(rank_fit.quadrature_error_per_day),
        "gumbel_scale": float(rank_fit.gumbel_scale),
        "day_shock_scale": float(rank_fit.day_shock_scale),
        "draws": int(draws),
        "mc_seed": int(seed),
        "validation_days": int(len(daily)),
        "saa_training_quantile": float(saa_quantile),
        "saa_MeanCost": saa_cost,
        "MeanCost": mean_cost,
        "P_vs_SAA": float(1.0 - mean_cost / saa_cost),
        f"Coverage_{tau:g}": float(metrics["Coverage"].mean()),
        f"SL_{target:g}": float(metrics["SL"].mean()),
        "Pinball": float(metrics["Pinball"].mean()),
        "mean_allocation": float(metrics["Allocation"].mean()),
        "zero_allocation_share": float((metrics["Allocation"] == 0).mean()),
        "artifact": str(artifact_path.resolve()),
        "artifact_sha256": sha256(artifact_path),
    }


def _evaluate_candidate(
    *,
    rank_fit: LinearRankFit,
    anchor: float,
    profile: str,
    artifact_path: Path,
    calibration: MECHCalibration,
    daily: pd.DataFrame,
    orders: pd.DataFrame,
    training_demand: np.ndarray,
    draws: int,
    args: argparse.Namespace,
    force_paths: bool = False,
) -> tuple[dict[str, Any], np.ndarray | None]:
    name = _candidate_name(rank_fit.rank, anchor)
    result_path = args.output / "evaluations" / f"{name}_{profile}_{int(draws)}.json"
    if result_path.exists() and not force_paths:
        result = json.loads(result_path.read_text(encoding="utf-8"))
        compatible = (
            result.get("artifact_sha256") == sha256(artifact_path)
            and int(result.get("draws", -1)) == int(draws)
            and result.get("cache_identity") == args.cache_identity
            and result.get("calibration_fingerprint") == calibration.fingerprint()
            and np.isclose(float(result.get("tau", np.nan)), float(args.tau), rtol=0.0, atol=1e-12)
            and np.isclose(float(result.get("target", np.nan)), float(args.target), rtol=0.0, atol=1e-12)
            and int(result.get("mc_seed", -1)) == int(args.mc_seed)
            and int(result.get("chunk_paths", -1)) == int(args.chunk_paths)
        )
        if not compatible:
            raise ValueError(f"Cached evaluation {result_path.name} is incompatible")
        return result, None
    print(f"EVAL {profile} rank={rank_fit.rank} gamma_anchor={anchor:g} draws={draws}", flush=True)
    quantiles = _simulate_quantiles(
        calibration,
        artifact_path,
        daily,
        orders,
        draws=int(draws),
        tau=float(args.tau),
        chunk_paths=int(args.chunk_paths),
        seed=int(args.mc_seed),
    )
    result = _aggregate_result(
        name=name,
        rank_fit=rank_fit,
        anchor=anchor,
        profile=profile,
        artifact_path=artifact_path,
        quantiles=quantiles,
        daily=daily,
        training_demand=training_demand,
        tau=float(args.tau),
        target=float(args.target),
        draws=int(draws),
        seed=int(args.mc_seed),
    )
    result.update(
        cache_identity=args.cache_identity,
        calibration_fingerprint=calibration.fingerprint(),
        tau=float(args.tau),
        target=float(args.target),
        chunk_paths=int(args.chunk_paths),
    )
    _atomic_json(result_path, result)
    print(
        f"  COST {result['MeanCost']:.6f}  P_vs_SAA {result['P_vs_SAA']:.6f}  "
        f"coverage {result[f'Coverage_{args.tau:g}']:.6f}",
        flush=True,
    )
    return result, quantiles


def _screen(
    packed,
    calibration: MECHCalibration,
    daily: pd.DataFrame,
    orders: pd.DataFrame,
    training_demand: np.ndarray,
    args: argparse.Namespace,
) -> list[dict[str, Any]]:
    results: dict[str, dict[str, Any]] = {}

    def candidate(rank: int, anchor: float, warm: LinearRankFit | None):
        fitted, artifact = _fit_artifact(
            packed=packed,
            calibration=calibration,
            output=args.output,
            rank=rank,
            anchor=anchor,
            warm_start=warm,
            profile="screen",
            args=args,
        )
        result, _ = _evaluate_candidate(
            rank_fit=fitted,
            anchor=anchor,
            profile="screen",
            artifact_path=artifact,
            calibration=calibration,
            daily=daily,
            orders=orders,
            training_demand=training_demand,
            draws=args.screen_draws,
            args=args,
        )
        results[result["candidate"]] = result
        return fitted

    # Coordinate 1: rank at the empirical Q.90 anchor.
    warm = None
    rank_fits: dict[int, LinearRankFit] = {}
    for rank in args.ranks:
        warm = candidate(rank, args.initial_anchor, warm)
        rank_fits[int(rank)] = warm
    initial_rows = [results[_candidate_name(rank, args.initial_anchor)] for rank in args.ranks]
    initial_eligible = _converged_rows(initial_rows, f"rank screening at gamma={args.initial_anchor:g}")
    best_rank = int(min(initial_eligible, key=lambda row: float(row["MeanCost"]))["rank"])
    anchor_root = rank_fits[best_rank]
    print(f"SCREEN best rank at anchor {args.initial_anchor:g}: {best_rank}", flush=True)

    # Coordinate 2: walk down and up from the anchor using adjacent warm starts.
    lower = sorted((a for a in args.anchors if a < args.initial_anchor), reverse=True)
    upper = sorted(a for a in args.anchors if a > args.initial_anchor)
    results.setdefault(
        _candidate_name(best_rank, args.initial_anchor), results[_candidate_name(best_rank, args.initial_anchor)]
    )
    warm = anchor_root
    for anchor in lower:
        warm = candidate(best_rank, anchor, warm)
    warm = anchor_root
    for anchor in upper:
        warm = candidate(best_rank, anchor, warm)
    anchor_rows = [results[_candidate_name(best_rank, anchor)] for anchor in args.anchors]
    anchor_eligible = _converged_rows(anchor_rows, f"gamma screening at rank={best_rank}")
    best_anchor = float(min(anchor_eligible, key=lambda row: float(row["MeanCost"]))["gamma_anchor"])
    print(f"SCREEN best anchor at rank {best_rank}: {best_anchor:g}", flush=True)

    # Coordinate 3: recheck the full rank grid at the cost-best anchor.
    if not np.isclose(best_anchor, args.initial_anchor, rtol=0.0, atol=1e-12):
        warm = None
        for rank in args.ranks:
            warm = candidate(rank, best_anchor, warm)

    ordered = _merge_csv_rows(
        args.output / "screen_summary.csv",
        [*_cached_evaluation_rows(args.output, "screen", args.cache_identity), *results.values()],
        key_fields=("candidate",),
        sort_key=lambda row: (float(row["MeanCost"]), int(row["rank"]), float(row["gamma_anchor"])),
    )
    best_screen_candidate = min(
        _converged_rows(ordered, "canonical screen selection"),
        key=lambda row: float(row["MeanCost"]),
    )
    _atomic_json(
        args.output / "screen_selection.json",
        {
            "selection_metric": "2019_MeanCost",
            "minimum_is_best": True,
            "best_screen_candidate": best_screen_candidate,
            "candidate_count": len(ordered),
            "common_random_numbers": True,
        },
    )
    return ordered


def _load_screen_rows(output: Path) -> list[dict[str, Any]]:
    path = output / "screen_summary.csv"
    if not path.exists():
        raise FileNotFoundError("Run --phase screen before --phase refine")
    frame = pd.read_csv(path)
    if frame.empty:
        raise ValueError("The screen summary is empty")
    return frame.to_dict(orient="records")


def _ensure_winner_prediction(
    predictions: dict[str, np.ndarray],
    winner: dict[str, Any],
    calibration: MECHCalibration,
    daily: pd.DataFrame,
    orders: pd.DataFrame,
    args: argparse.Namespace,
) -> None:
    """Recreate a cached winner's paths before paired inference when needed."""

    winner_name = str(winner["candidate"])
    if winner_name in predictions:
        return
    winner_artifact = Path(str(winner["artifact"]))
    if not winner_artifact.is_file() or sha256(winner_artifact) != str(winner["artifact_sha256"]):
        raise RuntimeError("The cached winning model is missing or has changed; cannot run paired bootstrap")
    predictions[winner_name] = _simulate_quantiles(
        calibration,
        winner_artifact,
        daily,
        orders,
        draws=int(winner["draws"]),
        tau=float(args.tau),
        chunk_paths=int(args.chunk_paths),
        seed=int(winner["mc_seed"]),
    )


def _refine(
    packed,
    calibration: MECHCalibration,
    daily: pd.DataFrame,
    orders: pd.DataFrame,
    training_demand: np.ndarray,
    screen_rows: list[dict[str, Any]],
    args: argparse.Namespace,
) -> list[dict[str, Any]]:
    unique = {}
    for row in sorted(screen_rows, key=lambda value: float(value["MeanCost"])):
        unique.setdefault(str(row["candidate"]), row)
    if args.refine_candidates:
        missing = sorted(set(args.refine_candidates) - set(unique))
        if missing:
            raise ValueError(f"Unknown refine candidates: {missing}")
        selected = [unique[name] for name in args.refine_candidates]
    else:
        selected = _converged_rows(unique.values(), "formal-refinement screening")[: int(args.top_k)]
    final_rows = []
    predictions: dict[str, np.ndarray] = {
        "SAA": np.full(len(daily), higher_quantile(training_demand, args.tau), dtype=float)
    }
    for row in selected:
        rank, anchor = int(row["rank"]), float(row["gamma_anchor"])
        screen_artifact = LinearMDCEVFit.load(Path(str(row["artifact"])))
        screen_fit = _rank_fit_from_artifact(screen_artifact)
        final_fit, final_artifact = _fit_artifact(
            packed=packed,
            calibration=calibration,
            output=args.output,
            rank=rank,
            anchor=anchor,
            warm_start=screen_fit,
            profile="final",
            args=args,
        )
        result, quantiles = _evaluate_candidate(
            rank_fit=final_fit,
            anchor=anchor,
            profile="final",
            artifact_path=final_artifact,
            calibration=calibration,
            daily=daily,
            orders=orders,
            training_demand=training_demand,
            draws=args.final_draws,
            args=args,
            force_paths=True,
        )
        final_rows.append(result)
        predictions[result["candidate"]] = np.asarray(quantiles, float)

    canonical_rows = _merge_csv_rows(
        args.output / "final_summary.csv",
        [*_cached_evaluation_rows(args.output, "final", args.cache_identity), *final_rows],
        key_fields=("candidate",),
        sort_key=lambda row: (float(row["MeanCost"]), int(row["rank"]), float(row["gamma_anchor"])),
    )
    eligible = _converged_rows(canonical_rows, "formal model selection")
    winner = min(eligible, key=lambda row: float(row["MeanCost"]))
    _ensure_winner_prediction(predictions, winner, calibration, daily, orders, args)

    demand = daily["D"].to_numpy(float)
    inventory = daily["It"].to_numpy(float)
    for block_days, suffix, seed in ((7, "7d", args.bootstrap_seed), (14, "14d", args.bootstrap_seed + 1)):
        rows = paired_moving_block_bootstrap(
            predictions,
            "SAA",
            demand,
            inventory,
            training_demand,
            args.tau,
            args.target,
            replicates=args.bootstrap_replicates,
            block_days=block_days,
            seed=seed,
        )
        _merge_csv_rows(
            args.output / f"paired_block_bootstrap_{suffix}.csv",
            rows,
            key_fields=("candidate", "reference", "metric", "block_days"),
            sort_key=lambda row: (str(row["candidate"]), str(row["metric"])),
        )
    _atomic_json(
        args.output / "selected_model.json",
        {
            "selection_metric": "2019_MeanCost",
            "minimum_is_best": True,
            "eligibility": "formal_MLE_converged",
            "winner": winner,
            "screen_top_k_refined_this_run": int(args.top_k),
            "canonical_refined_candidates": len(canonical_rows),
            "common_random_numbers": True,
            "bootstrap": {"replicates": args.bootstrap_replicates, "block_days": [7, 14]},
        },
    )
    return canonical_rows


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--processed",
        type=Path,
        default=ROOT / "Data" / "processed_study2019_2020" / "study2019_2020",
    )
    parser.add_argument("--output", type=Path, default=ROOT / "outputs" / "new" / "mdcev_selection_2019")
    parser.add_argument("--phase", choices=("screen", "refine", "all"), default="all")
    parser.add_argument("--train-end", default=TRAIN_END)
    parser.add_argument("--validation-start", default=VALIDATION_START)
    parser.add_argument("--validation-end", default=VALIDATION_END)
    parser.add_argument("--ranks", type=int, nargs="+", default=[0, 1, 2, 4, 8])
    parser.add_argument(
        "--anchors",
        type=float,
        nargs="+",
        default=[2.0, 3.0, 4.0, 4.5, 6.0, 8.0, 12.0, 16.0, 24.0, 32.0, 48.0, 64.0, 128.0],
    )
    parser.add_argument("--initial-anchor", type=float, default=4.0)
    parser.add_argument("--screen-draws", type=int, default=512)
    parser.add_argument("--final-draws", type=int, default=2048)
    parser.add_argument("--chunk-paths", type=int, default=256)
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument(
        "--refine-candidates",
        nargs="+",
        default=None,
        help="Explicit candidate names to refine instead of taking the cost-best top-k",
    )
    parser.add_argument("--tau", type=float, default=0.9)
    parser.add_argument("--target", type=float, default=280.0)
    parser.add_argument("--fit-seed", type=int, default=20261201)
    parser.add_argument("--mc-seed", type=int, default=2026111401)
    parser.add_argument("--bootstrap-seed", type=int, default=20261130)
    parser.add_argument("--bootstrap-replicates", type=int, default=2000)
    parser.add_argument("--screen-adam-steps", type=int, default=300)
    parser.add_argument("--screen-lbfgs-steps", type=int, default=100)
    parser.add_argument("--final-starts", type=int, default=3)
    parser.add_argument("--final-adam-steps", type=int, default=300)
    parser.add_argument("--final-lbfgs-steps", type=int, default=100)
    parser.add_argument("--refine-lbfgs-steps", type=int, default=500)
    parser.add_argument("--learning-rate", type=float, default=0.015)
    parser.add_argument("--gradient-tolerance", type=float, default=1e-4)
    parser.add_argument("--quadrature-nodes", type=int, default=61)
    parser.add_argument("--validation-nodes", type=int, default=101)
    parser.add_argument(
        "--threads", type=int, default=0, help="Torch CPU threads; zero preserves the environment default"
    )
    parser.add_argument(
        "--force-fit",
        action="store_true",
        help="Refine an existing candidate artifact again, using it as the warm start",
    )
    parser.add_argument("--smoke", action="store_true")
    return parser


def main() -> int:
    args = _parser().parse_args()
    args.processed = args.processed.resolve()
    args.output = args.output.resolve() / ("smoke" if args.smoke else "formal")
    if args.threads > 0:
        torch.set_num_threads(int(args.threads))
    if not 0 < args.tau < 1 or min(args.target, args.initial_anchor) <= 0:
        raise ValueError("tau, target, and gamma anchor are invalid")
    args.ranks = sorted(set(int(value) for value in args.ranks))
    args.anchors = sorted(set(float(value) for value in [*args.anchors, args.initial_anchor]))
    if any(value < 0 or value > min(len(PATIENT_FEATURES), len(DAY_OPERATIONAL_FEATURES)) for value in args.ranks):
        raise ValueError("A requested interaction rank is invalid")
    if any(value <= 0 for value in args.anchors):
        raise ValueError("Gamma anchors must be positive")
    if args.smoke:
        args.ranks = [0, 1]
        args.anchors = [2.0, args.initial_anchor]
        args.screen_draws = 16
        args.final_draws = 32
        args.top_k = 1
        args.screen_adam_steps = 2
        args.screen_lbfgs_steps = 1
        args.final_starts = 1
        args.final_adam_steps = 2
        args.final_lbfgs_steps = 1
        args.refine_lbfgs_steps = 1
        args.bootstrap_replicates = 20
        args.gradient_tolerance = 1e9
    _validate_three_way_contract(
        args.processed,
        args.train_end,
        args.validation_start,
        args.validation_end,
    )
    args.output.mkdir(parents=True, exist_ok=True)

    calibration = _load_or_fit_calibration(args.processed, args.output, args.train_end)
    packed = packed_linear_mdcev_training_data(args.processed, calibration, train_end=args.train_end)
    fold, daily, orders, training_demand = _load_validation(
        args.processed,
        args.train_end,
        args.validation_start,
        args.validation_end,
        args.smoke,
    )
    search_contract = {
        "processed_manifest_sha256": sha256(args.processed / "manifest.json"),
        "calibration_fingerprint": calibration.fingerprint(),
        "training_period": ["2013-01-18", args.train_end],
        "validation_period": [args.validation_start, args.validation_end],
        "validation_fingerprint": _validation_fingerprint(daily, orders, training_demand),
        "tau": float(args.tau),
        "target": float(args.target),
        "mc_seed": int(args.mc_seed),
        "chunk_paths": int(args.chunk_paths),
        "gradient_tolerance": float(args.gradient_tolerance),
        "quadrature_nodes": int(args.quadrature_nodes),
        "validation_nodes": int(args.validation_nodes),
        "bootstrap_seed": int(args.bootstrap_seed),
        "bootstrap_replicates": int(args.bootstrap_replicates),
    }
    args.cache_identity = _write_or_validate_search_contract(args.output, search_contract)
    print(
        f"DATA train_days={packed.n_days} validation_days={len(daily)} "
        f"SAA_Q{args.tau:g}={higher_quantile(training_demand, args.tau):g}",
        flush=True,
    )
    screen_rows = (
        _load_screen_rows(args.output)
        if args.phase == "refine"
        else _screen(packed, calibration, daily, orders, training_demand, args)
    )
    final_rows = []
    if args.phase in {"refine", "all"}:
        final_rows = _refine(packed, calibration, daily, orders, training_demand, screen_rows, args)

    artifacts = {
        str(path.relative_to(args.output)): sha256(path)
        for path in args.output.rglob("*")
        if path.is_file() and path.name != "manifest.json"
    }
    _atomic_json(
        args.output / "manifest.json",
        {
            "complete": (args.output / "final_summary.csv").exists(),
            "phase": args.phase,
            "selection_metric": "2019_MeanCost",
            "training_period": ["2013-01-18", args.train_end],
            "validation_period": [args.validation_start, args.validation_end],
            "test_period_used": False,
            "processed_manifest_sha256": sha256(args.processed / "manifest.json"),
            "calibration_fingerprint": calibration.fingerprint(),
            "cache_identity": args.cache_identity,
            "privacy": "aggregate_and_fitted_parameters_only",
            "common_random_numbers": True,
            "screen_candidates": len(screen_rows),
            "final_candidates": len(final_rows),
            "arguments": {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
            "artifacts": artifacts,
        },
    )
    fold.close()
    if final_rows:
        eligible = [row for row in final_rows if str(row["converged"]).lower() == "true"]
        winner = min(eligible, key=lambda row: float(row["MeanCost"]))
        print(json.dumps({"winner": winner}, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
