"""Sole command-line entry point for the ``new`` research workflow."""

from __future__ import annotations

import argparse
from copy import deepcopy
import importlib
import json
from pathlib import Path
import sys
from typing import Any, Mapping


ROOT = Path(__file__).resolve().parents[1]
for source in (ROOT / "src", ROOT / "MECH-DGP" / "src", ROOT / "DAT" / "src"):
    sys.path.insert(0, str(source))

from dat_study.new_study_config import (  # noqa: E402
    BRIDGE_STAGES,
    GROUP_IDS,
    REAL_GROUPS,
    load_new_study_config,
)
from dat_study.io import sha256  # noqa: E402


def _json(value: Any) -> None:
    print(json.dumps(value, ensure_ascii=False, indent=2, default=str))


def _runtime_config(config: Mapping[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    """Keep every smoke artifact physically separate from formal outputs."""
    selected = deepcopy(config)
    if not bool(getattr(args, "smoke", False)):
        return selected
    root = Path(selected["output"]["root"]) / "smoke"
    artifacts = root / "artifacts"
    selected["output"].update(root=str(root), artifact_dir=str(artifacts))
    selected["mech"].update(
        calibration_artifact=str(artifacts / "mech_calibration.json"),
        mdcev_artifact=str(artifacts / Path(selected["mech"]["mdcev_artifact"]).name),
        synthetic_root=str(artifacts / "mech_pretraining"),
    )
    selected["dat"]["pretrained_checkpoints"] = {
        variant: str(artifacts / Path(path).name) for variant, path in selected["dat"]["pretrained_checkpoints"].items()
    }
    return selected


def _processed_fold(config: Mapping[str, Any]) -> Path:
    return Path(config["data"]["processed_root"]) / str(config["data"]["fold"])


def build_plan(config: Mapping[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    """Build the deterministic dispatch plan used by dry runs and manifests."""

    common = {
        "study": config["study_name"],
        "command": args.command,
        "config_hash": config["_meta"]["config_hash"],
        "processed_fold": str(_processed_fold(config)),
        "test_window": [str(config["data"]["test_start"]), str(config["data"]["test_end"])],
        "tau": float(config["decision"]["tau"]),
        "target_inventory": float(config["decision"]["target_inventory"]),
        "synthetic_pretrain_days": int(config["mech"]["synthetic_pretrain_days"]),
        "synthetic_diagnostic_days": int(config["mech"]["synthetic_diagnostic_days"]),
        "dat_pretraining": dict(config["dat"]["pretraining"]),
        "dat_real_training": dict(config["dat"]["real_training"]),
        "lora": dict(config["transfer"]["lora"]),
        "seeds": list(config["dat"]["seeds"]),
    }
    if args.command == "theory":
        common.update(
            scope="controlled_theory_only",
            experiments=list(config["theory"]["experiments"]),
            output=str(Path(config["output"]["root"]) / "theory" / args.run),
            smoke=bool(args.smoke),
        )
    elif args.command == "bridge":
        common.update(
            scope="synthetic_pretraining_bridge",
            stage=args.stage,
            mdcev_rank=int(config["mech"]["rank"]),
            mdcev_error_scale=config["mech"]["error_scale"],
            mdcev_day_shock=config["mech"]["day_shock"],
            gauss_hermite_nodes=int(config["mech"]["gauss_hermite_nodes"]),
            phi_day_dim=int(config["mech"]["phi_day_dim"]),
            inventory_enters_phi=bool(config["mech"]["inventory_enters_phi"]),
            calibration=config["mech"]["calibration_artifact"],
            warm_start=config["mech"]["warm_start_artifact"],
            mdcev=config["mech"]["mdcev_artifact"],
            synthetic_root=config["mech"]["synthetic_root"],
            pretrained_checkpoints=config["dat"]["pretrained_checkpoints"],
            smoke=bool(args.smoke),
        )
    elif args.command == "real":
        selected = list(REAL_GROUPS) if args.group == "all" else [args.group]
        common.update(
            scope="heldout_2020_real_data",
            group=args.group,
            protocols=[next(key for key, value in GROUP_IDS.items() if value == group) for group in selected],
            smoke=bool(args.smoke),
        )
    elif args.command == "summarize":
        common.update(scope="real_data_summary", run=args.run)
    return common


def _theory_mapping(config: Mapping[str, Any], smoke: bool) -> dict[str, Any]:
    design = config["theory"]
    sample_sizes = [int(value) for value in design["sample_sizes"]]
    widths = [int(value) for value in design["widths"]]
    repetitions = design["repetitions"]
    mapping = {
        "tau": float(config["decision"]["tau"]),
        "seed": int(config["seed"]),
        "estimation": {
            "sample_sizes": sample_sizes,
            "replications": int(repetitions["estimation"]),
        },
        "approximation": {
            "widths": widths,
            "test_states": int(design["test_states"]),
            "seeds": list(range(int(repetitions["approximation"]))),
        },
        "consistency": {
            "sample_sizes": sample_sizes,
            "replications": int(repetitions["consistency"]),
            "test_states": int(design["test_states"]),
        },
    }
    if smoke:
        mapping["estimation"] = {"sample_sizes": [64, 128], "replications": 2}
        mapping["approximation"] = {
            "widths": [4],
            "train_states": 128,
            "test_states": 128,
            "seeds": [0],
            "epochs": 1,
            "batch_size": 64,
        }
        mapping["consistency"] = {
            "sample_sizes": [128],
            "replications": 1,
            "test_states": 128,
            "epochs": 1,
            "batch_size": 64,
        }
    return mapping


def _run_theory(config: Mapping[str, Any], args: argparse.Namespace) -> Any:
    from dat_study.controlled_theory import run_controlled_theory

    output = Path(config["output"]["root"]) / "theory" / args.run
    return run_controlled_theory(
        _theory_mapping(config, args.smoke),
        output,
        experiments=("estimation", "approximation", "consistency"),
    )


def _bridge_calibrate(config: Mapping[str, Any]) -> Any:
    from axid_synthetic.mech_calibration import MECHCalibration

    output = Path(config["mech"]["calibration_artifact"])
    if output.exists():
        raise FileExistsError(f"Calibration artifact already exists: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    fitted = MECHCalibration.fit(_processed_fold(config))
    fitted.save(output)
    return {"stage": "calibrate", "output": str(output), "metadata": fitted.metadata}


def _bridge_fit_mdcev(config: Mapping[str, Any], smoke: bool) -> Any:
    from axid_synthetic.generator_mech import MECHMDCEVFit, fit_mdcev_from_processed
    from axid_synthetic.mech_calibration import MECHCalibration

    source = Path(config["mech"]["calibration_artifact"])
    output = Path(config["mech"]["mdcev_artifact"])
    if output.exists():
        raise FileExistsError(f"MDCEV artifact already exists: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    warm_path = Path(config["mech"]["warm_start_artifact"])
    warm_start = None if smoke else MECHMDCEVFit.load(warm_path)
    fit = config["mech"]["fit"]
    fitted = fit_mdcev_from_processed(
        _processed_fold(config),
        MECHCalibration.load(source),
        ranks=[2],
        warm_start_fit=warm_start,
        warm_start_feature_steps=0 if smoke else int(fit.get("warm_start_feature_steps", 0)),
        warm_start_feature_learning_rate=float(fit.get("warm_start_feature_learning_rate", 0.02)),
        starts=1 if smoke else int(fit["starts"]),
        adam_steps=2 if smoke else int(fit["adam_steps"]),
        adam_learning_rate=float(fit["learning_rate"]),
        lbfgs_steps=1 if smoke else int(fit["lbfgs_steps"]),
        lbfgs_rounds=1 if smoke else int(fit.get("lbfgs_rounds", 2)),
        seed=int(config["mech"]["seed"]),
        device="cpu",
        gradient_tolerance=float(fit["gradient_tolerance"]),
        require_convergence=not smoke,
    )
    if int(fitted.selected_rank) != 2:
        raise RuntimeError("The MDCEV fit did not preserve frozen rank=2")
    if fitted.phi_day_dimension != 23 or not bool(config["mech"]["inventory_enters_phi"]):
        raise RuntimeError("The MDCEV fit did not include standardized inventory in phi")
    if (
        config["mech"]["error_scale"] != "estimated_mle"
        or fitted.gumbel_scale_mode != "estimated_mle"
        or not float(fitted.gumbel_scale) > 0
        or config["mech"]["day_shock"] != "normal_estimated_mle"
        or fitted.day_shock_scale_mode != "normal_estimated_mle"
        or not float(fitted.day_shock_scale) > 0
    ):
        raise RuntimeError("The MDCEV fit did not jointly estimate positive patient and day disturbance scales")
    selected_diagnostic = next(row for row in fitted.diagnostics if int(row["rank"]) == fitted.selected_rank)
    if selected_diagnostic.get("gumbel_scale_near_boundary", False):
        raise RuntimeError("The MDCEV Gumbel scale is near its estimation boundary; widen the bounds and refit")
    if selected_diagnostic.get("day_shock_scale_near_upper_boundary", False):
        raise RuntimeError("The MDCEV day-shock scale is near its estimation boundary; widen the bounds and refit")
    if warm_start is not None:
        selected_diagnostic["warm_start_artifact"] = str(warm_path)
        selected_diagnostic["warm_start_artifact_sha256"] = sha256(warm_path)
    fitted.save(output)
    return {
        "stage": "fit-mdcev",
        "output": str(output),
        "artifact_sha256": sha256(output),
        "selected_rank": 2,
        "phi_day_dimension": fitted.phi_day_dimension,
        "inventory_enters_phi": True,
        "warm_start_artifact_sha256": None if warm_start is None else sha256(warm_path),
        "error_scale": "estimated_mle",
        "gumbel_scale_mode": fitted.gumbel_scale_mode,
        "gumbel_scale": float(fitted.gumbel_scale),
        "day_shock_scale_mode": fitted.day_shock_scale_mode,
        "day_shock_scale": float(fitted.day_shock_scale),
        "day_shock_variance": float(fitted.day_shock_scale) ** 2,
        "gauss_hermite_nodes": int(config["mech"]["gauss_hermite_nodes"]),
        "calibration_fingerprint": fitted.calibration_fingerprint,
        "fits": fitted.diagnostics,
    }


def _bridge_generate(config: Mapping[str, Any], smoke: bool) -> Any:
    from axid_synthetic.generator_mech import MECHDGP, MECHMDCEVFit
    from axid_synthetic.mech_calibration import MECHCalibration

    output = Path(config["mech"]["synthetic_root"])
    if output.exists():
        raise FileExistsError(f"Synthetic output already exists: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    n_train = 32 if smoke else int(config["mech"]["synthetic_pretrain_days"])
    n_test = 8 if smoke else int(config["mech"]["synthetic_diagnostic_days"])
    generated = MECHDGP(
        MECHCalibration.load(config["mech"]["calibration_artifact"]),
        MECHMDCEVFit.load(config["mech"]["mdcev_artifact"]),
    ).generate_compact(
        output,
        n_train=n_train,
        n_test=n_test,
        train_seed=int(config["mech"]["seed"]),
        test_seed=int(config["mech"]["seed"]) + 1,
        chunk_days=64 if smoke else 2048,
    )
    return {"stage": "generate", "output": str(generated), "n_train": n_train, "n_test": n_test}


def _real_study_function(name: str):
    module = importlib.import_module("dat_study.real_study")
    try:
        return getattr(module, name)
    except AttributeError as exc:
        raise RuntimeError(f"dat_study.real_study must expose {name}()") from exc


def _run_bridge(config: Mapping[str, Any], args: argparse.Namespace) -> Any:
    if args.stage == "calibrate":
        return _bridge_calibrate(config)
    if args.stage == "fit-mdcev":
        return _bridge_fit_mdcev(config, args.smoke)
    if args.stage == "generate":
        return _bridge_generate(config, args.smoke)
    return _real_study_function("run_bridge_pretrain")(config, smoke=args.smoke)


def dispatch(config: Mapping[str, Any], args: argparse.Namespace) -> Any:
    """Dispatch one validated command; real-study logic remains in its orchestrator."""

    if args.command == "theory":
        return _run_theory(config, args)
    if args.command == "bridge":
        return _run_bridge(config, args)
    if args.command == "real":
        return _real_study_function("run_real_group")(config, args.group, smoke=args.smoke)
    if args.command == "summarize":
        return _real_study_function("summarize_real_study")(config, run=args.run)
    raise ValueError(f"Unknown command: {args.command}")


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run the frozen new DAT study")
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "new_study.yaml")
    parser.add_argument("--dry-run", action="store_true", help="Validate and print the dispatch plan without writing")
    commands = parser.add_subparsers(dest="command", required=True)

    theory = commands.add_parser("theory", help="Run controlled theory checks only")
    theory.add_argument("--run", default="main", help="Output bundle name below outputs/new/theory")
    theory.add_argument("--smoke", action="store_true")

    bridge = commands.add_parser("bridge", help="Build the MECH-DGP synthetic-pretraining bridge")
    bridge.add_argument("--stage", choices=BRIDGE_STAGES, required=True)
    bridge.add_argument("--smoke", action="store_true")

    real = commands.add_parser("real", help="Run held-out 2020 P1/P2/P3 experiments")
    real.add_argument("--group", choices=(*REAL_GROUPS, "all"), required=True)
    real.add_argument("--smoke", action="store_true")

    summarize = commands.add_parser("summarize", help="Summarize one real-data run")
    summarize.add_argument("--run", required=True, help="Run identifier or path understood by the real orchestrator")
    return parser


def main(argv: list[str] | None = None) -> Any:
    args = _parser().parse_args(argv)
    config = _runtime_config(load_new_study_config(args.config, repo_root=ROOT), args)
    plan = build_plan(config, args)
    if args.dry_run:
        _json(plan)
        return plan
    result = dispatch(deepcopy(config), args)
    _json(result)
    return result


if __name__ == "__main__":
    main()
