"""Sole command-line entry point for the ``new`` research workflow."""

from __future__ import annotations

import argparse
from copy import deepcopy
import importlib
import json
import math
from pathlib import Path
import sys
from typing import Any, Mapping

import numpy as np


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
    smoke_namespace = "smoke-h" if getattr(args, "command", None) == "ec-mope-h" else "smoke"
    root = Path(selected["output"]["root"]) / smoke_namespace
    artifacts = root / "artifacts"
    selected["output"].update(root=str(root), artifact_dir=str(artifacts))
    selected["mech"].update(
        calibration_artifact=str(artifacts / "mech_calibration.json"),
        mdcev_artifact=str(artifacts / Path(selected["mech"]["mdcev_artifact"]).name),
    )
    selected["ec_mope_pretraining"].update(
        feature_calibration_artifact=str(artifacts / "ec_mope_h_feature_calibration.json"),
        synthetic_root=str(artifacts / "ec_mope_h_pretraining"),
    )
    selected["dat"]["pretrained_checkpoints"] = {
        mixture: {variant: str(artifacts / Path(path).name) for variant, path in paths.items()}
        for mixture, paths in selected["dat"]["pretrained_checkpoints"].items()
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
        "train_window": [str(config["data"]["train_start"]), str(config["data"]["train_end"])],
        "test_window": [str(config["data"]["test_start"]), str(config["data"]["test_end"])],
        "validation_used": False,
        "checkpoint_policy": config["dat"]["real_training"]["checkpoint_policy"],
        "tau": float(config["decision"]["tau"]),
        "target_inventory": float(config["decision"]["target_inventory"]),
        "synthetic_pretrain_days": int(config["ec_mope_pretraining"]["training_days"]),
        "synthetic_diagnostic_days": int(config["ec_mope_pretraining"]["diagnostic_days"]),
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
            scope="ec_mope_synthetic_pretraining_bridge",
            stage=args.stage,
            mdcev_rank=int(config["mech"]["rank"]),
            gamma_intercept_mode=config["mech"]["gamma_intercept_mode"],
            gamma_intercept_source=config["mech"]["gamma_intercept_source"],
            gamma_intercept_anchor=float(config["mech"]["gamma_intercept_anchor"]),
            mdcev_selection=dict(config["mech"]["selection"]),
            mdcev_error_scale=config["mech"]["error_scale"],
            mdcev_day_shock=config["mech"]["day_shock"],
            mdcev_outside_good=config["mech"]["outside_good"],
            quadrature=config["mech"]["quadrature"],
            gauss_hermite_nodes=int(config["mech"]["gauss_hermite_nodes"]),
            quadrature_check_nodes=int(config["mech"]["quadrature_check_nodes"]),
            phi_day_dim=int(config["mech"]["phi_day_dim"]),
            inventory_enters_phi=bool(config["mech"]["inventory_enters_phi"]),
            calibration=config["mech"]["calibration_artifact"],
            mdcev=config["mech"]["mdcev_artifact"],
            ec_mope_weights=config["ec_mope_pretraining"]["weights_artifact"],
            ec_mope_experts=config["ec_mope_pretraining"]["expert_artifact_root"],
            feature_calibration=config["ec_mope_pretraining"]["feature_calibration_artifact"],
            synthetic_root=config["ec_mope_pretraining"]["synthetic_root"],
            ec_mope_primary_variant=config["ec_mope_pretraining"]["primary_variant"],
            common_random_numbers=bool(config["ec_mope_pretraining"]["common_random_numbers"]),
            pretrained_checkpoints=config["dat"]["pretrained_checkpoints"],
            smoke=bool(args.smoke),
        )
    elif args.command == "real":
        selected = list(REAL_GROUPS) if args.group == "all" else [args.group]
        if args.group == "dat-full":
            protocols = ["P2-DAT-FULL-FT"]
        elif args.group == "ec-mope":
            protocols = ["EC-MoPE-WEIGHT-FIT"]
        else:
            protocols = [next(key for key, value in GROUP_IDS.items() if value == group) for group in selected]
        common.update(
            scope="heldout_2019_real_data_fixed_final",
            group=args.group,
            protocols=protocols,
            smoke=bool(args.smoke),
        )
    elif args.command == "ec-mope-h":
        common.update(
            scope="ec_mope_h_primary_pipeline",
            stages=["calibrate", "generate", "main_pretraining", "real_P1_comparison"],
            pretraining_methods=["NN-PTO", "Set-PTO", "NN-QR", "Set-QR", "DAT"],
            omitted_as_redundant=[
                "expert_refit",
                "weight_refit",
                "EC-MoPE-EW",
                "L-PTO synthetic pretraining",
                "LQR synthetic pretraining",
                "synthetic performance evaluation",
                "P2",
                "P3",
                "MDCEV",
            ],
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
    from dat_study.data import FoldData
    from dat_study.ec_mope_generator import ECMoPEFeatureCalibration, calibrate_ec_mope_features

    ec_output = Path(config["ec_mope_pretraining"]["feature_calibration_artifact"])
    if ec_output.is_file():
        ec_fitted = ECMoPEFeatureCalibration.load(ec_output)
    else:
        calibrate_ec_mope_features(
            _processed_fold(config),
            ec_output,
            train_end=config["data"]["train_end"],
            neighbor_k=int(config["ec_mope_pretraining"].get("hierarchical_neighbor_k", 3)),
        )
        ec_fitted = ECMoPEFeatureCalibration.load(ec_output)
    processed = _processed_fold(config)
    data = FoldData(processed)
    data_identity = data.identity
    data.close()
    expected_k = int(config["ec_mope_pretraining"].get("hierarchical_neighbor_k", 3))
    expected_end = str(config["data"]["train_end"])
    if (
        ec_fitted.data_identity != data_identity
        or ec_fitted.processed_manifest_sha256 != sha256(processed / "manifest.json")
        or ec_fitted.preprocessing_state_sha256 != sha256(processed / "preprocessing_state.json")
        or ec_fitted.fit_end != expected_end
        or ec_fitted.neighbor_k != expected_k
    ):
        raise ValueError("EC-MoPE-H calibration does not match the frozen training data")
    return {
        "stage": "calibrate",
        "ec_mope_feature_output": str(ec_output),
        "ec_mope_calibration_fingerprint": ec_fitted.fingerprint(),
        "data_identity": ec_fitted.data_identity,
        "fit_window": [ec_fitted.fit_start, ec_fitted.fit_end],
        "neighbor_k": ec_fitted.neighbor_k,
        "training_days": ec_fitted.training_days,
        "visible_patients": ec_fitted.visible_patients,
    }


def _bridge_fit_mdcev(config: Mapping[str, Any], smoke: bool) -> Any:
    from axid_synthetic.linear_mdcev import (
        LinearMDCEVFit,
        fit_linear_mdcev_rank,
        packed_linear_mdcev_training_data,
    )
    from axid_synthetic.mech_calibration import MECHCalibration

    source = Path(config["mech"]["calibration_artifact"])
    output = Path(config["mech"]["mdcev_artifact"])
    if output.exists():
        raise FileExistsError(f"MDCEV artifact already exists: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    calibration = MECHCalibration.load(source)
    data = packed_linear_mdcev_training_data(
        _processed_fold(config),
        calibration,
        train_end=config["data"]["train_end"],
    )
    fit = config["mech"]["fit"]
    selected_rank = int(config["mech"]["rank"])
    configured_anchor = float(config["mech"]["gamma_intercept_anchor"])
    rank_fit = fit_linear_mdcev_rank(
        data,
        rank=selected_rank,
        starts=1 if smoke else int(fit["starts"]),
        adam_steps=2 if smoke else int(fit["adam_steps"]),
        adam_learning_rate=float(fit["learning_rate"]),
        lbfgs_steps=1 if smoke else int(fit["lbfgs_steps"]),
        seed=int(config["mech"]["seed"]),
        gradient_tolerance=float(fit["gradient_tolerance"]),
        quadrature_nodes=int(config["mech"]["gauss_hermite_nodes"]),
        validation_nodes=int(config["mech"]["quadrature_check_nodes"]),
        fixed_gamma_intercept=math.log(configured_anchor),
        estimate_gumbel_scale=True,
        device="cpu",
    )
    if not smoke:
        rank_fit = fit_linear_mdcev_rank(
            data,
            rank=selected_rank,
            warm_start=rank_fit,
            starts=1,
            adam_steps=0,
            adam_learning_rate=float(fit["learning_rate"]),
            lbfgs_steps=int(fit["refine_lbfgs_steps"]),
            seed=int(config["mech"]["seed"]),
            gradient_tolerance=float(fit["gradient_tolerance"]),
            quadrature_nodes=int(config["mech"]["gauss_hermite_nodes"]),
            validation_nodes=int(config["mech"]["quadrature_check_nodes"]),
            fixed_gamma_intercept=math.log(configured_anchor),
            estimate_gumbel_scale=True,
            device="cpu",
        )
    fitted = LinearMDCEVFit.from_rank_fit(rank_fit, calibration.fingerprint())
    if int(fitted.selected_rank) != selected_rank:
        raise RuntimeError("The MDCEV fit did not preserve the 2019-selected rank")
    if fitted.phi_day_dimension != 22 or bool(fitted.inventory_enters_phi):
        raise RuntimeError("The MDCEV fit must exclude inventory from the 22-dimensional phi state")
    if (
        fitted.outside_good != "linear"
        or config["mech"]["gamma_intercept_mode"] != "fixed_validation_selected_anchor"
        or config["mech"]["gamma_intercept_source"] != "validation_decision_cost_selection"
        or fitted.gamma_intercept_mode != "fixed_validation_selected_anchor"
        or not np.isclose(float(fitted.gamma_intercept_anchor), configured_anchor, rtol=0.0, atol=1e-12)
        or config["mech"]["error_scale"] != "estimated_mle"
        or fitted.gumbel_scale_mode != "estimated_mle"
        or not float(fitted.gumbel_scale) > 0
        or config["mech"]["day_shock"] != "normal_estimated_mle"
        or fitted.day_shock_scale_mode != "normal_estimated_mle"
        or not float(fitted.day_shock_scale) > 0
    ):
        raise RuntimeError(
            "The MDCEV fit did not preserve the validation-selected gamma anchor and estimated disturbance scales"
        )
    if not smoke and not bool(rank_fit.converged):
        raise RuntimeError(f"Linear MDCEV MLE did not converge; gradient_inf={rank_fit.gradient_inf:g}")
    fitted.save(output)
    return {
        "stage": "fit-mdcev",
        "output": str(output),
        "artifact_sha256": sha256(output),
        "selected_rank": selected_rank,
        "phi_day_dimension": fitted.phi_day_dimension,
        "inventory_enters_phi": False,
        "outside_good": "linear",
        "hospital_target_inventory": None,
        "patient_allocation_cap": None,
        "gamma_intercept_mode": config["mech"]["gamma_intercept_mode"],
        "gamma_intercept_source": config["mech"]["gamma_intercept_source"],
        "gamma_intercept_anchor": configured_anchor,
        "gamma_anchor_source": config["mech"]["gamma_intercept_source"],
        "selection_metric": config["mech"]["selection"]["metric"],
        "selection_period": config["mech"]["selection"].get("period"),
        "error_scale": "estimated_mle",
        "gumbel_scale_mode": fitted.gumbel_scale_mode,
        "gumbel_scale": float(fitted.gumbel_scale),
        "day_shock_scale_mode": fitted.day_shock_scale_mode,
        "day_shock_scale": float(fitted.day_shock_scale),
        "day_shock_variance": float(fitted.day_shock_scale) ** 2,
        "gauss_hermite_nodes": int(config["mech"]["gauss_hermite_nodes"]),
        "quadrature_check_nodes": int(config["mech"]["quadrature_check_nodes"]),
        "calibration_fingerprint": fitted.calibration_fingerprint,
        "fits": fitted.diagnostics,
    }


def _bridge_generate(config: Mapping[str, Any], smoke: bool) -> Any:
    from dat_study.ec_mope_generator import generate_ec_mope_compact

    section = config["ec_mope_pretraining"]
    output = Path(section["synthetic_root"])
    if output.exists():
        raise FileExistsError(f"Synthetic output already exists: {output}")
    n_train = 32 if smoke else int(section["training_days"])
    n_test = 8 if smoke else int(section["diagnostic_days"])
    generated = generate_ec_mope_compact(
        config,
        output,
        n_train=n_train,
        n_test=n_test,
        train_seed=int(section["feature_seed"]),
        test_seed=int(section["diagnostic_seed"]),
        chunk_days=int(section["chunk_days"]),
        expert_batch=int(section["expert_batch_size"]),
        device="auto",
    )
    return {
        "stage": "generate",
        "generator": "EC-MoPE-H",
        "output": str(generated),
        "n_train": n_train,
        "n_test": n_test,
    }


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
    if args.stage == "pretrain":
        return _real_study_function("run_bridge_pretrain")(config, smoke=args.smoke)
    from dat_study.synthetic_performance import run_synthetic_mle_performance

    skipped = ("LQR",) if bool(getattr(args, "skip_lqr", False)) else ()
    output = run_synthetic_mle_performance(config, smoke=args.smoke, skip_methods=skipped)
    executed = [
        method
        for method in ["L-PTO", "NN-PTO", "Set-PTO", "LQR", "NN-QR", "Set-QR", "DAT"]
        if method not in skipped
    ]
    return {
        "stage": "performance",
        "dgp": "EC-MoPE-H",
        "output": str(output),
        "methods": ["SAA", *executed, "Oracle", "PerfectForesight"],
        "skipped_methods": list(skipped),
    }


def _run_ec_mope_h_main(config: Mapping[str, Any], args: argparse.Namespace) -> Any:
    """Run the shortest complete EC-MoPE-H-to-2019 primary path."""

    calibration = _bridge_calibrate(config)
    synthetic_root = Path(config["ec_mope_pretraining"]["synthetic_root"])
    if synthetic_root.exists():
        from dat_study.data import FoldData
        from dat_study.synthetic_performance import _validate_fold

        existing_synthetic = FoldData(synthetic_root)
        try:
            _validate_fold(config, existing_synthetic, args.smoke)
        finally:
            existing_synthetic.close()
        generation = {"stage": "generate", "output": str(synthetic_root), "reused": True}
    else:
        generation = _bridge_generate(config, args.smoke)
        generation["reused"] = False

    diagnostics_path = synthetic_root / "ec_mope_h_marginal_diagnostics.json"
    if not diagnostics_path.is_file():
        from dat_study.ec_mope_h_diagnostics import write_ec_mope_h_diagnostics

        write_ec_mope_h_diagnostics(
            _processed_fold(config),
            synthetic_root,
            diagnostics_path,
            train_end=config["data"]["train_end"],
        )
    diagnostics = json.loads(diagnostics_path.read_text(encoding="utf-8"))
    hard_checks = diagnostics.get("acceptance_checks", {})
    if not hard_checks.get("hierarchy_exact") or not hard_checks.get("training_only"):
        raise ValueError("EC-MoPE-H failed hierarchy consistency or the frozen training boundary")

    from dat_study.synthetic_performance import run_ec_mope_h_pretraining

    pretraining = run_ec_mope_h_pretraining(config, smoke=args.smoke)
    comparison = _real_study_function("run_real_group")(
        config,
        "comparison",
        smoke=args.smoke,
    )
    return {
        "complete": True,
        "pipeline": "EC-MoPE-H-primary",
        "calibration": calibration,
        "generation": generation,
        "marginal_diagnostics": str(diagnostics_path),
        "marginal_acceptance_all_pass": bool(diagnostics.get("all_acceptance_checks_pass")),
        "pretraining": str(pretraining),
        "real_comparison": str(comparison),
        "test_period": [
            str(config["data"]["test_start"]),
            str(config["data"]["test_end"]),
        ],
        "validation_used": False,
    }


def dispatch(config: Mapping[str, Any], args: argparse.Namespace) -> Any:
    """Dispatch one validated command; real-study logic remains in its orchestrator."""

    if args.command == "theory":
        return _run_theory(config, args)
    if args.command == "bridge":
        return _run_bridge(config, args)
    if args.command == "real":
        if args.group == "dat-full":
            return _real_study_function("run_dat_full_ablation")(config, smoke=args.smoke)
        if args.group == "ec-mope":
            return importlib.import_module("dat_study.ec_mope").fit_ec_mope(config, smoke=args.smoke)
        return _real_study_function("run_real_group")(config, args.group, smoke=args.smoke)
    if args.command == "ec-mope-h":
        return _run_ec_mope_h_main(config, args)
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

    bridge = commands.add_parser("bridge", help="Build the EC-MoPE synthetic-pretraining bridge")
    bridge.add_argument("--stage", choices=BRIDGE_STAGES, required=True)
    bridge.add_argument("--smoke", action="store_true")
    bridge.add_argument(
        "--skip-lqr",
        action="store_true",
        help="Omit synthetic LQR from an explicitly reduced diagnostic run",
    )

    real = commands.add_parser("real", help="Run real-data fits and held-out P1/P2/P3 experiments")
    real.add_argument(
        "--group",
        choices=(*REAL_GROUPS, "all", "dat-full", "ec-mope"),
        required=True,
    )
    real.add_argument("--smoke", action="store_true")

    primary = commands.add_parser(
        "ec-mope-h",
        help="Run only the primary EC-MoPE-H generation, neural pretraining, and 2019 P1 path",
    )
    primary.add_argument("--smoke", action="store_true")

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
