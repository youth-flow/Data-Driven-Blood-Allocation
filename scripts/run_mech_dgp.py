"""Calibrate and generate the MDCEV-Based Empirically Calibrated Hierarchical DGP."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "MECH-DGP" / "src"))

from axid_synthetic.generator_mech import MECHDGP, MECHMDCEVFit, fit_mdcev_from_processed  # noqa: E402
from axid_synthetic.mech_calibration import MECHCalibration, NAME  # noqa: E402


def main(argv=None):
    parser = argparse.ArgumentParser(description=NAME)
    commands = parser.add_subparsers(dest="command", required=True)

    calibrate = commands.add_parser("calibrate", help="Fit all non-MDCEV layers from the real training fold")
    calibrate.add_argument("--processed", type=Path, required=True)
    calibrate.add_argument("--output", type=Path, required=True)

    mdcev = commands.add_parser("fit-mdcev", help="Fit bounded MDCEV ranks by closed-form maximum likelihood")
    mdcev.add_argument("--processed", type=Path, required=True)
    mdcev.add_argument("--calibration", type=Path, required=True)
    mdcev.add_argument("--output", type=Path, required=True)
    mdcev.add_argument("--ranks", nargs="+", type=int, default=[0, 1, 2])
    mdcev.add_argument("--starts", type=int, default=3)
    mdcev.add_argument("--adam-steps", type=int, default=400)
    mdcev.add_argument("--lbfgs-steps", type=int, default=80)
    mdcev.add_argument("--learning-rate", type=float, default=0.02)
    mdcev.add_argument("--device", default="cpu")
    mdcev.add_argument("--seed", type=int, default=20261130)
    mdcev.add_argument("--gradient-tolerance", type=float, default=1.0e-3)
    mdcev.add_argument("--allow-unconverged", action="store_true", help="Diagnostics/smoke only; never use formally")

    generate = commands.add_parser("generate", help="Generate independent synthetic train/test folds")
    generate.add_argument("--calibration", type=Path, required=True)
    generate.add_argument("--mdcev", type=Path, required=True)
    generate.add_argument("--output", type=Path, required=True)
    generate.add_argument("--n-train", type=int, required=True)
    generate.add_argument("--n-test", type=int, required=True)
    generate.add_argument("--train-seed", type=int, default=2026111401)
    generate.add_argument("--test-seed", type=int, default=2026111402)
    generate.add_argument("--chunk-days", type=int, default=2048)

    args = parser.parse_args(argv)
    if args.command == "calibrate":
        if args.output.exists():
            raise ValueError("Calibration output already exists")
        fitted = MECHCalibration.fit(args.processed)
        fitted.save(args.output)
        print(json.dumps(fitted.metadata, ensure_ascii=False))
        return
    calibration = MECHCalibration.load(args.calibration)
    if args.command == "fit-mdcev":
        if args.output.exists():
            raise ValueError("MDCEV output already exists")
        fitted = fit_mdcev_from_processed(
            args.processed,
            calibration,
            ranks=args.ranks,
            starts=args.starts,
            adam_steps=args.adam_steps,
            adam_learning_rate=args.learning_rate,
            lbfgs_steps=args.lbfgs_steps,
            seed=args.seed,
            device=args.device,
            gradient_tolerance=args.gradient_tolerance,
            require_convergence=not args.allow_unconverged,
        )
        fitted.save(args.output)
        print(json.dumps({"selected_rank": fitted.selected_rank, "fits": fitted.diagnostics}, ensure_ascii=False))
        return
    fitted = MECHMDCEVFit.load(args.mdcev)
    output = MECHDGP(calibration, fitted).generate_compact(
        args.output,
        n_train=args.n_train,
        n_test=args.n_test,
        train_seed=args.train_seed,
        test_seed=args.test_seed,
        chunk_days=args.chunk_days,
    )
    print(json.dumps({"output": str(output), "name": NAME}, ensure_ascii=False))


if __name__ == "__main__":
    main()
