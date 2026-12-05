"""Small artifact-safe command line helpers for EC-MoPE-DGP."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import yaml

from .gate import DEFAULT_EXPERTS, fit_constant_softmax_gate


def _config(path: str | Path) -> dict:
    value = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(value, dict) or value.get("protocol") != "ec_mope_h_v1":
        raise ValueError("Unsupported EC-MoPE-DGP configuration")
    if value["conditional"]["experts"] != list(DEFAULT_EXPERTS):
        raise ValueError("EC-MoPE-DGP requires frozen L/NN/Set PTO experts")
    if value["gate"]["type"] != "constant_softmax" or int(value["gate"]["free_parameters"]) != 2:
        raise ValueError("EC-MoPE-DGP requires the identified two-logit constant gate")
    return value


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("plan", "fit-gate"))
    parser.add_argument("--config", default=str(Path(__file__).parents[2] / "configs" / "default.yaml"))
    parser.add_argument("--log-densities", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    config = _config(args.config)
    if args.stage == "plan":
        print(yaml.safe_dump(config, sort_keys=False, allow_unicode=True).strip())
        return
    if args.log_densities is None or args.output is None:
        parser.error("fit-gate requires --log-densities and --output")
    if args.output.exists():
        raise FileExistsError(f"Refusing to overwrite {args.output}")
    values = np.load(args.log_densities, allow_pickle=False)
    fitted = fit_constant_softmax_gate(values, config["conditional"]["experts"])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(fitted.to_dict(), indent=2) + "\n", encoding="utf-8")


__all__ = ["main"]
