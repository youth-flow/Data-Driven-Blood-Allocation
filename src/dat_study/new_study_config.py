"""Strict configuration contract for the ``new`` study.

The old repository contains several historical experiment configurations.  This
module intentionally accepts only the frozen design used by
``scripts/run_new_study.py`` so that a stale validation split, MDCEV rank, or
performance metric cannot silently enter the new results.
"""

from __future__ import annotations

from copy import deepcopy
from datetime import date
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Mapping

import yaml


TOP_LEVEL_KEYS = {
    "schema_version",
    "study_name",
    "seed",
    "data",
    "decision",
    "theory",
    "mech",
    "ec_mope_pretraining",
    "dat",
    "transfer",
    "groups",
    "evaluation",
    "output",
}
REAL_GROUPS = ("comparison", "ablation", "information")
GROUP_IDS = {"P1": "comparison", "P2": "ablation", "P3": "information"}
BRIDGE_STAGES = ("calibrate", "fit-mdcev", "generate", "pretrain", "performance")
REQUIRED_METRICS = {"MeanCost", "Coverage_0.9", "SL_280", "Pinball", "P"}
EXPECTED_COMPARISON = (
    "L-PTO",
    "NN-PTO",
    "Set-PTO",
    "LQR",
    "NN-QR",
    "Set-QR",
    "DAT",
)
EXPECTED_ABLATION = (
    "DAT",
    "No-SA",
    "No-State-Patient",
    "Mean-Pool",
    "Sum-Pool",
    "DAT-Scratch",
    "Synthetic-Only",
    "PT-Full-FT",
)
EXPECTED_MDCEV_RANKS = (0, 1, 2, 4, 8)
EXPECTED_GAMMA_ANCHORS = (2.0, 3.0, 4.0, 4.5, 6.0, 8.0, 12.0, 16.0, 24.0, 32.0, 48.0, 64.0, 128.0)
EXPECTED_SELECTED_MDCEV_RANK = 0
EXPECTED_SELECTED_GAMMA_ANCHOR = 64.0
EXPECTED_MDCEV_ARTIFACT_NAME = "mech_mdcev_train2013_2018_rank0_gamma64_sigma_mle_gh61.npz"

EXPECTED_LORA_TARGETS = (
    "patient_encoder.mlp.net.*",
    "self_attention.in_proj_weight",
    "self_attention.out_proj",
    "day_encoder.net.*",
    "cross_attention.in_proj_weight",
    "cross_attention.out_proj",
    "day_ffn.net.*",
)
EXPECTED_LORA_MODULES_TO_SAVE = ("head", "sa_norm", "query_norm", "memory_norm")


class NewStudyConfigError(ValueError):
    """Raised when the frozen new-study contract is violated."""


def _mapping(value: Any, name: str) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise NewStudyConfigError(f"{name} must be a mapping")
    return dict(value)


def _require(mapping: Mapping[str, Any], keys: set[str], name: str) -> None:
    missing = keys - set(mapping)
    if missing:
        raise NewStudyConfigError(f"{name} is missing required keys: {sorted(missing)}")


def _unique_sequence(value: Any, name: str) -> tuple[Any, ...]:
    if not isinstance(value, list) or not value:
        raise NewStudyConfigError(f"{name} must be a nonempty list")
    sequence = tuple(value)
    if len(sequence) != len(set(sequence)):
        raise NewStudyConfigError(f"{name} must not contain duplicates")
    return sequence


def _as_date(value: Any, name: str) -> date:
    try:
        return date.fromisoformat(str(value))
    except ValueError as exc:
        raise NewStudyConfigError(f"{name} must be an ISO date") from exc


def _path_within_repo(value: Any, name: str, repo_root: Path) -> str:
    path = Path(str(value))
    resolved = (repo_root / path).resolve() if not path.is_absolute() else path.resolve()
    try:
        resolved.relative_to(repo_root)
    except ValueError as exc:
        raise NewStudyConfigError(f"{name} must remain inside the repository") from exc
    return str(resolved)


def _expanded_columns(groups: Mapping[str, Any], level: str) -> set[str]:
    information = _mapping(groups["information"], "groups.information")
    spec = _mapping(information[level], f"groups.information.{level}")
    columns = _mapping(groups["information_columns"], "groups.information_columns")
    expanded: set[str] = set()
    for group in spec.get("day_groups", []):
        if group not in columns:
            raise NewStudyConfigError(f"Unknown information column group: {group}")
        expanded.update(_unique_sequence(columns[group], f"groups.information_columns.{group}"))
    return expanded


def validate_new_study_config(config: Mapping[str, Any], *, repo_root: str | Path | None = None) -> dict[str, Any]:
    """Validate and normalize a new-study mapping without mutating the input."""

    config = deepcopy(_mapping(config, "configuration"))
    unknown = set(config) - TOP_LEVEL_KEYS
    if unknown:
        raise NewStudyConfigError(f"Unknown top-level configuration keys: {sorted(unknown)}")
    _require(config, TOP_LEVEL_KEYS, "configuration")
    if config["schema_version"] != 1 or config["study_name"] != "new":
        raise NewStudyConfigError("Only schema_version=1 and study_name='new' are supported")
    if not isinstance(config["seed"], int):
        raise NewStudyConfigError("seed must be an integer")

    data = _mapping(config["data"], "data")
    _require(
        data,
        {
            "processed_root",
            "fold",
            "train_start",
            "train_end",
            "train_validation_gap_start",
            "train_validation_gap_end",
            "validation_start",
            "validation_end",
            "validation_test_gap_start",
            "validation_test_gap_end",
            "test_start",
            "test_end",
            "training_protocol",
            "patient_dim",
            "operational_day_dim",
            "inventory_dim",
        },
        "data",
    )
    if data["fold"] != "study2019_2020":
        raise NewStudyConfigError("The new study uses the strict study2019_2020 fold only")
    dates = {
        name: _as_date(data[name], f"data.{name}")
        for name in (
            "train_start",
            "train_end",
            "train_validation_gap_start",
            "train_validation_gap_end",
            "validation_start",
            "validation_end",
            "validation_test_gap_start",
            "validation_test_gap_end",
            "test_start",
            "test_end",
        )
    }
    expected_dates = {
        "train_start": date(2013, 1, 18),
        "train_end": date(2018, 12, 28),
        "train_validation_gap_start": date(2018, 12, 29),
        "train_validation_gap_end": date(2018, 12, 31),
        "validation_start": date(2019, 1, 1),
        "validation_end": date(2019, 12, 28),
        "validation_test_gap_start": date(2019, 12, 29),
        "validation_test_gap_end": date(2019, 12, 31),
        "test_start": date(2020, 1, 1),
        "test_end": date(2020, 11, 30),
    }
    if dates != expected_dates:
        raise NewStudyConfigError(
            "The frozen protocol is train=2013-01-18..2018-12-28, "
            "validation=2019-01-01..2019-12-28, and test=2020-01-01..2020-11-30"
        )
    if dates["test_start"] != date(2020, 1, 1) or dates["test_end"] != date(2020, 11, 30):
        raise NewStudyConfigError("The untouched test window must be 2020-01-01 through 2020-11-30")
    if not (
        dates["train_start"]
        <= dates["train_end"]
        < dates["train_validation_gap_start"]
        <= dates["train_validation_gap_end"]
        < dates["validation_start"]
        <= dates["validation_end"]
        < dates["validation_test_gap_start"]
        <= dates["validation_test_gap_end"]
        < dates["test_start"]
        <= dates["test_end"]
    ):
        raise NewStudyConfigError("Training, validation, gaps, and test dates are not chronological")
    if data["training_protocol"] != "train_2013_2018_validate_2019_test_2020":
        raise NewStudyConfigError("2019 and 2020 must remain independent validation and test periods")
    if (data["patient_dim"], data["operational_day_dim"], data["inventory_dim"]) != (17, 22, 1):
        raise NewStudyConfigError("The real-data contract is patient=17, operational day=22, inventory=1")

    decision = _mapping(config["decision"], "decision")
    _require(
        decision,
        {"tau", "target_inventory", "underage_weight", "overage_weight"},
        "decision",
    )
    if float(decision["tau"]) != 0.9 or float(decision["target_inventory"]) != 280.0:
        raise NewStudyConfigError("The frozen decision pair is tau=0.9 and target_inventory=280")
    if abs(float(decision["underage_weight"]) + float(decision["overage_weight"]) - 1.0) > 1e-12:
        raise NewStudyConfigError("Decision weights must sum to one")
    theory = _mapping(config["theory"], "theory")
    _require(
        theory,
        {"family", "performance_comparisons", "experiments", "sample_sizes", "widths", "repetitions", "test_states"},
        "theory",
    )
    if theory["family"] != "simple_analytic_quantile" or theory["performance_comparisons"] is not False:
        raise NewStudyConfigError("Controlled theory must use the simple analytic DGP and no performance comparisons")
    if set(_unique_sequence(theory["experiments"], "theory.experiments")) != {
        "estimation_error",
        "approximation_error",
        "consistency",
        "permutation_check",
    }:
        raise NewStudyConfigError("Theory experiments must be estimation, approximation, consistency, and permutation")
    if any(int(value) <= 1 for value in _unique_sequence(theory["sample_sizes"], "theory.sample_sizes")):
        raise NewStudyConfigError("Theory sample sizes must exceed one")
    if any(int(value) <= 0 for value in _unique_sequence(theory["widths"], "theory.widths")):
        raise NewStudyConfigError("Theory widths must be positive")
    repetitions = _mapping(theory["repetitions"], "theory.repetitions")
    _require(repetitions, {"estimation", "approximation", "consistency"}, "theory.repetitions")
    if any(int(repetitions[name]) <= 0 for name in ("estimation", "approximation", "consistency")):
        raise NewStudyConfigError("Theory repetition counts must be positive")

    mech = _mapping(config["mech"], "mech")
    _require(
        mech,
        {
            "role",
            "outside_good",
            "rank",
            "gamma_intercept_mode",
            "gamma_intercept_source",
            "gamma_intercept_anchor",
            "selection",
            "error_scale",
            "day_shock",
            "quadrature",
            "gauss_hermite_nodes",
            "quadrature_check_nodes",
            "phi_day_dim",
            "inventory_enters_phi",
            "hospital_target_inventory",
            "patient_allocation_cap",
            "calibration_artifact",
            "mdcev_artifact",
            "conditional_draws",
            "conditional_chunk_paths",
            "seed",
            "fit",
        },
        "mech",
    )
    if mech["role"] != "structured_pto_baseline":
        raise NewStudyConfigError("MECH-DGP is retained only as the structured MDCEV-PTO baseline")
    if mech["outside_good"] != "linear":
        raise NewStudyConfigError("The hospital MECH model requires a linear outside good")
    selection = _mapping(mech["selection"], "mech.selection")
    _require(
        selection,
        {
            "metric",
            "eligibility",
            "rank_candidates",
            "gamma_anchor_candidates",
            "screen_draws",
            "final_draws",
            "common_random_numbers",
        },
        "mech.selection",
    )
    ranks = tuple(
        int(value) for value in _unique_sequence(selection["rank_candidates"], "mech.selection.rank_candidates")
    )
    anchors = tuple(
        float(value)
        for value in _unique_sequence(selection["gamma_anchor_candidates"], "mech.selection.gamma_anchor_candidates")
    )
    if (
        ranks != EXPECTED_MDCEV_RANKS
        or anchors != EXPECTED_GAMMA_ANCHORS
        or selection["metric"] != "MeanCost"
        or selection["eligibility"] != "formal_MLE_converged"
        or int(selection["screen_draws"]) != 512
        or int(selection["final_draws"]) != 2048
        or selection["common_random_numbers"] is not True
    ):
        raise NewStudyConfigError("MDCEV structure must be selected by 2019 MeanCost on the frozen CRN grid")
    if int(mech["rank"]) not in ranks:
        raise NewStudyConfigError("Selected MDCEV rank is outside the 2019 decision-cost grid")
    if not any(
        math.isclose(float(mech["gamma_intercept_anchor"]), value, rel_tol=0.0, abs_tol=1e-12) for value in anchors
    ):
        raise NewStudyConfigError("Selected gamma anchor is outside the 2019 decision-cost grid")
    if int(mech["rank"]) != EXPECTED_SELECTED_MDCEV_RANK or not math.isclose(
        float(mech["gamma_intercept_anchor"]),
        EXPECTED_SELECTED_GAMMA_ANCHOR,
        rel_tol=0.0,
        abs_tol=1e-12,
    ):
        raise NewStudyConfigError("The frozen 2019 validation winner is MDCEV rank=0 with gamma anchor=64")
    if (
        mech["gamma_intercept_mode"] != "fixed_validation_selected_anchor"
        or mech["gamma_intercept_source"] != "validation_decision_cost_selection"
    ):
        raise NewStudyConfigError("MDCEV gamma anchor must be fixed by 2019 validation decision cost")
    if mech["error_scale"] != "estimated_mle":
        raise NewStudyConfigError(
            "MDCEV Gumbel scale must be estimated conditional on the validation-selected gamma anchor"
        )
    if (
        mech["day_shock"] != "normal_estimated_mle"
        or mech["quadrature"] != "fixed_gauss_hermite"
        or int(mech["gauss_hermite_nodes"]) != 61
        or int(mech["quadrature_check_nodes"]) != 101
    ):
        raise NewStudyConfigError("MDCEV requires a mean-zero Normal day shock with GH-61 and GH-101 verification")
    if int(mech["phi_day_dim"]) != 22 or mech["inventory_enters_phi"] is not False:
        raise NewStudyConfigError("Hospital phi must use the 22 operational features and exclude inventory")
    if mech["hospital_target_inventory"] is not None:
        raise NewStudyConfigError("The hospital MDCEV has no target inventory; G=280 belongs to the decision layer")
    if mech["patient_allocation_cap"] is not None:
        raise NewStudyConfigError("The hospital MDCEV has no structural patient-allocation cap")
    mdcev_path = Path(str(mech["mdcev_artifact"]))
    if mdcev_path.name != EXPECTED_MDCEV_ARTIFACT_NAME:
        raise NewStudyConfigError("MDCEV artifact must identify the frozen train2013_2018 rank0/gamma64 model")
    if int(mech["conditional_draws"]) != 2048 or int(mech["conditional_chunk_paths"]) != 256:
        raise NewStudyConfigError("MDCEV-PTO Monte Carlo is frozen at 2048 draws in chunks of 256 paths")
    mech_fit = _mapping(mech["fit"], "mech.fit")
    _require(
        mech_fit,
        {
            "starts",
            "adam_steps",
            "lbfgs_steps",
            "refine_lbfgs_steps",
            "learning_rate",
            "gradient_tolerance",
        },
        "mech.fit",
    )
    expected_mech_fit = {
        "starts": 3,
        "adam_steps": 300,
        "lbfgs_steps": 100,
        "refine_lbfgs_steps": 500,
        "learning_rate": 0.015,
        "gradient_tolerance": 0.0001,
    }
    if any(float(mech_fit[key]) != value for key, value in expected_mech_fit.items()):
        raise NewStudyConfigError("MDCEV optimizer differs from the frozen two-stage refinement profile")

    ec_mope = _mapping(config["ec_mope_pretraining"], "ec_mope_pretraining")
    _require(
        ec_mope,
        {
            "role",
            "weights_artifact",
            "expert_artifact_root",
            "feature_calibration_artifact",
            "synthetic_root",
            "training_days",
            "diagnostic_days",
            "feature_seed",
            "diagnostic_seed",
            "chunk_days",
            "expert_batch_size",
            "demand_unit",
            "patient_count_upper",
            "primary_variant",
            "robustness_variant",
            "common_random_numbers",
        },
        "ec_mope_pretraining",
    )
    if ec_mope["role"] != "synthetic_pretraining_only":
        raise NewStudyConfigError("EC-MoPE is the sole synthetic-pretraining DGP")
    if (int(ec_mope["training_days"]), int(ec_mope["diagnostic_days"])) != (262144, 4096):
        raise NewStudyConfigError("EC-MoPE pretraining uses 262144 training days and 4096 diagnostic days")
    if (
        int(ec_mope["feature_seed"]) != 2026111401
        or int(ec_mope["diagnostic_seed"]) != 2026111402
        or int(ec_mope["chunk_days"]) != 2048
        or int(ec_mope["expert_batch_size"]) != 512
        or not math.isclose(float(ec_mope["demand_unit"]), 0.5, rel_tol=0.0, abs_tol=1e-12)
        or int(ec_mope["patient_count_upper"]) != 136
    ):
        raise NewStudyConfigError("EC-MoPE generation budget or empirical support differs from the frozen design")
    if (
        ec_mope["primary_variant"] != "EC-MoPE-MLE"
        or ec_mope["robustness_variant"] != "EC-MoPE-EW"
        or ec_mope["common_random_numbers"] is not True
    ):
        raise NewStudyConfigError("EC-MoPE requires MLE primary weights and an equal-weight CRN robustness variant")

    dat = _mapping(config["dat"], "dat")
    _require(
        dat,
        {"config", "config_sha256", "pretrained_checkpoints", "pretraining", "real_training", "seeds"},
        "dat",
    )
    pretraining = _mapping(dat["pretraining"], "dat.pretraining")
    optimizer_keys = {
        "steps",
        "batch_size",
        "learning_rate",
        "minimum_lr",
        "warmup_steps",
        "warmup_start_lr",
        "weight_decay",
        "precision",
        "num_workers",
        "threads",
        "prefetch_factor",
        "pin_memory",
        "persistent_workers",
        "bucket_by_length",
        "early_stopping",
        "deterministic",
        "use_tf32",
        "compile",
    }
    _require(pretraining, optimizer_keys, "dat.pretraining")
    expected_pretraining = {
        "steps": 4096,
        "batch_size": 512,
        "learning_rate": 0.001,
        "minimum_lr": 0.0001,
        "warmup_steps": 256,
        "warmup_start_lr": 0.00001,
        "weight_decay": 0.0001,
        "precision": "fp32",
        "num_workers": 4,
        "threads": 6,
        "prefetch_factor": 4,
        "pin_memory": True,
        "persistent_workers": True,
        "bucket_by_length": True,
        "early_stopping": False,
        "deterministic": True,
        "use_tf32": False,
        "compile": False,
    }
    if any(pretraining[key] != value for key, value in expected_pretraining.items()):
        raise NewStudyConfigError("DAT pretraining optimizer differs from the frozen 4096-step profile")
    real_training = _mapping(dat["real_training"], "dat.real_training")
    _require(
        real_training,
        {"steps", "batch_size", "warmup_steps", "warmup_start_lr", "weight_decay", "profiles"},
        "dat.real_training",
    )
    expected_real = {
        "steps": 800,
        "batch_size": 64,
        "warmup_steps": 80,
        "warmup_start_lr": 0.00001,
        "weight_decay": 0.0001,
    }
    if any(float(real_training[key]) != value for key, value in expected_real.items()):
        raise NewStudyConfigError("DAT real-data optimizer differs from the frozen 800-step profile")
    profiles = _mapping(real_training["profiles"], "dat.real_training.profiles")
    expected_profiles = {
        "lora": {"learning_rate": 0.0005, "minimum_lr": 0.00005},
        "scratch": {"learning_rate": 0.001, "minimum_lr": 0.0001},
        "full_finetune": {"learning_rate": 0.0002, "minimum_lr": 0.00002},
    }
    if profiles != expected_profiles:
        raise NewStudyConfigError("DAT transfer learning-rate profiles differ from the frozen design")
    if any(not isinstance(seed, int) for seed in _unique_sequence(dat["seeds"], "dat.seeds")):
        raise NewStudyConfigError("DAT seeds must be integers")
    checkpoints = _mapping(dat["pretrained_checkpoints"], "dat.pretrained_checkpoints")
    expected_variants = {"full", "no_self_attention", "no_day_query", "mean_pool", "sum_pool"}
    if set(checkpoints) != {"EC-MoPE-MLE", "EC-MoPE-EW"}:
        raise NewStudyConfigError("DAT pretraining checkpoints must contain the MLE and equal-weight EC-MoPE variants")
    mle_checkpoints = _mapping(checkpoints["EC-MoPE-MLE"], "dat.pretrained_checkpoints.EC-MoPE-MLE")
    ew_checkpoints = _mapping(checkpoints["EC-MoPE-EW"], "dat.pretrained_checkpoints.EC-MoPE-EW")
    if set(mle_checkpoints) != expected_variants or set(ew_checkpoints) != {"full"}:
        raise NewStudyConfigError("EC-MoPE-MLE requires five P2 structures and EC-MoPE-EW requires full DAT only")

    transfer = _mapping(config["transfer"], "transfer")
    _require(transfer, {"primary_mode", "lora", "full_finetune_ablation", "synthetic_only_ablation"}, "transfer")
    if transfer["primary_mode"] != "lora":
        raise NewStudyConfigError("LoRA is the primary real-data transfer mode")
    lora = _mapping(transfer["lora"], "transfer.lora")
    _require(lora, {"rank", "alpha", "target_modules", "modules_to_save"}, "transfer.lora")
    if (int(lora["rank"]), float(lora["alpha"])) != (4, 8.0):
        raise NewStudyConfigError("DAT LoRA is frozen at rank=4 and alpha=8")
    if _unique_sequence(lora["target_modules"], "transfer.lora.target_modules") != EXPECTED_LORA_TARGETS:
        raise NewStudyConfigError("DAT LoRA target modules differ from the frozen design")
    if (
        _unique_sequence(lora["modules_to_save"], "transfer.lora.modules_to_save")
        != EXPECTED_LORA_MODULES_TO_SAVE
    ):
        raise NewStudyConfigError("DAT LoRA full-rank calibration modules differ from the frozen design")

    groups = _mapping(config["groups"], "groups")
    _require(groups, {"comparison", "ablation", "information", "information_columns"}, "groups")
    if _unique_sequence(groups["comparison"], "groups.comparison") != EXPECTED_COMPARISON:
        raise NewStudyConfigError("P1 comparison list differs from the frozen design")
    if _unique_sequence(groups["ablation"], "groups.ablation") != EXPECTED_ABLATION:
        raise NewStudyConfigError("P2 ablation list differs from the frozen design")
    information = _mapping(groups["information"], "groups.information")
    if set(information) != {"L0", "L1", "L2", "L3"}:
        raise NewStudyConfigError("P3 information levels must be exactly L0, L1, L2, and L3")
    for level in information:
        spec = _mapping(information[level], f"groups.information.{level}")
        _require(spec, {"day_groups", "patient_tokens"}, f"groups.information.{level}")
        _unique_sequence(spec["day_groups"], f"groups.information.{level}.day_groups")
        if not isinstance(spec["patient_tokens"], bool):
            raise NewStudyConfigError(f"groups.information.{level}.patient_tokens must be boolean")
    if any(information[level]["patient_tokens"] for level in ("L0", "L1", "L2")):
        raise NewStudyConfigError("L0-L2 cannot see patient tokens")
    if information["L3"]["patient_tokens"] is not True:
        raise NewStudyConfigError("L3 must see patient tokens")
    expanded = {level: _expanded_columns(groups, level) for level in information}
    if not (expanded["L0"] < expanded["L1"] < expanded["L2"] == expanded["L3"]):
        raise NewStudyConfigError("P3 must satisfy L0 < L1 < L2 and L2/L3 must share day information")
    if len(expanded["L2"]) != 23:
        raise NewStudyConfigError("The full day state must contain 22 operational fields plus inventory")

    evaluation = _mapping(config["evaluation"], "evaluation")
    _require(
        evaluation,
        {"metrics", "forbidden_metrics", "bootstrap", "primary_reference", "multiplicity"},
        "evaluation",
    )
    metrics = set(_unique_sequence(evaluation["metrics"], "evaluation.metrics"))
    forbidden = set(_unique_sequence(evaluation["forbidden_metrics"], "evaluation.forbidden_metrics"))
    if (
        metrics != REQUIRED_METRICS
        or not {"P_Oracle", "P_vs_SAA"} <= forbidden
        or metrics & forbidden
    ):
        raise NewStudyConfigError(
            "Evaluation metrics must use the SAA-to-perfect P and exclude obsolete ratios"
        )
    bootstrap = _mapping(evaluation["bootstrap"], "evaluation.bootstrap")
    _require(bootstrap, {"type", "replicates", "block_days", "robustness_block_days"}, "evaluation.bootstrap")
    if (
        bootstrap["type"] != "paired_moving_block"
        or int(bootstrap["replicates"]) != 2000
        or int(bootstrap["block_days"]) != 7
        or int(bootstrap["robustness_block_days"]) != 14
    ):
        raise NewStudyConfigError("Evaluation requires paired moving-block bootstrap: 2000 repeats, blocks 7 and 14")
    if evaluation["primary_reference"] != "DAT":
        raise NewStudyConfigError("DAT must be the primary real-study reference")

    output = _mapping(config["output"], "output")
    _require(output, {"root", "artifact_dir", "require_manifest_hashes"}, "output")
    if output["require_manifest_hashes"] is not True:
        raise NewStudyConfigError("Artifact manifests must contain hashes")

    semantic_hash = config_hash(config)
    root = Path(repo_root).resolve() if repo_root is not None else Path.cwd().resolve()
    path_keys = {
        ("data", "processed_root"),
        ("mech", "calibration_artifact"),
        ("mech", "mdcev_artifact"),
        ("ec_mope_pretraining", "weights_artifact"),
        ("ec_mope_pretraining", "expert_artifact_root"),
        ("ec_mope_pretraining", "feature_calibration_artifact"),
        ("ec_mope_pretraining", "synthetic_root"),
        ("dat", "config"),
        ("output", "root"),
        ("output", "artifact_dir"),
    }
    for section, key in path_keys:
        config[section][key] = _path_within_repo(config[section][key], f"{section}.{key}", root)
    dat_config = Path(config["dat"]["config"])
    dat_payload = yaml.safe_load(dat_config.read_text(encoding="utf-8"))
    canonical = json.dumps(dat_payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    if digest != str(config["dat"]["config_sha256"]):
        raise NewStudyConfigError("DAT architecture config hash mismatch")
    config["dat"]["pretrained_checkpoints"] = {
        mixture: {
            variant: _path_within_repo(path, f"dat.pretrained_checkpoints.{mixture}.{variant}", root)
            for variant, path in paths.items()
        }
        for mixture, paths in config["dat"]["pretrained_checkpoints"].items()
    }
    config["_meta"] = {
        "repo_root": str(root),
        "group_ids": dict(GROUP_IDS),
        "config_hash": semantic_hash,
    }
    return config


def config_hash(config: Mapping[str, Any]) -> str:
    """Return a stable SHA-256 digest, excluding transient metadata."""

    payload = deepcopy(dict(config))
    payload.pop("_meta", None)
    serialized = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


def load_new_study_config(path: str | Path, *, repo_root: str | Path | None = None) -> dict[str, Any]:
    """Load the sole active study configuration and enforce the frozen contract."""

    path = Path(path).resolve()
    if not path.is_file():
        raise NewStudyConfigError(f"Configuration does not exist: {path}")
    loaded = yaml.safe_load(path.read_text(encoding="utf-8"))
    root = Path(repo_root).resolve() if repo_root is not None else path.parent.parent.resolve()
    return validate_new_study_config(loaded, repo_root=root)


__all__ = [
    "BRIDGE_STAGES",
    "GROUP_IDS",
    "NewStudyConfigError",
    "REAL_GROUPS",
    "config_hash",
    "load_new_study_config",
    "validate_new_study_config",
]
