from copy import deepcopy
from pathlib import Path
import yaml


METHODS = (
    "SAA",
    "wSAA",
    "Set-ETO",
    "Set-PTO",
    "DAT",
    "LQR",
    "GBQR",
    "DeepQR",
    "Set-QR",
    "NB",
    "PTO",
    "Deep-PTO",
    "L-PTO",
    "GB-PTO",
)
METHOD_ALIASES = {"NB": "PTO", "Deep-PTO": "PTO", "Set-ETO": "Set-PTO"}
FOLDS = ("study2019_2020",)


def _merge(base, updates):
    result = deepcopy(base)
    for key, value in updates.items():
        result[key] = (
            _merge(result[key], value)
            if isinstance(value, dict) and isinstance(result.get(key), dict)
            else deepcopy(value)
        )
    return result


def load_config(path, _visited=None):
    path = Path(path).resolve()
    visited = set() if _visited is None else set(_visited)
    if path in visited:
        raise ValueError("Configuration inheritance cycle")
    visited.add(path)
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    parent = config.pop("extends", None)
    if parent is not None:
        config = _merge(load_config(path.parent / parent, visited), config)
    if config.get("schema_version") not in {1, 2}:
        raise ValueError("Unsupported experiment configuration version")
    for key in ("data_root", "output_root"):
        config[key] = str((path.parent / config[key]).resolve())
    if "model_configs" in config:
        config["model_configs"] = {
            method: str((path.parent / filename).resolve()) for method, filename in config["model_configs"].items()
        }
    for key in ("taus", "targets"):
        values = config[key]
        if not values or values != sorted(set(values)):
            raise ValueError(f"{key} must be nonempty, unique and increasing")
    if any(not 0 < t < 1 for t in config["taus"]):
        raise ValueError("Quantile levels must be in (0, 1)")
    if "loss" in config and config["taus"] != config["loss"]["taus"]:
        raise ValueError("Model and evaluation quantile levels must agree")
    if "three_stage" in config:
        raise ValueError("Retired three-stage configuration: DAT now uses direct daily training only")
    return config


def smoke_config(config):
    config = deepcopy(config)
    config["_smoke"] = True
    if "training" in config:
        config["training"].update(epochs=1, batch_size=8, patience=1)
    if "wsaa" in config:
        config["wsaa"]["n_estimators"] = 8
    for section in ("lqr", "gbqr"):
        if section in config and "grid" in config[section]:
            config[section]["grid"] = {k: v[:1] for k, v in config[section]["grid"].items()}
    if "gbqr" in config:
        config["gbqr"]["grid"]["max_iter"] = [5]
    if "wsaa" in config and "grid" in config["wsaa"]:
        config["wsaa"]["grid"] = {k: v[:1] for k, v in config["wsaa"]["grid"].items()}
    if "set_eto" in config and "distributions" in config["set_eto"]:
        config["set_eto"]["distributions"] = config["set_eto"]["distributions"][:1]
    return config


def model_config(config, method):
    """Resolve one model's own file; the root controls only common experiment settings."""
    base_method = method
    if method not in METHODS:
        raise ValueError("Unknown method")
    if "model_configs" in config:
        selected = load_config(config["model_configs"][base_method])
        if selected.get("method") != METHOD_ALIASES.get(base_method, base_method):
            raise ValueError("Model configuration belongs to a different method")
        for key in ("data_root", "output_root", "seed", "taus", "targets"):
            selected[key] = deepcopy(config[key])
        for key in ("ablation", "information"):
            if key in config:
                selected[key] = deepcopy(config[key])
        if "selection_metric" in config:
            selected["selection_metric"] = config["selection_metric"]
        # Optional common runtime overrides, e.g. CPU-only smoke verification.
        selected["training"] = _merge(selected["training"], config.get("training", {}))
        selected = _merge(selected, config.get("model_overrides", {}).get(method, {}))
        if "loss" in selected:
            selected["loss"]["taus"] = list(selected["taus"])
    else:
        selected = deepcopy(config)
        if selected.get("method", base_method) != METHOD_ALIASES.get(base_method, base_method):
            raise ValueError("Model configuration belongs to a different method")
    return smoke_config(selected) if config.get("_smoke") else selected
