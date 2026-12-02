"""EC-MoPE: empirically calibrated mixture of predictive experts."""

from __future__ import annotations

import json
import math
from pathlib import Path

import torch
import numpy as np
from scipy.special import gammaln, logsumexp

from .config import load_config
from .data import DailySets, FoldData
from .io import save_json, sha256
from .mixture_weights import fit_three_component_mixture
from .real_study import (
    BASELINE_CONFIGS,
    ROOT,
    _common_model_config,
    _is_smoke_runtime,
    _path,
)
from .registry import backend as model_backend
from .runtime import loader, to_device
from .tabular import PsiFeatures


PROTOCOL_VERSION = "ec_mope_weight_fit_v1"
FAMILIES = ("L-PTO", "NN-PTO", "Set-PTO")


def nb2_logpmf(counts, mean, dispersion) -> np.ndarray:
    """Evaluate the NB2 log PMF on a common nonnegative-integer support."""

    y = np.asarray(counts, dtype=np.float64).reshape(-1)
    mu = np.asarray(mean, dtype=np.float64).reshape(-1)
    r = np.asarray(dispersion, dtype=np.float64)
    if r.ndim == 0:
        r = np.full_like(mu, float(r))
    else:
        r = r.reshape(-1)
    if not (len(y) == len(mu) == len(r)) or not len(y):
        raise ValueError("NB2 counts, means, and dispersions must align")
    if (
        not np.isfinite(y).all()
        or not np.isfinite(mu).all()
        or not np.isfinite(r).all()
        or (y < 0).any()
        or (mu <= 0).any()
        or (r <= 0).any()
        or not np.allclose(y, np.rint(y), rtol=0.0, atol=1e-8)
    ):
        raise ValueError("Invalid NB2 density arguments")
    total = r + mu
    return (
        gammaln(y + r)
        - gammaln(r)
        - gammaln(y + 1.0)
        + r * (np.log(r) - np.log(total))
        + y * (np.log(mu) - np.log(total))
    )


def equal_seed_log_density(seed_log_densities) -> np.ndarray:
    """Average predictive densities, rather than parameters, within a family."""

    values = np.asarray(seed_log_densities, dtype=np.float64)
    if values.ndim != 2 or not values.shape[0] or not values.shape[1] or not np.isfinite(values).all():
        raise ValueError("Seed log densities must be a finite seed-by-day matrix")
    return logsumexp(values, axis=0) - math.log(values.shape[0])


def _selected_config(method, config, data, seed):
    selected = load_config(ROOT / BASELINE_CONFIGS[method])
    selected = _common_model_config(selected, config, data, seed)
    selected["training"]["device"] = "cpu"
    selected["training"]["num_workers"] = 0
    return selected


def _trusted_artifact(path: Path, iid_root: Path, manifest) -> dict:
    relative = str(path.relative_to(iid_root))
    recorded = manifest.get("artifacts", {}).get(relative)
    observed = sha256(path)
    if recorded != observed:
        raise ValueError(f"PTO artifact fails its IID-seven manifest hash: {relative}")
    state = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(state, dict):
        raise ValueError(f"PTO artifact is not a state mapping: {relative}")
    return state


def _l_pto_log_density(data, config, iid_root, manifest, counts):
    seed = int(config["seed"])
    path = iid_root / "fits" / "L-PTO" / str(seed) / "artifact.pt"
    state = _trusted_artifact(path, iid_root, manifest)
    model = model_backend("L-PTO", "model").LinearNB2.from_state(state)
    if not np.isclose(float(model.demand_unit), 0.5, rtol=0.0, atol=1e-12):
        raise ValueError("EC-MoPE requires the common half-unit demand grid")
    features = PsiFeatures().fit(data).transform(data, data.daily_split("train"))
    values = nb2_logpmf(counts, model.mean(features), model.dispersion)
    return values, {"seeds": [seed], "artifacts": {str(seed): sha256(path)}}


def _nn_pto_log_density(data, config, iid_root, manifest, counts):
    module = model_backend("NN-PTO", "training")
    features = PsiFeatures().fit(data).transform(data, data.daily_split("train"))
    x = torch.as_tensor(features, dtype=torch.float32)
    densities, hashes = [], {}
    for seed in map(int, config["dat"]["seeds"]):
        path = iid_root / "fits" / "NN-PTO" / str(seed) / "artifact.pt"
        state = _trusted_artifact(path, iid_root, manifest)
        if state.get("distribution") != "negative_binomial_nb2" or not np.isclose(
            float(state.get("demand_unit", 0.0)), 0.5, rtol=0.0, atol=1e-12
        ):
            raise ValueError("NN-PTO artifact has an incompatible conditional distribution")
        selected = _selected_config("NN-PTO", config, data, seed)
        model = module._new_model(data, selected)
        model.load_state_dict(state["model_state"], strict=True)
        model.eval()
        with torch.no_grad():
            mean, dispersion = model(x)
        densities.append(
            nb2_logpmf(counts, mean.detach().cpu().numpy(), float(dispersion.detach().cpu()))
        )
        hashes[str(seed)] = sha256(path)
    return equal_seed_log_density(densities), {
        "seeds": [int(seed) for seed in config["dat"]["seeds"]],
        "artifacts": hashes,
        "within_family_aggregation": "equal_probability_mixture",
    }


def _set_pto_log_density(data, config, iid_root, manifest, counts):
    module = model_backend("Set-PTO", "training")
    densities, hashes = [], {}
    for seed in map(int, config["dat"]["seeds"]):
        path = iid_root / "fits" / "Set-PTO" / str(seed) / "artifact.pt"
        state = _trusted_artifact(path, iid_root, manifest)
        if state.get("distribution") != "NegativeBinomial" or not np.isclose(
            float(state.get("demand_unit", 0.0)), 0.5, rtol=0.0, atol=1e-12
        ):
            raise ValueError("Set-PTO artifact has an incompatible conditional distribution")
        selected = _selected_config("Set-PTO", config, data, seed)
        model = module.new_model(data, selected)
        model.load_state_dict(state["model_state"], strict=True)
        model.eval()
        means, dispersions = [], []
        dataset = DailySets(data, "train")
        with torch.no_grad():
            for raw in loader(dataset, selected):
                batch = to_device(raw, torch.device("cpu"))
                parameters = model(module.set_context(batch, data))
                means.append(parameters["mean_count"].detach().cpu().numpy())
                dispersions.append(parameters["dispersion"].detach().cpu().numpy())
        densities.append(
            nb2_logpmf(counts, np.concatenate(means), np.concatenate(dispersions))
        )
        hashes[str(seed)] = sha256(path)
        dataset.close()
    return equal_seed_log_density(densities), {
        "seeds": [int(seed) for seed in config["dat"]["seeds"]],
        "artifacts": hashes,
        "within_family_aggregation": "equal_probability_mixture",
    }


def training_family_log_densities(config, data):
    """Return a train-day by three-family log-density matrix and provenance."""

    iid_root = _path(config["output"]["root"]) / "real" / "iid-seven"
    manifest_path = iid_root / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError("Run real --group iid-seven before fitting EC-MoPE weights")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if (
        not manifest.get("complete")
        or manifest.get("data_identity") != data.identity
        or manifest.get("config_hash") != config.get("_meta", {}).get("config_hash")
        or not set(FAMILIES) <= set(manifest.get("methods", ()))
    ):
        raise ValueError("IID-seven artifacts are incompatible with EC-MoPE")
    demand = data.daily_split("train").D.to_numpy(np.float64)
    counts = demand / 0.5
    if not np.allclose(counts, np.rint(counts), rtol=0.0, atol=1e-8):
        raise ValueError("EC-MoPE training demand does not lie on the half-unit grid")
    counts = np.rint(counts)
    l_values, l_source = _l_pto_log_density(data, config, iid_root, manifest, counts)
    nn_values, nn_source = _nn_pto_log_density(data, config, iid_root, manifest, counts)
    set_values, set_source = _set_pto_log_density(data, config, iid_root, manifest, counts)
    matrix = np.column_stack([l_values, nn_values, set_values])
    if matrix.shape != (len(demand), 3) or not np.isfinite(matrix).all():
        raise RuntimeError("EC-MoPE produced invalid training log densities")
    return matrix, {
        "source_iid_seven": str(iid_root),
        "source_manifest_sha256": sha256(manifest_path),
        "families": {
            "L-PTO": l_source,
            "NN-PTO": nn_source,
            "Set-PTO": set_source,
        },
    }


def build_ec_mope_variants(result) -> dict:
    """Build the MLE-weighted and fixed equal-weight EC-MoPE variants."""

    mle_weights = np.asarray(result["direct"]["weights"], dtype=np.float64)
    if (
        mle_weights.shape != (len(FAMILIES),)
        or not np.isfinite(mle_weights).all()
        or (mle_weights < 0.0).any()
        or not np.isclose(mle_weights.sum(), 1.0, rtol=0.0, atol=1e-10)
    ):
        raise ValueError("EC-MoPE MLE weights must lie on the three-expert simplex")
    return {
        "EC-MoPE-MLE": {
            "weights": mle_weights.tolist(),
            "free_weight_parameters": 2,
            "weight_source": "training_in_sample_simplex_mle",
        },
        "EC-MoPE-EW": {
            "weights": [1.0 / len(FAMILIES)] * len(FAMILIES),
            "free_weight_parameters": 0,
            "weight_source": "fixed_equal_weights",
        },
    }


def fit_ec_mope(config, smoke=False) -> Path:
    """Fit and save the MLE-weighted and equal-weight EC-MoPE variants."""

    if bool(smoke) != _is_smoke_runtime(config):
        raise ValueError("Smoke EC-MoPE fits must use the isolated smoke namespace")
    data = FoldData(_path(config["data"]["processed_root"]) / config["data"]["fold"])
    log_densities, provenance = training_family_log_densities(config, data)
    result = fit_three_component_mixture(log_densities, labels=FAMILIES)
    single_total = {
        label: float(log_densities[:, index].sum()) for index, label in enumerate(FAMILIES)
    }
    equal_total = float((logsumexp(log_densities, axis=1) - math.log(3.0)).sum())
    output = _path(config["output"]["root"]) / "real" / "ec-mope" / "weights.json"
    payload = {
        "complete": True,
        "protocol_version": PROTOCOL_VERSION,
        "fit_sample": "in_sample_2013_2018",
        "training_period": [str(config["data"]["train_start"]), str(config["data"]["train_end"])],
        "training_days": int(len(log_densities)),
        "demand_unit": 0.5,
        "families": list(FAMILIES),
        "variants": build_ec_mope_variants(result),
        "component_parameters": "frozen_iid_seven_fits",
        "single_family_total_log_likelihood": single_total,
        "equal_weight_total_log_likelihood": equal_total,
        "fit": result,
        "data_identity": data.identity,
        "config_hash": config.get("_meta", {}).get("config_hash"),
        "provenance": provenance,
    }
    save_json(output, payload)
    return output


__all__ = [
    "FAMILIES",
    "PROTOCOL_VERSION",
    "build_ec_mope_variants",
    "equal_seed_log_density",
    "fit_ec_mope",
    "nb2_logpmf",
    "training_family_log_densities",
]
