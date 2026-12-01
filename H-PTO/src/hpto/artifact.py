"""Portable non-pickle artifact for a fitted H-PTO model."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
import torch

from .model import HierarchicalHurdleNB


@dataclass
class HPTOMLEFit:
    input_dim: int
    state: dict[str, np.ndarray]
    diagnostics: dict
    feature_names: tuple[str, ...] = ()
    demand_unit: float = 0.5
    feature_center: np.ndarray | None = None
    feature_scale: np.ndarray | None = None
    provenance: dict | None = None

    def __post_init__(self):
        self.input_dim = int(self.input_dim)
        if self.input_dim <= 0:
            raise ValueError("H-PTO artifact input dimension must be positive")
        if len(self.feature_names) not in {0, self.input_dim}:
            raise ValueError("H-PTO artifact feature names do not match its width")
        if (self.feature_center is None) != (self.feature_scale is None):
            raise ValueError("H-PTO artifact scaler arrays must be supplied together")
        if self.feature_center is not None:
            self.feature_center = np.asarray(self.feature_center, dtype=np.float64).reshape(-1)
            self.feature_scale = np.asarray(self.feature_scale, dtype=np.float64).reshape(-1)
            if (
                self.feature_center.shape != (self.input_dim,)
                or self.feature_scale.shape != (self.input_dim,)
                or not np.isfinite(self.feature_center).all()
                or not np.isfinite(self.feature_scale).all()
                or (self.feature_scale <= 0).any()
            ):
                raise ValueError("Invalid H-PTO artifact feature scaler")
        self.provenance = {} if self.provenance is None else dict(self.provenance)

    @classmethod
    def from_model(
        cls,
        model,
        diagnostics,
        feature_names=(),
        demand_unit=0.5,
        feature_center=None,
        feature_scale=None,
        provenance=None,
    ):
        state = {
            name: value.detach().cpu().numpy()
            for name, value in model.state_dict().items()
        }
        center = None if feature_center is None else np.asarray(feature_center, dtype=np.float64)
        scale = None if feature_scale is None else np.asarray(feature_scale, dtype=np.float64)
        return cls(
            model.input_dim,
            state,
            dict(diagnostics),
            tuple(feature_names),
            float(demand_unit),
            center,
            scale,
            {} if provenance is None else dict(provenance),
        )

    def model(self, device="cpu"):
        model = HierarchicalHurdleNB(self.input_dim).to(device=device, dtype=torch.float64)
        model.load_state_dict(
            {
                name: torch.as_tensor(value, dtype=torch.float64, device=device)
                for name, value in self.state.items()
            },
            strict=True,
        )
        return model

    def standardize_features(self, features):
        """Apply the stored training-only scaler to raw inference features."""

        if self.feature_center is None or self.feature_scale is None:
            raise ValueError("This H-PTO artifact does not contain a feature scaler")
        values = np.asarray(features, dtype=np.float64)
        if values.ndim != 2 or values.shape[1] != self.input_dim:
            raise ValueError("Invalid raw H-PTO feature matrix")
        return (values - self.feature_center) / self.feature_scale

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        metadata = {
            "schema_version": "hpto_mle_v2",
            "input_dim": int(self.input_dim),
            "feature_names": list(self.feature_names),
            "demand_unit": float(self.demand_unit),
            "diagnostics": self.diagnostics,
            "provenance": {} if self.provenance is None else self.provenance,
            "state_names": sorted(self.state),
        }
        payload = {f"state__{name}": value for name, value in self.state.items()}
        if self.feature_center is not None:
            payload["feature_center"] = np.asarray(self.feature_center, dtype=np.float64)
            payload["feature_scale"] = np.asarray(self.feature_scale, dtype=np.float64)
        try:
            encoded_metadata = json.dumps(metadata, sort_keys=True, allow_nan=False)
        except (TypeError, ValueError) as error:
            raise ValueError("H-PTO diagnostics and provenance must be finite JSON") from error
        payload["metadata"] = np.asarray(encoded_metadata)
        temporary = path.with_suffix(path.suffix + ".tmp")
        with temporary.open("wb") as handle:
            np.savez_compressed(handle, **payload)
        temporary.replace(path)

    @classmethod
    def load(cls, path):
        with np.load(Path(path), allow_pickle=False) as archive:
            metadata = json.loads(str(archive["metadata"].item()))
            if metadata.get("schema_version") not in {"hpto_mle_v1", "hpto_mle_v2"}:
                raise ValueError("Unsupported H-PTO artifact")
            state = {name: archive[f"state__{name}"].copy() for name in metadata["state_names"]}
            center = archive["feature_center"].copy() if "feature_center" in archive else None
            scale = archive["feature_scale"].copy() if "feature_scale" in archive else None
        return cls(
            int(metadata["input_dim"]),
            state,
            dict(metadata["diagnostics"]),
            tuple(metadata["feature_names"]),
            float(metadata["demand_unit"]),
            center,
            scale,
            dict(metadata.get("provenance", {})),
        )
