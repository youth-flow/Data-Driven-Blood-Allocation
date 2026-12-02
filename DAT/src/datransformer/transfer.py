"""Synthetic-pretraining checkpoint and parameter-efficient DAT transfer.

The pretrained backbone is immutable during LoRA fine-tuning.  Low-rank
updates are registered as weight parametrizations, including for the packed
``in_proj_weight`` used by :class:`torch.nn.MultiheadAttention`.  A small,
explicit ``modules_to_save`` set may be trained in full for output calibration
and normalization and is stored alongside the adapters.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from fnmatch import fnmatchcase
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch
from torch import nn
from torch.nn.utils import parametrize


@dataclass(frozen=True)
class LoRASpec:
    rank: int
    alpha: float
    target_modules: tuple[str, ...]
    injected_parameters: tuple[str, ...]
    modules_to_save: tuple[str, ...]
    saved_parameters: tuple[str, ...]


class LoRAWeight(nn.Module):
    """Add ``(alpha / rank) B A`` to a frozen two-dimensional weight."""

    def __init__(self, out_features: int, in_features: int, rank: int, alpha: float):
        super().__init__()
        if rank <= 0:
            raise ValueError("LoRA rank must be positive")
        if alpha <= 0:
            raise ValueError("LoRA alpha must be positive")
        self.rank = int(rank)
        self.alpha = float(alpha)
        self.lora_A = nn.Parameter(torch.empty(self.rank, int(in_features)))
        self.lora_B = nn.Parameter(torch.zeros(int(out_features), self.rank))
        nn.init.kaiming_uniform_(self.lora_A, a=5**0.5)

    @property
    def scale(self) -> float:
        return self.alpha / self.rank

    def forward(self, base_weight: torch.Tensor) -> torch.Tensor:
        return base_weight + (self.lora_B @ self.lora_A).to(base_weight.dtype) * self.scale


def _matches(name: str, patterns: Sequence[str]) -> bool:
    return any(fnmatchcase(name, pattern) or fnmatchcase(name.removesuffix(".weight"), pattern) for pattern in patterns)


def _register_weight(module: nn.Module, attribute: str, full_name: str, rank: int, alpha: float) -> None:
    weight = getattr(module, attribute, None)
    if not isinstance(weight, torch.Tensor) or weight.ndim != 2:
        raise ValueError(f"LoRA target {full_name} is not a two-dimensional weight")
    if parametrize.is_parametrized(module, attribute):
        raise ValueError(f"LoRA target {full_name} is already parametrized")
    update = LoRAWeight(weight.shape[0], weight.shape[1], rank, alpha).to(device=weight.device, dtype=weight.dtype)
    parametrize.register_parametrization(module, attribute, update)
    module.parametrizations[attribute].original.requires_grad_(False)


def inject_lora(
    model: nn.Module,
    target_modules: Sequence[str],
    *,
    rank: int,
    alpha: float | None = None,
    freeze_base: bool = True,
    modules_to_save: Sequence[str] = (),
) -> LoRASpec:
    """Inject LoRA updates into matching DAT projections.

    Patterns may match a linear module (for example ``"head"`` or
    ``"day_ffn.net.*"``), its full ``.weight`` name, or an attention packed
    projection such as ``"self_attention.in_proj_weight"``.
    """

    if isinstance(target_modules, str):
        target_modules = (target_modules,)
    patterns = tuple(str(item) for item in target_modules)
    saved_modules = tuple(str(item) for item in modules_to_save)
    if not patterns:
        raise ValueError("At least one LoRA target pattern is required")
    if len(saved_modules) != len(set(saved_modules)):
        raise ValueError("LoRA modules_to_save must be unique")
    rank, alpha = int(rank), float(rank if alpha is None else alpha)
    if freeze_base:
        for parameter in model.parameters():
            parameter.requires_grad_(False)

    injected: list[str] = []
    modules = tuple(model.named_modules())
    for name, module in modules:
        if isinstance(module, nn.Linear):
            full_name = f"{name}.weight" if name else "weight"
            if _matches(full_name, patterns):
                _register_weight(module, "weight", full_name, rank, alpha)
                injected.append(full_name)
        if isinstance(module, nn.MultiheadAttention):
            full_name = f"{name}.in_proj_weight" if name else "in_proj_weight"
            if _matches(full_name, patterns):
                _register_weight(module, "in_proj_weight", full_name, rank, alpha)
                injected.append(full_name)

    if not injected:
        available = [name for name, module in modules if isinstance(module, (nn.Linear, nn.MultiheadAttention))]
        raise ValueError(f"No LoRA target matched {patterns}; available modules include {available}")

    saved_parameters: list[str] = []
    named_modules = dict(model.named_modules())
    for module_name in saved_modules:
        module = named_modules.get(module_name)
        if module is None:
            raise ValueError(f"LoRA module_to_save {module_name!r} does not exist")
        parameters = tuple(module.named_parameters(recurse=False))
        if not parameters:
            raise ValueError(f"LoRA module_to_save {module_name!r} has no direct parameters")
        for parameter_name, parameter in parameters:
            parameter.requires_grad_(True)
            saved_parameters.append(f"{module_name}.{parameter_name}")

    spec = LoRASpec(
        rank,
        alpha,
        patterns,
        tuple(injected),
        saved_modules,
        tuple(saved_parameters),
    )
    model._lora_spec = spec  # type: ignore[attr-defined]
    return spec


def lora_parameters(model: nn.Module):
    for name, parameter in model.named_parameters():
        if name.endswith("lora_A") or name.endswith("lora_B"):
            yield parameter


def trainable_parameter_summary(model: nn.Module) -> dict[str, int]:
    spec = getattr(model, "_lora_spec", None)
    saved = set(spec.saved_parameters) if isinstance(spec, LoRASpec) else set()
    return {
        "allocated_parameters": int(sum(parameter.numel() for parameter in model.parameters())),
        "trainable_parameters": int(
            sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
        ),
        "lora_parameters": int(sum(parameter.numel() for parameter in lora_parameters(model))),
        "modules_to_save_parameters": int(
            sum(parameter.numel() for name, parameter in model.named_parameters() if name in saved)
        ),
    }


def adapter_state_dict(model: nn.Module) -> dict[str, torch.Tensor]:
    spec = getattr(model, "_lora_spec", None)
    if not isinstance(spec, LoRASpec):
        raise ValueError("Model has no injected LoRA adapter")
    saved = set(spec.saved_parameters)
    state = model.state_dict()
    return {
        name: value.detach().cpu().clone()
        for name, value in state.items()
        if name.endswith("lora_A") or name.endswith("lora_B") or name in saved
    }


def adapter_payload(model: nn.Module, metadata: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Return a portable adapter-only checkpoint."""

    spec = getattr(model, "_lora_spec", None)
    if not isinstance(spec, LoRASpec):
        raise ValueError("Model has no injected LoRA adapter")
    return {
        "format": "dat-lora-v1",
        "spec": asdict(spec),
        "adapter_state": adapter_state_dict(model),
        "metadata": dict(metadata or {}),
    }


def load_adapter_state_dict(model: nn.Module, state: Mapping[str, torch.Tensor], *, strict: bool = True) -> None:
    expected = set(adapter_state_dict(model))
    supplied = set(state)
    if strict and expected != supplied:
        raise ValueError(
            f"Adapter state mismatch: missing={sorted(expected - supplied)}, unexpected={sorted(supplied - expected)}"
        )
    current = model.state_dict()
    with torch.no_grad():
        for name in expected & supplied:
            if current[name].shape != state[name].shape:
                raise ValueError(f"Adapter tensor shape mismatch for {name}")
            current[name].copy_(state[name].to(device=current[name].device, dtype=current[name].dtype))


def save_adapter(path: str | Path, model: nn.Module, metadata: Mapping[str, Any] | None = None) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    torch.save(adapter_payload(model, metadata), destination)


def load_adapter_payload(payload: Mapping[str, Any], model: nn.Module, *, strict: bool = True) -> dict[str, Any]:
    """Inject and load an adapter payload into an unparametrized base model."""

    if payload.get("format") != "dat-lora-v1":
        raise ValueError("Unsupported DAT adapter format")
    spec = payload["spec"]
    inject_lora(
        model,
        spec["target_modules"],
        rank=int(spec["rank"]),
        alpha=float(spec["alpha"]),
        freeze_base=True,
        modules_to_save=spec.get("modules_to_save", ()),
    )
    load_adapter_state_dict(model, payload["adapter_state"], strict=strict)
    return dict(payload.get("metadata", {}))


def load_adapter(path: str | Path, model: nn.Module, *, strict: bool = True) -> dict[str, Any]:
    payload = torch.load(Path(path), map_location="cpu", weights_only=False)
    if not isinstance(payload, Mapping):
        raise ValueError("DAT adapter checkpoint must contain a mapping")
    return load_adapter_payload(payload, model, strict=strict)


def _checkpoint_payload(checkpoint: str | Path | Mapping[str, Any]) -> Mapping[str, Any]:
    if isinstance(checkpoint, Mapping):
        return checkpoint
    loaded = torch.load(Path(checkpoint), map_location="cpu", weights_only=False)
    if not isinstance(loaded, Mapping):
        raise ValueError("Pretraining checkpoint must contain a mapping")
    return loaded


def _model_state(payload: Mapping[str, Any], tau: float | None) -> Mapping[str, torch.Tensor]:
    for key in ("model_state", "state_dict"):
        if key in payload:
            return payload[key]
    scalar = payload.get("scalar_models")
    if isinstance(scalar, Sequence) and scalar:
        candidates = list(scalar)
        if tau is not None:
            candidates = [item for item in candidates if abs(float(item.get("tau")) - float(tau)) < 1e-10]
        if len(candidates) != 1:
            raise ValueError("Pretraining artifact does not identify exactly one scalar DAT model")
        return candidates[0]["model_state"]
    raise ValueError("Pretraining checkpoint contains no DAT model state")


def load_pretrained_checkpoint(
    model: nn.Module,
    checkpoint: str | Path | Mapping[str, Any],
    *,
    tau: float | None = None,
    strict: bool = True,
) -> None:
    state = _model_state(_checkpoint_payload(checkpoint), tau)
    model.load_state_dict(state, strict=strict)


DEFAULT_LORA_TARGETS = (
    "patient_encoder.mlp.net.*",
    "self_attention.in_proj_weight",
    "self_attention.out_proj",
    "day_encoder.net.*",
    "cross_attention.in_proj_weight",
    "cross_attention.out_proj",
    "day_ffn.net.*",
)

DEFAULT_LORA_MODULES_TO_SAVE = (
    "head",
    "sa_norm",
    "query_norm",
    "memory_norm",
)


__all__ = [
    "DEFAULT_LORA_TARGETS",
    "DEFAULT_LORA_MODULES_TO_SAVE",
    "LoRASpec",
    "LoRAWeight",
    "adapter_payload",
    "adapter_state_dict",
    "inject_lora",
    "load_adapter",
    "load_adapter_payload",
    "load_adapter_state_dict",
    "load_pretrained_checkpoint",
    "lora_parameters",
    "save_adapter",
    "trainable_parameter_summary",
]
