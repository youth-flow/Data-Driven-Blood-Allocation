"""Frozen models for the controlled MDCEV performance experiment.

These models implement only the new 6-dimensional day summary and optional
3-dimensional patient-token contract.  They are intentionally independent of
the legacy 17+22 dimensional experiment.  PTO has no hurdle: its backbone
predicts one location and it has one global ``log_sigma`` parameter.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Iterable, Sequence

import torch
from torch import Tensor, nn
from torch.nn import functional as F


SUMMARY_DIM = 6
TOKEN_DIM = 3
WIDTH = 32
DAT_VARIANTS = frozenset({"full", "no_sa", "no_state_patient", "mean_pool", "sum_pool"})
SET_POOLINGS = frozenset({"sum", "sqrt", "mean"})


@dataclass(frozen=True)
class InformationControls:
    """The registered summary gate and patient-token intervention."""

    summary_gate: tuple[bool, bool, bool, bool, bool, bool]
    drop_tokens: bool


_INFORMATION = {
    "L0": InformationControls((True, True, False, False, False, False), True),
    "L1": InformationControls((True, True, True, True, False, False), True),
    "L2": InformationControls((True, True, True, True, True, True), True),
    "L3": InformationControls((True, True, True, True, True, True), False),
    "full": InformationControls((True, True, True, True, True, True), False),
}


def information_controls(level: str) -> InformationControls:
    """Return the fixed L0--L3 information intervention."""

    try:
        return _INFORMATION[level]
    except KeyError as exc:
        raise ValueError(f"Unknown information level {level!r}") from exc


def _make_gate(values: Sequence[bool] | Tensor | None) -> Tensor:
    gate = torch.as_tensor((True,) * SUMMARY_DIM if values is None else values, dtype=torch.bool)
    if gate.shape != (SUMMARY_DIM,):
        raise ValueError(f"summary_gate must contain exactly {SUMMARY_DIM} entries")
    return gate


def _gate_summary(summary: Tensor, gate: Tensor) -> Tensor:
    if summary.ndim != 2 or summary.shape[-1] != SUMMARY_DIM:
        raise ValueError(f"summary must have shape [batch, {SUMMARY_DIM}]")
    if not summary.is_floating_point():
        raise TypeError("summary must be floating point")
    return summary * gate.to(device=summary.device, dtype=summary.dtype)


def _check_tokens(tokens: Tensor | None, mask: Tensor | None, batch: int) -> tuple[Tensor, Tensor]:
    if tokens is None:
        raise ValueError("tokens are required when drop_tokens=False")
    if tokens.ndim != 3 or tokens.shape[0] != batch or tokens.shape[-1] != TOKEN_DIM:
        raise ValueError(f"tokens must have shape [batch, patients, {TOKEN_DIM}]")
    if not tokens.is_floating_point():
        raise TypeError("tokens must be floating point")
    if mask is None:
        mask = torch.ones(tokens.shape[:2], dtype=torch.bool, device=tokens.device)
    if mask.shape != tokens.shape[:2] or mask.dtype != torch.bool:
        raise ValueError("mask must be boolean with shape [batch, patients]")
    if mask.device != tokens.device:
        raise ValueError("tokens and mask must be on the same device")
    return tokens, mask


def _embedding_mlp(input_dim: int) -> nn.Sequential:
    return nn.Sequential(nn.Linear(input_dim, WIDTH), nn.ReLU(), nn.Linear(WIDTH, WIDTH))


class SummaryBackbone(nn.Module):
    """The fixed summary-only 6-32-32 network."""

    output_dim = WIDTH

    def __init__(self, summary_gate: Sequence[bool] | Tensor | None = None) -> None:
        super().__init__()
        self.register_buffer("summary_gate", _make_gate(summary_gate), persistent=False)
        self.encoder = nn.Sequential(
            nn.Linear(SUMMARY_DIM, WIDTH),
            nn.ReLU(),
            nn.Linear(WIDTH, WIDTH),
            nn.ReLU(),
        )

    def forward(self, summary: Tensor, tokens: Tensor | None = None, mask: Tensor | None = None) -> Tensor:
        del tokens, mask
        return self.encoder(_gate_summary(summary, self.summary_gate))


class DayBackbone(nn.Module):
    """The direct day-only ``(c, I, N-minus) -> 32 -> 32`` network."""

    output_dim = WIDTH

    def __init__(self) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(3, WIDTH),
            nn.ReLU(),
            nn.Linear(WIDTH, WIDTH),
            nn.ReLU(),
        )

    def forward(
        self,
        summary: Tensor,
        tokens: Tensor | None = None,
        mask: Tensor | None = None,
    ) -> Tensor:
        del tokens, mask
        if summary.ndim != 2 or summary.shape[-1] not in {3, SUMMARY_DIM}:
            raise ValueError(
                f"day summary must have shape [batch, 3] or [batch, {SUMMARY_DIM}]"
            )
        if not summary.is_floating_point():
            raise TypeError("summary must be floating point")
        return self.encoder(summary[:, :3])


class SetBackbone(nn.Module):
    """3-32-32 tokens, 6-32-32 state, mean pool, 64-64-32 fusion."""

    output_dim = WIDTH

    def __init__(
        self,
        summary_gate: Sequence[bool] | Tensor | None = None,
        drop_tokens: bool = False,
    ) -> None:
        super().__init__()
        self.register_buffer("summary_gate", _make_gate(summary_gate), persistent=False)
        self.drop_tokens = bool(drop_tokens)
        self.token_encoder = _embedding_mlp(TOKEN_DIM)
        self.state_encoder = _embedding_mlp(SUMMARY_DIM)
        self.fusion = nn.Sequential(
            nn.Linear(2 * WIDTH, 2 * WIDTH),
            nn.ReLU(),
            nn.Linear(2 * WIDTH, WIDTH),
            nn.ReLU(),
        )

    def pooled_patients(self, summary: Tensor, tokens: Tensor | None, mask: Tensor | None) -> Tensor:
        if self.drop_tokens:
            return summary.new_zeros((summary.shape[0], WIDTH))
        tokens, mask = _check_tokens(tokens, mask, summary.shape[0])
        if tokens.shape[1] == 0:
            return summary.new_zeros((summary.shape[0], WIDTH))
        encoded = self.token_encoder(tokens)
        weights = mask.to(encoded.dtype).unsqueeze(-1)
        return (encoded * weights).sum(1) / weights.sum(1).clamp_min(1.0)

    def forward(self, summary: Tensor, tokens: Tensor | None = None, mask: Tensor | None = None) -> Tensor:
        state = self.state_encoder(_gate_summary(summary, self.summary_gate))
        patients = self.pooled_patients(summary, tokens, mask)
        return self.fusion(torch.cat((state, patients), dim=-1))


class PoolingSetBackbone(nn.Module):
    """Parameter-matched DeepSets backbone for the L0--L3 information ladder.

    The day branch always reads only normalized ``(c, I, N-minus)``.  L0 has
    no patient context, L1 and L2 encode the registered aggregate summaries as
    one pseudo-token, and L3 pools the actual visible ``(u, r, s)`` tokens.
    Keeping the same token encoder for the pseudo-token and patient set makes
    every information level exactly parameter matched.  The default L3 module
    layout is intentionally unchanged from the pooling-selection experiment,
    so its checkpoints remain loadable without key or shape conversion.
    """

    output_dim = WIDTH

    def __init__(self, pooling: str, information: str = "L3") -> None:
        super().__init__()
        pooling = str(pooling).lower()
        if pooling not in SET_POOLINGS:
            raise ValueError(f"Unknown DeepSets pooling {pooling!r}")
        information = str(information).upper()
        if information not in {"L0", "L1", "L2", "L3"}:
            raise ValueError(f"Unknown information level {information!r}")
        self.pooling = pooling
        self.information = information
        self.token_encoder = _embedding_mlp(TOKEN_DIM)
        self.day_encoder = _embedding_mlp(3)
        self.fusion = nn.Sequential(
            nn.Linear(2 * WIDTH, 2 * WIDTH),
            nn.ReLU(),
            nn.Linear(2 * WIDTH, WIDTH),
            nn.ReLU(),
        )

    def pooled_patients(
        self,
        summary: Tensor,
        tokens: Tensor | None,
        mask: Tensor | None,
    ) -> Tensor:
        tokens, mask = _check_tokens(tokens, mask, summary.shape[0])
        if tokens.shape[1] == 0:
            return summary.new_zeros((summary.shape[0], WIDTH))
        encoded = self.token_encoder(tokens)
        valid = mask.to(encoded.dtype).unsqueeze(-1)
        total = (encoded * valid).sum(dim=1)
        count = valid.sum(dim=1).clamp_min(1.0)
        if self.pooling == "sqrt":
            total = total / count.sqrt()
        elif self.pooling == "mean":
            total = total / count
        empty = ~mask.any(dim=1)
        return total.masked_fill(empty.unsqueeze(-1), 0.0)

    def information_context(
        self,
        summary: Tensor,
        tokens: Tensor | None,
        mask: Tensor | None,
    ) -> Tensor:
        """Return the registered L0--L3 context without changing capacity."""

        if self.information == "L0":
            return summary.new_zeros((summary.shape[0], WIDTH))
        if self.information in {"L1", "L2"}:
            aggregate = summary[:, 3:6]
            if self.information == "L1":
                aggregate = torch.cat((aggregate[:, :1], torch.zeros_like(aggregate[:, 1:])), dim=-1)
            return self.token_encoder(aggregate)
        return self.pooled_patients(summary, tokens, mask)

    def forward(
        self,
        summary: Tensor,
        tokens: Tensor | None = None,
        mask: Tensor | None = None,
    ) -> Tensor:
        if summary.ndim != 2 or summary.shape[-1] != SUMMARY_DIM:
            raise ValueError(f"summary must have shape [batch, {SUMMARY_DIM}]")
        day = self.day_encoder(summary[:, :3])
        patients = self.information_context(summary, tokens, mask)
        return self.fusion(torch.cat((day, patients), dim=-1))


class DATBackbone(nn.Module):
    """Width-32, four-head DAT with one patient SA and one state-query CA.

    The three pre-LayerNorm modules are ``sa_norm``, ``query_norm``, and
    ``memory_norm``.  Every variant allocates the same modules; interventions
    only change the active computation.
    """

    output_dim = WIDTH

    def __init__(
        self,
        variant: str = "full",
        summary_gate: Sequence[bool] | Tensor | None = None,
        drop_tokens: bool = False,
        layer_norm_eps: float = 1e-5,
    ) -> None:
        super().__init__()
        if variant not in DAT_VARIANTS:
            raise ValueError(f"Unknown DAT variant {variant!r}")
        if layer_norm_eps <= 0:
            raise ValueError("layer_norm_eps must be positive")
        self.variant = variant
        self.drop_tokens = bool(drop_tokens)
        self.register_buffer("summary_gate", _make_gate(summary_gate), persistent=False)
        self.token_encoder = _embedding_mlp(TOKEN_DIM)
        self.sa_norm = nn.LayerNorm(WIDTH, eps=layer_norm_eps)
        self.self_attention = nn.MultiheadAttention(WIDTH, 4, dropout=0.0, batch_first=True)
        self.state_encoder = _embedding_mlp(SUMMARY_DIM)
        self.query_norm = nn.LayerNorm(WIDTH, eps=layer_norm_eps)
        self.memory_norm = nn.LayerNorm(WIDTH, eps=layer_norm_eps)
        self.cross_attention = nn.MultiheadAttention(WIDTH, 4, dropout=0.0, batch_first=True)
        self.ffn = nn.Sequential(nn.Linear(WIDTH, 2 * WIDTH), nn.ReLU(), nn.Linear(2 * WIDTH, WIDTH))
        for attention in (self.self_attention, self.cross_attention):
            nn.init.xavier_uniform_(attention.out_proj.weight)
            nn.init.zeros_(attention.out_proj.bias)
        if self.variant == "no_state_patient":
            self.constant_query = nn.Parameter(torch.zeros(1, 1, WIDTH))

    def _state(self, summary: Tensor) -> Tensor:
        return self.state_encoder(_gate_summary(summary, self.summary_gate)).unsqueeze(1)

    @staticmethod
    def _safe_set(tokens: Tensor, mask: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        batch = tokens.shape[0]
        if tokens.shape[1] == 0:
            tokens = tokens.new_zeros((batch, 1, TOKEN_DIM))
            mask = torch.zeros((batch, 1), dtype=torch.bool, device=tokens.device)
        empty = ~mask.any(1)
        safe_mask = mask.clone()
        safe_mask[empty, 0] = True
        tokens = tokens.masked_fill(~mask.unsqueeze(-1), 0.0)
        return tokens, safe_mask, empty

    def patient_context(self, summary: Tensor, tokens: Tensor | None, mask: Tensor | None) -> Tensor:
        state = self._state(summary)
        if self.drop_tokens:
            return state.new_zeros((summary.shape[0], WIDTH))
        tokens, mask = _check_tokens(tokens, mask, summary.shape[0])
        tokens, safe_mask, empty = self._safe_set(tokens, mask)
        memory = self.token_encoder(tokens)
        if self.variant != "no_sa":
            normalized = self.sa_norm(memory)
            update, _ = self.self_attention(
                normalized,
                normalized,
                normalized,
                key_padding_mask=~safe_mask,
                need_weights=False,
            )
            memory = memory + update
        memory = self.memory_norm(memory)

        if self.variant in {"mean_pool", "sum_pool"}:
            value_weight = self.cross_attention.in_proj_weight.chunk(3, dim=0)[2]
            value_bias = self.cross_attention.in_proj_bias.chunk(3, dim=0)[2]
            values = F.linear(memory, value_weight, value_bias) * safe_mask[..., None]
            context = values.sum(1, keepdim=True)
            if self.variant == "mean_pool":
                count = safe_mask.sum(1).clamp_min(1).to(values.dtype)[:, None, None]
                context = context / count
            context = self.cross_attention.out_proj(context)
        else:
            query = self.constant_query.expand_as(state) if self.variant == "no_state_patient" else state
            context, _ = self.cross_attention(
                self.query_norm(query),
                memory,
                memory,
                key_padding_mask=~safe_mask,
                need_weights=False,
            )
        return context.masked_fill(empty[:, None, None], 0.0).squeeze(1)

    def forward(self, summary: Tensor, tokens: Tensor | None = None, mask: Tensor | None = None) -> Tensor:
        state = self._state(summary).squeeze(1)
        fused = state + self.patient_context(summary, tokens, mask)
        return fused + self.ffn(fused)


class QuantileRegressor(nn.Module):
    """A scalar affine QR head; forward returns the raw conditional quantile."""

    def __init__(self, backbone: nn.Module, initial_quantile: float | None = None) -> None:
        super().__init__()
        if getattr(backbone, "output_dim", None) != WIDTH:
            raise ValueError(f"backbone must expose output_dim={WIDTH}")
        self.backbone = backbone
        self.head = nn.Linear(WIDTH, 1)
        if initial_quantile is not None:
            if not math.isfinite(float(initial_quantile)):
                raise ValueError("initial_quantile must be finite")
            nn.init.zeros_(self.head.weight)
            nn.init.constant_(self.head.bias, float(initial_quantile))

    def forward(self, summary: Tensor, tokens: Tensor | None = None, mask: Tensor | None = None) -> Tensor:
        return self.head(self.backbone(summary, tokens, mask)).squeeze(-1)


class GaussianPTO(nn.Module):
    """Location backbone plus one global log standard deviation."""

    def __init__(
        self,
        backbone: nn.Module,
        family: str,
        scale_floor: float,
        initial_location: float | None = None,
        initial_sigma: float = 1.0,
    ) -> None:
        super().__init__()
        family = family.lower()
        if family not in {"normal", "lognormal"}:
            raise ValueError("family must be 'normal' or 'lognormal'")
        if getattr(backbone, "output_dim", None) != WIDTH:
            raise ValueError(f"backbone must expose output_dim={WIDTH}")
        if not math.isfinite(float(scale_floor)) or scale_floor <= 0:
            raise ValueError("scale_floor must be finite and positive")
        if not math.isfinite(float(initial_sigma)) or initial_sigma <= 0:
            raise ValueError("initial_sigma must be finite and positive")
        self.backbone = backbone
        self.family = family
        self.scale_floor = float(scale_floor)
        self.location_head = nn.Linear(WIDTH, 1)
        self.log_sigma = nn.Parameter(torch.tensor(math.log(float(initial_sigma))))
        if initial_location is not None:
            if not math.isfinite(float(initial_location)):
                raise ValueError("initial_location must be finite")
            nn.init.zeros_(self.location_head.weight)
            nn.init.constant_(self.location_head.bias, float(initial_location))

    @property
    def sigma(self) -> Tensor:
        return self.log_sigma.exp().clamp_min(self.scale_floor)

    def forward(self, summary: Tensor, tokens: Tensor | None = None, mask: Tensor | None = None) -> Tensor:
        """Return the raw-scale Normal or log1p-scale Lognormal location."""

        return self.location_head(self.backbone(summary, tokens, mask)).squeeze(-1)


class FlatPTO(nn.Module):
    """Independent-patient hurdle model plus aggregate new-demand Normal.

    Each visible patient receives only its own normalized ``(u, r, s)`` token.
    The amount head is constrained to ``[0, u_i]``.  A separate day-only MLP
    predicts the Normal location of aggregate new-patient demand and uses one
    global standard deviation, matching the simple registered Flat baseline.
    """

    INPUT_SPEC = "patient_only_a_v2"
    PATIENT_INPUTS = ("u", "r", "s")
    NEW_DEMAND_INPUTS = ("c", "I", "N_minus")

    def __init__(
        self,
        scale_floor: float,
        *,
        initial_new_location: float | None = None,
        initial_new_sigma: float = 1.0,
    ) -> None:
        super().__init__()
        if not math.isfinite(float(scale_floor)) or scale_floor <= 0:
            raise ValueError("scale_floor must be finite and positive")
        if not math.isfinite(float(initial_new_sigma)) or initial_new_sigma <= 0:
            raise ValueError("initial_new_sigma must be finite and positive")
        self.scale_floor = float(scale_floor)
        self.patient_encoder = nn.Sequential(
            nn.Linear(TOKEN_DIM, WIDTH),
            nn.ReLU(),
            nn.Linear(WIDTH, WIDTH),
            nn.ReLU(),
        )
        self.positive_head = nn.Linear(WIDTH, 1)
        self.amount_head = nn.Linear(WIDTH, 1)
        self.new_demand_encoder = nn.Sequential(
            nn.Linear(3, WIDTH),
            nn.ReLU(),
            nn.Linear(WIDTH, WIDTH),
            nn.ReLU(),
        )
        self.new_location_head = nn.Linear(WIDTH, 1)
        self.log_new_sigma = nn.Parameter(torch.tensor(math.log(float(initial_new_sigma))))
        if initial_new_location is not None:
            if not math.isfinite(float(initial_new_location)):
                raise ValueError("initial_new_location must be finite")
            nn.init.zeros_(self.new_location_head.weight)
            nn.init.constant_(self.new_location_head.bias, float(initial_new_location))

    @property
    def new_sigma(self) -> Tensor:
        return self.log_new_sigma.exp().clamp_min(self.scale_floor)

    def forward(
        self,
        summary: Tensor,
        tokens: Tensor | None,
        mask: Tensor | None,
    ) -> tuple[Tensor, Tensor, Tensor]:
        if summary.ndim != 2 or summary.shape[-1] != SUMMARY_DIM:
            raise ValueError(f"summary must have shape [batch, {SUMMARY_DIM}]")
        tokens, mask = _check_tokens(tokens, mask, summary.shape[0])
        patient_hidden = self.patient_encoder(tokens)
        positive_logits = self.positive_head(patient_hidden).squeeze(-1)
        raw_u = 0.5 + 5.5 * tokens[..., 0]
        amount = raw_u * torch.sigmoid(self.amount_head(patient_hidden).squeeze(-1))
        positive_logits = positive_logits.masked_fill(~mask, 0.0)
        amount = amount.masked_fill(~mask, 0.0)
        new_hidden = self.new_demand_encoder(summary[:, :3])
        new_location = self.new_location_head(new_hidden).squeeze(-1)
        return positive_logits, amount, new_location


def flat_pto_loss(
    model: FlatPTO,
    positive_logits: Tensor,
    amount: Tensor,
    new_location: Tensor,
    visible_allocations: Tensor,
    visible_tokens: Tensor,
    visible_mask: Tensor,
    demand_plus: Tensor,
    *,
    positive_threshold: float = 1e-8,
    return_components: bool = False,
) -> Tensor | dict[str, Tensor]:
    """Registered Flat loss with separately averaged, dimensionless terms."""

    if not isinstance(model, FlatPTO):
        raise TypeError("model must be a FlatPTO")
    if positive_logits.shape != amount.shape or amount.shape != visible_allocations.shape:
        raise ValueError("Flat patient outputs and allocations must have identical shapes")
    if visible_tokens.shape != (*amount.shape, TOKEN_DIM):
        raise ValueError(f"visible_tokens must have shape [batch, patients, {TOKEN_DIM}]")
    if visible_mask.shape != amount.shape or visible_mask.dtype != torch.bool:
        raise ValueError("visible_mask must be boolean and match patient outputs")
    if new_location.shape != demand_plus.shape or new_location.ndim != 1:
        raise ValueError("new_location and demand_plus must be aligned day vectors")
    if not all(
        torch.isfinite(value).all()
        for value in (positive_logits, amount, visible_allocations, visible_tokens, new_location, demand_plus)
    ):
        raise ValueError("Flat loss inputs must be finite")
    if bool((visible_allocations < 0).any()) or bool((demand_plus < 0).any()):
        raise ValueError("Flat demand targets must be nonnegative")
    threshold = float(positive_threshold)
    if not math.isfinite(threshold) or threshold < 0:
        raise ValueError("positive_threshold must be finite and nonnegative")

    valid = visible_mask
    positive = valid & (visible_allocations > threshold)
    event_target = positive.to(positive_logits.dtype)
    if bool(valid.any()):
        positive_bce = F.binary_cross_entropy_with_logits(
            positive_logits[valid], event_target[valid]
        )
    else:
        positive_bce = positive_logits.sum() * 0.0

    raw_u = 0.5 + 5.5 * visible_tokens[..., 0]
    tolerance = 1e-6 * raw_u.clamp_min(1.0)
    if bool((visible_allocations[valid] > raw_u[valid] + tolerance[valid]).any()):
        raise ValueError("visible allocations cannot exceed patient request caps")
    if bool(positive.any()):
        predicted_fraction = amount[positive] / raw_u[positive]
        target_fraction = visible_allocations[positive] / raw_u[positive]
        amount_mse = F.mse_loss(predicted_fraction, target_fraction)
    else:
        amount_mse = amount.sum() * 0.0

    sigma = model.new_sigma
    new_demand_nll = (
        0.5 * ((demand_plus - new_location) / sigma).square()
        + sigma.log()
        + 0.5 * math.log(2.0 * math.pi)
    ).mean()
    total = positive_bce + amount_mse + new_demand_nll
    if return_components:
        return {
            "total": total,
            "positive_bce": positive_bce,
            "amount_mse": amount_mse,
            "new_demand_nll": new_demand_nll,
        }
    return total


def pto_nll(
    model: GaussianPTO,
    location: Tensor,
    target: Tensor,
    reduction: str = "mean",
) -> Tensor:
    """Normal raw-demand or log1p-Lognormal negative log likelihood."""

    if location.shape != target.shape:
        raise ValueError("location and target must have identical shapes")
    if model.family == "lognormal":
        if bool((target < 0).any()):
            raise ValueError("lognormal demand targets must be nonnegative")
        transformed = torch.log1p(target)
        jacobian = transformed
    else:
        transformed = target
        jacobian = torch.zeros_like(target)
    sigma = model.sigma
    losses = 0.5 * ((transformed - location) / sigma).square() + sigma.log() + 0.5 * math.log(2.0 * math.pi) + jacobian
    if reduction == "none":
        return losses
    if reduction == "sum":
        return losses.sum()
    if reduction == "mean":
        return losses.mean()
    raise ValueError("reduction must be 'none', 'sum', or 'mean'")


def pto_quantile(model: GaussianPTO, location: Tensor, taus: float | Iterable[float]) -> Tensor:
    """Return one column per requested conditional demand quantile."""

    if location.ndim != 1:
        raise ValueError("location must have shape [batch]")
    levels = torch.as_tensor(taus, device=location.device, dtype=location.dtype)
    if levels.ndim == 0:
        levels = levels.unsqueeze(0)
    if levels.ndim != 1 or levels.numel() == 0 or bool(((levels <= 0) | (levels >= 1)).any()):
        raise ValueError("taus must be nonempty and strictly between zero and one")
    z = math.sqrt(2.0) * torch.erfinv(2.0 * levels - 1.0)
    result = location[:, None] + model.sigma * z[None, :]
    return torch.expm1(result) if model.family == "lognormal" else result


def pinball_loss(prediction: Tensor, target: Tensor, tau: float) -> Tensor:
    if prediction.shape != target.shape:
        raise ValueError("prediction and target must have identical shapes")
    if not 0 < float(tau) < 1:
        raise ValueError("tau must lie strictly between zero and one")
    residual = target - prediction
    return torch.maximum(float(tau) * residual, (float(tau) - 1.0) * residual).mean()


def build_backbone(kind: str, variant: str = "full", information: str = "L3") -> nn.Module:
    controls = information_controls(information)
    kind = kind.lower()
    if kind == "nn":
        if variant != "full":
            raise ValueError("DAT variants cannot be applied to NN")
        return SummaryBackbone(controls.summary_gate)
    if kind == "set":
        if variant != "full":
            raise ValueError("DAT variants cannot be applied to Set")
        return SetBackbone(controls.summary_gate, controls.drop_tokens)
    if kind == "dat":
        return DATBackbone(variant, controls.summary_gate, controls.drop_tokens)
    raise ValueError("kind must be 'nn', 'set', or 'dat'")


def build_qr_model(
    kind: str,
    variant: str = "full",
    information: str = "L3",
    initial_quantile: float | None = None,
) -> QuantileRegressor:
    return QuantileRegressor(
        build_backbone(kind, variant=variant, information=information),
        initial_quantile=initial_quantile,
    )


def build_day_qr_model(initial_quantile: float | None = None) -> QuantileRegressor:
    """Build the direct three-feature Day-NN quantile regressor."""

    return QuantileRegressor(
        DayBackbone(),
        initial_quantile=initial_quantile,
    )


def build_pooling_set_qr_model(
    pooling: str,
    *,
    information: str = "L3",
    initial_quantile: float | None = None,
) -> QuantileRegressor:
    """Build one of the parameter-matched Sum/Sqrt/Mean E2E-Set models."""

    return QuantileRegressor(
        PoolingSetBackbone(pooling, information=information),
        initial_quantile=initial_quantile,
    )


def build_pooling_set_pto_model(
    pooling: str,
    family: str,
    scale_floor: float,
    *,
    information: str = "L3",
    initial_location: float | None = None,
    initial_sigma: float = 1.0,
) -> GaussianPTO:
    """Build a PTO model on the same registered pooling backbone as E2E-Set."""

    return GaussianPTO(
        PoolingSetBackbone(pooling, information=information),
        family,
        scale_floor,
        initial_location=initial_location,
        initial_sigma=initial_sigma,
    )


def build_pto_model(
    kind: str,
    family: str,
    scale_floor: float,
    variant: str = "full",
    information: str = "L3",
    initial_location: float | None = None,
    initial_sigma: float = 1.0,
) -> GaussianPTO:
    return GaussianPTO(
        build_backbone(kind, variant=variant, information=information),
        family,
        scale_floor,
        initial_location=initial_location,
        initial_sigma=initial_sigma,
    )


def parameter_count(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters())


__all__ = [
    "DAT_VARIANTS",
    "DATBackbone",
    "DayBackbone",
    "FlatPTO",
    "GaussianPTO",
    "InformationControls",
    "PoolingSetBackbone",
    "QuantileRegressor",
    "SET_POOLINGS",
    "SetBackbone",
    "SummaryBackbone",
    "build_backbone",
    "build_day_qr_model",
    "build_pooling_set_pto_model",
    "build_pto_model",
    "build_pooling_set_qr_model",
    "build_qr_model",
    "flat_pto_loss",
    "information_controls",
    "parameter_count",
    "pinball_loss",
    "pto_nll",
    "pto_quantile",
]
