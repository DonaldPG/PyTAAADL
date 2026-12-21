"""PyTorch policy and variable-candidate training-action sampling."""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from typing import Sequence

import torch
from torch import Tensor, nn
from torch.nn import functional as F

MINIMUM_PL_WEIGHT: float = 1e-6


class CausalConv1d(nn.Conv1d):
    """A Conv1d whose output at time t never observes times after t."""

    def __init__(self, *args: object, **kwargs: object) -> None:
        padding = kwargs.pop("padding", 0)
        if padding not in (0, (0,)):
            raise ValueError("CausalConv1d does not support explicit padding")
        super().__init__(*args, padding=0, **kwargs)

    def forward(self, input: Tensor) -> Tensor:
        left_padding = (self.kernel_size[0] - 1) * self.dilation[0]
        return super().forward(F.pad(input, (left_padding, 0)))


class StockSelectionPolicy(nn.Module):
    """Shared temporal encoder for independently scored eligible stocks."""

    def __init__(self, convolution_mode: str = "causal") -> None:
        super().__init__()
        if convolution_mode not in {"causal", "same"}:
            raise ValueError("convolution_mode must be 'causal' or 'same'")
        convolution = CausalConv1d if convolution_mode == "causal" else nn.Conv1d
        first_padding = 0 if convolution_mode == "causal" else 2
        second_padding = 0 if convolution_mode == "causal" else 1
        self.convolution_mode = convolution_mode
        self.temporal = nn.Sequential(
            convolution(9, 32, kernel_size=5, padding=first_padding),
            nn.ReLU(),
            convolution(32, 16, kernel_size=3, padding=second_padding),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),
        )
        self.stock_projection = nn.Sequential(nn.Linear(16, 16), nn.ReLU())
        self.global_projection = nn.Sequential(nn.Linear(3, 4), nn.ReLU())
        self.probability_head = nn.Linear(20, 1)

    def forward(
        self,
        stock_features: Tensor,
        global_context: Tensor,
        eligibility_mask: Tensor | None = None,
    ) -> Tensor:
        """Return raw sigmoid probabilities for the selected eligible rows."""
        return torch.sigmoid(
            self.forward_logits(stock_features, global_context, eligibility_mask)
        )

    def forward_logits(
        self,
        stock_features: Tensor,
        global_context: Tensor,
        eligibility_mask: Tensor | None = None,
    ) -> Tensor:
        """Return pre-sigmoid scores for the selected eligible rows."""
        if stock_features.ndim != 3 or stock_features.shape[-1] != 9:
            raise ValueError("stock_features must have shape (symbols, sessions, 9)")
        if global_context.ndim == 2 and global_context.shape[0] == 1:
            global_context = global_context.squeeze(0)
        if global_context.shape != (3,):
            raise ValueError("global_context must have shape (3,)")
        if eligibility_mask is None:
            chosen = stock_features
        else:
            mask = torch.as_tensor(
                eligibility_mask, dtype=torch.bool, device=stock_features.device
            )
            if mask.shape != (stock_features.shape[0],):
                raise ValueError("eligibility_mask must have one value per symbol")
            chosen = stock_features[mask]
        if chosen.shape[0] == 0:
            return stock_features.new_empty((0,))
        encoded = self.temporal(chosen.transpose(1, 2)).squeeze(-1)
        stock_representation = self.stock_projection(encoded)
        global_representation = self.global_projection(
            global_context.to(dtype=stock_features.dtype).reshape(1, 3)
        ).expand(chosen.shape[0], -1)
        return self.probability_head(
            torch.cat((stock_representation, global_representation), dim=-1)
        ).squeeze(-1)


@dataclass(frozen=True, slots=True)
class SampledAction:
    ordered_indexes: tuple[int, ...]
    ordered_probabilities: tuple[float, ...]
    log_probability: Tensor

    @property
    def selected_indexes(self) -> tuple[int, ...]:
        return self.ordered_indexes

    @property
    def all_cash(self) -> bool:
        return not self.ordered_indexes


def sample_plackett_luce(
    probabilities: Tensor,
    *,
    number_stocks: int,
    minimum_selection_probability: float = 0.5,
    minimum_weight: float = MINIMUM_PL_WEIGHT,
    generator: torch.Generator | None = None,
) -> SampledAction:
    """Sample an ordered, no-replacement action from strict candidates."""
    if probabilities.ndim != 1:
        raise ValueError("probabilities must be one-dimensional")
    if number_stocks < 1:
        raise ValueError("number_stocks must be positive")
    if not isfinite(minimum_selection_probability):
        raise ValueError("minimum_selection_probability must be finite")
    if not isfinite(minimum_weight) or minimum_weight <= 0:
        raise ValueError("minimum_weight must be finite and positive")
    if probabilities.shape[0] == 0:
        return SampledAction((), (), probabilities.sum())

    candidate_mask = probabilities > minimum_selection_probability
    candidates = torch.nonzero(candidate_mask, as_tuple=False).flatten()
    if candidates.numel() == 0:
        return SampledAction((), (), probabilities.sum() * 0.0)
    remaining = candidates.clone()
    sampled: list[int] = []
    ordered_probabilities: list[float] = []
    log_parts: list[Tensor] = []
    action_length = min(number_stocks, remaining.numel())
    if probabilities.device.type == "mps":
        all_indexes = torch.arange(probabilities.numel(), device=probabilities.device)
    for _ in range(action_length):
        if probabilities.device.type == "mps":
            # MPS advanced-index backward is not deterministic in PyTorch 2.13.
            weights = probabilities.masked_select(candidate_mask)
        else:
            weights = probabilities[remaining]
        weights = weights.clamp_min(minimum_weight)
        local = torch.multinomial(weights, 1, generator=generator)
        denominator = weights.sum()
        chosen = remaining[local[0]]
        sampled.append(int(chosen.item()))
        ordered_probabilities.append(float(probabilities[chosen].detach().item()))
        log_parts.append(torch.log(weights[int(local.item())]) - torch.log(denominator))
        remaining = remaining[torch.arange(remaining.numel(), device=remaining.device) != local[0]]
        if probabilities.device.type == "mps":
            candidate_mask = candidate_mask & (all_indexes != chosen)
    return SampledAction(
        tuple(sampled),
        tuple(ordered_probabilities),
        torch.stack(log_parts).sum(),
    )


def plackett_luce_log_probability(
    probabilities: Tensor,
    ordered_indexes: Sequence[int],
) -> Tensor:
    """Evaluate the specified action probability with floored positive weights."""
    if probabilities.ndim != 1:
        raise ValueError("probabilities must be one-dimensional")
    if not ordered_indexes:
        return probabilities.sum() * 0.0
    if len(set(ordered_indexes)) != len(ordered_indexes):
        raise ValueError("ordered action cannot repeat an index")
    if any(index < 0 or index >= probabilities.numel() for index in ordered_indexes):
        raise IndexError("ordered action index out of range")
    remaining = list(range(probabilities.numel()))
    terms: list[Tensor] = []
    if probabilities.device.type == "mps":
        remaining_mask = torch.ones_like(probabilities, dtype=torch.bool)
        all_indexes = torch.arange(probabilities.numel(), device=probabilities.device)
    for selected in ordered_indexes:
        if probabilities.device.type == "mps":
            weights = probabilities.masked_select(remaining_mask)
        else:
            weights = probabilities[remaining]
        weights = weights.clamp_min(MINIMUM_PL_WEIGHT)
        local = remaining.index(selected)
        terms.append(torch.log(weights[local]) - torch.log(weights.sum()))
        remaining.pop(local)
        if probabilities.device.type == "mps":
            remaining_mask = remaining_mask & (all_indexes != selected)
    return torch.stack(terms).sum()


TemporalStockEncoder = StockSelectionPolicy
SharedTemporalCNN = StockSelectionPolicy

