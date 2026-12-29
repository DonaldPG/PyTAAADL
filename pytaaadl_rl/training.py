"""Deterministic custom REINFORCE training utilities."""

from __future__ import annotations

import random
from dataclasses import asdict, dataclass, field, replace
from datetime import date
from hashlib import sha256
import json
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import torch
from torch import Tensor, nn
from torch.optim import Adam

from .features import FeatureNormalizer
from .environment import PortfolioState, mark_to_market, rebalance, realized_reward
from .policy import (
    SampledAction,
    StockSelectionPolicy,
    sample_plackett_luce,
    sample_portfolio_action,
)
from .selection import (
    ProbabilityPrediction,
    Selection,
    select_exposure,
    select_probabilities,
)


@dataclass(frozen=True, slots=True)
class TrainingConfig:
    learning_rate: float = 3e-4
    probability_loss_weight: float = 1.0
    relative_score_weight: float = 0.0
    l2_weight: float = 1e-5
    gradient_clip_norm: float = 5.0
    batch_size: int = 16
    discount_factor: float = 0.99
    baseline_rate: float = 0.01
    risk_metric: str = "sortino"
    risk_adjusted_objective_weight: float = 1.0
    minimum_selection_probability: float = 0.5
    number_stocks: int = 7
    seed: int = 0
    deterministic: bool = True
    device: str = "cpu"
    convolution_mode: str = "causal"
    initial_account_value: float = 100000.0
    commission_bps: float = 10.0
    slippage_bps: float = 5.0
    impact_bps: float = 0.0
    exposure_mode: str = "fixed"
    exposure_entropy_weight: float = 0.01
    exposure_policy_weight: float = 1.0
    exposure_inference_mode: str = "argmax"
    exposure_minimum_probability: float = 0.0

    def __post_init__(self) -> None:
        if self.learning_rate <= 0:
            raise ValueError("learning_rate must be positive")
        if any(
            not np.isfinite(value)
            for value in (
                self.probability_loss_weight,
                self.relative_score_weight,
                self.l2_weight,
            )
        ):
            raise ValueError("loss weights must be finite")
        if min(
            self.probability_loss_weight,
            self.relative_score_weight,
            self.l2_weight,
        ) < 0:
            raise ValueError("loss weights must be nonnegative")
        if self.gradient_clip_norm <= 0:
            raise ValueError("gradient_clip_norm must be positive")
        if self.batch_size < 1 or self.number_stocks < 1:
            raise ValueError("batch and stock counts must be positive")
        if not 0 <= self.discount_factor <= 1:
            raise ValueError("discount_factor must be in [0, 1]")
        if not 0 <= self.baseline_rate <= 1:
            raise ValueError("baseline_rate must be in [0, 1]")
        if self.convolution_mode not in {"causal", "same"}:
            raise ValueError("convolution_mode must be 'causal' or 'same'")
        if self.risk_metric not in {"sortino", "sharpe"}:
            raise ValueError("risk_metric must be 'sortino' or 'sharpe'")
        if self.risk_adjusted_objective_weight < 0:
            raise ValueError("risk_adjusted_objective_weight cannot be negative")
        if self.initial_account_value <= 0:
            raise ValueError("initial_account_value must be positive")
        if min(self.commission_bps, self.slippage_bps, self.impact_bps) < 0:
            raise ValueError("cost basis points must be nonnegative")
        if self.exposure_mode not in {"fixed", "learned"}:
            raise ValueError("exposure_mode must be fixed or learned")
        if self.exposure_inference_mode != "argmax":
            raise ValueError("exposure_inference_mode must be argmax")
        if min(
            self.exposure_entropy_weight,
            self.exposure_policy_weight,
            self.exposure_minimum_probability,
        ) < 0:
            raise ValueError("exposure weights must be nonnegative")
        if self.exposure_minimum_probability > 1.0:
            raise ValueError("exposure_minimum_probability must be in [0, 1]")


@dataclass(frozen=True, slots=True)
class TrainingDecision:
    stock_features: Tensor
    global_context: Tensor
    labels: Tensor
    label_mask: Tensor
    reward: float
    symbols: tuple[str, ...] = ()
    eligible_fraction: float = 1.0
    fill_date: date | None = None
    next_fill_date: date | None = None
    fill_prices: Mapping[str, float] | None = None
    next_fill_prices: Mapping[str, float] | None = None
    segment: int = 0
    reward_excluded_symbols: tuple[str, ...] = ()
    horizon_gains: Tensor = field(
        default_factory=lambda: torch.empty(0, dtype=torch.float32)
    )

    @property
    def target_labels(self) -> Tensor:
        return self.labels

    @property
    def has_execution_data(self) -> bool:
        return (
            bool(self.symbols)
            and self.fill_date is not None
            and self.next_fill_date is not None
            and self.fill_prices is not None
            and self.next_fill_prices is not None
        )


@dataclass(frozen=True, slots=True)
class LossBreakdown:
    loss: Tensor
    policy_gradient: Tensor
    probability_bce: Tensor
    l2: Tensor
    grad_norm: float
    baseline: float
    actions: tuple[SampledAction, ...]
    advantages: Tensor
    relative_ranking_loss: Tensor = field(
        default_factory=lambda: torch.tensor(0.0)
    )
    exposure_policy_gradient: Tensor = field(
        default_factory=lambda: torch.tensor(0.0)
    )
    exposure_entropy: Tensor = field(
        default_factory=lambda: torch.tensor(0.0)
    )
    stock_policy_gradient: Tensor = field(
        default_factory=lambda: torch.tensor(0.0)
    )
    mean_exposure_slots: float = 0.0
    all_cash_action_fraction: float = 0.0
    exposure_action_counts: tuple[int, ...] = ()
    exposure_head_gradient_norm: float = 0.0

    @property
    def total_loss(self) -> Tensor:
        return self.loss


def resolve_device(device: str) -> torch.device:
    """Resolve automatic GPU selection and validate explicitly requested GPUs."""
    if device == "auto":
        if torch.backends.mps.is_available():
            return torch.device("mps")
        if torch.cuda.is_available():
            return torch.device("cuda")
        return torch.device("cpu")
    selected = torch.device(device)
    if selected.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    if selected.type == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS was requested but is unavailable")
    return selected


def setup_training(seed: int, *, deterministic: bool = True, device: str = "cpu") -> torch.device:
    """Seed Python, NumPy, and PyTorch and select a device."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(deterministic)
    selected = resolve_device(device)
    if selected.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    return selected


def return_to_go(rewards: Tensor | Sequence[float], discount: float = 0.99) -> Tensor:
    values = torch.as_tensor(rewards, dtype=torch.float32).reshape(-1)
    if not 0 <= discount <= 1:
        raise ValueError("discount must be in [0, 1]")
    result = torch.empty_like(values)
    running = values.new_zeros(())
    for index in range(values.numel() - 1, -1, -1):
        running = values[index] + discount * running
        result[index] = running
    return result


def masked_bce(
    probabilities: Tensor, labels: Tensor, mask: Tensor | None = None
) -> Tensor:
    if probabilities.shape != labels.shape:
        raise ValueError("probabilities and labels must have equal shapes")
    if mask is None:
        valid = torch.ones_like(probabilities, dtype=torch.bool)
    else:
        valid = torch.as_tensor(mask, dtype=torch.bool, device=probabilities.device)
        if valid.shape != probabilities.shape:
            raise ValueError("label mask must match probability shape")
    if not torch.any(valid):
        return probabilities.sum() * 0.0
    return nn.functional.binary_cross_entropy(
        probabilities.masked_select(valid),
        labels.to(probabilities).masked_select(valid),
        reduction="mean",
    )


def _pairwise_ranking_components(
    logits: Tensor,
    horizon_gains: Tensor,
    mask: Tensor | None = None,
) -> tuple[Tensor, int]:
    if logits.ndim != 1 or horizon_gains.ndim != 1:
        raise ValueError("logits and horizon gains must be one-dimensional")
    if logits.shape != horizon_gains.shape:
        raise ValueError("logits and horizon gains must have equal shapes")
    valid = (
        torch.ones_like(logits, dtype=torch.bool)
        if mask is None
        else torch.as_tensor(mask, dtype=torch.bool, device=logits.device)
    )
    if valid.shape != logits.shape:
        raise ValueError("pair mask must match logit shape")
    gains = horizon_gains.detach().cpu()
    valid_cpu = valid.detach().cpu()
    if torch.any(valid_cpu) and not torch.isfinite(gains[valid_cpu]).all():
        raise ValueError("valid horizon gains must be finite")
    indexes = torch.nonzero(valid_cpu, as_tuple=False).flatten()
    if indexes.numel() < 2:
        return logits.sum() * 0.0, 0
    left, right = torch.triu_indices(
        indexes.numel(), indexes.numel(), offset=1
    )
    left_indexes = indexes[left]
    right_indexes = indexes[right]
    left_gains = gains[left_indexes]
    right_gains = gains[right_indexes]
    tied = left_gains == right_gains
    if torch.all(tied):
        return logits.sum() * 0.0, 0
    winner_indexes = torch.where(
        left_gains > right_gains, left_indexes, right_indexes
    )
    loser_indexes = torch.where(
        left_gains > right_gains, right_indexes, left_indexes
    )
    winner_indexes = winner_indexes[~tied]
    loser_indexes = loser_indexes[~tied]
    # MPS cannot deterministically backpropagate repeated advanced indexes.
    indexed_logits = logits.cpu() if logits.device.type == "mps" else logits
    winner_indexes = winner_indexes.to(indexed_logits.device)
    loser_indexes = loser_indexes.to(indexed_logits.device)
    margins = indexed_logits[winner_indexes] - indexed_logits[loser_indexes]
    losses = nn.functional.softplus(-margins)
    return losses.sum().to(logits.device), int(losses.numel())


def pairwise_ranking_loss(
    logits: Tensor,
    horizon_gains: Tensor,
    mask: Tensor | None = None,
) -> Tensor:
    """Return mean RankNet loss for valid, non-tied stock pairs."""
    total, pair_count = _pairwise_ranking_components(
        logits, horizon_gains, mask
    )
    return total / pair_count if pair_count else total


def l2_parameter_penalty(model: nn.Module) -> Tensor:
    weights = [parameter for name, parameter in model.named_parameters() if "bias" not in name]
    if not weights:
        return torch.zeros((), device=next(model.parameters()).device)
    return sum((parameter.square().sum() for parameter in weights), start=torch.tensor(0.0, device=weights[0].device))


class ReinforceTrainer:
    """One policy, optimizer, and EMA baseline for training episodes."""

    def __init__(
        self,
        model: StockSelectionPolicy,
        config: TrainingConfig,
        *,
        normalizer: FeatureNormalizer | None = None,
        initialize_parameters: bool = True,
    ) -> None:
        self.device = setup_training(
            config.seed, deterministic=config.deterministic, device=config.device
        )
        if initialize_parameters:
            for module in model.modules():
                reset = getattr(module, "reset_parameters", None)
                if callable(reset):
                    reset()
        self.model = model.to(self.device)
        self.config = config
        if config.exposure_mode == "learned":
            if model.number_stocks != config.number_stocks:
                raise ValueError(
                    "learned exposure model and training K are incompatible"
                )
        elif model.number_stocks is not None:
            raise ValueError("fixed exposure training requires a stock-only model")
        self.normalizer = normalizer
        self.optimizer = Adam(self.model.parameters(), lr=config.learning_rate)
        self.baseline = 0.0
        self.generator = torch.Generator(device=self.device).manual_seed(config.seed)

    def train_episodes(
        self, episodes: Sequence[Sequence[TrainingDecision]]
    ) -> LossBreakdown:
        if not episodes:
            raise ValueError("at least one episode is required")
        complete = tuple(tuple(episode) for episode in episodes if episode)
        if not complete:
            raise ValueError("episodes contain no decisions")
        chunks: list[tuple[tuple[TrainingDecision, ...], ...]] = []
        current: list[tuple[TrainingDecision, ...]] = []
        count = 0
        for episode in complete:
            # Episodes are indivisible: a gap boundary can never be split to
            # satisfy a batch target, though a naturally large episode is
            # processed as one larger-than-target update.
            if current and count + len(episode) > self.config.batch_size:
                chunks.append(tuple(current))
                current = []
                count = 0
            current.append(episode)
            count += len(episode)
        if current:
            chunks.append(tuple(current))
        results = [self._train_batch(batch) for batch in chunks]
        return self._combine_losses(results)

    def _train_batch(
        self, episodes: Sequence[Sequence[TrainingDecision]]
    ) -> LossBreakdown:
        self.model.train()
        self.optimizer.zero_grad(set_to_none=True)
        bce_sums: list[Tensor] = []
        valid_label_counts = 0
        ranking_sums: list[Tensor] = []
        ranking_pair_count = 0
        log_terms: list[Tensor] = []
        returns: list[Tensor] = []
        episode_rewards: list[list[float]] = []
        actions: list[SampledAction] = []
        action_flags: list[bool] = []
        exposure_terms: list[Tensor] = []
        stock_terms: list[Tensor] = []
        entropy_terms: list[Tensor] = []
        sampled_exposure_slots: list[int] = []
        for episode in episodes:
            if not episode:
                continue
            state = PortfolioState(
                self.config.initial_account_value,
                {},
                self.config.initial_account_value,
            )
            prior_turnover = 0.0
            realized: list[float] = []
            episode_actions: list[SampledAction] = []
            for decision in episode:
                features = decision.stock_features.to(self.device)
                fill_prices: dict[str, float] = {}
                if self.normalizer is not None:
                    features = self.normalizer.transform(features)
                if not isinstance(features, Tensor):
                    raise TypeError("normalized stock features must be a tensor")
                if decision.has_execution_data:
                    fill_prices = dict(decision.fill_prices or {})
                    pre_trade = mark_to_market(state, fill_prices)
                    state = replace(state, account_value=pre_trade)
                    context = torch.tensor(
                        [
                            state.cash / pre_trade,
                            decision.eligible_fraction,
                            prior_turnover,
                        ],
                        dtype=torch.float32,
                        device=self.device,
                    )
                else:
                    context = decision.global_context.to(self.device)
                logits: Tensor | None = None
                if self.config.relative_score_weight:
                    logits = self.model.forward_logits(features, context)
                    probabilities = torch.sigmoid(logits)
                else:
                    probabilities = self.model(features, context)
                if probabilities.numel() != decision.labels.numel():
                    raise ValueError("label count must match the scored symbol count")
                if not torch.isfinite(probabilities).all():
                    raise RuntimeError("policy produced a non-finite probability")
                valid = decision.label_mask.to(
                    self.device, dtype=torch.bool
                )
                if valid.shape != probabilities.shape:
                    raise ValueError("label mask must match the scored symbol count")
                labels = decision.labels.to(self.device, dtype=probabilities.dtype)
                bce_sums.append(
                    nn.functional.binary_cross_entropy(
                        probabilities.masked_select(valid),
                        labels.masked_select(valid),
                        reduction="sum",
                    )
                )
                valid_label_counts += int(valid.sum().item())
                if self.config.relative_score_weight:
                    assert logits is not None
                    ranking_sum, pair_count = _pairwise_ranking_components(
                        logits, decision.horizon_gains, valid
                    )
                    ranking_sums.append(ranking_sum)
                    ranking_pair_count += pair_count
                if self.config.exposure_mode == "learned":
                    assert self.model.exposure_head is not None
                    exposure_logits = self.model.forward_exposure_logits(context)
                    executable_set = set(decision.reward_excluded_symbols)
                    executable_indexes = tuple(
                        index
                        for index, symbol in enumerate(
                            decision.symbols
                            or tuple(str(index) for index in range(probabilities.numel()))
                        )
                        if symbol not in executable_set
                    )
                    executable_mask = torch.tensor(
                        [
                            index in set(executable_indexes)
                            for index in range(probabilities.numel())
                        ],
                        dtype=torch.bool,
                        device=probabilities.device,
                    )
                    executable_probabilities = probabilities.masked_select(
                        executable_mask
                    )
                    local_action = sample_portfolio_action(
                        executable_probabilities,
                        exposure_logits,
                        number_stocks=self.config.number_stocks,
                        minimum_exposure_probability=(
                            self.config.exposure_minimum_probability
                        ),
                        generator=self.generator,
                    )
                    action = replace(
                        local_action,
                        ordered_indexes=tuple(
                            executable_indexes[index]
                            for index in local_action.ordered_indexes
                        ),
                    )
                    allowed_count = min(
                        self.config.number_stocks,
                        executable_probabilities.numel(),
                    )
                    exposure_probabilities = torch.softmax(
                        exposure_logits[: allowed_count + 1], dim=0
                    ).clamp_min(self.config.exposure_minimum_probability)
                    exposure_probabilities = (
                        exposure_probabilities / exposure_probabilities.sum()
                    )
                    action_entropy = -(
                        exposure_probabilities
                        * torch.log(exposure_probabilities)
                    ).sum()
                    assert action.exposure_log_probability is not None
                    assert action.stock_log_probability is not None
                    exposure_terms.append(action.exposure_log_probability)
                    stock_terms.append(action.stock_log_probability)
                    entropy_terms.append(action_entropy)
                    sampled_exposure_slots.append(action.exposure_slots)
                else:
                    action = sample_plackett_luce(
                        probabilities,
                        number_stocks=self.config.number_stocks,
                        minimum_selection_probability=0.0,
                        generator=self.generator,
                    )
                    exposure_terms.append(probabilities.sum() * 0.0)
                    stock_terms.append(action.log_probability)
                    entropy_terms.append(probabilities.sum() * 0.0)
                    sampled_exposure_slots.append(len(action.ordered_indexes))
                if decision.has_execution_data:
                    selected_indexes = action.ordered_indexes
                    selected = tuple(decision.symbols[index] for index in selected_indexes)
                    reward_excluded = bool(
                        set(selected) & set(decision.reward_excluded_symbols)
                    )
                    executable_indexes = tuple(
                        index
                        for index in selected_indexes
                        if decision.symbols[index]
                        not in set(decision.reward_excluded_symbols)
                    )
                    executable = tuple(
                        decision.symbols[index] for index in executable_indexes
                    )
                    selected_probabilities = tuple(
                        float(probabilities[index].detach().cpu())
                        for index in executable_indexes
                    )
                    count = len(executable)
                    selection = Selection(
                        ordered_symbols=executable,
                        selected_count=count,
                        probabilities=selected_probabilities,
                        conceptual_slot_weights=(
                            (1.0 / self.config.number_stocks,) * count
                        ),
                        cash_slots=self.config.number_stocks - count,
                        cash_weight=(
                            (self.config.number_stocks - count)
                            / self.config.number_stocks
                        ),
                        desired_integer_shares=None,
                        decision_date=decision.fill_date,
                        fill_date=decision.fill_date,
                        status="ALL_CASH" if count == 0 else "SELECTED",
                        number_stocks=self.config.number_stocks,
                    )
                    result = rebalance(
                        state,
                        selection,
                        fill_prices,
                        commission_bps=self.config.commission_bps,
                        slippage_bps=self.config.slippage_bps,
                        impact_bps=self.config.impact_bps,
                    )
                    next_pre_trade = mark_to_market(
                        result.state, dict(decision.next_fill_prices or {})
                    )
                    reward = realized_reward(
                        result.account_value_after, next_pre_trade
                    )
                    state = replace(
                        result.state,
                        account_value=next_pre_trade,
                    )
                    prior_turnover = result.turnover
                else:
                    reward = decision.reward
                    reward_excluded = False
                realized.append(reward)
                episode_actions.append(action)
                actions.append(action)
                log_terms.append(action.log_probability)
                if (
                    self.config.exposure_mode == "fixed"
                    and decision.has_execution_data
                    and reward_excluded
                ):
                    action_flags.append(False)
                else:
                    action_flags.append(
                        self.config.exposure_mode == "learned"
                        or not action.all_cash
                    )
            returns.append(
                return_to_go(realized, self.config.discount_factor).to(self.device)
            )
            episode_rewards.append(realized)
        if not log_terms:
            raise ValueError("episodes contain no decisions")

        raw_returns = torch.cat(returns)
        centered_returns = raw_returns - raw_returns.mean()
        objective_bonus: list[Tensor] = []
        for episode, episode_return_to_go in zip(
            episode_rewards, returns, strict=True
        ):
            monthly = np.expm1(np.asarray(episode, dtype=np.float64))
            terminal_multiple = float(np.exp(np.sum(episode)))
            mean = float(monthly.mean()) if monthly.size else 0.0
            if self.config.risk_metric == "sortino":
                downside = monthly[monthly < 0]
                risk_denominator = (
                    float(np.sqrt(np.mean(np.square(downside))))
                    if downside.size
                    else 0.0
                )
            else:
                risk_denominator = (
                    float(monthly.std(ddof=1)) if monthly.size > 1 else 0.0
                )
            ratio = (
                mean * np.sqrt(12.0) / risk_denominator
                if risk_denominator
                else 0.0
            )
            terminal_risk_score = terminal_multiple * ratio
            bounded_bonus = float(
                np.sign(terminal_risk_score)
                * np.log1p(abs(terminal_risk_score))
            )
            objective_bonus.append(
                torch.full_like(episode_return_to_go, bounded_bonus)
            )
        if self.config.risk_adjusted_objective_weight:
            centered_returns = centered_returns + (
                self.config.risk_adjusted_objective_weight
                * torch.cat(objective_bonus)
            )
        flat_log_terms = torch.stack(log_terms)
        active = torch.tensor(action_flags, device=self.device)
        advantages = centered_returns - self.baseline
        if torch.any(active):
            active_advantages = advantages.masked_select(active)
            active_exposure_terms = torch.stack(exposure_terms).masked_select(active)
            active_stock_terms = torch.stack(stock_terms).masked_select(active)
            exposure_policy_gradient = -(
                self.config.exposure_policy_weight
                * active_advantages
                * active_exposure_terms
            ).mean()
            stock_policy_gradient = -(
                self.config.exposure_policy_weight
                * active_advantages
                * active_stock_terms
            ).mean()
            policy_gradient = exposure_policy_gradient + stock_policy_gradient
        else:
            policy_gradient = flat_log_terms.sum() * 0.0
            exposure_policy_gradient = flat_log_terms.sum() * 0.0
            stock_policy_gradient = flat_log_terms.sum() * 0.0
        if valid_label_counts:
            probability_bce = torch.stack(bce_sums).sum() / valid_label_counts
        else:
            probability_bce = flat_log_terms.sum() * 0.0
        if ranking_pair_count:
            relative_ranking_loss = (
                torch.stack(ranking_sums).sum() / ranking_pair_count
            )
        else:
            relative_ranking_loss = flat_log_terms.sum() * 0.0
        l2 = l2_parameter_penalty(self.model)
        exposure_entropy = torch.stack(entropy_terms).mean()
        loss = (
            policy_gradient
            + self.config.probability_loss_weight * probability_bce
            + self.config.relative_score_weight * relative_ranking_loss
            + self.config.l2_weight * l2
            - self.config.exposure_entropy_weight * exposure_entropy
        )
        loss.backward()
        parameters = [p for p in self.model.parameters() if p.grad is not None]
        if parameters:
            if any(
                not torch.isfinite(gradient).all()
                for parameter in parameters
                if (gradient := parameter.grad) is not None
            ):
                raise RuntimeError("training produced a non-finite gradient")
            grad_norm = float(
                torch.nn.utils.clip_grad_norm_(
                    parameters, self.config.gradient_clip_norm
                ).item()
            )
        else:
            grad_norm = 0.0
        exposure_head_gradient_norm = 0.0
        if self.model.exposure_head is not None:
            exposure_gradients = [
                parameter.grad.detach().reshape(-1)
                for parameter in self.model.exposure_head.parameters()
                if parameter.grad is not None
            ]
            if exposure_gradients:
                exposure_head_gradient_norm = float(
                    torch.linalg.vector_norm(
                        torch.cat(exposure_gradients)
                    ).item()
                )
        self.optimizer.step()
        self.baseline += self.config.baseline_rate * (
            float(raw_returns.mean().item()) - self.baseline
        )
        return LossBreakdown(
            loss=loss.detach(),
            policy_gradient=policy_gradient.detach(),
            probability_bce=probability_bce.detach(),
            l2=l2.detach(),
            grad_norm=grad_norm,
            baseline=self.baseline,
            actions=tuple(actions),
            advantages=advantages.detach(),
            relative_ranking_loss=relative_ranking_loss.detach(),
            exposure_policy_gradient=exposure_policy_gradient.detach(),
            exposure_entropy=exposure_entropy.detach(),
            stock_policy_gradient=stock_policy_gradient.detach(),
            mean_exposure_slots=float(np.mean(sampled_exposure_slots)),
            all_cash_action_fraction=float(
                np.mean([slots == 0 for slots in sampled_exposure_slots])
            ),
            exposure_action_counts=tuple(
                sampled_exposure_slots.count(level)
                for level in range(self.config.number_stocks + 1)
            ),
            exposure_head_gradient_norm=exposure_head_gradient_norm,
        )

    def evaluate_calibration(
        self,
        episodes: Sequence[Sequence[TrainingDecision]],
        *,
        minimum_selection_probability: float,
    ) -> dict[str, float | int | str | None]:
        """Score a model deterministically without changing training state."""
        complete = tuple(tuple(episode) for episode in episodes if episode)
        if not complete:
            raise ValueError("calibration contains no decisions")
        if not 0.0 <= minimum_selection_probability <= 1.0:
            raise ValueError("minimum_selection_probability must be in [0, 1]")

        self.model.eval()
        rewards: list[float] = []
        bce_values: list[Tensor] = []
        selected_counts: list[int] = []
        all_cash_decisions = 0
        state = PortfolioState(
            self.config.initial_account_value,
            {},
            self.config.initial_account_value,
        )
        previous_segment: int | None = None
        prior_turnover = 0.0
        with torch.no_grad():
            for episode in complete:
                for decision in episode:
                    fill_prices: dict[str, float] = {}
                    if previous_segment is not None and decision.segment != previous_segment:
                        state = PortfolioState(
                            self.config.initial_account_value,
                            {},
                            self.config.initial_account_value,
                        )
                        prior_turnover = 0.0
                    previous_segment = decision.segment
                    features = decision.stock_features.to(self.device)
                    if self.normalizer is not None:
                        features = self.normalizer.transform(features)
                    if not isinstance(features, Tensor):
                        raise TypeError("normalized stock features must be a tensor")
                    if decision.has_execution_data:
                        fill_prices = dict(decision.fill_prices or {})
                        pre_trade = mark_to_market(state, fill_prices)
                        state = replace(state, account_value=pre_trade)
                        context = torch.tensor(
                            [
                                state.cash / pre_trade,
                                decision.eligible_fraction,
                                prior_turnover,
                            ],
                            dtype=torch.float32,
                            device=self.device,
                        )
                    else:
                        context = decision.global_context.to(self.device)
                    logits = self.model.forward_logits(features, context)
                    probabilities = logits.clamp(0.0, 1.0)
                    valid = decision.label_mask.to(
                        self.device, dtype=torch.bool
                    )
                    if valid.shape != probabilities.shape:
                        raise ValueError("label mask must match scored symbol count")
                    if torch.any(valid):
                        labels = decision.labels.to(
                            self.device, dtype=logits.dtype
                        )
                        bce_values.append(
                            nn.functional.binary_cross_entropy(
                                torch.sigmoid(logits[valid]),
                                labels[valid],
                                reduction="sum",
                            )
                        )

                    excluded = set(decision.reward_excluded_symbols)
                    symbols = decision.symbols or tuple(
                        str(index) for index in range(probabilities.numel())
                    )
                    scored = [
                        (symbol, float(probability), float(logit))
                        for symbol, probability, logit in zip(
                            symbols, probabilities.cpu().tolist(),
                            logits.cpu().tolist(), strict=True,
                        )
                        if symbol not in excluded
                    ]
                    prediction = ProbabilityPrediction(
                        {symbol: probability for symbol, probability, _ in scored},
                        model_version="StockSelectionPolicy",
                        logits={symbol: logit for symbol, _, logit in scored},
                    )
                    scored_symbols = [symbol for symbol, _, _ in scored]
                    if self.config.exposure_mode == "learned":
                        exposure_logits = self.model.forward_exposure_logits(context)
                        supported_count = min(
                            self.config.number_stocks, len(scored_symbols)
                        )
                        exposure_slots = int(
                            torch.argmax(
                                exposure_logits[: supported_count + 1]
                            ).item()
                        )
                        selection = select_exposure(
                            prediction,
                            scored_symbols,
                            exposure_slots=exposure_slots,
                            number_stocks=self.config.number_stocks,
                            decision_date=decision.fill_date,
                            fill_date=decision.fill_date,
                            exposure_probability=float(
                                torch.softmax(
                                    exposure_logits[: supported_count + 1], dim=0
                                )[exposure_slots].detach().cpu()
                            ),
                        )
                    else:
                        selection = select_probabilities(
                            prediction,
                            scored_symbols,
                            minimum_selection_probability=minimum_selection_probability,
                            number_stocks=self.config.number_stocks,
                            decision_date=decision.fill_date,
                            fill_date=decision.fill_date,
                        )
                    selected_count = selection.selected_count
                    selected_counts.append(selected_count)
                    if not selected_count:
                        all_cash_decisions += 1

                    if decision.has_execution_data:
                        result = rebalance(
                            state,
                            selection,
                            fill_prices,
                            commission_bps=self.config.commission_bps,
                            slippage_bps=self.config.slippage_bps,
                            impact_bps=self.config.impact_bps,
                        )
                        next_pre_trade = mark_to_market(
                            result.state, dict(decision.next_fill_prices or {})
                        )
                        reward = realized_reward(
                            result.account_value_after, next_pre_trade
                        )
                        state = replace(result.state, account_value=next_pre_trade)
                        prior_turnover = result.turnover
                    else:
                        reward = decision.reward
                    rewards.append(reward)

        monthly_returns = np.expm1(np.asarray(rewards, dtype=np.float64))
        cumulative_log_return = float(np.sum(rewards))
        terminal_account_value = (
            self.config.initial_account_value * float(np.exp(cumulative_log_return))
        )
        portfolio_return = float(np.expm1(cumulative_log_return))
        sharpe_ratio: float | None = None
        sortino_ratio: float | None = None
        if monthly_returns.size > 1:
            std = float(monthly_returns.std(ddof=1))
            if std:
                sharpe_ratio = float(
                    monthly_returns.mean() / std * np.sqrt(12.0)
                )
        downside_returns = monthly_returns[monthly_returns < 0]
        if downside_returns.size:
            downside_deviation = float(
                np.sqrt(np.mean(np.square(downside_returns)))
            )
            if downside_deviation:
                sortino_ratio = float(
                    monthly_returns.mean()
                    * np.sqrt(12.0)
                    / downside_deviation
                )
        valid_label_count = sum(
            int(decision.label_mask.to(dtype=torch.bool).sum().item())
            for episode in complete
            for decision in episode
        )
        probability_bce = (
            float(torch.stack(bce_values).sum().item() / valid_label_count)
            if valid_label_count
            else 0.0
        )
        selected_risk_ratio = (
            sortino_ratio if self.config.risk_metric == "sortino" else sharpe_ratio
        )
        risk_adjusted_objective = (
            terminal_account_value * selected_risk_ratio
            if selected_risk_ratio is not None
            else None
        )
        decision_count = len(rewards)
        return {
            "decision_count": decision_count,
            "terminal_account_value": terminal_account_value,
            "portfolio_return": portfolio_return,
            "sharpe_ratio": sharpe_ratio,
            "sortino_ratio": sortino_ratio,
            "risk_metric": self.config.risk_metric,
            "risk_adjusted_objective": risk_adjusted_objective,
            "risk_adjusted_objective_weight": (
                self.config.risk_adjusted_objective_weight
            ),
            "probability_bce": probability_bce,
            "selection_coverage": (
                float(sum(count > 0 for count in selected_counts) / decision_count)
            ),
            "mean_selected_fraction": (
                float(
                    np.mean(
                        [
                            count / self.config.number_stocks
                            for count in selected_counts
                        ]
                    )
                )
            ),
            "all_cash_decisions": all_cash_decisions,
            "mean_exposure_slots": (
                float(np.mean(selected_counts)) if selected_counts else 0.0
            ),
            "partial_cash_decisions": sum(
                0 < count < self.config.number_stocks for count in selected_counts
            ),
        }

    def _combine_losses(self, values: Sequence[LossBreakdown]) -> LossBreakdown:
        if len(values) == 1:
            return values[0]
        return LossBreakdown(
            loss=values[-1].loss,
            policy_gradient=torch.stack([item.policy_gradient for item in values]).mean(),
            probability_bce=torch.stack([item.probability_bce for item in values]).mean(),
            l2=values[-1].l2,
            grad_norm=float(np.mean([item.grad_norm for item in values])),
            baseline=self.baseline,
            actions=tuple(action for item in values for action in item.actions),
            advantages=torch.cat([item.advantages for item in values]),
            relative_ranking_loss=torch.stack(
                [item.relative_ranking_loss for item in values]
            ).mean(),
            exposure_policy_gradient=torch.stack(
                [item.exposure_policy_gradient for item in values]
            ).mean(),
            exposure_entropy=torch.stack(
                [item.exposure_entropy for item in values]
            ).mean(),
            stock_policy_gradient=torch.stack(
                [item.stock_policy_gradient for item in values]
            ).mean(),
            mean_exposure_slots=float(
                np.mean([item.mean_exposure_slots for item in values])
            ),
            all_cash_action_fraction=float(
                np.mean([item.all_cash_action_fraction for item in values])
            ),
            exposure_action_counts=tuple(
                sum(
                    item.exposure_action_counts[index]
                    if index < len(item.exposure_action_counts)
                    else 0
                    for item in values
                )
                for index in range(self.config.number_stocks + 1)
            ),
            exposure_head_gradient_norm=float(
                np.mean([item.exposure_head_gradient_norm for item in values])
            ),
        )

    def checkpoint(self) -> dict[str, object]:
        """Return a complete, serializable CPU checkpoint payload."""
        def cpu_value(value: object) -> object:
            if isinstance(value, Tensor):
                return value.detach().cpu()
            if isinstance(value, dict):
                return {key: cpu_value(item) for key, item in value.items()}
            if isinstance(value, list):
                return [cpu_value(item) for item in value]
            if isinstance(value, tuple):
                return tuple(cpu_value(item) for item in value)
            return value

        return {
            "format_version": 2,
            "config": asdict(self.config),
            "model_state_dict": {
                key: value.detach().cpu() for key, value in self.model.state_dict().items()
            },
            "optimizer_state_dict": cpu_value(self.optimizer.state_dict()),
            "baseline": self.baseline,
            "generator_state": self.generator.get_state().cpu(),
            "normalizer": self.normalizer.state_dict() if self.normalizer else None,
        }

    def save_checkpoint(self, path: str | Path) -> None:
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        torch.save(self.checkpoint(), destination)

    def load_checkpoint(
        self, payload: dict[str, object], *, inference_only: bool = False
    ) -> None:
        """Restore a compatible checkpoint; corruption remains a hard error."""
        config = payload.get("config")
        expected = asdict(self.config)
        if (
            not inference_only
            and isinstance(config, dict)
            and float(config.get("relative_score_weight", 0.0))
            != expected["relative_score_weight"]
        ):
            raise ValueError(
                "checkpoint training objective is incompatible: "
                "relative_score_weight differs"
            )
        if isinstance(config, dict):
            config = {**expected, **config}
        if inference_only and isinstance(config, dict):
            config = {
                **config,
                "device": expected["device"],
                "relative_score_weight": expected["relative_score_weight"],
            }
        if not isinstance(config, dict) or config != expected:
            raise ValueError("checkpoint training configuration is incompatible")
        model_state = payload.get("model_state_dict")
        optimizer_state = payload.get("optimizer_state_dict")
        if not isinstance(model_state, dict) or not isinstance(optimizer_state, dict):
            raise ValueError("checkpoint model or optimizer state is missing")
        self.model.load_state_dict(model_state, strict=True)
        if not inference_only:
            self.optimizer.load_state_dict(optimizer_state)
            baseline = payload.get("baseline", 0.0)
            if not isinstance(baseline, (int, float)):
                raise ValueError("checkpoint baseline is invalid")
            self.baseline = float(baseline)
        normalizer = payload.get("normalizer")
        if normalizer is None:
            self.normalizer = None
        else:
            if not isinstance(normalizer, dict):
                raise ValueError("checkpoint normalizer is invalid")
            self.normalizer = FeatureNormalizer.from_state_dict(normalizer)
        if not inference_only:
            generator_state = payload.get("generator_state")
            if not isinstance(generator_state, Tensor):
                raise ValueError("checkpoint RNG state is missing")
            self.generator.set_state(generator_state)

    def checkpoint_hash(self) -> str:
        """Hash checkpoint values independently of PyTorch archive metadata."""
        def canonical(value: object) -> object:
            if isinstance(value, Tensor):
                return {
                    "dtype": str(value.dtype),
                    "shape": list(value.shape),
                    "values": value.detach().cpu().tolist(),
                }
            if isinstance(value, dict):
                return {
                    str(key): canonical(item)
                    for key, item in sorted(value.items(), key=lambda pair: str(pair[0]))
                }
            if isinstance(value, (list, tuple)):
                return [canonical(item) for item in value]
            return value

        encoded = json.dumps(
            canonical(self.checkpoint()),
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8")
        return sha256(encoded).hexdigest()


def training_smoke_test(
    *,
    stock_features: Tensor,
    labels: Tensor,
    global_context: Tensor | None = None,
    epochs: int = 5,
    config: TrainingConfig | None = None,
) -> LossBreakdown:
    """Train on a tiny in-memory fixture and return the final loss components."""
    chosen_config = config or TrainingConfig(
        batch_size=1,
        number_stocks=2,
        seed=0,
        device="cpu",
    )
    if stock_features.ndim != 3 or stock_features.shape[-1] != 9:
        raise ValueError("stock_features must have shape (symbols, sessions, 9)")
    if labels.shape != (stock_features.shape[0],):
        raise ValueError("labels must contain one value per symbol")
    normalizer = FeatureNormalizer.fit([stock_features])
    model = StockSelectionPolicy(chosen_config.convolution_mode)
    trainer = ReinforceTrainer(model, chosen_config, normalizer=normalizer)
    decision = TrainingDecision(
        stock_features=stock_features,
        global_context=(
            torch.zeros(3) if global_context is None else global_context
        ),
        labels=labels,
        label_mask=torch.ones_like(labels, dtype=torch.bool),
        reward=1.0,
    )
    result: LossBreakdown | None = None
    for _ in range(max(1, epochs)):
        result = trainer.train_episodes(((decision,),))
    assert result is not None
    return result


def create_checkpoint_payload(trainer: ReinforceTrainer) -> dict[str, object]:
    return trainer.checkpoint()


run_training_smoke = training_smoke_test

