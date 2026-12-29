"""Operational run construction and bounded REINFORCE execution."""

from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import date
from hashlib import sha256
import json
import math
import random
import sys
import warnings
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch

from .artifacts import (
    ArtifactError,
    RunManifest,
    append_event,
    atomic_torch_save,
    file_sha256,
    git_revision,
    new_run,
    run_lock,
    save_manifest,
)
from .config import ExperimentConfig, config_dict, write_config_toml
from .data import MarketDataError, MarketPanel, load_market_panel
from .features import (
    FeatureNormalizer,
    MonthlyDecision,
    build_monthly_decision,
    contiguous_history_eligible,
    monthly_decision_indexes,
)
from .policy import StockSelectionPolicy
from .splits import PseudoPricePanel, _segment_permission_array, contiguous_segments
from .training import (
    ReinforceTrainer,
    TrainingConfig,
    TrainingDecision,
    resolve_device,
)

SORTINO_SCORE_METHOD = "value_times_signed_sqrt_sortino_v1"
CHECKPOINT_POLICY = "all_epochs_v1"


def complete_years(panel: MarketPanel) -> tuple[int, ...]:
    """Find complete calendar years represented near both calendar boundaries."""
    by_year: dict[int, set[int]] = {}
    dates_by_year: dict[int, list[date]] = {}
    for value in panel.dates:
        by_year.setdefault(value.year, set()).add(value.month)
        dates_by_year.setdefault(value.year, []).append(value)
    return tuple(
        year
        for year in sorted(by_year)
        if by_year[year] == set(range(1, 13))
        and dates_by_year[year][0].month == 1
        and dates_by_year[year][0].day <= 7
        and dates_by_year[year][-1].month == 12
        and dates_by_year[year][-1].day >= 25
    )


@dataclass(frozen=True, slots=True)
class SplitWindow:
    split_mode: str
    split_kind: str
    data_start_year: int
    train_start_year: int
    train_end_year: int
    val_start_year: int
    val_end_year: int
    locked_start_year: int
    locked_end_year: int
    locked_holdout_years: tuple[int, int]
    chronologically_unbiased: bool
    validation_year: int
    validation_lookback_policy: str
    development_years: tuple[int, ...]

    @property
    def locked_years(self) -> tuple[int, int]:
        return self.locked_holdout_years

    @property
    def validation_label(self) -> str:
        if self.val_start_year == self.val_end_year:
            return str(self.val_start_year)
        return f"{self.val_start_year}-{self.val_end_year}"

    def metadata(self) -> dict[str, Any]:
        return {
            "mode": self.split_mode,
            "split_mode": self.split_mode,
            "split_kind": self.split_kind,
            "data_start_year": self.data_start_year,
            "train_start_year": self.train_start_year,
            "train_end_year": self.train_end_year,
            "val_start_year": self.val_start_year,
            "val_end_year": self.val_end_year,
            "locked_start_year": self.locked_start_year,
            "locked_end_year": self.locked_end_year,
            "locked_holdout": list(self.locked_years),
            "chronologically_unbiased": self.chronologically_unbiased,
            "validation_year": self.validation_year,
            "validation_lookback_policy": self.validation_lookback_policy,
            "development_years": list(self.development_years),
        }

    def compatibility_metadata(self) -> dict[str, Any]:
        return {
            key: value
            for key, value in self.metadata().items()
            if key not in {"mode", "development_years"}
        }


def resolve_year_split(
    panel: MarketPanel,
    config: ExperimentConfig,
    *,
    legacy_validation_year: int | None = None,
    legacy_locked_years: tuple[int, int] | None = None,
) -> SplitWindow:
    if not panel.dates:
        raise MarketDataError("market panel has no observed dates")
    data_start_year = min(value.year for value in panel.dates)
    observed_years = {value.year for value in panel.dates}
    years = list(complete_years(panel))
    if len(years) < 2 and legacy_locked_years is None:
        raise MarketDataError(
            "at least two complete years are required for the locked holdout"
        )
    locked = (
        legacy_locked_years
        if legacy_locked_years is not None
        else (years[len(years) - 2], years[len(years) - 1])
    )
    if locked[0] == locked[1]:
        raise MarketDataError("locked holdout must contain two distinct years")
    locked_values = sorted(locked)
    if any(year not in observed_years for year in locked):
        raise MarketDataError("both locked holdout years must exist in the panel")
    locked_start, locked_end = min(locked), max(locked)
    development = tuple(year for year in years if year < locked_start)
    training = config.training
    explicit = (
        training.train_start_year,
        training.train_end_year,
        training.val_start_year,
        training.val_end_year,
    )
    if any(explicit):
        train_start, train_end, val_start, val_end = explicit
        for field_name, year in (
            ("train_start_year", train_start),
            ("train_end_year", train_end),
            ("val_start_year", val_start),
            ("val_end_year", val_end),
        ):
            if year not in observed_years:
                raise MarketDataError(
                    f"{field_name}={year} does not exist in the loaded panel"
                )
        if train_start < data_start_year + 3:
            raise MarketDataError(
                f"train_start_year must be at least data_start_year + 3 "
                f"({data_start_year + 3})"
            )
        if train_start > train_end:
            raise MarketDataError(
                "train_start_year must not exceed train_end_year"
            )
        if val_start <= train_end:
            raise MarketDataError(
                "val_start_year must be after train_end_year"
            )
        if val_end < val_start:
            raise MarketDataError("val_end_year must not precede val_start_year")
        if val_end >= locked_start:
            raise MarketDataError(
                f"val_end_year={val_end} must be before locked_start_year="
                f"{locked_start}"
            )
        selected_validation_year = (
            val_start if val_start == val_end else 0
        )
        split_kind = (
            "non_temporal_diagnostic"
            if training.split_mode == "leave-year-out"
            else "walk_forward"
        )
    else:
        if len(development) == 0:
            raise MarketDataError("no complete development validation year")
        requested = (
            training.validation_year
            if legacy_validation_year is None
            else legacy_validation_year
        )
        if requested == 0:
            rng = random.Random(training.seed)
            selected_validation_year = rng.choice(development)
        elif requested not in development:
            raise MarketDataError(
                f"validation_year {requested} is not an eligible development year"
            )
        else:
            selected_validation_year = requested
        val_start = val_end = selected_validation_year
        train_start = data_start_year
        train_end = (
            locked_start - 1
            if training.split_mode == "leave-year-out"
            else selected_validation_year - 1
        )
        split_kind = (
            "non_temporal_diagnostic"
            if training.split_mode == "leave-year-out"
            else "legacy_single_year_walk_forward"
        )

    if val_start not in observed_years or val_end not in observed_years:
        raise MarketDataError("validation boundary years must exist in the panel")
    split = SplitWindow(
        split_mode=training.split_mode,
        split_kind=split_kind,
        data_start_year=data_start_year,
        train_start_year=train_start,
        train_end_year=train_end,
        val_start_year=val_start,
        val_end_year=val_end,
        locked_start_year=locked_start,
        locked_end_year=locked_end,
        locked_holdout_years=(locked_values[0], locked_values[1]),
        chronologically_unbiased=training.split_mode == "walk-forward",
        validation_year=selected_validation_year,
        validation_lookback_policy=training.validation_lookback_policy,
        development_years=development,
    )
    return split


def split_feature_masks(
    panel: MarketPanel, split: SplitWindow
) -> tuple[np.ndarray, np.ndarray]:
    years = np.asarray([value.year for value in panel.dates])
    holdout = np.isin(years, split.locked_years)
    training_context_end = (
        split.val_start_year
        if split.split_mode == "walk-forward"
        else split.locked_start_year
    )
    training_features = (years < training_context_end) & ~holdout
    if split.validation_lookback_policy == "disjoint":
        validation_features = (
            (years >= split.val_start_year) & (years <= split.val_end_year)
        )
    else:
        validation_features = (years <= split.val_end_year) & ~holdout
    return training_features, validation_features


def validation_history_skips(
    panel: MarketPanel,
    validation_mask: np.ndarray,
    feature_permitted: np.ndarray,
    lookback_sessions: int,
) -> dict[str, Any]:
    skipped = sum(
        not contiguous_history_eligible(
            panel,
            decision_index,
            lookback_sessions,
            permitted_sessions=feature_permitted,
        )
        for decision_index, _ in monthly_decision_indexes(panel, validation_mask)
    )
    reasons = (
        {"insufficient_in_window_feature_history": skipped} if skipped else {}
    )
    return {"count": skipped, "reasons": reasons}


def validation_decision_mask(
    panel: MarketPanel,
    validation_mask: np.ndarray,
    feature_permitted: np.ndarray,
    lookback_sessions: int,
) -> np.ndarray:
    """Exclude validation decisions that cannot form their full feature history."""
    effective = np.asarray(validation_mask, dtype=bool).copy()
    for decision_index, fill_index in monthly_decision_indexes(
        panel, validation_mask
    ):
        if not contiguous_history_eligible(
            panel,
            decision_index,
            lookback_sessions,
            permitted_sessions=feature_permitted,
        ):
            effective[decision_index : fill_index + 1] = False
    return effective


def _training_config_hash(
    config: ExperimentConfig, split: SplitWindow
) -> str:
    value = {
        "config": config_dict(config),
        "split": split.compatibility_metadata(),
    }
    return sha256(json.dumps(value, sort_keys=True).encode("utf-8")).hexdigest()


def _legacy_manifest_split(
    panel: MarketPanel,
    config: ExperimentConfig,
    *,
    validation_year: int,
    locked_years: tuple[int, int],
) -> SplitWindow:
    """Reconstruct resolved metadata for manifests written before split windows."""
    if not panel.dates:
        raise MarketDataError("market panel has no observed dates")
    data_start_year = min(value.year for value in panel.dates)
    locked_start, locked_end = min(locked_years), max(locked_years)
    locked_values = sorted(locked_years)
    if config.training.split_mode == "walk-forward":
        train_end = validation_year - 1
        split_kind = "legacy_single_year_walk_forward"
    else:
        train_end = locked_start - 1
        split_kind = "non_temporal_diagnostic"
    return SplitWindow(
        split_mode=config.training.split_mode,
        split_kind=split_kind,
        data_start_year=data_start_year,
        train_start_year=data_start_year,
        train_end_year=train_end,
        val_start_year=validation_year,
        val_end_year=validation_year,
        locked_start_year=locked_start,
        locked_end_year=locked_end,
        locked_holdout_years=(locked_values[0], locked_values[1]),
        chronologically_unbiased=config.training.split_mode == "walk-forward",
        validation_year=validation_year,
        validation_lookback_policy=config.training.validation_lookback_policy,
        development_years=tuple(
            year for year in complete_years(panel) if year < locked_start
        ),
    )


def _split_masks(
    panel: MarketPanel,
    *,
    horizon: int,
    split: SplitWindow | None = None,
    validation_year: int | None = None,
    locked_years: tuple[int, int] | None = None,
    split_mode: str = "walk-forward",
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if horizon < 0:
        raise ValueError("horizon cannot be negative")
    if split is None:
        if validation_year is None or locked_years is None:
            raise ValueError("split or legacy validation_year and locked_years are required")
        if not panel.dates:
            raise MarketDataError("market panel has no observed dates")
        data_start_year = min(value.year for value in panel.dates)
        locked_start, locked_end = min(locked_years), max(locked_years)
        locked_values = sorted(locked_years)
        split = SplitWindow(
            split_mode=split_mode,
            split_kind=(
                "non_temporal_diagnostic"
                if split_mode == "leave-year-out"
                else "legacy_single_year_walk_forward"
            ),
            data_start_year=data_start_year,
            train_start_year=data_start_year,
            train_end_year=(
                locked_start - 1
                if split_mode == "leave-year-out"
                else validation_year - 1
            ),
            val_start_year=validation_year,
            val_end_year=validation_year,
            locked_start_year=locked_start,
            locked_end_year=locked_end,
            locked_holdout_years=(locked_values[0], locked_values[1]),
            chronologically_unbiased=split_mode == "walk-forward",
            validation_year=validation_year,
            validation_lookback_policy="overlap",
            development_years=tuple(
                year for year in complete_years(panel) if year < locked_start
            ),
        )
    years = np.asarray([value.year for value in panel.dates])
    validation = (years >= split.val_start_year) & (years <= split.val_end_year)
    holdout = np.isin(years, split.locked_years)
    train = (
        (years >= split.train_start_year)
        & (years <= split.train_end_year)
        & ~validation
        & ~holdout
    )
    for role in (validation, holdout):
        indexes = np.flatnonzero(role)
        if indexes.size:
            train[
                max(0, int(indexes[0]) - horizon) : min(
                    len(train), int(indexes[-1]) + horizon + 1
                )
            ] = False
    if split.split_mode == "walk-forward":
        validation_indexes = np.flatnonzero(validation)
        if validation_indexes.size:
            train[int(validation_indexes[0]) :] = False
    elif split.split_mode != "leave-year-out":
        raise ValueError(f"unsupported split_mode={split.split_mode!r}")
    if np.any(train & validation) or np.any(train & holdout) or np.any(validation & holdout):
        raise MarketDataError("resolved split masks overlap")
    if split.split_mode == "walk-forward" and validation.any():
        first_validation = int(np.flatnonzero(validation)[0])
        if train[first_validation:].any():
            raise MarketDataError(
                "walk-forward training sessions extend into validation"
            )
    return train, validation, holdout


def load_fixed_withheld_symbols(
    path: Path | None,
    universe: Sequence[str],
) -> tuple[str, ...]:
    if path is None:
        return ()
    symbols = [
        line.strip()
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]
    if len(symbols) != len(set(symbols)):
        raise MarketDataError("fixed withheld symbol list contains duplicates")
    unknown = sorted(set(symbols) - set(universe))
    if unknown:
        raise MarketDataError(
            "fixed withheld symbol list contains unknown symbols: "
            + ", ".join(unknown)
        )
    return tuple(sorted(symbols))


def choose_withheld_symbols(
    panel: MarketPanel,
    fraction: float,
    seed: int,
    fixed_symbols: Sequence[str] = (),
) -> tuple[str, ...]:
    universe = list(panel.universe_symbols)
    count = int(round(len(universe) * fraction))
    fixed = set(fixed_symbols)
    unknown = fixed - set(universe)
    if unknown:
        raise MarketDataError(
            "fixed withheld symbols are absent from the training universe: "
            + ", ".join(sorted(unknown))
        )
    if len(fixed) > count:
        raise MarketDataError(
            f"fixed withheld symbol count {len(fixed)} exceeds "
            f"the requested total of {count}"
        )
    remaining = [symbol for symbol in universe if symbol not in fixed]
    rng = random.Random(seed)
    sampled = rng.sample(remaining, min(count - len(fixed), len(remaining)))
    return tuple(sorted((*fixed, *sampled)))


def choose_configured_withheld_symbols(
    panel: MarketPanel,
    config: ExperimentConfig,
    seed: int,
) -> tuple[str, ...]:
    fixed = load_fixed_withheld_symbols(
        config.training.fixed_withheld_symbols_path,
        panel.universe_symbols,
    )
    return choose_withheld_symbols(
        panel,
        config.training.withheld_stock_fraction,
        seed,
        fixed,
    )


def build_training_decisions(
    panel: MarketPanel,
    config: ExperimentConfig,
    *,
    pseudo: PseudoPricePanel,
    permitted: np.ndarray,
    feature_permitted: np.ndarray | None = None,
    withheld: Sequence[str],
) -> tuple[tuple[TrainingDecision, ...], list[dict[str, Any]]]:
    decisions: list[TrainingDecision] = []
    metadata: list[dict[str, Any]] = []
    feature_mask = permitted if feature_permitted is None else np.asarray(
        feature_permitted, dtype=bool
    )
    if feature_mask.shape != permitted.shape:
        raise ValueError("feature_permitted must match the session mask")
    pairs = monthly_decision_indexes(panel, permitted)
    segment_lookup = {
        index: number
        for number, segment in enumerate(pseudo.segments)
        for index in range(segment.start, segment.stop + 1)
    }
    threshold = config.strategy.threshold_percent / 100.0
    for pair_index, (decision_index, fill_index) in enumerate(pairs):
        endpoint = fill_index + config.strategy.horizon_sessions
        if endpoint >= len(panel.dates):
            continue
        if not permitted[decision_index : endpoint + 1].all():
            continue
        repeated_exclusions = panel.repeated_price_month_exclusions(
            maximum_repeated_sessions=config.strategy.maximum_repeated_sessions_per_month,
            atol=config.strategy.repeat_return_atol,
            permitted_sessions=_segment_permission_array(len(panel.dates), permitted, fill_index),
        )
        monthly = build_monthly_decision(
            panel,
            decision_index,
            config.strategy.lookback_sessions,
            permitted_sessions=feature_mask,
            withheld_symbols=withheld,
            maximum_repeated_sessions_per_month=config.strategy.maximum_repeated_sessions_per_month,
            repeat_return_atol=config.strategy.repeat_return_atol,
        )
        next_pair = pairs[pair_index + 1] if pair_index + 1 < len(pairs) else None
        if (
            next_pair is None
            or segment_lookup[fill_index] != segment_lookup[next_pair[1]]
        ):
            continue
        eligible_symbols = monthly.eligible_symbols
        reward_excluded_symbols = tuple(
            symbol
            for symbol in eligible_symbols
            if any(
                (
                    session_date.year,
                    session_date.month,
                    symbol,
                )
                in repeated_exclusions
                for session_date in panel.dates[fill_index : endpoint + 1]
            )
        )
        if not eligible_symbols:
            continue
        positions = {
            symbol: panel.symbols.index(symbol) for symbol in eligible_symbols
        }
        active_fills = np.asarray(
            [
                pseudo.prices[fill_index, positions[symbol]]
                for symbol in eligible_symbols
            ]
        )
        active_endpoints = np.asarray(
            [
                pseudo.prices[endpoint, positions[symbol]]
                for symbol in eligible_symbols
            ]
        )
        try:
            horizon_gains = _validated_horizon_gains(
                active_fills, active_endpoints, fill_date=panel.dates[fill_index]
            )
        except MarketDataError as exc:
            warnings.warn(
                f"skipping training decision: {exc}", RuntimeWarning, stacklevel=2
            )
            continue
        labels = np.asarray(
            horizon_gains >= threshold,
            dtype=np.float32,
        )
        next_fill = next_pair[1]
        fill_prices = {
            symbol: float(pseudo.prices[fill_index, column])
            for column, symbol in enumerate(panel.symbols)
            if np.isfinite(pseudo.prices[fill_index, column])
            and pseudo.prices[fill_index, column] > 0
        }
        next_fill_prices = {
            symbol: float(pseudo.prices[next_fill, column])
            for column, symbol in enumerate(panel.symbols)
            if np.isfinite(pseudo.prices[next_fill, column])
            and pseudo.prices[next_fill, column] > 0
        }
        decisions.append(
            TrainingDecision(
                stock_features=torch.from_numpy(
                    monthly.feature_tensor.astype(np.float32)
                ),
                global_context=torch.tensor([1.0, 1.0, 0.0], dtype=torch.float32),
                labels=torch.from_numpy(labels),
                label_mask=torch.tensor(
                    [
                        symbol not in reward_excluded_symbols
                        for symbol in eligible_symbols
                    ],
                    dtype=torch.bool,
                ),
                reward=0.0,
                symbols=eligible_symbols,
                eligible_fraction=(
                    len(eligible_symbols) / max(1, len(panel.universe_symbols))
                ),
                fill_date=panel.dates[fill_index],
                next_fill_date=panel.dates[next_fill],
                fill_prices=fill_prices,
                next_fill_prices=next_fill_prices,
                segment=segment_lookup[fill_index],
                reward_excluded_symbols=reward_excluded_symbols,
                horizon_gains=torch.from_numpy(horizon_gains),
            )
        )
        metadata.append(
            {
                "decision_date": monthly.decision_date.isoformat(),
                "fill_date": monthly.fill_date.isoformat(),
                "endpoint_date": panel.dates[endpoint].isoformat(),
                "eligible_count": len(eligible_symbols),
                "segment": segment_lookup[fill_index],
                "next_fill_date": panel.dates[next_fill].isoformat(),
            }
        )
    return tuple(decisions), metadata


def _validated_horizon_gains(
    active_fills: np.ndarray,
    active_endpoints: np.ndarray,
    *,
    fill_date: date,
) -> np.ndarray:
    if active_fills.shape != active_endpoints.shape:
        raise MarketDataError(
            f"active training prices have mismatched shapes at fill {fill_date}"
        )
    invalid = (
        ~np.isfinite(active_fills)
        | ~np.isfinite(active_endpoints)
        | (active_fills <= 0)
        | (active_endpoints <= 0)
    )
    if np.any(invalid):
        positions = np.flatnonzero(invalid).tolist()
        raise MarketDataError(
            f"invalid active fill or endpoint price at fill {fill_date}; "
            f"positions={positions}"
        )
    gains = active_endpoints / active_fills - 1.0
    if not np.isfinite(gains).all():
        raise MarketDataError(
            f"invalid horizon gains at fill {fill_date}"
        )
    return gains


def relabel_training_decisions(
    decisions: Sequence[TrainingDecision],
    panel: MarketPanel,
    pseudo: PseudoPricePanel,
    *,
    horizon_sessions: int,
    threshold_percent: float,
) -> tuple[TrainingDecision, ...]:
    """Replace threshold-dependent labels without rebuilding features."""
    fill_indexes = {value: index for index, value in enumerate(panel.dates)}
    symbol_indexes = {symbol: index for index, symbol in enumerate(panel.symbols)}
    threshold = threshold_percent / 100.0
    relabeled: list[TrainingDecision] = []
    for decision in decisions:
        if decision.fill_date is None:
            raise MarketDataError("training decision is missing its fill date")
        try:
            fill_index = fill_indexes[decision.fill_date]
        except KeyError as exc:
            raise MarketDataError(
                f"training fill date {decision.fill_date} is not in the market panel"
            ) from exc
        endpoint = fill_index + horizon_sessions
        if endpoint >= len(panel.dates):
            raise MarketDataError("training decision endpoint is outside the panel")
        positions = [symbol_indexes[symbol] for symbol in decision.symbols]
        active_fills = np.asarray(
            [pseudo.prices[fill_index, position] for position in positions]
        )
        active_endpoints = np.asarray(
            [pseudo.prices[endpoint, position] for position in positions]
        )
        horizon_gains = _validated_horizon_gains(
            active_fills, active_endpoints, fill_date=decision.fill_date
        )
        labels = np.asarray(
            horizon_gains >= threshold,
            dtype=np.float32,
        )
        relabeled.append(
            replace(
                decision,
                labels=torch.from_numpy(labels),
                horizon_gains=torch.from_numpy(horizon_gains),
            )
        )
    return tuple(relabeled)


def _input_hashes(config: ExperimentConfig) -> dict[str, str]:
    return {
        "hdf5": file_sha256(config.data.hdf5_path),
        "symbols": file_sha256(config.data.symbols_path),
    }


def _episode_groups(
    decisions: Sequence[TrainingDecision],
) -> tuple[tuple[TrainingDecision, ...], ...]:
    episodes: list[tuple[TrainingDecision, ...]] = []
    current: list[TrainingDecision] = []
    previous: int | None = None
    for decision in decisions:
        if previous is not None and decision.segment != previous and current:
            episodes.append(tuple(current))
            current = []
        current.append(decision)
        previous = decision.segment
    if current:
        episodes.append(tuple(current))
    return tuple(episodes)


def _value_risk_score(
    account_value: float, risk_ratio: float | None, risk_metric: str
) -> float | None:
    if risk_ratio is None:
        return None
    ratio = float(risk_ratio)
    if risk_metric == "sortino":
        ratio = math.copysign(math.sqrt(abs(ratio)), ratio)
    return float(account_value) * ratio


def _calibration_score(
    metrics: dict[str, Any], risk_metric: str = "sortino"
) -> tuple[float, float, float, float, float]:
    risk_ratio = metrics.get(f"{risk_metric}_ratio")
    combined = _value_risk_score(
        metrics["terminal_account_value"], risk_ratio, risk_metric
    )
    return (
        combined if combined is not None else float("-inf"),
        float(metrics["portfolio_return"]),
        float(risk_ratio) if risk_ratio is not None else float("-inf"),
        -float(metrics["probability_bce"]),
        float(metrics["selection_coverage"]),
    )


def _format_optional_float(value: Any, *, decimals: int = 3) -> str:
    if value is None:
        return "-"
    return f"{float(value):.{decimals}f}"


def _format_account_value(value: Any) -> str:
    return f"{int(float(value)):,}"


def _training_table_columns(epochs: int, risk_metric: str) -> tuple[tuple[str, int], ...]:
    return (
        ("seed", 4), ("epoch", max(len(str(epochs)), 5)),
        ("policy\nvalue", 11),
        (f"policy\n{risk_metric}", 7), ("basket\nvalue", 11),
        (f"basket\n{risk_metric}", 7), ("calibration\nscore", 11),
        ("beat\nbasket", 6),
        (f"new\nhigh\n{risk_metric}", 7), ("new\nbest\nvalue\nrisk", 5),
        ("new\nbest\ncalibration", 11),
    )


def _training_table_header(*, epochs: int, risk_metric: str) -> str:
    columns = _training_table_columns(epochs, risk_metric)
    height = max(len(label.splitlines()) for label, _ in columns)
    labels = [
        [""] * (height - len(label.splitlines())) + label.splitlines()
        for label, _ in columns
    ]
    lines = [
        "  ".join(f"{parts[row]:>{width}}" for parts, (_, width) in zip(labels, columns))
        for row in range(height)
    ]
    lines.append("  ".join("-" * width for _, width in columns))
    return "\n".join(lines)


def _training_table_row(
    *,
    seed: int,
    epoch: int,
    epochs: int,
    policy_metrics: dict[str, Any],
    benchmark_metrics: dict[str, Any],
    beat_basket: bool,
    new_high_risk: bool,
    new_best_value_risk: bool,
    risk_metric: str,
    calibration_value: float | None = None,
    new_best_calibration: bool = False,
) -> str:
    values = (
        str(seed), str(epoch),
        _format_account_value(policy_metrics["terminal_account_value"]),
        _format_optional_float(policy_metrics[f"{risk_metric}_ratio"]),
        _format_account_value(benchmark_metrics["terminal_account_value"]),
        _format_optional_float(benchmark_metrics[f"{risk_metric}_ratio"]),
        _format_account_value(calibration_value) if calibration_value is not None else "-",
        "x" if beat_basket else "", "x" if new_high_risk else "",
        "x" if new_best_value_risk else "", "x" if new_best_calibration else "",
    )
    return "  ".join(
        f"{value:>{width}}"
        for value, (_, width) in zip(
            values, _training_table_columns(epochs, risk_metric), strict=True
        )
    )


def _full_history_progress(
    seed: int, completed: int, total: int, phase: str, *, width: int = 24
) -> str:
    if total < 1:
        raise ValueError("full-history progress total must be positive")
    completed = min(max(completed, 0), total)
    filled = int(round(width * completed / total))
    return (
        f"full-history: seed={seed} "
        f"[{'#' * filled}{'-' * (width - filled)}] "
        f"{completed}/{total} {phase}"
    )


def _formatted_progress_metrics(
    policy_metrics: dict[str, Any],
    benchmark_metrics: dict[str, Any],
    risk_metric: str = "sortino",
) -> dict[str, str]:
    return {
        "policy_value": _format_account_value(
            policy_metrics["terminal_account_value"]
        ),
        f"policy_{risk_metric}": _format_optional_float(
            policy_metrics[f"{risk_metric}_ratio"]
        ),
        "basket_value": _format_account_value(
            benchmark_metrics["terminal_account_value"]
        ),
        f"basket_{risk_metric}": _format_optional_float(
            benchmark_metrics[f"{risk_metric}_ratio"]
        ),
        "unavailable_fills": (
            f"{policy_metrics['execution_data_unavailable']}/"
            f"{benchmark_metrics['execution_data_unavailable']}"
        ),
    }


def _initial_threshold_percent(config: ExperimentConfig) -> float:
    if config.training.adaptive_threshold_enabled:
        return config.training.adaptive_threshold_minimum
    return config.strategy.threshold_percent


def _adaptive_threshold_update(
    *,
    current_threshold: float,
    policy_risk: float | None,
    basket_risk: float | None,
    best_policy_risk: float | None,
    epochs_since_high: int,
    config: ExperimentConfig,
) -> tuple[float, float | None, int, bool, str | None]:
    training = config.training
    new_high = policy_risk is not None and (
        best_policy_risk is None or policy_risk > best_policy_risk
    )
    next_best = policy_risk if new_high else best_policy_risk
    beats_basket = (
        policy_risk is not None
        and basket_risk is not None
        and policy_risk > basket_risk
    )
    next_epochs_since_high = 0 if new_high else epochs_since_high + 1
    next_threshold = current_threshold
    reason: str | None = None
    if training.adaptive_threshold_enabled and new_high and beats_basket:
        next_threshold = min(
            training.adaptive_threshold_maximum,
            current_threshold + training.adaptive_threshold_increase,
        )
        reason = "new_policy_risk_high_and_beat_basket"
    elif (
        training.adaptive_threshold_enabled
        and next_epochs_since_high >= training.adaptive_threshold_patience
    ):
        next_threshold = max(
            training.adaptive_threshold_minimum,
            current_threshold - training.adaptive_threshold_decrease,
        )
        next_epochs_since_high = 0
        reason = "no_new_policy_risk_high"
    return (
        next_threshold,
        next_best,
        next_epochs_since_high,
        new_high,
        reason,
    )


def train_run(
    config: ExperimentConfig,
    *,
    resume: str | None = None,
    recover_lock: bool = False,
    recover_failed: bool = False,
) -> dict[str, Any]:
    config = replace(
        config,
        training=replace(
            config.training, device=str(resolve_device(config.training.device))
        ),
    )
    panel = load_market_panel(
        config.data.hdf5_path,
        key=config.data.hdf5_key,
        symbols_path=config.data.symbols_path,
    )
    hashes = _input_hashes(config)
    run_dir, manifest = new_run(
        config,
        hashes,
        resume=resume,
        recover_lock=recover_lock,
        recover_failed=recover_failed,
    )
    if run_dir != config.artifacts.root / manifest.run_id:
        raise ArtifactError("run path escaped artifact root")
    with run_lock(run_dir, recover_stale=recover_lock):
        if resume and any(
            record.get("checkpoint_policy") != CHECKPOINT_POLICY
            for record in manifest.checkpoints
        ):
            raise ArtifactError(
                "checkpoint selection policy is incompatible; start a new run"
            )
        if config.training.risk_metric == "sortino" and any(
            record.get("policy_value_risk_method") != SORTINO_SCORE_METHOD
            for record in manifest.checkpoints
        ):
            raise ArtifactError(
                "Sortino checkpoint scoring method is incompatible; start a new run"
            )
        try:
            manifest.software_status = "running"
            append_event(run_dir, {"event": "training_started"})
            save_manifest(run_dir, manifest)
            print(f"artifact_dir: {run_dir.resolve()}", flush=True)
            print(
                f"train: run {manifest.run_id}, device={config.training.device}; preparing data",
                file=sys.stderr, flush=True,
            )
            write_config_toml(config, run_dir / "config.toml")
            split = resolve_year_split(panel, config)
            validation_year = split.validation_year
            train_mask, validation_mask, holdout_mask = _split_masks(
                panel,
                split=split,
                horizon=config.strategy.horizon_sessions,
            )
            training_feature_mask, validation_feature_mask = split_feature_masks(
                panel, split
            )
            validation_skips = validation_history_skips(
                panel,
                validation_mask,
                validation_feature_mask,
                config.strategy.lookback_sessions,
            )
            validation_execution_mask = validation_decision_mask(
                panel,
                validation_mask,
                validation_feature_mask,
                config.strategy.lookback_sessions,
            )
            manifest.split = split.metadata()
            manifest.split["base_commit"] = git_revision("main")
            manifest.metrics["scenario"] = {
                "name": "learnable-exposure",
                "branch": "experiment/learnable-exposure",
                "base_commit": manifest.split["base_commit"],
                "role": (
                    "candidate"
                    if config.training.exposure_mode == "learned"
                    else "control"
                ),
            }
            manifest.split["validation_skipped_decisions"] = validation_skips
            if split.split_kind == "non_temporal_diagnostic":
                manifest.split["warning"] = (
                    "NON-TEMPORAL DIAGNOSTIC: leave-year-out may train on dates "
                    "after validation and is not a walk-forward or deployment-like estimate."
                )
            save_manifest(run_dir, manifest)
            pseudo = PseudoPricePanel.from_market_panel(panel, train_mask)
            from .evaluation import prepare_progress_backtests, progress_policy_backtest
            from .environment import AccountingError
            from .full_history import (
                _best_beat_bh_key, combine_full_history_reports, format_full_history_summary_table,
                prepare_full_history_inputs, report_full_history, split_overlay_masks,
                write_full_history_csv,
            )
            from .scenario_reporting import (
                write_scenario_decision_csv,
                write_scenario_epoch_csv,
                write_scenario_epoch_plot,
                write_scenario_overlays,
            )

            print(
                "train: preparing inference comparison for validation window "
                f"{split.validation_label}",
                file=sys.stderr, flush=True,
            )
            progress_decisions, benchmark_metrics = prepare_progress_backtests(
                panel,
                config,
                validation_execution_mask,
                holdout_mask,
                feature_permitted=validation_feature_mask,
            )
            trainer_config = TrainingConfig(
                learning_rate=config.training.learning_rate,
                probability_loss_weight=config.training.probability_loss_weight,
                relative_score_weight=config.training.relative_score_weight,
                l2_weight=config.training.l2_weight,
                gradient_clip_norm=config.training.gradient_clip_norm,
                batch_size=config.training.batch_size,
                discount_factor=config.training.discount_factor,
                baseline_rate=config.training.baseline_update_rate,
                minimum_selection_probability=config.strategy.minimum_selection_probability,
                number_stocks=config.strategy.number_stocks,
                seed=config.training.seed,
                deterministic=config.training.deterministic,
                device=config.training.device,
                initial_account_value=config.costs.initial_account_value,
                commission_bps=config.costs.commission_bps,
                slippage_bps=config.costs.slippage_bps,
                impact_bps=config.costs.impact_bps,
                convolution_mode=config.training.convolution_mode,
                risk_metric=config.training.risk_metric,
                risk_adjusted_objective_weight=(
                    config.training.risk_adjusted_objective_weight
                ),
                exposure_mode=config.training.exposure_mode,
                exposure_entropy_weight=config.training.exposure_entropy_weight,
                exposure_policy_weight=config.training.exposure_policy_weight,
                exposure_inference_mode=config.training.exposure_inference_mode,
                exposure_minimum_probability=(
                    config.training.exposure_minimum_probability
                ),
            )
            train_indexes = np.flatnonzero(train_mask)
            validation_indexes = np.flatnonzero(validation_mask)
            if not train_indexes.size or not validation_indexes.size:
                raise MarketDataError(
                    "training and validation windows must both contain sessions"
                )
            train_start = panel.dates[int(train_indexes[0])]
            train_stop = panel.dates[int(train_indexes[-1])]
            validation_start = panel.dates[int(validation_indexes[0])]
            validation_stop = panel.dates[int(validation_indexes[-1])]
            print(
                "split verification: "
                f"kind={split.split_kind} "
                f"mode={split.split_mode} "
                f"training={train_start.isoformat()}..{train_stop.isoformat()} "
                f"({train_start.year}-{train_stop.year}) "
                f"validation={validation_start.isoformat()}..{validation_stop.isoformat()} "
                f"({validation_start.year}-{validation_stop.year})",
                flush=True,
            )
            if split.split_kind == "non_temporal_diagnostic":
                print(
                    "NON-TEMPORAL DIAGNOSTIC: leave-year-out may train on dates "
                    "after validation; this is not walk-forward or deployment-like.",
                    file=sys.stderr,
                    flush=True,
                )
            if validation_skips["count"]:
                print(
                    "validation history skips: "
                    f"{validation_skips['count']} "
                    f"({validation_skips['reasons']})",
                    flush=True,
                )
            config_hash = _training_config_hash(config, split)
            seed_metrics: dict[str, dict[str, Any]] = {}
            primary_loss = None
            all_seeds = tuple(dict.fromkeys(config.training.seeds))
            seed_training_summary: dict[int, dict[str, Any]] = {}
            fixed_withheld = load_fixed_withheld_symbols(
                config.training.fixed_withheld_symbols_path,
                panel.universe_symbols,
            )
            for seed in all_seeds:
                withheld = choose_withheld_symbols(
                    panel,
                    config.training.withheld_stock_fraction,
                    seed,
                    fixed_withheld,
                )
                training, training_meta = build_training_decisions(
                    panel,
                    config,
                    pseudo=pseudo,
                    permitted=train_mask,
                    feature_permitted=training_feature_mask,
                    withheld=withheld,
                )
                if not training:
                    raise MarketDataError(
                        f"seed {seed} has no eligible training decisions "
                        "after split and warmup"
                    )
                split_at = max(1, int(len(training) * 0.8))
                calibration_start = split_at
                if split_at >= len(training):
                    # A small synthetic run may have one decision in calibration.
                    split_at = max(1, len(training) - 1)
                    calibration_start = split_at
                strict_train = training[:split_at]
                calibration = training[calibration_start:]
                if not strict_train or calibration_start >= len(training):
                    raise MarketDataError(
                        f"seed {seed} has no nonempty calibration slice"
                    )
                normalizer = FeatureNormalizer.fit(
                    [decision.stock_features for decision in strict_train]
                )
                seed_training_summary[seed] = {
                    "fixed_withheld_symbols": list(fixed_withheld),
                    "withheld_symbols": list(withheld),
                    "training_decisions": len(strict_train),
                    "calibration_decisions": len(training) - split_at,
                    "training_first_decision": training_meta[0]["decision_date"],
                    "training_last_decision": training_meta[split_at - 1][
                        "decision_date"
                    ],
                    "training_last_information_date": max(
                        max(
                            training_meta[index]["endpoint_date"],
                            training_meta[index]["next_fill_date"],
                        )
                        for index in range(split_at)
                    ),
                }
                seed_config = replace(trainer_config, seed=seed)
                trainer = ReinforceTrainer(
                    StockSelectionPolicy(
                        config.training.convolution_mode,
                        config.strategy.number_stocks
                        if config.training.exposure_mode == "learned"
                        else None,
                    ),
                    seed_config,
                    normalizer=normalizer,
                )
                start_epoch = 0
                seed_records = [
                    item
                    for item in manifest.checkpoints
                    if int(item.get("seed", config.training.seed)) == seed
                ]
                epochs = sorted(int(item["epoch"]) for item in seed_records)
                if epochs and epochs != list(range(1, epochs[-1] + 1)):
                    raise ArtifactError(f"seed {seed} is missing or has duplicate epoch checkpoints")
                best_record = next(
                    (item for item in reversed(seed_records) if item.get("selected")),
                    None,
                )
                best_score = (
                    _calibration_score(
                        best_record["calibration"], config.training.risk_metric
                    )
                    if best_record is not None and "calibration" in best_record
                    else None
                )
                latest_record = (
                    max(seed_records, key=lambda item: item["epoch"])
                    if seed_records
                    else None
                )
                development_records = [
                    record for record in seed_records
                    if record.get("policy_value_risk") is not None
                    and math.isfinite(float(record["policy_value_risk"]))
                ]
                best_development_record = max(
                    development_records, key=lambda record: record["policy_value_risk"],
                    default=None,
                )
                best_value_risk = (
                    float(best_development_record["policy_value_risk"])
                    if best_development_record is not None else None
                )
                current_threshold = float(
                    (latest_record or {}).get(
                        "next_threshold_percent",
                        _initial_threshold_percent(config),
                    )
                )
                best_policy_risk = (
                    float(latest_record["best_policy_risk"])
                    if latest_record is not None
                    and latest_record.get("best_policy_risk") is not None
                    else None
                )
                threshold_epochs_since_high = int(
                    (latest_record or {}).get("threshold_epochs_since_high", 0)
                )
                if current_threshold != config.strategy.threshold_percent:
                    threshold_training = relabel_training_decisions(
                        training,
                        panel,
                        pseudo,
                        horizon_sessions=config.strategy.horizon_sessions,
                        threshold_percent=current_threshold,
                    )
                    strict_train = threshold_training[:split_at]
                    calibration = threshold_training[calibration_start:]
                else:
                    strict_train = training[:split_at]
                    calibration = training[calibration_start:]
                initial_threshold_event = {
                    "event": "threshold_initialized",
                    "seed": seed,
                    "epoch": start_epoch,
                    "threshold_percent": current_threshold,
                    "adaptive": config.training.adaptive_threshold_enabled,
                    "display": {
                        "threshold_percent": f"{current_threshold:.3f}",
                    },
                }
                append_event(run_dir, initial_threshold_event)
                print(
                    f"threshold: seed={seed} initial "
                    f"threshold_percent={current_threshold:.3f} "
                    f"adaptive={str(config.training.adaptive_threshold_enabled).lower()}",
                    flush=True,
                )
                if resume:
                    if seed_records:
                        checkpoint_record = max(
                            seed_records, key=lambda item: item["epoch"]
                        )
                        checkpoint_path = run_dir / str(checkpoint_record["path"])
                        if (
                            file_sha256(checkpoint_path)
                            != checkpoint_record["sha256"]
                        ):
                            raise ArtifactError("checkpoint manifest hash mismatch")
                        payload = _load_checkpoint(checkpoint_path)
                        if payload.get("config_hash") != config_hash:
                            raise ArtifactError(
                                "checkpoint config hash is incompatible"
                            )
                        checkpoint_withheld = payload.get("withheld_symbols")
                        if (
                            checkpoint_withheld is not None
                            and tuple(checkpoint_withheld) != withheld
                        ):
                            raise ArtifactError(
                                f"checkpoint withheld symbols are incompatible "
                                f"for seed {seed}"
                            )
                        if (
                            checkpoint_withheld is None
                            and seed != config.training.seed
                            and config.training.withheld_stock_fraction > 0.0
                        ):
                            raise ArtifactError(
                                "legacy checkpoint does not record per-seed "
                                "withheld symbols; start a new run"
                            )
                        trainer.load_checkpoint(payload)
                        random.setstate(payload["python_rng_state"])
                        np.random.set_state(payload["numpy_rng_state"])
                        torch.set_rng_state(payload["torch_rng_state"])
                        if torch.cuda.is_available():
                            torch.cuda.set_rng_state_all(
                                payload["cuda_rng_states"]
                            )
                        start_epoch = int(payload["epoch"])
                last_loss = None
                for epoch in range(start_epoch + 1, config.training.epochs + 1):
                    if epoch == start_epoch + 1:
                        print("training:", flush=True)
                        print(
                            _training_table_header(
                                epochs=config.training.epochs,
                                risk_metric=config.training.risk_metric,
                            ),
                            flush=True,
                        )
                    last_loss = trainer.train_episodes(
                        _episode_groups(strict_train)
                    )
                    calibration_metrics = trainer.evaluate_calibration(
                        _episode_groups(calibration),
                        minimum_selection_probability=(
                            config.strategy.minimum_selection_probability
                        ),
                    )
                    calibration_score = _calibration_score(
                        calibration_metrics, config.training.risk_metric
                    )
                    policy_metrics = progress_policy_backtest(
                        trainer,
                        panel,
                        config,
                        validation_execution_mask,
                        progress_decisions,
                    )
                    risk_key = f"{config.training.risk_metric}_ratio"
                    policy_risk = policy_metrics[risk_key]
                    basket_risk = benchmark_metrics[risk_key]
                    value_risk = _value_risk_score(
                        policy_metrics["terminal_account_value"],
                        policy_risk,
                        config.training.risk_metric,
                    )
                    new_best_value_risk = (
                        value_risk is not None
                        and math.isfinite(value_risk)
                        and (best_value_risk is None or value_risk > best_value_risk)
                    )
                    selected = math.isfinite(calibration_score[0]) and (
                        best_score is None or calibration_score > best_score
                    )
                    beat_basket = (
                        policy_risk is not None
                        and basket_risk is not None
                        and policy_risk > basket_risk
                    )
                    (
                        next_threshold,
                        best_policy_risk,
                        threshold_epochs_since_high,
                        new_high_risk,
                        threshold_reason,
                    ) = _adaptive_threshold_update(
                        current_threshold=current_threshold,
                        policy_risk=policy_risk,
                        basket_risk=basket_risk,
                        best_policy_risk=best_policy_risk,
                        epochs_since_high=threshold_epochs_since_high,
                        config=config,
                    )
                    checkpoint = trainer.checkpoint()
                    checkpoint.update(
                        {
                            "epoch": epoch,
                            "seed": seed,
                            "config_hash": config_hash,
                            "python_rng_state": random.getstate(),
                            "numpy_rng_state": np.random.get_state(),
                            "torch_rng_state": torch.get_rng_state(),
                            "cuda_rng_states": (
                                torch.cuda.get_rng_state_all()
                                if torch.cuda.is_available()
                                else []
                            ),
                            "scheduler_state_dict": None,
                            "run_id": manifest.run_id,
                            "threshold_percent": current_threshold,
                            "fixed_withheld_symbols": list(fixed_withheld),
                            "withheld_symbols": list(withheld),
                        }
                    )
                    checkpoint_name = f"seed-{seed}-epoch-{epoch:05d}.pt"
                    atomic_torch_save(checkpoint, run_dir / "checkpoints" / checkpoint_name)
                    checkpoint_hash = file_sha256(run_dir / "checkpoints" / checkpoint_name)
                    checkpoint_record = {
                        "path": f"checkpoints/{checkpoint_name}",
                        "epoch": epoch,
                        "seed": seed,
                        "sha256": checkpoint_hash,
                        "selected": selected,
                        "checkpoint_policy": CHECKPOINT_POLICY,
                        "calibration": calibration_metrics,
                        "training_metrics": {
                            "loss": float(last_loss.loss),
                            "probability_bce": float(last_loss.probability_bce),
                            "policy_gradient": float(last_loss.policy_gradient),
                            "grad_norm": last_loss.grad_norm,
                            "relative_ranking_loss": float(
                                getattr(
                                    last_loss,
                                    "relative_ranking_loss",
                                    0.0,
                                )
                            ),
                            "exposure_policy_gradient": float(
                                getattr(
                                    last_loss,
                                    "exposure_policy_gradient",
                                    0.0,
                                )
                            ),
                            "stock_policy_gradient": float(
                                getattr(
                                    last_loss,
                                    "stock_policy_gradient",
                                    last_loss.policy_gradient,
                                )
                            ),
                            "exposure_entropy": float(
                                getattr(last_loss, "exposure_entropy", 0.0)
                            ),
                            "mean_exposure_slots": getattr(
                                last_loss, "mean_exposure_slots", 0.0
                            ),
                            "all_cash_action_fraction": (
                                getattr(
                                    last_loss, "all_cash_action_fraction", 0.0
                                )
                            ),
                            "exposure_action_counts": list(
                                getattr(
                                    last_loss,
                                    "exposure_action_counts",
                                    (),
                                )
                            ),
                            "exposure_head_gradient_norm": (
                                getattr(
                                    last_loss, "exposure_head_gradient_norm", 0.0
                                )
                            ),
                        },
                        "policy_value_risk": value_risk,
                        "policy_value_risk_method": (
                            SORTINO_SCORE_METHOD
                            if config.training.risk_metric == "sortino"
                            else "value_times_sharpe"
                        ),
                        "development_metrics": dict(policy_metrics),
                        "development_benchmark": dict(benchmark_metrics),
                        "threshold_percent": current_threshold,
                        "next_threshold_percent": next_threshold,
                        "best_policy_risk": best_policy_risk,
                        "threshold_epochs_since_high": threshold_epochs_since_high,
                        "fixed_withheld_symbols": list(fixed_withheld),
                        "withheld_symbols": list(withheld),
                    }
                    if selected:
                        for record in seed_records:
                            record["selected"] = False
                        best_score = calibration_score
                        best_record = checkpoint_record
                    if new_best_value_risk:
                        best_value_risk = value_risk
                        best_development_record = checkpoint_record
                    manifest.checkpoints.append(checkpoint_record)
                    seed_records.append(checkpoint_record)
                    save_manifest(run_dir, manifest)
                    append_event(
                        run_dir,
                        {
                            "event": "checkpoint_saved",
                            "epoch": epoch,
                            "seed": seed,
                            "selected": selected,
                        },
                    )
                    append_event(
                        run_dir,
                        {
                            "event": "calibration_checkpoint",
                            "seed": seed,
                            "epoch": epoch,
                            "selected": selected,
                            **calibration_metrics,
                        },
                    )
                    progress = {
                        "event": "epoch_backtest",
                        "seed": seed,
                        "epoch": epoch,
                        "role": "development_validation",
                        "validation_year": validation_year,
                        "split_kind": split.split_kind,
                        "chronologically_unbiased": split.chronologically_unbiased,
                        "risk_free_rate": 0.0,
                        "policy": policy_metrics,
                        "equal_weight_benchmark": benchmark_metrics,
                        "display": _formatted_progress_metrics(
                            policy_metrics,
                            benchmark_metrics,
                            config.training.risk_metric,
                        ),
                        "beat_basket": beat_basket,
                        "new_high_risk": new_high_risk,
                        "new_best_value_risk": new_best_value_risk,
                        "new_best_calibration": selected,
                        "calibration_score": calibration_score[0] if math.isfinite(calibration_score[0]) else None,
                        "policy_value_risk": value_risk,
                        "threshold_percent": current_threshold,
                    }
                    append_event(run_dir, progress)
                    row = _training_table_row(
                        seed=seed,
                        epoch=epoch,
                        epochs=config.training.epochs,
                        policy_metrics=policy_metrics,
                        benchmark_metrics=benchmark_metrics,
                        beat_basket=beat_basket,
                        new_high_risk=new_high_risk,
                        new_best_value_risk=new_best_value_risk,
                        risk_metric=config.training.risk_metric,
                        calibration_value=calibration_score[0] if math.isfinite(calibration_score[0]) else None,
                        new_best_calibration=selected,
                    )
                    print(row, flush=True)
                    if (
                        policy_metrics["execution_data_unavailable"]
                        or benchmark_metrics["execution_data_unavailable"]
                    ):
                        print(
                            f"warning: seed={seed} epoch={epoch} unavailable fills "
                            f"(policy/basket)={progress['display']['unavailable_fills']}",
                            file=sys.stderr, flush=True,
                        )
                    if next_threshold != current_threshold:
                        threshold_event = {
                            "event": "threshold_changed",
                            "seed": seed,
                            "epoch": epoch,
                            "previous_threshold_percent": current_threshold,
                            "threshold_percent": next_threshold,
                            "reason": threshold_reason,
                            f"policy_{config.training.risk_metric}": policy_risk,
                            f"basket_{config.training.risk_metric}": basket_risk,
                            "epochs_since_high": threshold_epochs_since_high,
                            "display": {
                                "previous_threshold_percent": (
                                    f"{current_threshold:.3f}"
                                ),
                                "threshold_percent": f"{next_threshold:.3f}",
                            },
                        }
                        append_event(run_dir, threshold_event)
                        print(
                            f"threshold: seed={seed} epoch={epoch} "
                            f"threshold_percent={current_threshold:.3f}->"
                            f"{next_threshold:.3f} reason={threshold_reason}",
                            flush=True,
                        )
                        current_threshold = next_threshold
                        threshold_training = relabel_training_decisions(
                            training,
                            panel,
                            pseudo,
                            horizon_sessions=config.strategy.horizon_sessions,
                            threshold_percent=current_threshold,
                        )
                        strict_train = threshold_training[:split_at]
                        calibration = threshold_training[calibration_start:]
                if best_record is None:
                    reason = f"seed {seed} has no checkpoint with a finite calibration score"
                    seed_metrics[str(seed)] = {
                        "status": "skipped",
                        "reason": reason,
                        "fixed_withheld_symbols": list(fixed_withheld),
                        "withheld_symbols": list(withheld),
                    }
                    append_event(run_dir, {"event": "seed_skipped", "seed": seed, "reason": reason})
                    print(f"train: skipping {reason}", file=sys.stderr, flush=True)
                    continue
                selected_training = dict(best_record.get("training_metrics", {}))
                seed_metrics[str(seed)] = {
                    "selected_epoch": int(best_record["epoch"]),
                    "best_development_epoch": (
                        int(best_development_record["epoch"])
                        if best_development_record is not None else None
                    ),
                    "final_loss": float(selected_training.get(
                        "loss", 0.0
                    )),
                    "final_probability_bce": float(selected_training.get(
                        "probability_bce",
                        best_record["calibration"]["probability_bce"],
                    )),
                    "final_policy_gradient": float(selected_training.get(
                        "policy_gradient", 0.0
                    )),
                    "training_decisions": len(strict_train),
                    "calibration": best_record["calibration"],
                    "fixed_withheld_symbols": list(fixed_withheld),
                    "withheld_symbols": list(withheld),
                }
                history: dict[str, Any]
                development_history: dict[str, Any] | None = None
                if not (config.artifacts.seed_backtest_plot or config.artifacts.epoch_backtest_plots):
                    history = {
                        "status": "skipped",
                        "reason": "full-history backtesting disabled by artifact settings",
                    }
                    seed_metrics[str(seed)]["full_history"] = history
                    append_event(run_dir, {"event": "full_history_report", "seed": seed, **history})
                    print(f"full-history report skipped for seed={seed}: {history['reason']}", flush=True)
                    if seed == config.training.seed:
                        primary_loss = seed_metrics[str(seed)]
                    continue
                shared_inputs = None
                reports: dict[int, dict[str, Any]] = {}
                best_beat_bh_epoch: int | None = None
                best_train_score_epoch: int | None = None
                try:
                    if best_development_record is None:
                        raise MarketDataError(
                            f"seed {seed} has no checkpoint with a finite development score"
                        )
                    shared_inputs = prepare_full_history_inputs(panel, config)
                    calibration_epoch = int(best_record["epoch"])
                    development_epoch = int(best_development_record["epoch"])
                    split_overlay = (
                        panel.dates,
                        split_overlay_masks(
                            train_mask, validation_mask, training_feature_mask,
                            validation_feature_mask, config.strategy.lookback_sessions,
                        ),
                    )
                    ordered_records = sorted(
                        (record for record in seed_records if not record.get("pruned")),
                        key=lambda item: int(item["epoch"]),
                    )
                    progress_total = len(ordered_records) + 1
                    print(
                        _full_history_progress(seed, 0, progress_total, "preparing"),
                        end="\r",
                        flush=True,
                    )
                    for completed, record in enumerate(ordered_records, start=1):
                        epoch = int(record["epoch"])
                        checkpoint_path = run_dir / str(record["path"])
                        if file_sha256(checkpoint_path) != record["sha256"]:
                            raise ArtifactError(f"checkpoint hash mismatch for seed {seed} epoch {epoch}")
                        trainer.load_checkpoint(_load_checkpoint(checkpoint_path), inference_only=True)
                        report = report_full_history(
                            panel, config, trainer, run_dir, manifest.run_id,
                            seed, epoch, prepared_inputs=shared_inputs,
                            render_plot=config.artifacts.epoch_backtest_plots,
                            split_overlay=split_overlay,
                            target_threshold_percent=float(
                                record.get(
                                    "threshold_percent",
                                    _initial_threshold_percent(config),
                                )
                            ),
                        )
                        if report["status"] != "completed":
                            raise MarketDataError(
                                f"full-history report unavailable for epoch {epoch}: {report['reason']}"
                            )
                        reports[epoch] = report
                        epoch_record = next(
                            item
                            for item in seed_records
                            if int(item["epoch"]) == epoch
                        )
                        scenario_record = {
                            **epoch_record,
                            "best_development": epoch == development_epoch,
                        }
                        write_scenario_epoch_csv(
                            run_dir,
                            manifest.run_id,
                            seed,
                            report,
                            scenario_record,
                            config,
                            manifest.to_dict(),
                        )
                        write_scenario_decision_csv(
                            run_dir,
                            manifest.run_id,
                            seed,
                            report,
                            config,
                        )
                        write_scenario_epoch_plot(run_dir, report, config)
                        write_full_history_csv(
                            run_dir, manifest.run_id, seed, [report],
                            calibration_epoch, development_epoch, config=config,
                        )
                        print(
                            _full_history_progress(
                                seed,
                                completed,
                                progress_total,
                                f"backtested epoch {epoch}",
                            ),
                            end="\r",
                            flush=True,
                        )
                    history = reports[calibration_epoch]
                    development_history = reports[development_epoch]
                    write_scenario_overlays(
                        run_dir, reports, config, seed
                    )
                    best_beat_bh_epoch = max(
                        reports, key=lambda epoch: _best_beat_bh_key(epoch, reports[epoch])
                    )
                    best_beat_bh_value = reports[best_beat_bh_epoch]["beat_BH_pct"]
                    best_train_score_epoch = _best_train_score_epoch(reports)
                    combined_plot = (
                        run_dir / f"full-history-seed-{seed}-all-epochs.png"
                        if config.artifacts.seed_backtest_plot else None
                    )
                    print(
                        _full_history_progress(
                            seed,
                            len(ordered_records),
                            progress_total,
                            "creating plot" if config.artifacts.seed_backtest_plot
                            else "finalizing reports",
                        ),
                        end="\r",
                        flush=True,
                    )
                    combine_full_history_reports(
                        run_dir, history, reports[development_epoch], config, manifest.run_id,
                        seed, calibration_epoch, development_epoch,
                        split_overlay=split_overlay,
                        render_plot=config.artifacts.seed_backtest_plot,
                        plot_path=combined_plot,
                        other_reports=[
                            report for epoch, report in reports.items()
                            if epoch not in {calibration_epoch, development_epoch}
                        ],
                    )
                    if combined_plot is not None:
                        if history.get(
                            "plot_created", config.artifacts.epoch_backtest_plots is True
                        ):
                            history["combined_plot"] = combined_plot.name
                        else:
                            history["plot"] = combined_plot.name
                        if config.artifacts.epoch_backtest_plots is not True:
                            write_full_history_csv(
                                run_dir, manifest.run_id, seed, list(reports.values()),
                                calibration_epoch, development_epoch, config=config,
                                combined_plot=combined_plot,
                            )
                    if config.artifacts.epoch_backtest_plots == "score":
                        _prune_low_score_epochs(
                            run_dir, manifest, seed, ordered_records, reports,
                            config.artifacts.score_min_train_score,
                            protected={
                                calibration_epoch,
                                development_epoch,
                                best_beat_bh_epoch,
                                best_train_score_epoch,
                                max(int(item["epoch"]) for item in seed_records),
                            },
                        )
                    print(
                        _full_history_progress(
                            seed, progress_total, progress_total, "complete"
                        ),
                        flush=True,
                    )
                    seed_metrics[str(seed)]["best_beat_BH2_epoch"] = best_beat_bh_epoch
                    seed_metrics[str(seed)]["best_beat_BH2"] = best_beat_bh_value
                except (AccountingError, MarketDataError, OSError) as exc:
                    history = {"status": "unavailable", "reason": str(exc)}
                finally:
                    shared_inputs = None
                seed_metrics[str(seed)]["full_history"] = history
                append_event(run_dir, {"event": "full_history_report", "seed": seed, **history})
                if history["status"] == "completed":
                    assert development_history is not None
                    assert best_development_record is not None
                    assert best_beat_bh_epoch is not None
                    assert best_train_score_epoch is not None
                    summary = format_full_history_summary_table((
                        ("devel score", seed, int(best_development_record["epoch"]), development_history),
                        ("cali score", seed, int(best_record["epoch"]), history),
                        ("beat_BH2", seed, best_beat_bh_epoch, reports[best_beat_bh_epoch]),
                        (
                            "train_score", seed, best_train_score_epoch,
                            reports[best_train_score_epoch],
                        ),
                    ))
                    print("full-history exploratory:\n" + "\n".join(summary), flush=True)
                else:
                    print(
                        f"full-history report unavailable for seed={seed}: {history['reason']}",
                        file=sys.stderr, flush=True,
                    )
                if seed == config.training.seed:
                    primary_loss = seed_metrics[str(seed)]
            primary_seed_summary = seed_training_summary[config.training.seed]
            manifest.split.update({
                "train_sessions": int(train_mask.sum()),
                "validation_sessions": int(validation_mask.sum()),
                "holdout_sessions": int(holdout_mask.sum()),
                "training_decisions": primary_seed_summary["training_decisions"],
                "calibration_decisions": primary_seed_summary[
                    "calibration_decisions"
                ],
                "training_first_decision": primary_seed_summary[
                    "training_first_decision"
                ],
                "training_last_decision": primary_seed_summary[
                    "training_last_decision"
                ],
                "training_last_information_date": primary_seed_summary[
                    "training_last_information_date"
                ],
                "embargo_sessions": config.strategy.horizon_sessions,
            })
            final_losses = [
                item["final_loss"] for item in seed_metrics.values()
                if "final_loss" in item
            ]
            scenario_metrics = manifest.metrics.get("scenario")
            manifest.metrics = {
                **({"scenario": scenario_metrics} if scenario_metrics else {}),
                "seed_metrics": seed_metrics,
                "aggregate": {
                    "mean_final_loss": float(np.mean(final_losses)) if final_losses else None,
                    "median_final_loss": float(np.median(final_losses)) if final_losses else None,
                },
                "final_loss": (
                    float(primary_loss["final_loss"])
                    if primary_loss is not None
                    else None
                ),
                "final_probability_bce": (
                    float(primary_loss["final_probability_bce"])
                    if primary_loss is not None
                    else None
                ),
                "final_policy_gradient": (
                    float(primary_loss["final_policy_gradient"])
                    if primary_loss is not None
                    else None
                ),
                "training_decisions": primary_seed_summary["training_decisions"],
            }
            manifest.software_status = "completed"
            manifest.economic_assessment = "not_assessed"
            manifest.error = None
            save_manifest(run_dir, manifest)
            append_event(run_dir, {"event": "training_completed"})
            return {
                "run_id": manifest.run_id,
                "artifact_dir": str(run_dir),
                "metrics": manifest.metrics,
                "split": manifest.split,
            }
        except Exception as exc:
            manifest.software_status = "failed"
            manifest.error = f"{type(exc).__name__}: {exc}"
            save_manifest(run_dir, manifest)
            append_event(run_dir, {"event": "training_failed", "error": manifest.error})
            raise


def _best_train_score_epoch(reports: Mapping[int, Mapping[str, Any]]) -> int:
    return max(
        reports,
        key=lambda epoch: (
            float(reports[epoch]["train_score"]),
            float(reports[epoch]["traded"]["final_value"]),
            -epoch,
        ),
    )


def _prune_low_score_epochs(
    run_dir: Path,
    manifest: RunManifest,
    seed: int,
    records: Sequence[dict[str, Any]],
    reports: Mapping[int, Mapping[str, Any]],
    minimum_score: float,
    *,
    protected: set[int],
) -> list[int]:
    """Delete checkpoint and report files for unprotected epochs below the score cutoff."""
    pruned = []
    for record in records:
        epoch = int(record["epoch"])
        report = reports.get(epoch)
        if (
            report is None
            or epoch in protected
            or float(report["train_score"]) >= minimum_score
        ):
            continue
        for name in (record["path"], report["data"], report["plot"]):
            (run_dir / str(name)).unlink(missing_ok=True)
        record["pruned"] = True
        pruned.append(epoch)
    if pruned:
        save_manifest(run_dir, manifest)
        append_event(
            run_dir,
            {
                "event": "low_score_epochs_pruned",
                "seed": seed,
                "epochs": pruned,
                "minimum_train_score": minimum_score,
            },
        )
        print(
            f"pruned {len(pruned)} epoch(s) below train_score {minimum_score} "
            f"for seed={seed}",
            flush=True,
        )
    return pruned


def _latest_checkpoint(run_dir: Path) -> Path:
    paths = sorted((run_dir / "checkpoints").glob("epoch-*.pt"))
    if not paths:
        raise ArtifactError("running run has no compatible checkpoint")
    return paths[-1]


def _load_checkpoint(path: Path) -> dict[str, Any]:
    try:
        payload = torch.load(path, map_location="cpu", weights_only=False)
    except Exception as exc:
        raise ArtifactError(f"corrupt checkpoint {path}: {exc}") from exc
    if not isinstance(payload, dict):
        raise ArtifactError("checkpoint payload is not a mapping")
    return payload


def load_trainer_checkpoint(
    run_dir: str | Path,
    manifest: RunManifest,
    *,
    seed: int | None = None,
) -> tuple[ReinforceTrainer, dict[str, Any]]:
    from .config import config_from_dict

    if manifest.run_id != Path(run_dir).name:
        raise ArtifactError("manifest run ID does not match directory")
    if not manifest.checkpoints:
        raise ArtifactError("run has no checkpoints")
    config = config_from_dict(manifest.resolved_config)
    selected_seed = config.training.seed if seed is None else seed
    seed_result = manifest.metrics.get("seed_metrics", {}).get(str(selected_seed), {})
    if seed_result.get("status") == "skipped":
        raise ArtifactError(seed_result["reason"])
    trainer = ReinforceTrainer(
        StockSelectionPolicy(
            config.training.convolution_mode,
            config.strategy.number_stocks
            if config.training.exposure_mode == "learned"
            else None,
        ),
        TrainingConfig(
            learning_rate=config.training.learning_rate,
            probability_loss_weight=config.training.probability_loss_weight,
            relative_score_weight=config.training.relative_score_weight,
            l2_weight=config.training.l2_weight,
            gradient_clip_norm=config.training.gradient_clip_norm,
            batch_size=config.training.batch_size,
            discount_factor=config.training.discount_factor,
            baseline_rate=config.training.baseline_update_rate,
            minimum_selection_probability=config.strategy.minimum_selection_probability,
            number_stocks=config.strategy.number_stocks,
            seed=selected_seed,
            deterministic=config.training.deterministic,
            device="cpu" if config.training.device == "cpu" else "auto",
            initial_account_value=config.costs.initial_account_value,
            commission_bps=config.costs.commission_bps,
            slippage_bps=config.costs.slippage_bps,
            impact_bps=config.costs.impact_bps,
            convolution_mode=config.training.convolution_mode,
            risk_metric=config.training.risk_metric,
            risk_adjusted_objective_weight=(
                config.training.risk_adjusted_objective_weight
            ),
            exposure_mode=config.training.exposure_mode,
            exposure_entropy_weight=config.training.exposure_entropy_weight,
            exposure_policy_weight=config.training.exposure_policy_weight,
            exposure_inference_mode=config.training.exposure_inference_mode,
            exposure_minimum_probability=(
                config.training.exposure_minimum_probability
            ),
        ),
    )
    primary_records = [
        item
        for item in manifest.checkpoints
        if int(item.get("seed", config.training.seed)) == selected_seed
    ]
    if not primary_records:
        raise ArtifactError(f"run has no checkpoint for seed {selected_seed}")
    selected_records = [item for item in primary_records if item.get("selected")]
    checkpoint_record = max(
        selected_records or primary_records,
        key=lambda item: int(item["epoch"]),
    )
    checkpoint_path = Path(run_dir) / str(checkpoint_record["path"])
    if file_sha256(checkpoint_path) != checkpoint_record["sha256"]:
        raise ArtifactError("checkpoint hash mismatch")
    payload = _load_checkpoint(checkpoint_path)
    checkpoint_config = config_dict(config)
    for section, values in checkpoint_config.items():
        original = manifest.resolved_config.get(section, {})
        for key in set(values) - set(original):
            values.pop(key)
    if manifest.split.get("split_kind") is None:
        config_hash = sha256(
            json.dumps(checkpoint_config, sort_keys=True).encode("utf-8")
        ).hexdigest()
    else:
        compatibility_keys = (
            "split_mode",
            "split_kind",
            "data_start_year",
            "train_start_year",
            "train_end_year",
            "val_start_year",
            "val_end_year",
            "locked_start_year",
            "locked_end_year",
            "locked_holdout",
            "chronologically_unbiased",
            "validation_year",
            "validation_lookback_policy",
        )
        compatibility_split = {
            key: manifest.split[key]
            for key in compatibility_keys
        }
        config_hash = sha256(
            json.dumps(
                {"config": checkpoint_config, "split": compatibility_split},
                sort_keys=True,
            ).encode("utf-8")
        ).hexdigest()
    if payload.get("config_hash") != config_hash:
        raise ArtifactError("checkpoint config hash mismatch")
    trainer.load_checkpoint(payload, inference_only=True)
    return trainer, payload
