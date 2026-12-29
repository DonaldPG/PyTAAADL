"""Policy, baseline, recommendation, and report evaluation surfaces."""

from __future__ import annotations

from dataclasses import replace
from datetime import date
from math import sqrt
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
import torch

from .artifacts import RunManifest, atomic_write_json, load_manifest
from .baselines import (
    eligible_universe_equal_weight,
    lexicographic_top_k,
    momentum_12_1,
    no_trade,
    random_top_k,
)
from .config import ExperimentConfig, config_from_dict
from .data import MarketDataError, MarketPanel, load_market_panel
from .environment import (
    PortfolioState,
    StepResult,
    mark_to_market,
    run_monthly_backtest,
)
from .experiments import (
    _split_masks,
    _legacy_manifest_split,
    build_training_decisions,
    choose_configured_withheld_symbols,
    load_trainer_checkpoint,
    resolve_year_split,
    split_feature_masks,
    validation_decision_mask,
    validation_history_skips,
)
from .features import (
    MonthlyDecision,
    build_monthly_decision,
    eligibility_at_decision,
    monthly_decision_indexes,
)
from .selection import (
    ProbabilityPrediction,
    Selection,
    select_exposure,
    select_probabilities,
)
from .splits import PseudoPricePanel, _segment_permission_array


def account_metrics(
    results: Sequence[StepResult], initial_account_value: float
) -> dict[str, Any]:
    if not results:
        raise MarketDataError("evaluation has no executable monthly decisions")
    values = np.asarray(
        [result.account_value_after for result in results], dtype=np.float64
    )
    rewards = np.asarray(
        [result.reward for result in results if result.reward is not None],
        dtype=np.float64,
    )
    terminal = float(values[-1])
    total_return = terminal / initial_account_value - 1.0
    drawdown = values / np.maximum.accumulate(
        np.concatenate(([initial_account_value], values))
    )[1:] - 1.0
    monthly = np.expm1(rewards)
    annualized_return = (
        (terminal / initial_account_value) ** (12.0 / max(1, len(values))) - 1.0
    )
    volatility = (
        float(monthly.std(ddof=1) * sqrt(12.0)) if monthly.size > 1 else 0.0
    )
    mean = float(monthly.mean()) if monthly.size else 0.0
    std = float(monthly.std(ddof=1)) if monthly.size > 1 else 0.0
    downside = monthly[monthly < 0]
    downside_deviation = (
        float(np.sqrt(np.mean(np.square(downside)))) if downside.size else 0.0
    )
    average_holdings = float(
        np.mean([len(result.state.shares) for result in results])
    )
    return {
        "decision_count": len(results),
        "terminal_account_value": terminal,
        "cumulative_return": float(total_return),
        "annualized_return": float(annualized_return),
        "annualized_volatility": volatility,
        "maximum_drawdown": float(drawdown.min()) if drawdown.size else 0.0,
        "sharpe_ratio": float(mean / std * sqrt(12.0)) if std else 0.0,
        "sortino_ratio": (
            float(mean * sqrt(12.0) / downside_deviation)
            if downside_deviation
            else 0.0
        ),
        "average_holdings": average_holdings,
        "average_turnover": float(np.mean([item.turnover for item in results])),
        "cumulative_costs": float(
            results[-1].state.cumulative_costs if results else 0.0
        ),
        "monthly_returns": monthly.tolist(),
        "all_cash_decisions": sum(
            result.status == "ALL_CASH" for result in results
        ),
        "partial_cash_decisions": sum(
            0 < result.selection.selected_count
            < result.selection.number_stocks
            for result in results
        ),
        "mean_exposure": float(
            np.mean(
                [
                    result.selection.selected_count
                    / result.selection.number_stocks
                    for result in results
                ]
            )
        ),
        "exposure_churn": float(
            np.mean(
                [
                    abs(
                        current.selection.selected_count
                        - previous.selection.selected_count
                    )
                    / current.selection.number_stocks
                    for previous, current in zip(
                        results, results[1:], strict=False
                    )
                ]
            )
            if len(results) > 1
            else 0.0
        ),
        "account_values": values.tolist(),
    }


def _panel_from_config(config: ExperimentConfig) -> MarketPanel:
    return load_market_panel(
        config.data.hdf5_path,
        key=config.data.hdf5_key,
        symbols_path=config.data.symbols_path,
    )


def _predict_selection(
    trainer: Any,
    panel: MarketPanel,
    config: ExperimentConfig,
    decision_date: date,
    fill_date: date,
    eligible_symbols: Sequence[str],
    *,
    permitted: np.ndarray | None = None,
    withheld: Sequence[str] = (),
    portfolio_state: PortfolioState | None = None,
    prior_turnover: float = 0.0,
    prepared_decision: MonthlyDecision | None = None,
    universe_size: int | None = None,
) -> Selection:
    try:
        decision_index = panel.dates.index(decision_date)
    except ValueError as exc:
        raise MarketDataError("decision date is not an HDF5 session") from exc
    decision = prepared_decision or build_monthly_decision(
        panel,
        decision_index,
        config.strategy.lookback_sessions,
        permitted_sessions=permitted,
        withheld_symbols=withheld,
        maximum_repeated_sessions_per_month=config.strategy.maximum_repeated_sessions_per_month,
        repeat_return_atol=config.strategy.repeat_return_atol,
    )
    requested_symbols = set(eligible_symbols)
    eligible_symbols = tuple(
        symbol for symbol in decision.eligible_symbols if symbol in requested_symbols
    )
    features = torch.from_numpy(decision.feature_tensor.astype(np.float32)).to(trainer.device)
    trainer.model.eval()
    with torch.no_grad():
        normalized = (
            trainer.normalizer.transform(features)
            if trainer.normalizer is not None
            else features
        )
        if portfolio_state is None:
            context = torch.tensor([1.0, 1.0, prior_turnover])
        else:
            denominator = max(
                portfolio_state.account_value, portfolio_state.cash, 1.0
            )
            context = torch.tensor(
                [
                    portfolio_state.cash / denominator,
                    len(eligible_symbols) / max(
                        1, len(panel.universe_symbols) if universe_size is None else universe_size
                    ),
                    prior_turnover,
                ],
                dtype=torch.float32,
            )
        logits = trainer.model.forward_logits(normalized, context.to(trainer.device))
        probabilities = logits.clamp(0.0, 1.0)
    raw_logits = {
        symbol: float(logit)
        for symbol, logit in zip(
            decision.eligible_symbols, logits.cpu().tolist(), strict=True
        )
    }
    prediction = ProbabilityPrediction(
        {
            symbol: float(probability)
            for symbol, probability in zip(
                decision.eligible_symbols, probabilities.cpu().tolist(), strict=True
            )
        },
        model_version=trainer.model.__class__.__name__,
        run_version="checkpoint",
        logits=raw_logits,
    )
    scoped = {
        symbol: value
        for symbol, value in prediction.probabilities.items()
        if symbol in requested_symbols
    }
    prediction = ProbabilityPrediction(
        scoped,
        model_version="StockSelectionPolicy",
        run_version="checkpoint",
        logits={symbol: raw_logits[symbol] for symbol in scoped},
    )
    if config.training.exposure_mode == "learned":
        exposure_logits = trainer.model.forward_exposure_logits(
            context.to(trainer.device)
        )
        supported_count = min(config.strategy.number_stocks, len(eligible_symbols))
        exposure_slots = int(
            torch.argmax(exposure_logits[: supported_count + 1]).item()
        )
        exposure_distribution = torch.softmax(
            exposure_logits[: supported_count + 1], dim=0
        )
        return select_exposure(
            prediction,
            eligible_symbols,
            exposure_slots=exposure_slots,
            number_stocks=config.strategy.number_stocks,
            decision_date=decision_date,
            fill_date=fill_date,
            exposure_probability=float(
                exposure_distribution[exposure_slots].detach().cpu()
            ),
            exposure_entropy=float(
                (
                    -exposure_distribution
                    * torch.log(exposure_distribution)
                ).sum().detach().cpu()
            ),
        )
    return select_probabilities(
        prediction,
        eligible_symbols,
        minimum_selection_probability=config.strategy.minimum_selection_probability,
        number_stocks=config.strategy.number_stocks,
        decision_date=decision_date,
        fill_date=fill_date,
    )


def prepare_progress_backtests(
    panel: MarketPanel,
    config: ExperimentConfig,
    validation_mask: np.ndarray,
    holdout_mask: np.ndarray,
    *,
    feature_permitted: np.ndarray | None = None,
) -> tuple[dict[date, MonthlyDecision], dict[str, Any]]:
    """Prepare a fixed, inference-only comparison for the validation window."""
    if feature_permitted is None:
        feature_permitted = np.logical_not(holdout_mask)
    validation_mask = validation_decision_mask(
        panel,
        validation_mask,
        feature_permitted,
        config.strategy.lookback_sessions,
    )
    decisions: dict[date, MonthlyDecision] = {}
    eligible_basket: dict[date, tuple[str, ...]] = {}
    universe = set(panel.universe_symbols)
    for decision_index, _ in monthly_decision_indexes(panel, validation_mask):
        decision = build_monthly_decision(
            panel,
            decision_index,
            config.strategy.lookback_sessions,
            permitted_sessions=feature_permitted,
            maximum_repeated_sessions_per_month=config.strategy.maximum_repeated_sessions_per_month,
            repeat_return_atol=config.strategy.repeat_return_atol,
        )
        decisions[decision.decision_date] = decision
        current = decision.decision_date
        prior_month = (current.year - 1, 12) if current.month == 1 else (
            current.year, current.month - 1
        )
        exclusions = panel.repeated_price_month_exclusions(
            maximum_repeated_sessions=config.strategy.maximum_repeated_sessions_per_month,
            atol=config.strategy.repeat_return_atol,
            through_date=current,
            permitted_sessions=_segment_permission_array(
                len(panel.dates), feature_permitted, decision_index,
            ),
        )
        eligible_basket[current] = tuple(
            symbol for column, symbol in enumerate(panel.symbols)
            if symbol in universe
            and (*prior_month, symbol) not in exclusions
            and np.isfinite(panel.adjusted_close[decision_index, column])
            and panel.adjusted_close[decision_index, column] > 0
        )

    def choose_basket(decision_date: date, fill_date: date, eligible: tuple[str, ...]) -> Selection:
        return eligible_universe_equal_weight(
            eligible, decision_date=decision_date, fill_date=fill_date
        )

    common = dict(
        initial_account_value=config.costs.initial_account_value,
        number_stocks=config.strategy.number_stocks,
        commission_bps=config.costs.commission_bps,
        slippage_bps=config.costs.slippage_bps,
        impact_bps=config.costs.impact_bps,
        permitted_sessions=validation_mask,
        maximum_repeated_sessions_per_month=config.strategy.maximum_repeated_sessions_per_month,
        repeat_return_atol=config.strategy.repeat_return_atol,
        lookback_sessions=config.strategy.lookback_sessions,
    )
    basket_results = run_monthly_backtest(
        panel,
        choose_basket,
        eligibility_function=lambda index: eligible_basket[panel.dates[index]],
        **common,
    )
    metrics = _progress_metrics(
        basket_results, config.costs.initial_account_value
    )
    from .scenario_reporting import development_regime_metrics

    metrics["regime_metrics"] = development_regime_metrics(
        basket_results, config
    )
    return decisions, metrics


def _progress_metrics(results: Sequence[StepResult], initial_value: float) -> dict[str, Any]:
    if len(results) < 2:
        raise MarketDataError("progress backtest requires at least two monthly fills")
    values = np.asarray([item.account_value_after for item in results], dtype=np.float64)
    previous = np.concatenate(([initial_value], values[1:-1]))
    monthly_returns = values[1:] / previous - 1.0
    std = float(monthly_returns.std(ddof=1)) if len(monthly_returns) > 1 else 0.0
    downside = monthly_returns[monthly_returns < 0]
    downside_deviation = (
        float(np.sqrt(np.mean(np.square(downside)))) if downside.size else 0.0
    )
    all_values = np.concatenate(([initial_value], values))
    drawdown = all_values / np.maximum.accumulate(all_values) - 1.0
    return {
        "first_fill_date": results[0].selection.fill_date.isoformat(),
        "last_fill_date": results[-1].selection.fill_date.isoformat(),
        "terminal_account_value": float(values[-1]),
        "cumulative_return": float(values[-1] / initial_value - 1.0),
        "sharpe_ratio": (
            float(monthly_returns.mean() / std * sqrt(12.0)) if std else None
        ),
        "sortino_ratio": (
            float(monthly_returns.mean() * sqrt(12.0) / downside_deviation)
            if downside_deviation
            else None
        ),
        "maximum_drawdown": float(drawdown.min()),
        "average_drawdown": float(drawdown.mean()),
        "monthly_cvar_5": (
            float(
                np.sort(monthly_returns)[
                    : max(1, int(np.ceil(monthly_returns.size * 0.05)))
                ].mean()
            )
            if monthly_returns.size
            else None
        ),
        "negative_month_fraction": float(
            np.mean(monthly_returns < 0)
            if monthly_returns.size
            else 0.0
        ),
        "monthly_returns": monthly_returns.tolist(),
        "execution_data_unavailable": sum(
            item.status == "EXECUTION_DATA_UNAVAILABLE" for item in results
        ),
        "mean_exposure": float(
            np.mean(
                [
                    (
                        getattr(item.selection, "selected_count", 0)
                        / getattr(item.selection, "number_stocks", 1)
                    )
                    for item in results
                ]
            )
        ),
        "all_cash_decisions": sum(
            getattr(item.selection, "all_cash", False) for item in results
        ),
        "partial_cash_decisions": sum(
            0
            < getattr(item.selection, "selected_count", 0)
            < getattr(item.selection, "number_stocks", 0)
            for item in results
        ),
        "average_turnover": float(
            np.mean([getattr(item, "turnover", 0.0) for item in results])
        ),
        "cumulative_costs": float(
            getattr(getattr(results[-1], "state", None), "cumulative_costs", 0.0)
        ),
    }


def progress_policy_backtest(
    trainer: Any,
    panel: MarketPanel,
    config: ExperimentConfig,
    validation_mask: np.ndarray,
    decisions: dict[date, MonthlyDecision],
) -> dict[str, Any]:
    def choose_state(
        decision_date: date, fill_date: date, eligible: tuple[str, ...],
        state: PortfolioState, turnover: float,
    ) -> Selection:
        return _predict_selection(
            trainer, panel, config, decision_date, fill_date, eligible,
            portfolio_state=state, prior_turnover=turnover,
            prepared_decision=decisions[decision_date],
        )

    results = run_monthly_backtest(
        panel,
        lambda *_args: _impossible_legacy_callback(),
        initial_account_value=config.costs.initial_account_value,
        number_stocks=config.strategy.number_stocks,
        commission_bps=config.costs.commission_bps,
        slippage_bps=config.costs.slippage_bps,
        impact_bps=config.costs.impact_bps,
        permitted_sessions=validation_mask,
        maximum_repeated_sessions_per_month=config.strategy.maximum_repeated_sessions_per_month,
        repeat_return_atol=config.strategy.repeat_return_atol,
        stateful_selection_function=choose_state,
        lookback_sessions=config.strategy.lookback_sessions,
        eligibility_function=lambda index: decisions[panel.dates[index]].eligible_symbols,
    )
    metrics = _progress_metrics(results, config.costs.initial_account_value)
    from .scenario_reporting import development_regime_metrics

    metrics["regime_metrics"] = development_regime_metrics(results, config)
    return metrics


def evaluate_run(
    artifact_root: str | Path,
    run_id: str,
    *,
    include_holdout: bool = False,
) -> dict[str, Any]:
    run_dir = Path(artifact_root).resolve() / run_id
    manifest = load_manifest(run_dir)
    if manifest.software_status != "completed":
        raise RuntimeError("evaluation requires a completed run")
    config = config_from_dict(manifest.resolved_config)
    seed_metrics = manifest.metrics.get("seed_metrics", {})
    primary_result = seed_metrics.get(str(config.training.seed), {})
    if primary_result.get("status") == "skipped":
        raise RuntimeError(
            f"cannot evaluate primary seed: {primary_result['reason']}"
        )
    if include_holdout:
        if not config.artifacts.holdout_approved:
            raise ValueError("holdout evaluation requires holdout_approved=true")
        if manifest.git_dirty:
            raise ValueError("dirty-source runs cannot evaluate the locked holdout")
        role = "holdout"
    else:
        role = "validation"
    panel = _panel_from_config(config)
    if manifest.split.get("split_kind") is None:
        split = _legacy_manifest_split(
            panel,
            config,
            validation_year=int(manifest.split["validation_year"]),
            locked_years=tuple(manifest.split["locked_holdout"]),
        )
    else:
        split = resolve_year_split(panel, config)
        if any(
            manifest.split.get(key) != value
            for key, value in split.compatibility_metadata().items()
        ):
            raise MarketDataError(
                "resolved split metadata does not match the loaded panel and config"
            )
    train_mask, validation_mask, holdout_mask = _split_masks(
        panel,
        split=split,
        horizon=config.strategy.horizon_sessions,
    )
    del train_mask
    _training_feature_mask, validation_feature_mask = split_feature_masks(
        panel, split
    )
    validation_execution_mask = validation_decision_mask(
        panel,
        validation_mask,
        validation_feature_mask,
        config.strategy.lookback_sessions,
    )
    permitted = holdout_mask if include_holdout else validation_execution_mask
    feature_permitted = (
        np.ones(len(panel.dates), dtype=bool)
        if include_holdout
        else validation_feature_mask
    )
    validation_skips = (
        validation_history_skips(
            panel,
            validation_mask,
            validation_feature_mask,
            config.strategy.lookback_sessions,
        )
        if not include_holdout
        else {"count": 0, "reasons": {}}
    )
    pseudo = panel.adjusted_close if include_holdout else PseudoPricePanel.from_market_panel(
        panel, feature_permitted
    ).prices
    per_seed: dict[str, dict[str, Any]] = {}
    primary_metrics: dict[str, Any] | None = None
    primary_payload: dict[str, Any] | None = None
    for seed in dict.fromkeys(config.training.seeds):
        if seed_metrics.get(str(seed), {}).get("status") == "skipped":
            continue
        trainer, payload = load_trainer_checkpoint(
            run_dir, manifest, seed=seed
        )

        def choose_state(
            decision_date: date,
            fill_date: date,
            eligible: tuple[str, ...],
            state: PortfolioState,
            turnover: float,
        ) -> Selection:
            return _predict_selection(
                trainer,
                panel,
                config,
                decision_date,
                fill_date,
                eligible,
                permitted=feature_permitted,
                portfolio_state=state,
                prior_turnover=turnover,
            )

        results = run_monthly_backtest(
            panel,
            lambda *_args: _impossible_legacy_callback(),
            initial_account_value=config.costs.initial_account_value,
            number_stocks=config.strategy.number_stocks,
            commission_bps=config.costs.commission_bps,
            slippage_bps=config.costs.slippage_bps,
            impact_bps=config.costs.impact_bps,
            permitted_sessions=permitted,
            active_prices=pseudo,
            maximum_repeated_sessions_per_month=config.strategy.maximum_repeated_sessions_per_month,
            repeat_return_atol=config.strategy.repeat_return_atol,
            stateful_selection_function=choose_state,
            lookback_sessions=config.strategy.lookback_sessions,
            eligibility_function=lambda index: eligibility_at_decision(
                panel,
                index,
                config.strategy.lookback_sessions,
                permitted_sessions=feature_permitted,
                maximum_repeated_sessions_per_month=(
                    config.strategy.maximum_repeated_sessions_per_month
                ),
                repeat_return_atol=config.strategy.repeat_return_atol,
            ),
        )
        metrics = account_metrics(results, config.costs.initial_account_value)
        per_seed[str(seed)] = {
            "metrics": metrics,
            "epoch": int(payload.get("epoch", 0)),
            "statuses": [result.status for result in results],
        }
        if seed == config.training.seed:
            primary_metrics = metrics
            primary_payload = payload
    assert primary_metrics is not None and primary_payload is not None
    terminal_values = [
        item["metrics"]["terminal_account_value"] for item in per_seed.values()
    ]
    output = {
        "role": role,
        "run_id": run_id,
        "split": {
            **split.metadata(),
            "validation_skipped_decisions": validation_skips,
        },
        "split_kind": split.split_kind,
        "chronologically_unbiased": split.chronologically_unbiased,
        "warning": (
            "NON-TEMPORAL DIAGNOSTIC: leave-year-out may train on dates after "
            "validation and is not a walk-forward or deployment-like estimate."
            if split.split_kind == "non_temporal_diagnostic"
            else None
        ),
        "epoch": int(primary_payload.get("epoch", 0)),
        "metrics": primary_metrics,
        "statuses": per_seed[str(config.training.seed)]["statuses"],
        "per_seed": per_seed,
        "aggregate": {
            "median_terminal_account_value": float(np.median(terminal_values)),
            "iqm_terminal_account_value": float(
                np.mean(
                    sorted(terminal_values)[
                        len(terminal_values) // 4 :
                        max(len(terminal_values) - len(terminal_values) // 4, len(terminal_values) // 4 + 1)
                    ]
                )
            ),
        },
    }
    atomic_write_json(run_dir / "metrics" / f"{role}.json", output)
    manifest.metrics[role] = output
    from .artifacts import save_manifest

    save_manifest(run_dir, manifest)
    return output


def _impossible_legacy_callback() -> Selection:
    raise RuntimeError("stateful selection callback was not used")


def recommend(
    artifact_root: str | Path,
    run_id: str,
    as_of: date,
    portfolio: PortfolioState,
    prior_turnover: float = 0.0,
) -> dict[str, Any]:
    run_dir = Path(artifact_root).resolve() / run_id
    manifest = load_manifest(run_dir)
    config = config_from_dict(manifest.resolved_config)
    panel = _panel_from_config(config)
    if as_of not in panel.dates:
        raise MarketDataError("as-of date must exactly equal an HDF5 trading session")
    information_date = manifest.split.get("training_last_information_date")
    if information_date is None:
        information_date = manifest.split.get("training_last_decision")
    if information_date is None:
        raise MarketDataError("run manifest has no training information date")
    trained_through = date.fromisoformat(information_date)
    if trained_through >= as_of:
        raise MarketDataError("model must have been trained strictly before as-of")
    trainer, _ = load_trainer_checkpoint(run_dir, manifest)
    decision_index = panel.dates.index(as_of)
    portfolio = replace(
        portfolio,
        account_value=mark_to_market(
            portfolio,
            {
                symbol: float(panel.adjusted_close[decision_index, column])
                for column, symbol in enumerate(panel.symbols)
            },
        ),
    )
    if decision_index + 1 >= len(panel.dates):
        raise MarketDataError("as-of date has no executable next-session fill")
    from .features import eligibility_at_decision

    eligible = eligibility_at_decision(
        panel,
        decision_index,
        config.strategy.lookback_sessions,
        maximum_repeated_sessions_per_month=config.strategy.maximum_repeated_sessions_per_month,
        repeat_return_atol=config.strategy.repeat_return_atol,
    )
    selection = _predict_selection(
        trainer,
        panel,
        config,
        as_of,
        panel.dates[decision_index + 1],
        eligible,
        portfolio_state=portfolio,
        prior_turnover=prior_turnover,
    )
    return {
        "run_id": run_id,
        "as_of": as_of.isoformat(),
        "fill_date": panel.dates[decision_index + 1].isoformat(),
        "status": selection.status,
        "symbols": list(selection.ordered_symbols),
        "probabilities": list(selection.probabilities),
        "number_stocks": selection.number_stocks,
        "cash_slots": selection.cash_slots,
        "cash_weight": selection.cash_weight,
        "model_trained_through": trained_through.isoformat(),
        "input_cash": portfolio.cash,
        "input_shares": dict(portfolio.shares),
        "prior_turnover": prior_turnover,
        "advisory": "Experimental research output, not investment advice.",
    }


def report_run(
    artifact_root: str | Path,
    run_id: str,
) -> dict[str, Any]:
    run_dir = Path(artifact_root).resolve() / run_id
    manifest = load_manifest(run_dir)
    split = dict(manifest.split)
    if split.get("split_kind") is None:
        config = config_from_dict(manifest.resolved_config)
        diagnostic = config.training.split_mode == "leave-year-out"
        split["split_kind"] = (
            "non_temporal_diagnostic"
            if diagnostic
            else "legacy_single_year_walk_forward"
        )
        split["chronologically_unbiased"] = not diagnostic
        split["validation_lookback_policy"] = "overlap"
        if diagnostic:
            split["warning"] = (
                "NON-TEMPORAL DIAGNOSTIC: leave-year-out may train on dates "
                "after validation and is not a walk-forward or deployment-like estimate."
            )
    report = {
        "schema_version": 1,
        "run_id": run_id,
        "software_status": manifest.software_status,
        "economic_assessment": manifest.economic_assessment,
        "limitation": manifest.limitation,
        "universe_label": manifest.universe_label,
        "split": split,
        "warning": split.get("warning"),
        "metrics": manifest.metrics,
        "checkpoints": manifest.checkpoints,
    }
    atomic_write_json(run_dir / "report.json", report)
    return report


BASELINES = (
    "lexicographic_top_k",
    "random_top_k",
    "momentum_12_1",
    "logistic_top_k",
    "eligible_universe",
    "no_trade",
)


def run_baseline(
    config: ExperimentConfig, baseline: str
) -> dict[str, Any]:
    if baseline not in BASELINES:
        raise ValueError(f"unknown baseline {baseline!r}; choose from {', '.join(BASELINES)}")
    panel = _panel_from_config(config)
    split = resolve_year_split(panel, config)
    train_mask, validation_mask, _holdout_mask = _split_masks(
        panel,
        split=split,
        horizon=config.strategy.horizon_sessions,
    )
    training_feature_mask, validation_feature_mask = split_feature_masks(
        panel, split
    )
    validation_execution_mask = validation_decision_mask(
        panel,
        validation_mask,
        validation_feature_mask,
        config.strategy.lookback_sessions,
    )
    withheld = choose_configured_withheld_symbols(
        panel, config, config.training.seed
    )
    logistic: dict[str, Any] | None = None
    if baseline == "logistic_top_k":
        # Fit on complete, deterministic flattened feature vectors. The feature
        # normalizer is deliberately absent: StandardScaler belongs to the model.
        from sklearn.linear_model import LogisticRegression
        from sklearn.preprocessing import StandardScaler

        pairs = monthly_decision_indexes(panel, train_mask)
        x_rows: list[np.ndarray] = []
        y_rows: list[float] = []
        label_by_date = {
            item.decision_date: item
            for item in __import__(
                "pytaaadl_rl.features", fromlist=["threshold_labels"]
            ).threshold_labels(
                panel,
                config.strategy.horizon_sessions,
                config.strategy.threshold_percent / 100.0,
                permitted_sessions=train_mask,
                maximum_repeated_sessions_per_month=config.strategy.maximum_repeated_sessions_per_month,
                repeat_return_atol=config.strategy.repeat_return_atol,
                symbols=tuple(set(panel.universe_symbols) - set(withheld)),
            )
        }
        for decision_index, _ in pairs:
            decision = build_monthly_decision(
                panel,
                decision_index,
                config.strategy.lookback_sessions,
                permitted_sessions=training_feature_mask,
                withheld_symbols=withheld,
                maximum_repeated_sessions_per_month=config.strategy.maximum_repeated_sessions_per_month,
                repeat_return_atol=config.strategy.repeat_return_atol,
            )
            label = label_by_date.get(decision.decision_date)
            if label is None:
                continue
            for row, symbol in enumerate(decision.eligible_symbols):
                target = label.labels.get(symbol)
                if target is not None:
                    x_rows.append(decision.feature_tensor[row].reshape(-1))
                    y_rows.append(target)
        if len(set(y_rows)) < 2:
            # A deterministic all-zero result remains a valid all-cash baseline.
            logistic = {"constant": float(y_rows[0]) if y_rows else 0.0}
        else:
            scaler = StandardScaler()
            x = scaler.fit_transform(np.asarray(x_rows))
            model = LogisticRegression(random_state=config.training.seed, max_iter=500)
            model.fit(x, y_rows)
            logistic = {"scaler": scaler, "model": model}

    def choose(decision_date: date, fill_date: date, eligible: tuple[str, ...]) -> Selection:
        if baseline == "lexicographic_top_k":
            return lexicographic_top_k(
                eligible,
                config.strategy.number_stocks,
                decision_date=decision_date,
                fill_date=fill_date,
            )
        if baseline == "random_top_k":
            return random_top_k(
                eligible,
                config.strategy.number_stocks,
                config.training.seed + decision_date.toordinal(),
                decision_date=decision_date,
                fill_date=fill_date,
            )
        if baseline == "momentum_12_1":
            return momentum_12_1(
                panel,
                panel.dates.index(decision_date),
                config.strategy.number_stocks,
                eligible,
            )
        if baseline == "eligible_universe":
            return eligible_universe_equal_weight(
                eligible, decision_date=decision_date, fill_date=fill_date
            )
        if baseline == "no_trade":
            return no_trade(
                eligible,
                config.strategy.number_stocks,
                decision_date=decision_date,
                fill_date=fill_date,
            )
        assert logistic is not None
        if "constant" in logistic:
            values = {symbol: float(logistic["constant"]) for symbol in eligible}
        else:
            decision_index = panel.dates.index(decision_date)
            monthly = build_monthly_decision(
                panel,
                decision_index,
                config.strategy.lookback_sessions,
                permitted_sessions=validation_feature_mask,
                maximum_repeated_sessions_per_month=config.strategy.maximum_repeated_sessions_per_month,
                repeat_return_atol=config.strategy.repeat_return_atol,
            )
            indexes = [monthly.eligible_symbols.index(s) for s in eligible]
            matrix = monthly.feature_tensor[indexes].reshape(len(indexes), -1)
            estimates = logistic["model"].predict_proba(
                logistic["scaler"].transform(matrix)
            )[:, 1]
            values = dict(zip(eligible, estimates.tolist(), strict=True))
        return select_probabilities(
            ProbabilityPrediction(values, model_version="logistic_top_k"),
            eligible,
            minimum_selection_probability=config.strategy.minimum_selection_probability,
            number_stocks=config.strategy.number_stocks,
            decision_date=decision_date,
            fill_date=fill_date,
        )

    validation_pseudo = PseudoPricePanel.from_market_panel(
        panel, validation_execution_mask
    ).prices
    results = run_monthly_backtest(
        panel,
        choose,
        initial_account_value=config.costs.initial_account_value,
        number_stocks=config.strategy.number_stocks,
        commission_bps=config.costs.commission_bps,
        slippage_bps=config.costs.slippage_bps,
        impact_bps=config.costs.impact_bps,
        permitted_sessions=validation_execution_mask,
        active_prices=validation_pseudo,
        maximum_repeated_sessions_per_month=config.strategy.maximum_repeated_sessions_per_month,
        repeat_return_atol=config.strategy.repeat_return_atol,
        lookback_sessions=config.strategy.lookback_sessions,
        eligibility_function=lambda index: eligibility_at_decision(
            panel,
            index,
            config.strategy.lookback_sessions,
            permitted_sessions=validation_feature_mask,
            maximum_repeated_sessions_per_month=(
                config.strategy.maximum_repeated_sessions_per_month
            ),
            repeat_return_atol=config.strategy.repeat_return_atol,
        ),
    )
    skips = validation_history_skips(
        panel,
        validation_mask,
        validation_feature_mask,
        config.strategy.lookback_sessions,
    )
    return {
        "baseline": baseline,
        "role": "validation",
        "validation_year": split.validation_year,
        "split": {
            **split.metadata(),
            "validation_skipped_decisions": skips,
        },
        "warning": (
            "NON-TEMPORAL DIAGNOSTIC: leave-year-out may train on dates after "
            "validation and is not a walk-forward or deployment-like estimate."
            if split.split_kind == "non_temporal_diagnostic"
            else None
        ),
        "training_decisions": int(train_mask.sum()),
        "metrics": account_metrics(results, config.costs.initial_account_value),
    }
