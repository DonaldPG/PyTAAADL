from __future__ import annotations

from dataclasses import replace
from datetime import date

import numpy as np
import torch

from pytaaadl_rl.experiments import (
    _episode_groups,
    _legacy_manifest_split,
    _split_masks,
)
from pytaaadl_rl.policy import SampledAction
from pytaaadl_rl.training import ReinforceTrainer, TrainingConfig, TrainingDecision
from pytaaadl_rl.policy import StockSelectionPolicy


def _decision(
    *,
    segment: int = 0,
    fill: dict[str, float],
    next_fill: dict[str, float],
) -> TrainingDecision:
    return TrainingDecision(
        stock_features=torch.zeros((2, 2, 9)),
        global_context=torch.zeros(3),
        labels=torch.tensor([1.0, 0.0]),
        label_mask=torch.ones(2, dtype=torch.bool),
        reward=999.0,
        symbols=("A", "B"),
        eligible_fraction=1.0,
        fill_date=date(2020, 1, 2),
        next_fill_date=date(2020, 2, 2),
        fill_prices=fill,
        next_fill_prices=next_fill,
        segment=segment,
    )


def test_training_reward_depends_on_sampled_portfolio(monkeypatch) -> None:
    decisions = (
        _decision(
            fill={"A": 10.0, "B": 10.0},
            next_fill={"A": 12.0, "B": 10.0},
        ),
        _decision(
            fill={"A": 10.0, "B": 10.0},
            next_fill={"A": 10.0, "B": 8.0},
        ),
    )
    choices = iter((0, 1))
    monkeypatch.setattr(
        "pytaaadl_rl.training.sample_plackett_luce",
        lambda probabilities, **kwargs: SampledAction(
            (next(choices),),
            (float(probabilities[next((iter((0,))), 0)].detach()),),
            probabilities[0] * 0.0,
        ),
    )
    trainer = ReinforceTrainer(
        StockSelectionPolicy(),
        TrainingConfig(
            seed=1,
            number_stocks=1,
            batch_size=2,
            minimum_selection_probability=0.0,
            commission_bps=0.0,
            slippage_bps=0.0,
        ),
    )

    result = trainer.train_episodes(((decisions[0],), (decisions[1],)))

    assert result.advantages[0] > 0
    assert result.advantages[1] < 0
    assert all(reward != 999.0 for reward in result.advantages.tolist())


def test_future_invalid_sample_is_not_held_or_pg_active(monkeypatch) -> None:
    decision = replace(
        _decision(
            fill={"A": 10.0, "B": 10.0},
            next_fill={"A": 12.0, "B": 10.0},
        ),
        reward_excluded_symbols=("A",),
    )
    monkeypatch.setattr(
        "pytaaadl_rl.training.sample_plackett_luce",
        lambda probabilities, **kwargs: SampledAction(
            (0,), (float(probabilities[0].detach()),), probabilities[0] * 0.0
        ),
    )
    executed: list[tuple[str, ...]] = []
    original = __import__("pytaaadl_rl.training", fromlist=["rebalance"]).rebalance

    def capture(state, selection, *args, **kwargs):
        executed.append(selection.ordered_symbols)
        return original(state, selection, *args, **kwargs)

    monkeypatch.setattr("pytaaadl_rl.training.rebalance", capture)
    trainer = ReinforceTrainer(
        StockSelectionPolicy(),
        TrainingConfig(
            seed=3,
            number_stocks=1,
            minimum_selection_probability=0.0,
            batch_size=1,
        ),
    )
    result = trainer.train_episodes(((decision,),))
    assert executed == [()]
    assert result.policy_gradient.item() == 0.0


def test_episode_groups_and_batch_chunks_preserve_segment_boundaries(
    monkeypatch,
) -> None:
    decisions = (
        _decision(
            segment=0,
            fill={"A": 10.0, "B": 10.0},
            next_fill={"A": 10.0, "B": 10.0},
        ),
        _decision(
            segment=0,
            fill={"A": 10.0, "B": 10.0},
            next_fill={"A": 10.0, "B": 10.0},
        ),
        _decision(
            segment=1,
            fill={"A": 10.0, "B": 10.0},
            next_fill={"A": 10.0, "B": 10.0},
        ),
    )
    episodes = _episode_groups(decisions)
    assert [len(episode) for episode in episodes] == [2, 1]
    trainer = ReinforceTrainer(
        StockSelectionPolicy(), TrainingConfig(batch_size=2, seed=0)
    )
    calls: list[list[int]] = []
    original = trainer._train_batch

    def counted(batch):
        calls.append([len(episode) for episode in batch])
        return original(batch)

    monkeypatch.setattr(trainer, "_train_batch", counted)
    trainer.train_episodes(episodes)
    assert calls == [[2], [1]]


def test_training_account_resets_between_pseudo_segments(monkeypatch) -> None:
    decision_one = _decision(
        segment=0,
        fill={"A": 10.0, "B": 10.0},
        next_fill={"A": 12.0, "B": 10.0},
    )
    decision_two = _decision(
        segment=1,
        fill={"A": 10.0, "B": 10.0},
        next_fill={"A": 12.0, "B": 10.0},
    )
    trainer = ReinforceTrainer(
        StockSelectionPolicy(),
        TrainingConfig(
            seed=2,
            number_stocks=1,
            minimum_selection_probability=0.0,
            initial_account_value=100.0,
        ),
    )
    initial_states: list[tuple[float, dict[str, int]]] = []
    original = __import__("pytaaadl_rl.training", fromlist=["rebalance"]).rebalance

    def capture(state, *args, **kwargs):
        initial_states.append((state.account_value, dict(state.shares)))
        return original(state, *args, **kwargs)

    monkeypatch.setattr("pytaaadl_rl.training.rebalance", capture)
    trainer.train_episodes(((decision_one,), (decision_two,)))
    assert [(value, shares) for value, shares in initial_states] == [
        (100.0, {}),
        (100.0, {}),
    ]


def test_walk_forward_train_mask_has_no_validation_or_future_data(
    synthetic_panel,
) -> None:
    train, validation, holdout = _split_masks(
        synthetic_panel,
        validation_year=2021,
        locked_years=(2022, 2023),
        horizon=21,
        split_mode="walk-forward",
    )
    first_validation = np.flatnonzero(validation)[0]
    assert validation.any()
    assert not train[first_validation:].any()
    assert not np.any(train & holdout)


def test_repeated_price_in_horizon_removes_training_symbol(
    synthetic_panel,
) -> None:
    from pytaaadl_rl.config import load_config
    from pytaaadl_rl.experiments import build_training_decisions
    from pytaaadl_rl.features import monthly_decision_indexes
    from pytaaadl_rl.splits import PseudoPricePanel

    panel = synthetic_panel
    decision_index, _ = next(
        pair for pair in monthly_decision_indexes(panel) if pair[0] >= 260
    )
    endpoint_month = panel.dates[decision_index + 2 + 21]
    matrix = panel.adjusted_close.copy()
    for column, rate in enumerate((0.001, 0.002, -0.001, 0.003)):
        matrix[:, column] = 100.0 * np.power(
            1.0 + rate, np.arange(len(panel.dates))
        )
    repeated_indexes = [
        index
        for index, value in enumerate(panel.dates)
        if (value.year, value.month) == (
            endpoint_month.year,
            endpoint_month.month,
        )
    ]
    column = panel.symbols.index("AAPL")
    matrix[repeated_indexes[1] : repeated_indexes[7], column] = matrix[
        repeated_indexes[0], column
    ]
    panel = replace(panel, adjusted_close=matrix)
    config = load_config()
    # Isolate to a ten-decision development slice with enough monthly history.
    permitted = np.zeros(len(panel.dates), dtype=bool)
    permitted[decision_index - 260 : decision_index + 80] = True
    decisions, meta = build_training_decisions(
        panel,
        replace(
            config,
            strategy=replace(
                config.strategy,
                lookback_sessions=2,
                horizon_sessions=21,
            ),
        ),
        pseudo=PseudoPricePanel.from_market_panel(panel, permitted),
        permitted=permitted,
        withheld=(),
    )
    target = next(
        decision
        for decision, row in zip(decisions, meta)
        if row["decision_date"] == panel.dates[decision_index].isoformat()
    )
    assert "AAPL" in target.symbols
    assert "AAPL" in target.reward_excluded_symbols
    assert not target.label_mask[target.symbols.index("AAPL")]


def test_pseudo_price_stays_invalid_after_interior_gap(synthetic_panel) -> None:
    from pytaaadl_rl.splits import PseudoPricePanel

    matrix = synthetic_panel.adjusted_close.copy()
    column = synthetic_panel.symbols.index("AAPL")
    matrix[10, column] = np.nan
    panel = replace(synthetic_panel, adjusted_close=matrix)
    pseudo = PseudoPricePanel.from_market_panel(panel)
    assert np.isfinite(pseudo.prices[9, column])
    assert np.isnan(pseudo.prices[10:, column]).all()


def test_repeat_cache_is_causal(synthetic_panel) -> None:
    matrix = synthetic_panel.adjusted_close.copy()
    column = synthetic_panel.symbols.index("AAPL")
    month_indexes = np.flatnonzero(
        np.asarray(
            [
                value.month == 3 and value.year == 2020
                for value in synthetic_panel.dates
            ]
        )
    )
    matrix[month_indexes[1] : month_indexes[7], column] = matrix[
        month_indexes[0], column
    ]
    panel = replace(synthetic_panel, adjusted_close=matrix)
    final = panel.repeated_price_month_exclusions()
    causal = panel.repeated_price_month_exclusions(
        through_date=panel.dates[month_indexes[0]]
    )
    assert (2020, 3, "AAPL") in final
    assert (2020, 3, "AAPL") not in causal


def test_logistic_baseline_labels_are_limited_to_development_training(
    synthetic_panel, monkeypatch
) -> None:
    from pytaaadl_rl import evaluation
    from pytaaadl_rl.config import load_config
    import pytaaadl_rl.features as feature_module

    config = load_config()
    config = replace(
        config,
        strategy=replace(
            config.strategy,
            lookback_sessions=2,
            horizon_sessions=5,
            number_stocks=1,
            minimum_selection_probability=-0.1,
        ),
    )
    monkeypatch.setattr(
        evaluation, "_panel_from_config", lambda _config: synthetic_panel
    )
    monkeypatch.setattr(
        evaluation,
        "resolve_year_split",
        lambda panel, cfg: _legacy_manifest_split(
            panel,
            cfg,
            validation_year=2021,
            locked_years=(2022, 2023),
        ),
    )
    observed: list[np.ndarray] = []
    original_labels = feature_module.threshold_labels

    def capture_labels(*args, **kwargs):
        observed.append(np.asarray(kwargs["permitted_sessions"], dtype=bool))
        return original_labels(*args, **kwargs)

    monkeypatch.setattr(feature_module, "threshold_labels", capture_labels)
    result = evaluation.run_baseline(config, "logistic_top_k")

    assert observed
    validation_dates = np.asarray(
        [value.year == 2021 for value in synthetic_panel.dates]
    )
    assert not np.any(observed[0] & validation_dates)
    assert result["role"] == "validation"
    assert result["validation_year"] == 2021


def test_environment_baseline_callback_uses_hard_history_eligibility(
    synthetic_panel,
) -> None:
    from pytaaadl_rl.environment import run_monthly_backtest
    from pytaaadl_rl.baselines import no_trade

    matrix = synthetic_panel.adjusted_close.copy()
    target = 400
    matrix[target - 10, synthetic_panel.symbols.index("AAPL")] = np.nan
    panel = replace(synthetic_panel, adjusted_close=matrix)
    observed: list[tuple[str, ...]] = []

    def choose(decision_date, fill_date, eligible):
        if decision_date == panel.dates[target]:
            observed.append(eligible)
        return no_trade(eligible, 2, decision_date=decision_date, fill_date=fill_date)

    run_monthly_backtest(
        panel,
        choose,
        number_stocks=2,
        lookback_sessions=2,
        initial_account_value=100.0,
    )
    assert not observed or "AAPL" not in observed[0]


def test_stateful_selection_receives_prior_known_account_state(
    synthetic_panel,
) -> None:
    from pytaaadl_rl.environment import (
        PortfolioState,
        run_monthly_backtest,
    )
    from pytaaadl_rl.selection import ProbabilityPrediction, select_probabilities

    seen: list[PortfolioState] = []

    def stateful(decision_date, fill_date, eligible, state, turnover):
        seen.append(state)
        prediction = ProbabilityPrediction(
            {symbol: 0.9 for symbol in eligible}, model_version="fixture"
        )
        return select_probabilities(
            prediction,
            eligible,
            number_stocks=1,
            decision_date=decision_date,
            fill_date=fill_date,
        )

    results = run_monthly_backtest(
        synthetic_panel,
        lambda *_: (_ for _ in ()).throw(AssertionError("legacy callback used")),
        number_stocks=1,
        lookback_sessions=2,
        initial_account_value=100_000.0,
        maximum_repeated_sessions_per_month=1000,
        stateful_selection_function=stateful,
    )
    assert len(results) >= 2
    assert len(seen) == len(results)
    assert seen[0] == PortfolioState(100_000.0, {}, 100_000.0)
    invested = next(i for i, result in enumerate(results) if result.state.shares)
    assert invested + 1 < len(seen)
    assert seen[invested + 1] == results[invested].state


def test_momentum_observes_common_eligible_tuple(synthetic_panel) -> None:
    from pytaaadl_rl.baselines import momentum_12_1

    decision_index = 400
    selection = momentum_12_1(
        synthetic_panel,
        decision_index,
        2,
        ("AAPL",),
    )
    assert set(selection.ordered_symbols) <= {"AAPL"}


def test_recommendation_forwards_portfolio_turnover(
    tmp_path, synthetic_panel, monkeypatch
) -> None:
    from pytaaadl_rl import evaluation
    from pytaaadl_rl.environment import PortfolioState
    from pytaaadl_rl.config import load_config

    config = load_config()
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    captured: list[float] = []
    fake = type("Manifest", (), {
        "software_status": "completed",
        "resolved_config": {
            "data": {"hdf5_path": "x", "symbols_path": "x", "hdf5_key": "SP500_Symbols"},
            "strategy": {
                "lookback_sessions": 2,
                "horizon_sessions": 21,
                "threshold_percent": 2.0,
                "minimum_selection_probability": 0.5,
                "number_stocks": 1,
                "weighting": "equal",
                "maximum_repeated_sessions_per_month": 5,
                "repeat_return_atol": 1e-12,
            },
            "costs": {
                "initial_account_value": 100000.0,
                "commission_bps": 10.0,
                "slippage_bps": 5.0,
                "impact_bps": 0.0,
                "fractional_shares": False,
            },
            "training": {
                "seed": 0, "seeds": [0], "device": "cpu", "validation_year": 0,
                "withheld_stock_fraction": 0.0, "epochs": 1, "batch_size": 1,
                "learning_rate": 0.0003, "probability_loss_weight": 1.0,
                "l2_weight": 0.00001, "discount_factor": 0.99,
                "baseline_update_rate": 0.01, "gradient_clip_norm": 5.0,
                "deterministic": True, "split_mode": "leave-year-out",
            },
            "artifacts": {"root": "x", "holdout_approved": False},
        },
        "split": {"training_last_information_date": "2020-01-01"},
    })()
    monkeypatch.setattr(evaluation, "load_manifest", lambda _: fake)
    monkeypatch.setattr(evaluation, "config_from_dict", lambda value: replace(config, training=replace(config.training, seeds=(0,), seed=0), strategy=replace(config.strategy, lookback_sessions=2, number_stocks=1)))
    monkeypatch.setattr(evaluation, "_panel_from_config", lambda _: synthetic_panel)
    monkeypatch.setattr(evaluation, "load_trainer_checkpoint", lambda *_: (object(), {}))
    def capture(*args, **kwargs):
        captured.append(kwargs["prior_turnover"])
        return __import__("pytaaadl_rl.baselines", fromlist=["no_trade"]).no_trade(
            args[5], 1, decision_date=args[3], fill_date=args[4]
        )
    monkeypatch.setattr(evaluation, "_predict_selection", capture)
    evaluation.recommend(
        tmp_path,
        "run",
        synthetic_panel.dates[400],
        PortfolioState(100.0, {}, 100.0),
        0.75,
    )
    assert captured == [0.75]
