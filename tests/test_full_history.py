from __future__ import annotations

from dataclasses import replace
from datetime import date
import json

import numpy as np
import pandas as pd
import pytest
import torch

from pytaaadl_rl import full_history
from pytaaadl_rl.baselines import lexicographic_top_k
from pytaaadl_rl.config import load_config
from pytaaadl_rl.data import MarketPanel
from pytaaadl_rl.environment import AccountingError
from pytaaadl_rl.policy import StockSelectionPolicy
from pytaaadl_rl.training import ReinforceTrainer, TrainingConfig


@pytest.fixture
def history_panel(tmp_path):
    dates = tuple(value.date() for value in pd.bdate_range("2018-01-01", periods=700))
    symbols = tuple(f"S{index:02d}" for index in range(17))
    time = np.arange(len(dates))[:, None]
    rates = np.linspace(0.0001, 0.001, len(symbols))[None, :]
    prices = 20 * np.exp(time * rates)
    prices[300:305, :3] = prices[299, :3]
    return MarketPanel(
        dates=dates, symbols=symbols, adjusted_close=prices,
        source_path=tmp_path / "synthetic", data_hash="synthetic",
        configured_symbols=symbols[:4],
    )


def test_eligibility_requires_five_consecutive_returns_and_is_causal(history_panel):
    eligible = full_history._eligible_symbols
    assert len(eligible(history_panel, 303, 2, 1e-12)) == 17
    assert len(eligible(history_panel, 304, 2, 1e-12)) == 14
    assert len(eligible(history_panel, 560, 2, 1e-12)) == 17


def test_missing_price_excludes_future_decisions_but_not_earlier_holdings(history_panel):
    prices = history_panel.adjusted_close.copy()
    prices[305, 3] = np.nan
    panel = replace(history_panel, adjusted_close=prices)
    eligible = full_history._eligible_symbols

    assert "S03" in eligible(panel, 304, 2, 1e-12)
    assert "S03" not in eligible(panel, 305, 2, 1e-12)
    assert "S03" not in eligible(panel, 558, 2, 1e-12)
    assert "S03" in eligible(panel, 559, 2, 1e-12)
    with pytest.raises(AccountingError, match="INVALID_HOLDING_PRICE: S03"):
        full_history._fractional_value(0.0, {"S03": 1.0}, {"S03": np.nan})


def test_plot_normalizes_both_histories_without_changing_results(tmp_path, monkeypatch):
    from matplotlib.axes import Axes

    original_plot = Axes.plot
    original_text = Axes.text
    plotted = []
    labels = []

    def capture_plot(ax, *args, **kwargs):
        plotted.append((kwargs["label"], np.asarray(args[1]).copy()))
        return original_plot(ax, *args, **kwargs)

    def capture_text(ax, *args, **kwargs):
        labels.append(args[2])
        return original_text(ax, *args, **kwargs)

    monkeypatch.setattr(Axes, "plot", capture_plot)
    monkeypatch.setattr(Axes, "text", capture_text)
    config = load_config()
    config = replace(config, costs=replace(config.costs, initial_account_value=250_000))
    traded = np.array([250_000.0, 300_000.0])
    bh = np.array([250_000.0, 125_000.0])
    full_history._plot(
        tmp_path / "plot.png", [date(2020, 1, 1), date(2020, 1, 2)],
        traded, bh, config, "fixture", 0, 1, None,
    )
    assert plotted[0][0] == "BH"
    assert plotted[0][1] == pytest.approx([10_000, 5_000])
    assert plotted[1][0] == "Traded"
    assert plotted[1][1] == pytest.approx([10_000, 12_000])
    assert "Values outside fixed axis are clipped" in labels
    assert traded == pytest.approx([250_000, 300_000])
    assert bh == pytest.approx([250_000, 125_000])


def test_full_history_report_backtests_plots_and_scores(tmp_path, history_panel, monkeypatch):
    config = load_config()
    config = replace(
        config,
        strategy=replace(config.strategy, lookback_sessions=2, number_stocks=2),
        costs=replace(config.costs, commission_bps=0, slippage_bps=0, impact_bps=0),
    )
    seen = []

    def select(_trainer, panel, _config, decision_date, fill_date, eligible, **kwargs):
        assert kwargs["prepared_decision"].eligible_symbols == eligible
        assert kwargs["universe_size"] == len(panel.symbols)
        seen.append((decision_date, eligible))
        return lexicographic_top_k(
            eligible, 2, decision_date=decision_date, fill_date=fill_date
        )

    monkeypatch.setattr(full_history, "_predict_selection", select)
    result = full_history.report_full_history(
        history_panel, config, None, tmp_path, "fixture", 3, 7
    )
    assert result["status"] == "completed"
    assert (tmp_path / result["plot"]).read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
    report = json.loads((tmp_path / result["data"]).read_text())
    assert report["dates"][-1] == history_panel.dates[-1].isoformat()
    assert report["selected_epoch"] == 7
    assert report["traded_values"][0] == config.costs.initial_account_value
    assert any(len(symbols) == 17 for _, symbols in seen)
    cash_months = [month for month in report["months"] if month["bh_candidates"] < 15]
    assert cash_months
    assert all(month["bh_holdings"] == 0 and not month["traded_symbols"] for month in cash_months)
    assert any(month["bh_holdings"] == 17 for month in report["months"])
    points = sum(
        month["comparison"]["points"]
        for month in report["months"] if month["comparison"] is not None
    )
    assert report["beat_bh_points"] == points
    assert report["beat_bh_percent"] == pytest.approx(
        100 * points / (3 * report["beat_bh_months"])
    )
    assert result["traded"]["final_value"] == report["traded_values"][-1]
    assert result["bh"]["final_value"] == report["bh_values"][-1]


def test_monthly_risk_comparison_uses_zero_for_no_downside():
    metrics = full_history._risk_metrics(np.array([100.0, 110.0, 121.0]))
    assert metrics["profit"] == pytest.approx(0.21)
    assert metrics["sortino"] == 0.0
    assert metrics["average_drawdown"] == 0.0
    with_loss = full_history._risk_metrics(np.array([100.0, 110.0, 104.5]))
    assert with_loss["sortino"] == pytest.approx(0.5 * np.sqrt(252))
    assert with_loss["average_drawdown"] == pytest.approx(-0.05 / 3)
    assert full_history._risk_metrics(np.array([100.0, 100.0, 100.0]))["sharpe"] is None


def test_fractional_bh_is_equal_weighted_and_pays_costs():
    prices = {"A": 200.0, "B": 50.0, "C": 20.0}
    cash, shares = full_history._rebalance_fractional_bh(
        100.0, {}, ("A", "B"), prices, 0.01
    )
    assert cash == 0.0
    assert shares["A"] * prices["A"] == pytest.approx(shares["B"] * prices["B"])
    assert full_history._fractional_value(cash, shares, prices) == pytest.approx(100 / 1.01)
    before = full_history._fractional_value(cash, shares, prices)
    old_values = {symbol: quantity * prices[symbol] for symbol, quantity in shares.items()}
    cash, shares = full_history._rebalance_fractional_bh(
        cash, shares, ("A", "C"), prices, 0.01
    )
    new_values = {symbol: quantity * prices[symbol] for symbol, quantity in shares.items()}
    assert new_values["A"] == pytest.approx(new_values["C"])
    gross = sum(
        abs(new_values.get(symbol, 0.0) - old_values.get(symbol, 0.0))
        for symbol in prices
    )
    assert full_history._fractional_value(cash, shares, prices) == pytest.approx(before - 0.01 * gross)
    value = full_history._fractional_value(cash, shares, prices)
    cash, shares = full_history._rebalance_fractional_bh(cash, shares, (), prices, 0.01)
    assert not shares
    assert cash == pytest.approx(value * 0.99)
    with pytest.raises(AccountingError, match="below 100%"):
        full_history._rebalance_fractional_bh(cash, shares, ("A",), prices, 1.0)


def test_full_history_runs_actual_policy_inference(tmp_path, history_panel):
    time = np.arange(560)[:, None]
    rates = np.linspace(0.0001, 0.001, 17)[None, :]
    panel = replace(
        history_panel,
        dates=history_panel.dates[:560],
        adjusted_close=20 * np.exp(time * rates),
    )
    config = load_config()
    config = replace(
        config, strategy=replace(config.strategy, lookback_sessions=252, number_stocks=2)
    )
    trainer = ReinforceTrainer(StockSelectionPolicy(), TrainingConfig(device="cpu"))
    with torch.no_grad():
        for parameter in trainer.model.parameters():
            parameter.zero_()
        trainer.model.probability_head.bias.fill_(2.0)
    before = {name: value.clone() for name, value in trainer.model.state_dict().items()}
    result = full_history.report_full_history(panel, config, trainer, tmp_path, "fixture", 0, 3)
    report = json.loads((tmp_path / result["data"]).read_text())
    assert report["months"][0]["traded_symbols"] == ["S00", "S01"]
    assert all(
        torch.equal(before[name], value)
        for name, value in trainer.model.state_dict().items()
    )


def test_no_eligible_month_returns_explicit_status(tmp_path, synthetic_panel):
    result = full_history.report_full_history(
        synthetic_panel, load_config(), None, tmp_path, "fixture", 0, 1
    )
    assert result == {
        "status": "unavailable", "reason": "no month has 15 eligible stocks"
    }
