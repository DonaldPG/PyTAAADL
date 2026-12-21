from __future__ import annotations

import math

import pytest

from pytaaadl_rl.environment import (
    AccountingError,
    PortfolioState,
    mark_to_market,
    realized_reward,
    rebalance,
    run_monthly_backtest,
)
from pytaaadl_rl.baselines import no_trade
from pytaaadl_rl.selection import ProbabilityPrediction, select_probabilities
from pytaaadl_rl.data import panel_with_price_mode


def selection(symbols: tuple[str, ...], *, k: int = 2):
    probabilities = ProbabilityPrediction(
        {symbol: 0.8 for symbol in symbols}, model_version="fixture"
    )
    return select_probabilities(
        probabilities, list(symbols), number_stocks=k
    )


def test_whole_shares_cash_and_full_two_sided_transaction_cost() -> None:
    state = PortfolioState(
        cash=0.0, shares={"OLD": 10}, account_value=100.0
    )
    result = rebalance(
        state,
        selection(("BBB", "CCC")),
        {"OLD": 10.0, "BBB": 10.0, "CCC": 20.0},
        commission_bps=60.0,
        slippage_bps=30.0,
        impact_bps=10.0,
    )

    # V_pre=100, slot=50: 5 BBB and 2 CCC. Gross=100+50+40=190,
    # one-percent cost=1.90, so residual=100-90-1.90=8.10.
    assert result.state.shares == {"BBB": 5, "CCC": 2}
    assert result.gross_traded_notional == 190.0
    assert result.costs == pytest.approx(1.90)
    assert result.residual_cash == pytest.approx(8.10)
    assert result.account_value_after == pytest.approx(98.10)
    assert result.turnover == pytest.approx(1.90)
    assert result.order_quantities == {"BBB": 5, "CCC": 2, "OLD": -10}
    assert all(
        isinstance(quantity, int) and quantity >= 0
        for quantity in result.state.shares.values()
    )


def test_purchase_reduces_atomically_until_residual_cash_is_affordable() -> None:
    state = PortfolioState(cash=100.0, shares={}, account_value=100.0)
    result = rebalance(
        state,
        selection(("EXPENSIVE",), k=1),
        {"EXPENSIVE": 25.0},
        commission_bps=100.0,
        slippage_bps=0.0,
        impact_bps=0.0,
    )
    assert result.state.shares == {"EXPENSIVE": 3}
    assert result.costs == pytest.approx(0.75)
    assert result.residual_cash == pytest.approx(24.25)
    assert result.account_value_after == pytest.approx(99.25)


def test_large_rebalance_uses_scale_aware_conservation_tolerance() -> None:
    old_value = 70_748_642.4792028
    new_price = 57_884_677.85729599
    state = PortfolioState(cash=0.0, shares={"OLD": 1}, account_value=old_value)

    result = rebalance(
        state,
        selection(("NEW",), k=1),
        {"OLD": old_value, "NEW": new_price},
        commission_bps=10.0,
        slippage_bps=0.0,
        impact_bps=0.0,
    )

    assert result.account_value_after == pytest.approx(
        result.account_value_before - result.costs
    )
    assert result.state.shares == {"NEW": 1}


def test_unselected_holding_is_liquidated_and_all_cash_succeeds() -> None:
    state = PortfolioState(
        cash=5.0, shares={"OLD": 3}, account_value=35.0
    )
    no_names = select_probabilities(
        ProbabilityPrediction({"MISS": 0.1}, model_version="fixture"),
        ["MISS"],
        number_stocks=4,
    )
    result = rebalance(
        state,
        no_names,
        {"OLD": 10.0},
        commission_bps=10.0,
        slippage_bps=5.0,
    )
    assert result.status == "ALL_CASH"
    assert result.state.shares == {}
    assert result.order_quantities == {"OLD": -3}
    assert result.residual_cash == pytest.approx(34.955)
    assert result.account_value_after == pytest.approx(34.955)


def test_unpriced_holding_fails_without_forward_fill() -> None:
    state = PortfolioState(cash=0.0, shares={"OLD": 1}, account_value=10.0)
    with pytest.raises(AccountingError, match="INVALID_HOLDING_PRICE"):
        mark_to_market(state, {})


def test_missing_new_selection_cancels_all_orders_without_cost() -> None:
    state = PortfolioState(cash=90.0, shares={"OLD": 1}, account_value=100.0)
    chosen = selection(("NEW",), k=1)
    result = rebalance(state, chosen, {"OLD": 10.0})
    assert result.status == "EXECUTION_DATA_UNAVAILABLE"
    assert result.state == PortfolioState(cash=90.0, shares={"OLD": 1}, account_value=100.0)
    assert result.costs == 0.0
    assert result.order_quantities == {}


def test_fractional_shares_are_rejected() -> None:
    with pytest.raises(AccountingError, match="integer"):
        PortfolioState(cash=0.0, shares={"A": 1.5}, account_value=10.0)


def test_exact_reward_uses_next_pre_trade_value() -> None:
    assert realized_reward(100.0, 110.0) == math.log(1.1)


def test_inverse_price_drop_increases_portfolio_value(synthetic_panel) -> None:
    inverse = panel_with_price_mode(synthetic_panel, "inverse_daily_returns")
    symbol = "AAPL"
    column = inverse.symbols.index(symbol)
    session = 301
    raw_change = (
        synthetic_panel.adjusted_close[session + 1, column]
        / synthetic_panel.adjusted_close[session, column]
        - 1.0
    )
    assert raw_change < 0
    state = PortfolioState(
        cash=0.0,
        shares={symbol: 1},
        account_value=float(inverse.adjusted_close[session, column]),
    )

    next_value = mark_to_market(
        state, {symbol: float(inverse.adjusted_close[session + 1, column])}
    )

    assert next_value > state.account_value
    assert realized_reward(state.account_value, next_value) == pytest.approx(
        math.log(1.0 - raw_change)
    )


def test_monthly_backtest_resets_account_after_omitted_segment(
    synthetic_panel,
) -> None:
    permitted = [True] * len(synthetic_panel.dates)
    permitted[300] = False
    calls: list[object] = []

    def choose(decision_date, fill_date, eligible):
        calls.append(decision_date)
        return no_trade(
            eligible, 2, decision_date=decision_date, fill_date=fill_date
        )

    results = run_monthly_backtest(
        synthetic_panel,
        choose,
        initial_account_value=123.0,
        permitted_sessions=permitted,
        number_stocks=2,
    )
    assert calls
    assert all(result.account_value_before == 123.0 for result in results)
    assert all(result.status == "ALL_CASH" for result in results)
    boundary_results = [
        result
        for result in results
        if result.selection.decision_date < synthetic_panel.dates[300]
        and result.selection.fill_date > synthetic_panel.dates[300]
    ]
    assert not boundary_results
