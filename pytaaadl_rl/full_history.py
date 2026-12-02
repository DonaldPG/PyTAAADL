"""Exploratory full-history reporting for a selected training checkpoint."""

from __future__ import annotations

from dataclasses import replace
from datetime import date, datetime, timezone
import json
from pathlib import Path
import textwrap
from typing import Any, TypedDict

import numpy as np

from .artifacts import atomic_write_json
from .baselines import no_trade
from .config import ExperimentConfig, config_dict
from .data import MarketDataError, MarketPanel
from .environment import AccountingError, PortfolioState, mark_to_market, rebalance
from .evaluation import _predict_selection
from .features import build_monthly_decision, monthly_decision_indexes
from .training import ReinforceTrainer


def _eligible_symbols(
    panel: MarketPanel, decision_index: int, lookback: int, tolerance: float
) -> tuple[str, ...]:
    start = decision_index - ((lookback - 1) + 252)
    if start < 0:
        return ()
    history = panel.adjusted_close[start : decision_index + 1]
    valid = np.all(np.isfinite(history) & (history > 0), axis=0)
    repeated = np.isclose(
        history[1:], history[:-1], atol=0.0, rtol=tolerance, equal_nan=False
    )
    run = np.zeros(history.shape[1], dtype=int)
    unusable = np.zeros(history.shape[1], dtype=bool)
    for row in repeated:
        run = np.where(row, run + 1, 0)
        unusable |= run >= 5
    return tuple(
        symbol for symbol, usable in zip(panel.symbols, valid & ~unusable, strict=True)
        if usable
    )


class RiskMetrics(TypedDict):
    profit: float
    sharpe: float | None
    sortino: float
    average_drawdown: float


def _risk_metrics(values: np.ndarray) -> RiskMetrics:
    returns = values[1:] / values[:-1] - 1.0
    if not returns.size:
        raise MarketDataError("full-history metric requires at least two daily values")
    mean = float(returns.mean())
    std = float(returns.std(ddof=1)) if len(returns) > 1 else 0.0
    downside = returns[returns < 0]
    deviation = float(np.sqrt(np.mean(downside ** 2))) if downside.size else 0.0
    drawdown = values / np.maximum.accumulate(values) - 1.0
    return {
        "profit": float(values[-1] / values[0] - 1.0),
        "sharpe": float(mean / std * np.sqrt(252.0)) if std else None,
        "sortino": float(mean / deviation * np.sqrt(252.0)) if deviation else 0.0,
        "average_drawdown": float(drawdown.mean()),
    }


def _fractional_value(cash: float, shares: dict[str, float], prices: dict[str, float]) -> float:
    value = cash
    for symbol, quantity in shares.items():
        price = prices[symbol]
        if not np.isfinite(price) or price <= 0:
            raise AccountingError(f"INVALID_HOLDING_PRICE: {symbol}")
        value += quantity * price
    return value


def _rebalance_fractional_bh(
    cash: float, shares: dict[str, float], symbols: tuple[str, ...],
    prices: dict[str, float], cost_rate: float,
) -> tuple[float, dict[str, float]]:
    if not 0 <= cost_rate < 1:
        raise AccountingError("BH transaction cost rate must be below 100%")
    for symbol in symbols:
        if not np.isfinite(prices[symbol]) or prices[symbol] <= 0:
            raise MarketDataError(f"unavailable BH execution price: {symbol}")
    value = _fractional_value(cash, shares, prices)
    held = {symbol: quantity * prices[symbol] for symbol, quantity in shares.items()}
    if not symbols:
        return value - cost_rate * sum(held.values()), {}
    target = set(symbols)
    universe = sorted(set(held) | target)

    def transaction_cost(remaining: float) -> float:
        allocation = remaining / len(symbols)
        return cost_rate * sum(
            abs((allocation if symbol in target else 0.0) - held.get(symbol, 0.0))
            for symbol in universe
        )

    low, high = 0.0, value
    for _ in range(64):
        middle = (low + high) / 2.0
        if middle + transaction_cost(middle) > value:
            high = middle
        else:
            low = middle
    allocation = low / len(symbols)
    return 0.0, {symbol: allocation / prices[symbol] for symbol in symbols}


def _plot(
    path: Path, dates: list[date], traded: np.ndarray, bh: np.ndarray,
    config: ExperimentConfig, run_id: str, seed: int, epoch: int, score: float | None,
) -> None:
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    fig = Figure(figsize=(16, 11))
    FigureCanvasAgg(fig)
    ax = fig.add_axes((0.08, 0.44, 0.84, 0.48))
    plot_dates = np.asarray(dates, dtype="datetime64[D]")
    scale = 10_000.0 / config.costs.initial_account_value
    plot_bh = bh * scale
    plot_traded = traded * scale
    ax.plot(plot_dates, plot_bh, color="red", label="BH")
    ax.plot(plot_dates, plot_traded, color="black", label="Traded")
    ax.set_yscale("log")
    ax.set_ylim(7000, 1e10)
    ax.set_ylabel("Account value (normalized to $10,000)")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()
    score_label = f"{score:.1f}%" if score is not None else "unavailable"
    ax.set_title(
        f"Exploratory full-history backtest | run {run_id} | seed {seed} | epoch {epoch}"
        f" | beat_BH {score_label}"
    )
    if min(plot_traded.min(), plot_bh.min()) < 7000 or max(plot_traded.max(), plot_bh.max()) > 1e10:
        ax.text(0.99, 0.02, "Values outside fixed axis are clipped",
                transform=ax.transAxes, ha="right", fontsize=8)
    rows = []
    for years in (15, 10, 5, 3, 2, 1):
        periods = years * 252
        if len(traded) <= periods:
            rows.append([f"{years}y", "-", "-", "-", "-", "-", "-"])
            continue
        t = _risk_metrics(traded[-periods - 1 :])
        b = _risk_metrics(bh[-periods - 1 :])
        t_sharpe = f"{t['sharpe']:.2f}" if t["sharpe"] is not None else "-"
        b_sharpe = f"{b['sharpe']:.2f}" if b["sharpe"] is not None else "-"
        rows.append([
            f"{years}y",
            t_sharpe, f"{t['profit']:.1%}", f"{t['average_drawdown']:.1%}",
            b_sharpe, f"{b['profit']:.1%}", f"{b['average_drawdown']:.1%}",
        ])
    table_ax = fig.add_axes((0.08, 0.24, 0.84, 0.16))
    table_ax.axis("off")
    table_ax.table(
        cellText=rows,
        colLabels=["Period", "Traded Sharpe", "Traded profit", "Traded avg DD",
                   "BH Sharpe", "BH profit", "BH avg DD"],
        loc="center",
        cellLoc="center",
    )
    created = datetime.now(timezone.utc).isoformat(timespec="seconds")
    params = json.dumps(config_dict(config), sort_keys=True, ensure_ascii=True)
    fig.text(0.08, 0.20, f"Created (UTC): {created} | Parameters (JSON):", fontsize=7)
    fig.text(0.08, 0.185, textwrap.fill(params, width=170), fontsize=5, va="top")
    fig.savefig(path, dpi=150)


def report_full_history(
    panel: MarketPanel, config: ExperimentConfig, trainer: ReinforceTrainer,
    run_dir: Path, run_id: str, seed: int, epoch: int,
) -> dict[str, Any]:
    decisions = monthly_decision_indexes(panel)
    eligible_by_fill = {
        fill: (decision, _eligible_symbols(
            panel, decision, config.strategy.lookback_sessions,
            config.strategy.repeat_return_atol,
        ))
        for decision, fill in decisions
    }
    valid_fills = [fill for fill, (_, eligible) in eligible_by_fill.items() if len(eligible) >= 15]
    if not valid_fills:
        return {"status": "unavailable", "reason": "no month has 15 eligible stocks"}

    start = valid_fills[0]
    traded = PortfolioState(config.costs.initial_account_value, {}, config.costs.initial_account_value)
    bh_cash = config.costs.initial_account_value
    bh_shares: dict[str, float] = {}
    prior_turnover = 0.0
    dates = [panel.dates[start - 1]]
    traded_values = [config.costs.initial_account_value]
    bh_values = [config.costs.initial_account_value]
    months: list[dict[str, Any]] = []
    for index in range(start, len(panel.dates)):
        prices = dict(zip(panel.symbols, panel.adjusted_close[index], strict=True))
        if index in eligible_by_fill:
            decision_index, eligible = eligible_by_fill[index]
            decision_date = panel.dates[decision_index]
            fill_date = panel.dates[index]
            if len(eligible) >= 15:
                decision = build_monthly_decision(
                    panel, decision_index, config.strategy.lookback_sessions,
                    eligible_symbols=eligible,
                )
                state_at_fill = replace(traded, account_value=mark_to_market(traded, prices))
                selection = _predict_selection(
                    trainer, panel, config, decision_date, fill_date, eligible,
                    portfolio_state=state_at_fill, prior_turnover=prior_turnover,
                    prepared_decision=decision, universe_size=len(panel.symbols),
                )
            else:
                selection = no_trade(
                    (), config.strategy.number_stocks,
                    decision_date=decision_date, fill_date=fill_date,
                )
            t_result = rebalance(
                traded, selection, prices,
                commission_bps=config.costs.commission_bps,
                slippage_bps=config.costs.slippage_bps,
                impact_bps=config.costs.impact_bps,
            )
            bh_cash, bh_shares = _rebalance_fractional_bh(
                bh_cash, bh_shares, eligible if len(eligible) >= 15 else (), prices,
                (config.costs.commission_bps + config.costs.slippage_bps
                 + config.costs.impact_bps) / 10000.0,
            )
            if t_result.status == "EXECUTION_DATA_UNAVAILABLE":
                raise MarketDataError(f"unavailable execution prices on {fill_date}")
            traded = t_result.state
            prior_turnover = t_result.turnover
            months.append({
                "decision_date": decision_date.isoformat(), "fill_date": fill_date.isoformat(),
                "bh_candidates": len(eligible), "bh_holdings": len(bh_shares),
                "traded_symbols": list(traded.shares),
                "start_index": len(dates) - 1,
            })
        dates.append(panel.dates[index])
        traded_values.append(mark_to_market(traded, prices))
        bh_values.append(_fractional_value(bh_cash, bh_shares, prices))
    if len(dates) < 2:
        return {"status": "unavailable", "reason": "fewer than two daily observations"}
    traded_array = np.asarray(traded_values)
    bh_array = np.asarray(bh_values)
    total_points = 0
    compared = 0
    for i, month in enumerate(months):
        begin = month.pop("start_index")
        end = months[i + 1]["start_index"] if i + 1 < len(months) else len(dates) - 1
        if end <= begin:
            month["comparison"] = None
            continue
        t = _risk_metrics(traded_array[begin : end + 1])
        b = _risk_metrics(bh_array[begin : end + 1])
        points = (
            int(t["profit"] > b["profit"])
            + int(t["sortino"] > b["sortino"])
            + int(t["average_drawdown"] > b["average_drawdown"])
        )
        total_points += points
        compared += 1
        month["comparison"] = {"traded": t, "bh": b, "points": points}
    score = 100.0 * total_points / (3 * compared) if compared else None
    result = {
        "status": "completed", "exploratory_full_history": True,
        "seed": seed, "selected_epoch": epoch,
        "dates": [value.isoformat() for value in dates],
        "traded_values": traded_values, "bh_values": bh_values,
        "traded": {**_risk_metrics(traded_array), "final_value": float(traded_array[-1])},
        "bh": {**_risk_metrics(bh_array), "final_value": float(bh_array[-1])},
        "beat_bh_points": total_points, "beat_bh_months": compared,
        "beat_bh_percent": score, "months": months,
    }
    stem = f"full-history-seed-{seed}-epoch-{epoch:05d}"
    _plot(
        run_dir / f"{stem}.png", dates, traded_array, bh_array,
        config, run_id, seed, epoch, score,
    )
    atomic_write_json(run_dir / f"{stem}.json", result)
    return {
        "status": "completed", "plot": f"{stem}.png", "data": f"{stem}.json",
        "traded": result["traded"], "bh": result["bh"], "beat_bh_percent": score,
    }
