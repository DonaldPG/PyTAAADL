#!/usr/bin/env python3
"""Create three-way buy-and-hold/control/learned-exposure impact reports."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np


def _read_csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as source:
        return list(csv.DictReader(source))


def _selected_metrics(
    run_dir: Path, seed: int, epoch: int
) -> tuple[dict[str, str], dict[str, Any]]:
    rows = _read_csv_rows(run_dir / "epoch-metrics.csv")
    row = next(
        (
            item
            for item in rows
            if int(item["seed"]) == seed and int(item["epoch"]) == epoch
        ),
        None,
    )
    if row is None:
        raise ValueError(f"missing seed/epoch {seed}/{epoch} in {run_dir}")
    history_path = run_dir / row["json_file"]
    with history_path.open(encoding="utf-8") as source:
        history = json.load(source)
    return row, history


def _risk_metrics(values: np.ndarray) -> dict[str, float]:
    values = np.asarray(values, dtype=float)
    if len(values) < 2 or values[0] <= 0:
        raise ValueError("value series must contain at least two positive initial values")
    daily_returns = values[1:] / values[:-1] - 1.0
    downside = daily_returns[daily_returns < 0]
    drawdown = values / np.maximum.accumulate(values) - 1.0
    sharpe = (
        float(daily_returns.mean() / daily_returns.std(ddof=1) * np.sqrt(252.0))
        if daily_returns.std(ddof=1) > 0
        else 0.0
    )
    downside_deviation = float(np.sqrt(np.mean(np.square(downside)))) if downside.size else 0.0
    sortino = (
        float(daily_returns.mean() * np.sqrt(252.0) / downside_deviation)
        if downside_deviation > 0
        else 0.0
    )
    years = max(len(values) / 252.0, 1.0 / 252.0)
    return {
        "terminal_value": float(values[-1]),
        "return": float(values[-1] / values[0] - 1.0),
        "cagr": float((values[-1] / values[0]) ** (1.0 / years) - 1.0),
        "max_drawdown": float(drawdown.min()),
        "average_drawdown": float(drawdown.mean()),
        "sharpe": sharpe,
        "sortino": sortino,
    }


def _float(row: dict[str, str], field: str) -> float | None:
    value = row.get(field, "")
    return float(value) if value else None


def _comparison_row(
    split_id: str,
    seed: int,
    epoch: int,
    control_row: dict[str, str],
    candidate_row: dict[str, str],
) -> dict[str, Any]:
    control_dd = _float(control_row, "validation_max_drawdown")
    candidate_dd = _float(candidate_row, "validation_max_drawdown")
    control_bear = _float(control_row, "bear_03_traded_return")
    candidate_bear = _float(candidate_row, "bear_03_traded_return")
    candidate_terminal = _float(candidate_row, "validation_terminal_value")
    control_terminal = _float(control_row, "validation_terminal_value")
    drawdown_improvement = (
        abs(control_dd) - abs(candidate_dd)
        if control_dd is not None and candidate_dd is not None
        else None
    )
    terminal_retention = (
        candidate_terminal / control_terminal
        if candidate_terminal is not None and control_terminal
        else None
    )
    drawdown_effect = (
        "improved"
        if drawdown_improvement is not None and drawdown_improvement > 0
        else "worse"
        if drawdown_improvement is not None and drawdown_improvement < 0
        else "unchanged"
    )
    terminal_effect = (
        "improved"
        if terminal_retention is not None and terminal_retention > 1.0
        else "worse"
        if terminal_retention is not None and terminal_retention < 1.0
        else "unchanged"
    )
    overall_effect = (
        drawdown_effect
        if drawdown_effect == terminal_effect
        else "mixed"
    )
    return {
        "split": split_id,
        "seed": seed,
        "epoch": epoch,
        "control_validation_terminal_value": control_terminal,
        "candidate_validation_terminal_value": candidate_terminal,
        "candidate_terminal_retention": terminal_retention,
        "control_validation_max_drawdown": control_dd,
        "candidate_validation_max_drawdown": candidate_dd,
        "max_drawdown_improvement": drawdown_improvement,
        "drawdown_effect": drawdown_effect,
        "terminal_value_effect": terminal_effect,
        "overall_effect": overall_effect,
        "control_mean_exposure": _float(control_row, "mean_exposure"),
        "candidate_mean_exposure": _float(candidate_row, "mean_exposure"),
        "control_partial_cash_decisions": _float(
            control_row, "partial_cash_decisions"
        ),
        "candidate_partial_cash_decisions": _float(
            candidate_row, "partial_cash_decisions"
        ),
        "control_average_turnover": _float(control_row, "average_turnover"),
        "candidate_average_turnover": _float(candidate_row, "average_turnover"),
        "control_cumulative_costs": _float(control_row, "cumulative_costs"),
        "candidate_cumulative_costs": _float(candidate_row, "cumulative_costs"),
        "control_bear_2022_return": control_bear,
        "candidate_bear_2022_return": candidate_bear,
        "bear_2022_loss_improvement": (
            1.0 - abs(candidate_bear) / abs(control_bear)
            if control_bear is not None
            and candidate_bear is not None
            and control_bear < 0
            else None
        ),
    }


def _write_plot(
    output: Path,
    split_id: str,
    seed: int,
    epoch: int,
    control_history: dict[str, Any],
    candidate_history: dict[str, Any],
) -> None:
    dates = np.asarray(control_history["dates"], dtype="datetime64[D]")
    if control_history["dates"] != candidate_history["dates"]:
        raise ValueError("control and candidate full-history dates differ")
    benchmark = np.asarray(control_history["bh_values"], dtype=float)
    control = np.asarray(control_history["traded_values"], dtype=float)
    candidate = np.asarray(candidate_history["traded_values"], dtype=float)
    if control_history["bh_values"] != candidate_history["bh_values"]:
        raise ValueError("control and candidate eligible-basket baselines differ")

    series = (
        ("Eligible-basket buy-and-hold", benchmark, "#666666"),
        ("Fixed-exposure traded policy", control, "#1f77b4"),
        ("Learned partial-cash policy", candidate, "#ff7f0e"),
    )
    figure, (value_axis, drawdown_axis, exposure_axis) = plt.subplots(
        3,
        1,
        figsize=(15, 11),
        sharex=True,
        gridspec_kw={"height_ratios": [3, 1.5, 1]},
    )
    for label, values, color in series:
        normalized = values / values[0]
        value_axis.plot(dates, normalized, label=label, color=color, linewidth=1.5)
        drawdown_axis.plot(
            dates,
            values / np.maximum.accumulate(values) - 1.0,
            label=label,
            color=color,
            linewidth=1.0,
        )
    value_axis.set_yscale("log")
    value_axis.set_ylabel("Normalized value (log)")
    value_axis.legend(loc="upper left")
    value_axis.grid(alpha=0.25)
    drawdown_axis.set_ylabel("Drawdown")
    drawdown_axis.set_ylim(-1.0, 0.02)
    drawdown_axis.grid(alpha=0.25)

    candidate_months = candidate_history.get("months", ())
    if candidate_months:
        fill_dates = np.asarray(
            [item["fill_date"] for item in candidate_months],
            dtype="datetime64[D]",
        )
        exposure_axis.plot(
            fill_dates,
            [float(item["desired_stock_weight"]) for item in candidate_months],
            label="Desired stock exposure",
            color="#ff7f0e",
            linewidth=1.2,
        )
        exposure_axis.plot(
            fill_dates,
            [float(item["actual_stock_weight"]) for item in candidate_months],
            label="Actual stock exposure",
            color="#2ca02c",
            linewidth=0.9,
            alpha=0.8,
        )
    exposure_axis.set_ylim(-0.02, 1.02)
    exposure_axis.set_ylabel("Stock weight")
    exposure_axis.set_xlabel("Date")
    exposure_axis.legend(loc="upper left")
    exposure_axis.grid(alpha=0.25)
    figure.suptitle(
        f"Learned partial-cash impact — split {split_id}, seed {seed}, epoch {epoch}\n"
        "Exploratory full history; buy-and-hold line is the eligible-basket baseline"
    )
    figure.tight_layout()
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=150)
    output.chmod(0o644)
    plt.close(figure)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--comparison-root",
        type=Path,
        default=Path("../pyTAAA_runs/learnable-exposure-comparison"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("../pyTAAA_runs/learnable-exposure-comparison/impact-analysis"),
    )
    args = parser.parse_args()
    args.comparison_root = args.comparison_root.resolve()
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=True)

    impact_rows: list[dict[str, Any]] = []
    for split_dir in sorted(args.comparison_root.glob("split-??")):
        summary_path = split_dir / "paired-comparison.json"
        if not summary_path.is_file():
            continue
        split_id = split_dir.name.removeprefix("split-")
        with summary_path.open(encoding="utf-8") as source:
            summary = json.load(source)
        seed = int(summary["selected_seed"])
        epoch = int(summary["selected_epoch"])
        control_dir = Path(summary["control_run"]).resolve()
        candidate_dir = Path(summary["candidate_run"]).resolve()
        control_row, control_history = _selected_metrics(
            control_dir, seed, epoch
        )
        candidate_row, candidate_history = _selected_metrics(
            candidate_dir, seed, epoch
        )
        plot_path = args.output / f"split-{split_id}-three-way-impact.png"
        _write_plot(
            plot_path,
            split_id,
            seed,
            epoch,
            control_history,
            candidate_history,
        )
        impact_rows.append(
            _comparison_row(
                split_id, seed, epoch, control_row, candidate_row
            )
        )

        portfolio_rows = []
        for label, values in (
            ("eligible_basket_buy_and_hold", control_history["bh_values"]),
            ("fixed_exposure_control", control_history["traded_values"]),
            ("learned_partial_cash", candidate_history["traded_values"]),
        ):
            portfolio_rows.append(
                {
                    "split": split_id,
                    "seed": seed,
                    "epoch": epoch,
                    "portfolio": label,
                    **_risk_metrics(np.asarray(values, dtype=float)),
                }
            )
        with (args.output / f"split-{split_id}-portfolio-stats.csv").open(
            "w", newline="", encoding="utf-8"
        ) as destination:
            writer = csv.DictWriter(
                destination, fieldnames=list(portfolio_rows[0])
            )
            writer.writeheader()
            writer.writerows(portfolio_rows)

    if not impact_rows:
        raise ValueError(f"no split comparison summaries in {args.comparison_root}")
    impact_path = args.output / "candidate-vs-control-impact.csv"
    with impact_path.open("w", newline="", encoding="utf-8") as destination:
        writer = csv.DictWriter(destination, fieldnames=list(impact_rows[0]))
        writer.writeheader()
        writer.writerows(impact_rows)
    print(json.dumps({
        "output": str(args.output),
        "plots": len(impact_rows),
        "impact_csv": str(impact_path),
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
