"""External artifact reporting for the learnable-exposure scenario."""

from __future__ import annotations

import csv
from datetime import date
import io
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np

from .artifacts import (
    atomic_write_bytes,
    local_timestamp,
    make_output_directory,
    make_output_file_readable,
)
from .config import ExperimentConfig, config_dict
from .data import MarketDataError
from .full_history import HISTORICAL_PERIODS, calendar_period_metrics


REGIME_NAMES = ("bear", "neutral", "bull")


def load_regime_windows(path: str | Path) -> dict[str, tuple[tuple[str, date, date], ...]]:
    source = Path(path)
    try:
        payload = json.loads(source.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise MarketDataError(f"invalid regime window file {source}: {exc}") from exc
    if payload.get("schema_version") != 1:
        raise MarketDataError("regime window schema_version must be 1")
    windows: dict[str, tuple[tuple[str, date, date], ...]] = {}
    for regime in REGIME_NAMES:
        raw_windows = payload.get(regime)
        if not isinstance(raw_windows, list):
            raise MarketDataError(f"regime {regime} must contain a window list")
        parsed: list[tuple[str, date, date]] = []
        for index, raw in enumerate(raw_windows, start=1):
            if not isinstance(raw, list) or len(raw) != 2:
                raise MarketDataError(f"regime {regime} window {index} is invalid")
            try:
                start, end = (date.fromisoformat(str(item)) for item in raw)
            except ValueError as exc:
                raise MarketDataError(
                    f"regime {regime} window {index} has invalid dates"
                ) from exc
            if end < start:
                raise MarketDataError(
                    f"regime {regime} window {index} ends before it starts"
                )
            parsed.append((f"{regime}_{index:02d}", start, end))
        windows[regime] = tuple(parsed)
    return windows


def _write_csv_rows(
    path: Path,
    rows: Sequence[Mapping[str, Any]],
    key_fields: tuple[str, ...],
) -> None:
    if not rows:
        return
    fields = list(rows[0])
    existing: list[dict[str, str]] = []
    replacement_keys = {
        tuple(str(row[name]) for name in key_fields) for row in rows
    }
    if path.is_file():
        with path.open(newline="", encoding="utf-8") as stream:
            reader = csv.DictReader(stream)
            if reader.fieldnames != fields:
                raise MarketDataError(f"CSV schema does not match for {path.name}")
            existing = [
                row
                for row in reader
                if tuple(str(row[name]) for name in key_fields)
                not in replacement_keys
            ]
    output = io.StringIO(newline="")
    writer = csv.DictWriter(output, fieldnames=fields, extrasaction="raise")
    writer.writeheader()
    writer.writerows(existing + [dict(row) for row in rows])
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_bytes(path, output.getvalue().encode("utf-8"))


def _risk(values: np.ndarray) -> dict[str, float]:
    if values.size < 2 or not np.isfinite(values).all():
        return {}
    returns = values[1:] / values[:-1] - 1.0
    peaks = np.maximum.accumulate(values)
    drawdown = values / peaks - 1.0
    mean = float(returns.mean())
    std = float(returns.std(ddof=1)) if returns.size > 1 else 0.0
    downside = returns[returns < 0]
    downside_deviation = (
        float(np.sqrt(np.mean(np.square(downside))))
        if downside.size
        else 0.0
    )
    return {
        "return": float(values[-1] / values[0] - 1.0),
        "max_drawdown": float(drawdown.min()),
        "sharpe": float(mean / std * np.sqrt(252.0)) if std else 0.0,
        "sortino": (
            float(mean * np.sqrt(252.0) / downside_deviation)
            if downside_deviation
            else 0.0
        ),
    }


def _window_metrics(
    dates: Sequence[date],
    traded: np.ndarray,
    benchmark: np.ndarray,
    months: Sequence[Mapping[str, Any]],
    window_id: str,
    start: date,
    end: date,
) -> dict[str, Any]:
    indexes = [
        index for index, value in enumerate(dates) if start <= value <= end
    ]
    prefix = f"{window_id}_"
    if len(indexes) < 2:
        return {
            f"{prefix}decision_count": 0,
            f"{prefix}unavailable": True,
        }
    first, last = indexes[0], indexes[-1]
    traded_risk = _risk(traded[first : last + 1])
    benchmark_risk = _risk(benchmark[first : last + 1])
    matching_months = [
        month
        for month in months
        if start <= date.fromisoformat(str(month["fill_date"])) <= end
    ]
    return {
        f"{prefix}decision_count": len(matching_months),
        f"{prefix}traded_return": traded_risk["return"],
        f"{prefix}benchmark_return": benchmark_risk["return"],
        f"{prefix}control_return": "",
        f"{prefix}return_ratio": "",
        f"{prefix}traded_max_drawdown": traded_risk["max_drawdown"],
        f"{prefix}control_max_drawdown": benchmark_risk["max_drawdown"],
        f"{prefix}sharpe": traded_risk["sharpe"],
        f"{prefix}sortino": traded_risk["sortino"],
        f"{prefix}mean_exposure": (
            float(
                np.mean(
                    [
                        float(month["exposure_slots"])
                        / float(month["cash_slots"] + month["exposure_slots"])
                        for month in matching_months
                    ]
                )
            )
            if matching_months
            else ""
        ),
        f"{prefix}cumulative_costs": float(
            sum(float(month.get("costs", 0.0)) for month in matching_months)
        ),
        f"{prefix}unavailable": False,
    }


def _regime_for_date(
    value: date,
    windows: Mapping[str, Sequence[tuple[str, date, date]]],
) -> tuple[str, str] | tuple[str, None]:
    for regime in REGIME_NAMES:
        for window_id, start, end in windows[regime]:
            if start <= value <= end:
                return regime, window_id
    return "", None


def _config_fields(config: ExperimentConfig) -> dict[str, Any]:
    values = config_dict(config)
    flattened: dict[str, Any] = {}
    for section in ("strategy", "training", "artifacts"):
        for name, value in values[section].items():
            flattened[name] = value
    return flattened


def development_regime_metrics(
    results: Sequence[Any],
    config: ExperimentConfig,
) -> dict[str, Any]:
    """Calculate fixed-regime metrics from development validation only."""
    if config.artifacts.regime_windows_path is None:
        return {}
    windows = load_regime_windows(config.artifacts.regime_windows_path)
    metrics: dict[str, Any] = {}
    for regime in REGIME_NAMES:
        for window_id, start, end in windows[regime]:
            selected = [
                result
                for result in results
                if result.selection.fill_date is not None
                and start <= result.selection.fill_date <= end
            ]
            prefix = f"{window_id}_"
            if not selected:
                metrics[f"{prefix}decision_count"] = 0
                metrics[f"{prefix}unavailable"] = True
                continue
            initial = float(selected[0].account_value_before)
            values = np.asarray(
                [float(item.account_value_after) for item in selected]
            )
            returns = np.asarray(
                [float(item.reward) for item in selected]
                if all(item.reward is not None for item in selected)
                else values[1:] / values[:-1] - 1.0,
                dtype=float,
            )
            if all(item.reward is not None for item in selected):
                monthly = np.expm1(returns)
            else:
                monthly = returns
            downside = monthly[monthly < 0]
            downside_deviation = (
                float(np.sqrt(np.mean(np.square(downside))))
                if downside.size
                else 0.0
            )
            std = float(monthly.std(ddof=1)) if monthly.size > 1 else 0.0
            drawdown_values = np.concatenate(([initial], values))
            drawdown = (
                drawdown_values
                / np.maximum.accumulate(drawdown_values)
                - 1.0
            )
            exposure = np.mean(
                [
                    item.selection.selected_count / item.selection.number_stocks
                    for item in selected
                ]
            )
            mean = float(monthly.mean()) if monthly.size else 0.0
            metrics.update({
                f"{prefix}decision_count": len(selected),
                f"{prefix}traded_return": float(values[-1] / initial - 1.0),
                f"{prefix}traded_max_drawdown": float(drawdown.min()),
                f"{prefix}sharpe": (
                    float(mean / std * np.sqrt(12.0)) if std else 0.0
                ),
                f"{prefix}sortino": (
                    float(mean * np.sqrt(12.0) / downside_deviation)
                    if downside_deviation
                    else 0.0
                ),
                f"{prefix}mean_exposure": float(exposure),
                f"{prefix}cumulative_costs": float(
                    sum(float(item.costs) for item in selected)
                ),
                f"{prefix}unavailable": False,
            })
    return metrics


def write_scenario_epoch_csv(
    run_dir: Path,
    run_id: str,
    seed: int,
    report: Mapping[str, Any],
    checkpoint_record: Mapping[str, Any],
    config: ExperimentConfig,
    manifest: Mapping[str, Any],
) -> None:
    """Append one scenario-specific epoch row with fixed-regime metrics."""
    if config.artifacts.regime_windows_path is None:
        return
    data = json.loads((run_dir / str(report["data"])).read_text(encoding="utf-8"))
    dates = [date.fromisoformat(value) for value in data["dates"]]
    traded = np.asarray(data["traded_values"], dtype=float)
    benchmark = np.asarray(data["bh_values"], dtype=float)
    months = data.get("months", ())
    windows = load_regime_windows(config.artifacts.regime_windows_path)
    row: dict[str, Any] = {
        "scenario": "learnable-exposure",
        "branch": "experiment/learnable-exposure",
        "base_commit": str(
            manifest.get("split", {}).get(
                "base_commit",
                manifest.get("metrics", {})
                .get("scenario", {})
                .get("base_commit", manifest.get("git_commit", "")),
            )
        ),
        "run_commit": str(manifest.get("git_commit", "")),
        "run_id": run_id,
        "git_dirty": bool(manifest.get("git_dirty", True)),
        "config_sha256": str(checkpoint_record.get("config_hash", "")),
        "data_sha256": str(
            manifest.get("input_hashes", {}).get("hdf5", "")
        ),
        "json_file": str(report["data"]),
        "control_or_candidate": (
            "candidate"
            if config.training.exposure_mode == "learned"
            else "control"
        ),
        "datetime_local": local_timestamp(),
        "seed": seed,
        "epoch": int(data["selected_epoch"]),
        **_config_fields(config),
    }
    training = checkpoint_record.get("training_metrics", {})
    for field in (
        "loss",
        "policy_gradient",
        "probability_bce",
        "relative_ranking_loss",
        "l2",
        "grad_norm",
        "exposure_policy_gradient",
        "stock_policy_gradient",
        "exposure_entropy",
        "mean_exposure_slots",
        "all_cash_action_fraction",
        "exposure_head_gradient_norm",
    ):
        row[field] = training.get(field, "")
    counts = list(training.get("exposure_action_counts", ()))
    for level in range(config.strategy.number_stocks + 1):
        row[f"exposure_level_{level}"] = (
            counts[level] if level < len(counts) else ""
        )
    calibration = checkpoint_record.get("calibration", {})
    development = checkpoint_record.get("development_metrics", {})
    row.update({
        "calibration_terminal_value": calibration.get("terminal_account_value", ""),
        "calibration_return": calibration.get("portfolio_return", ""),
        "calibration_sharpe": calibration.get("sharpe_ratio", ""),
        "calibration_sortino": calibration.get("sortino_ratio", ""),
        "validation_terminal_value": development.get("terminal_account_value", data["traded"]["final_value"]),
        "validation_return": development.get("cumulative_return", data["traded"].get("profit", "")),
        "validation_sharpe": development.get("sharpe_ratio", data["traded"].get("sharpe", "")),
        "validation_sortino": development.get("sortino_ratio", data["traded"].get("sortino", "")),
        "validation_max_drawdown": development.get("maximum_drawdown", data["traded"].get("max_drawdown", "")),
        "validation_average_drawdown": development.get("average_drawdown", ""),
        "validation_monthly_cvar_5": development.get("monthly_cvar_5", ""),
        "validation_negative_month_fraction": development.get(
            "negative_month_fraction", ""
        ),
        "selection_coverage": calibration.get("selection_coverage", ""),
        "mean_exposure": development.get("mean_exposure", calibration.get("mean_exposure_slots", "")),
        "exposure_churn": development.get("exposure_churn", ""),
        "all_cash_decisions": development.get("all_cash_decisions", calibration.get("all_cash_decisions", "")),
        "partial_cash_decisions": development.get("partial_cash_decisions", calibration.get("partial_cash_decisions", "")),
        "average_holdings": development.get("average_holdings", ""),
        "average_turnover": development.get("average_turnover", development.get("average_turnover", "")),
        "cumulative_costs": development.get("cumulative_costs", sum(float(month.get("costs", 0.0)) for month in months)),
        "unavailable_fills": development.get("execution_data_unavailable", 0),
        "best_calibration": bool(checkpoint_record.get("selected", False)),
        "best_development": bool(checkpoint_record.get("best_development", False)),
    })
    for regime in REGIME_NAMES:
        for window_id, start, end in windows[regime]:
            exploratory = _window_metrics(
                dates, traded, benchmark, months, window_id, start, end
            )
            row.update({
                f"exploratory_{name}": value
                for name, value in exploratory.items()
            })
            for suffix in (
                "decision_count",
                "traded_return",
                "traded_max_drawdown",
                "sharpe",
                "sortino",
                "mean_exposure",
                "cumulative_costs",
                "unavailable",
            ):
                row.setdefault(f"{window_id}_{suffix}", "")
    row.update(dict(development.get("regime_metrics", {})))
    for label, start_year, end_year in HISTORICAL_PERIODS:
        for portfolio, values in (
            ("traded", traded),
            ("bh", benchmark),
        ):
            sharpe, sortino = calendar_period_metrics(
                dates, values, start_year, end_year
            )
            row[f"{portfolio}_sharpe_{label}"] = sharpe
            row[f"{portfolio}_sortino_{label}"] = sortino
    _write_csv_rows(
        run_dir / "epoch-metrics.csv",
        [row],
        ("run_id", "seed", "epoch"),
    )


def write_scenario_decision_csv(
    run_dir: Path,
    run_id: str,
    seed: int,
    report: Mapping[str, Any],
    config: ExperimentConfig,
) -> None:
    """Write one row per monthly full-history decision."""
    if config.artifacts.regime_windows_path is None:
        return
    windows = load_regime_windows(config.artifacts.regime_windows_path)
    data = json.loads((run_dir / str(report["data"])).read_text(encoding="utf-8"))
    rows: list[dict[str, Any]] = []
    for month in data.get("months", ()):
        fill_date = date.fromisoformat(str(month["fill_date"]))
        regime, window_id = _regime_for_date(fill_date, windows)
        rows.append({
            "run_id": run_id,
            "seed": seed,
            "epoch": int(data["selected_epoch"]),
            "decision_date": month["decision_date"],
            "fill_date": month["fill_date"],
            "segment": month.get("segment", ""),
            "regime": regime,
            "regime_window_id": window_id or "",
            "exposure_slots": month.get("exposure_slots", ""),
            "exposure_probability": month.get("exposure_probability", ""),
            "exposure_entropy": month.get("exposure_entropy", ""),
            "stock_count": len(month.get("traded_symbols", ())),
            "stock_symbols": "|".join(month.get("traded_symbols", ())),
            "cash_slots": month.get("cash_slots", ""),
            "desired_cash_weight": month.get("desired_cash_weight", ""),
            "desired_stock_weight": month.get("desired_stock_weight", ""),
            "actual_cash_weight": month.get("actual_cash_weight", ""),
            "actual_stock_weight": month.get("actual_stock_weight", ""),
            "previous_exposure_slots": month.get("previous_exposure_slots", ""),
            "exposure_change": month.get("exposure_change", ""),
            "turnover": month.get("turnover", ""),
            "gross_traded_notional": month.get("gross_traded_notional", ""),
            "costs": month.get("costs", ""),
            "account_value_before": month.get("account_value_before", ""),
            "account_value_after": month.get("account_value_after", ""),
            "ineligible_count": month.get("ineligible_count", ""),
            "unavailable_fill_count": 0 if month.get("status") != "EXECUTION_DATA_UNAVAILABLE" else 1,
            "status": month.get("status", ""),
            "inverse_cash_indicator": "",
        })
    for previous, current in zip(rows, rows[1:], strict=False):
        current_before = float(current["account_value_before"])
        previous_after = float(previous["account_value_after"])
        previous["reward"] = (
            float(np.log(current_before / previous_after))
            if current_before > 0 and previous_after > 0
            else ""
        )
    if rows:
        rows[-1]["reward"] = ""
    _write_csv_rows(
        run_dir / "decision-metrics.csv",
        rows,
        ("run_id", "seed", "epoch", "decision_date", "fill_date"),
    )


def _save_figure(path: Path) -> None:
    make_output_directory(path.parent)
    make_output_directory(path.parent.parent)
    plt.tight_layout()
    plt.savefig(path, dpi=120)
    make_output_file_readable(path)
    plt.close()


def _shade_regimes(
    axis: Any,
    windows: Mapping[str, Sequence[tuple[str, date, date]]],
) -> None:
    colors = {"bear": "#f4cccc", "neutral": "#fff2cc", "bull": "#d9ead3"}
    for regime in REGIME_NAMES:
        for window in windows[regime]:
            start, end = window[1], window[2]
            axis.axvspan(start, end, color=colors[regime], alpha=0.18)


def write_scenario_epoch_plot(
    run_dir: Path,
    report: Mapping[str, Any],
    config: ExperimentConfig,
) -> None:
    """Create a regime- and exposure-aware plot for one full-history epoch."""
    if config.artifacts.regime_windows_path is None:
        return
    windows = load_regime_windows(config.artifacts.regime_windows_path)
    data = json.loads((run_dir / str(report["data"])).read_text(encoding="utf-8"))
    dates = [date.fromisoformat(value) for value in data["dates"]]
    plot_dates = np.asarray(dates, dtype="datetime64[D]")
    months = data.get("months", ())
    figure, (account, cash, drawdown) = plt.subplots(
        3, 1, sharex=True, figsize=(12, 9), gridspec_kw={"height_ratios": [3, 1, 1]}
    )
    _shade_regimes(account, windows)
    traded = np.asarray(data["traded_values"], dtype=float)
    benchmark = np.asarray(data["bh_values"], dtype=float)
    account.plot(plot_dates, traded / traded[0], color="black", label="Traded")
    account.plot(
        plot_dates,
        benchmark / benchmark[0],
        color="red",
        label="Eligible basket",
    )
    account.set_yscale("log")
    account.set_ylabel("Normalized account")
    account.legend()
    if months:
        fill_dates = np.asarray(
            [date.fromisoformat(month["fill_date"]) for month in months],
            dtype="datetime64[D]",
        )
        cash.plot(
            fill_dates,
            [float(month.get("desired_cash_weight", 0.0)) for month in months],
            label="Desired cash",
        )
        cash.plot(
            fill_dates,
            [float(month.get("actual_cash_weight", 0.0)) for month in months],
            linestyle="--",
            label="Actual cash",
        )
    cash.set_ylim(0, 1)
    cash.set_ylabel("Cash weight")
    cash.legend()
    drawdown.plot(
        plot_dates,
        traded / np.maximum.accumulate(traded) - 1.0,
        color="#8b4513",
        label="Drawdown",
    )
    drawdown.set_ylabel("Drawdown")
    drawdown.xaxis.set_major_locator(mdates.YearLocator(2))
    drawdown.legend()
    figure.suptitle(
        f"Learnable exposure seed {data['seed']} epoch {data['selected_epoch']} "
        "(exploratory full history)"
    )
    destination = run_dir / "plots" / "scenario" / (
        f"seed-{data['seed']}-epoch-{int(data['selected_epoch']):05d}.png"
    )
    _save_figure(destination)


def write_scenario_overlays(
    run_dir: Path,
    reports: Mapping[int, Mapping[str, Any]],
    config: ExperimentConfig,
    seed: int,
) -> None:
    """Create all-epoch profit, regime consistency, and epoch scatter plots."""
    if config.artifacts.regime_windows_path is None or not reports:
        return
    windows = load_regime_windows(config.artifacts.regime_windows_path)
    loaded = [
        (
            epoch,
            json.loads((run_dir / str(report["data"])).read_text(encoding="utf-8")),
        )
        for epoch, report in sorted(reports.items())
    ]
    first = loaded[0][1]
    dates = [date.fromisoformat(value) for value in first["dates"]]
    plot_dates = np.asarray(dates, dtype="datetime64[D]")
    baseline = np.asarray(first["bh_values"], dtype=float)
    output = run_dir / "plots" / "scenario-overlays"
    figure, axis = plt.subplots(figsize=(12, 6))
    _shade_regimes(axis, windows)
    axis.plot(
        plot_dates,
        baseline / baseline[0],
        color="red",
        label="Eligible basket",
    )
    final_values = []
    for epoch, data in loaded:
        values = np.asarray(data["traded_values"], dtype=float)
        axis.plot(
            plot_dates,
            values / values[0],
            color="gray",
            linewidth=0.6,
            alpha=0.2,
        )
        final_values.append((float(values[-1]), epoch, values))
    _, best_epoch, best_values = max(final_values)
    axis.plot(
        plot_dates,
        best_values / best_values[0],
        color="black",
        linewidth=2.0,
        label=f"Highest terminal profit (epoch {best_epoch})",
    )
    axis.set_yscale("log")
    axis.legend()
    axis.set_title(f"Profit overlay seed {seed} (exploratory)")
    _save_figure(output / f"seed-{seed}-profit-overlay.png")

    figure, axes = plt.subplots(3, 1, figsize=(10, 10), sharex=False)
    for axis, regime in zip(axes, REGIME_NAMES, strict=True):
        plotted = False
        for window in windows[regime]:
            start, end = window[1], window[2]
            indexes = [
                index for index, value in enumerate(dates) if start <= value <= end
            ]
            if len(indexes) < 2:
                continue
            first_index, last_index = indexes[0], indexes[-1]
            selected_dates = np.asarray(
                dates[first_index : last_index + 1], dtype="datetime64[D]"
            )
            bench = baseline[first_index : last_index + 1]
            axis.plot(selected_dates, bench / bench[0], color="red", alpha=0.6)
            axis.plot(
                selected_dates,
                best_values[first_index : last_index + 1]
                / best_values[first_index],
                color="black",
                alpha=0.7,
            )
            plotted = True
        if plotted:
            axis.axhline(0.9, linestyle="--", color="orange")
        axis.set_title(regime.capitalize())
        axis.set_ylabel("Normalized return")
    figure.suptitle(
        f"Fixed-regime consistency seed {seed}; best profit epoch {best_epoch}"
    )
    _save_figure(output / f"seed-{seed}-consistency-overlay.png")

    points = []
    for epoch, data in loaded:
        values = np.asarray(data["traded_values"], dtype=float)
        regime_returns = []
        for regime in REGIME_NAMES:
            for window in windows[regime]:
                start, end = window[1], window[2]
                indexes = [
                    index for index, current in enumerate(dates)
                    if start <= current <= end
                ]
                if len(indexes) >= 2:
                    regime_returns.append(
                        values[indexes[-1]] / values[indexes[0]] - 1.0
                    )
        if regime_returns:
            points.append((min(regime_returns), float(values[-1]), epoch))
    if points:
        figure, axis = plt.subplots(figsize=(8, 6))
        axis.scatter(
            [point[0] for point in points],
            [point[1] for point in points],
            c=[point[2] for point in points],
        )
        for worst, terminal, epoch in points:
            axis.annotate(str(epoch), (worst, terminal))
        axis.set_xlabel("Worst fixed-regime return")
        axis.set_ylabel("Terminal traded value")
        axis.set_title(f"Profit/consistency epoch scatter seed {seed}")
        _save_figure(output / f"seed-{seed}-epoch-profit-consistency.png")


def compare_scenario_runs(
    control_run_dir: str | Path,
    candidate_run_dir: str | Path,
    output_dir: str | Path,
) -> dict[str, Any]:
    """Compare paired fixed-mode and learned-exposure epoch metrics."""
    control_root = Path(control_run_dir)
    candidate_root = Path(candidate_run_dir)
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)

    def read_rows(
        path: Path,
    ) -> dict[tuple[str, str, str, str, str, str], dict[str, str]]:
        if not path.is_file():
            raise MarketDataError(f"scenario metrics file missing: {path}")
        with path.open(newline="", encoding="utf-8") as stream:
            reader = csv.DictReader(stream)
            return {
                (
                    row["seed"],
                    row["epoch"],
                    row["train_start_year"],
                    row["train_end_year"],
                    row["val_start_year"],
                    row["val_end_year"],
                ): row
                for row in reader
            }

    control = read_rows(control_root / "epoch-metrics.csv")
    candidate = read_rows(candidate_root / "epoch-metrics.csv")
    shared = sorted(set(control) & set(candidate))
    if not shared:
        raise MarketDataError("control and candidate runs have no paired epoch rows")

    rows: list[dict[str, Any]] = []
    for key in shared:
        fixed = control[key]
        learned = candidate[key]
        if fixed["exposure_mode"] != "fixed" or learned["exposure_mode"] != "learned":
            raise MarketDataError("scenario comparison requires fixed and learned runs")
        control_terminal = float(fixed["validation_terminal_value"])
        candidate_terminal = float(learned["validation_terminal_value"])
        row: dict[str, Any] = {
            "seed": key[0],
            "epoch": key[1],
            "split": "-".join(key[2:]),
            "control_run_id": fixed["run_id"],
            "candidate_run_id": learned["run_id"],
            "control_json_file": fixed["json_file"],
            "candidate_json_file": learned["json_file"],
            "control_terminal_value": control_terminal,
            "candidate_terminal_value": candidate_terminal,
            "profit_retention": candidate_terminal / control_terminal,
        }
        bull_passes: list[bool] = []
        neutral_passes: list[bool] = []
        bear_passes: list[bool] = []
        for field in learned:
            if not field.endswith("_traded_return"):
                continue
            if not learned[field] or not fixed[field]:
                continue
            prefix = field[: -len("traded_return")]
            candidate_value = float(learned[field])
            control_value = float(fixed[field])
            candidate_factor = 1.0 + candidate_value
            control_factor = 1.0 + control_value
            retained = candidate_factor / control_factor
            row[f"{prefix}control_return"] = control_value
            row[f"{prefix}candidate_return"] = candidate_value
            row[f"{prefix}retention"] = retained
            if prefix.startswith("bull_"):
                bull_passes.append(retained >= 0.9)
            elif prefix.startswith("neutral_"):
                neutral_passes.append(retained >= 0.9)
            elif prefix.startswith("bear_"):
                if control_value < 0:
                    improvement = 1.0 - abs(candidate_value) / abs(control_value)
                    passes = improvement >= 0.2
                else:
                    improvement = candidate_value - control_value
                    passes = candidate_value >= control_value
                row[f"{prefix}loss_or_return_improvement"] = improvement
                bear_passes.append(passes)
        row["bull_guardrail_pass"] = all(bull_passes) if bull_passes else False
        row["neutral_guardrail_pass"] = all(neutral_passes) if neutral_passes else False
        row["bear_improvement_pass"] = all(bear_passes) if bear_passes else False
        row["passes_guardrails"] = (
            row["bull_guardrail_pass"]
            and row["neutral_guardrail_pass"]
            and row["bear_improvement_pass"]
        )
        rows.append(row)
    paired_path = destination / "paired-comparison.csv"
    _write_csv_rows(
        paired_path,
        rows,
        ("control_run_id", "candidate_run_id", "seed", "epoch", "split"),
    )
    passing = [row for row in rows if row["passes_guardrails"]]
    selected = max(
        passing or rows,
        key=lambda row: float(row["candidate_terminal_value"]),
    )
    summary = {
        "status": "completed",
        "control_run": str(control_root),
        "candidate_run": str(candidate_root),
        "paired_rows": len(rows),
        "guardrail_passing_rows": len(passing),
        "selected_seed": int(selected["seed"]),
        "selected_epoch": int(selected["epoch"]),
        "output_csv": str(paired_path),
        "economic_assessment": "inconclusive",
    }
    (destination / "paired-comparison.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    return summary
