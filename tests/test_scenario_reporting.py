from __future__ import annotations

import csv
from dataclasses import replace
from datetime import date
import json
import os
from pathlib import Path
import stat
from types import SimpleNamespace

import numpy as np
import pytest

from pytaaadl_rl.config import load_config
from pytaaadl_rl.full_history import calendar_period_metrics
from pytaaadl_rl.scenario_reporting import (
    compare_scenario_runs,
    development_regime_metrics,
    load_regime_windows,
    write_scenario_decision_csv,
    write_scenario_epoch_csv,
    write_scenario_epoch_plot,
    write_scenario_overlays,
)


@pytest.fixture
def scenario_report(tmp_path: Path) -> tuple[Path, dict[str, object], object]:
    regime_path = tmp_path / "regimes.json"
    regime_path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "bear": [["2020-01-01", "2020-01-31"]],
                "neutral": [["2020-02-01", "2020-02-29"]],
                "bull": [["2020-03-01", "2020-03-31"]],
            }
        ),
        encoding="utf-8",
    )
    base = load_config()
    config = replace(
        base,
        training=replace(base.training, exposure_mode="learned"),
        artifacts=replace(
            base.artifacts,
            regime_windows_path=regime_path,
            root=tmp_path,
        ),
    )
    dates = [
        "2020-01-01",
        "2020-01-15",
        "2020-01-31",
        "2020-02-15",
        "2020-03-01",
        "2020-03-15",
    ]
    months = [
        {
            "decision_date": "2019-12-30",
            "fill_date": "2020-01-15",
            "traded_symbols": [],
            "exposure_slots": 0,
            "cash_slots": 7,
            "desired_cash_weight": 1.0,
            "desired_stock_weight": 0.0,
            "actual_cash_weight": 1.0,
            "actual_stock_weight": 0.0,
            "previous_exposure_slots": 0,
            "exposure_change": 0,
            "turnover": 0.0,
            "costs": 0.0,
            "account_value_before": 100.0,
            "account_value_after": 100.0,
            "status": "ALL_CASH",
            "ineligible_count": 1,
        },
        {
            "decision_date": "2020-02-28",
            "fill_date": "2020-03-01",
            "traded_symbols": ["AAA", "BBB"],
            "exposure_slots": 2,
            "cash_slots": 5,
            "desired_cash_weight": 5 / 7,
            "desired_stock_weight": 2 / 7,
            "actual_cash_weight": 0.7,
            "actual_stock_weight": 0.3,
            "previous_exposure_slots": 0,
            "exposure_change": 2,
            "turnover": 0.3,
            "costs": 1.5,
            "account_value_before": 101.0,
            "account_value_after": 100.5,
            "status": "SELECTED",
            "ineligible_count": 0,
        },
    ]
    data = {
        "seed": 3,
        "selected_epoch": 4,
        "dates": dates,
        "traded_values": [100.0, 99.0, 98.0, 102.0, 110.0, 115.0],
        "bh_values": [100.0, 97.0, 96.0, 101.0, 104.0, 108.0],
        "traded": {
            "final_value": 115.0,
            "profit": 0.15,
            "max_drawdown": -0.02,
            "sharpe": 1.2,
            "sortino": 1.5,
        },
        "bh": {"final_value": 108.0},
        "months": months,
        "beat_bh_percent": 55.0,
        "beat_BH_pct": 60.0,
        "train_score": 0.5,
    }
    (tmp_path / "epoch.json").write_text(json.dumps(data), encoding="utf-8")
    report = {
        "status": "completed",
        "data": "epoch.json",
        "plot": "epoch.png",
        "traded": data["traded"],
        "bh": data["bh"],
        "beat_bh_percent": 55.0,
        "beat_BH_pct": 60.0,
        "train_score": 0.5,
    }
    return tmp_path, report, config


def test_regime_csv_and_plots_are_generated(
    scenario_report: tuple[Path, dict[str, object], object],
) -> None:
    run_dir, report, config = scenario_report
    checkpoint = {
        "config_hash": "abc",
        "selected": True,
        "best_development": True,
        "training_metrics": {
            "loss": 1.0,
            "policy_gradient": -0.2,
            "exposure_policy_gradient": -0.1,
            "stock_policy_gradient": -0.1,
            "exposure_entropy": 1.0,
            "mean_exposure_slots": 2.0,
            "all_cash_action_fraction": 0.5,
            "exposure_action_counts": [1, 0, 1, 0, 0, 0, 0, 0],
        },
        "calibration": {"terminal_account_value": 110.0},
        "development_metrics": {
            "terminal_account_value": 115.0,
            "mean_exposure": 1 / 7,
        },
    }
    manifest = {
        "git_commit": "def",
        "git_dirty": False,
        "split": {"base_commit": "abc"},
    }

    windows = load_regime_windows(config.artifacts.regime_windows_path)
    assert set(windows) == {"bear", "neutral", "bull"}
    write_scenario_epoch_csv(
        run_dir, "run-id", 3, report, checkpoint, config, manifest
    )
    write_scenario_decision_csv(run_dir, "run-id", 3, report, config)
    previous_umask = os.umask(0o077)
    try:
        write_scenario_epoch_plot(run_dir, report, config)
        write_scenario_overlays(run_dir, {4: report}, config, 3)
    finally:
        os.umask(previous_umask)

    with (run_dir / "epoch-metrics.csv").open(newline="", encoding="utf-8") as stream:
        row = next(csv.DictReader(stream))
    assert row["exposure_mode"] == "learned"
    assert row["bear_01_traded_return"] == ""
    assert row["exploratory_bear_01_traded_return"]
    assert row["base_commit"] == "abc"
    with (run_dir / "decision-metrics.csv").open(
        newline="", encoding="utf-8"
    ) as stream:
        decisions = list(csv.DictReader(stream))
    assert [item["regime"] for item in decisions] == ["bear", "bull"]
    assert (run_dir / "plots/scenario/seed-3-epoch-00004.png").is_file()
    assert (run_dir / "plots/scenario-overlays/seed-3-profit-overlay.png").is_file()
    assert (
        stat.S_IMODE(
            (run_dir / "plots/scenario/seed-3-epoch-00004.png").stat().st_mode
        )
        == 0o644
    )
    assert (
        stat.S_IMODE((run_dir / "plots").stat().st_mode)
        == 0o755
    )
    assert (
        run_dir
        / "plots/scenario-overlays/seed-3-consistency-overlay.png"
    ).is_file()
    assert (
        run_dir
        / "plots/scenario-overlays/seed-3-epoch-profit-consistency.png"
    ).is_file()


def test_development_regime_metrics_use_permitted_result_dates(
    scenario_report: tuple[Path, dict[str, object], object],
) -> None:
    _run_dir, _report, config = scenario_report
    results = [
        SimpleNamespace(
            selection=SimpleNamespace(
                fill_date=fill_date,
                selected_count=selected_count,
                number_stocks=7,
            ),
            account_value_before=before,
            account_value_after=after,
            reward=reward,
            costs=cost,
        )
        for fill_date, selected_count, before, after, reward, cost in (
            (date(2020, 1, 15), 0, 100.0, 99.0, -0.01, 0.0),
            (date(2020, 3, 1), 2, 99.0, 105.0, 0.04, 1.0),
        )
    ]

    metrics = development_regime_metrics(results, config)

    assert metrics["bear_01_traded_return"] == pytest.approx(-0.01)
    assert metrics["bear_01_mean_exposure"] == 0.0
    assert metrics["bull_01_traded_return"] == pytest.approx(6 / 99)


def test_calendar_period_metrics_calculate_daily_sharpe_and_sortino() -> None:
    dates = [
        date(2007, 1, 2),
        date(2007, 1, 3),
        date(2007, 1, 4),
        date(2008, 1, 2),
        date(2015, 1, 2),
    ]
    values = [100.0, 101.0, 100.0, 102.0, 110.0]

    sharpe, sortino = calendar_period_metrics(dates, np.asarray(values), 2007, 2008)
    returns = np.asarray([0.01, 100 / 101 - 1, 0.02])
    expected_sharpe = returns.mean() / returns.std(ddof=1) * np.sqrt(252.0)
    downside = returns[returns < 0]
    expected_sortino = (
        returns.mean()
        / np.sqrt(np.mean(np.square(downside)))
        * np.sqrt(252.0)
    )

    assert sharpe == pytest.approx(expected_sharpe)
    assert sortino == pytest.approx(expected_sortino)
    assert calendar_period_metrics(
        dates, np.asarray(values), 2021, 2022
    ) == (None, None)


def test_paired_scenario_comparison_separates_control_from_benchmark(
    tmp_path: Path,
    scenario_report: tuple[Path, dict[str, object], object],
) -> None:
    _source, report, candidate_config = scenario_report
    control_dir = tmp_path / "control"
    candidate_dir = tmp_path / "candidate"
    control_dir.mkdir()
    candidate_dir.mkdir()
    data = json.loads((Path(_source) / "epoch.json").read_text())
    for directory, config in (
        (control_dir, replace(
            candidate_config,
            training=replace(candidate_config.training, exposure_mode="fixed"),
        )),
        (candidate_dir, candidate_config),
    ):
        (directory / "epoch.json").write_text(json.dumps(data))
        checkpoint = {
            "training_metrics": {},
            "calibration": {},
            "development_metrics": {
                "terminal_account_value": 115.0,
                "cumulative_return": 0.15,
                "regime_metrics": {
                    "bear_01_traded_return": -0.1,
                    "neutral_01_traded_return": 0.02,
                    "bull_01_traded_return": 0.12,
                },
            },
        }
        write_scenario_epoch_csv(
            directory,
            f"{directory.name}-run",
            3,
            report,
            checkpoint,
            config,
            {"git_commit": "a", "git_dirty": False, "input_hashes": {}},
        )

    summary = compare_scenario_runs(
        control_dir, candidate_dir, tmp_path / "comparison"
    )

    with (tmp_path / "comparison/paired-comparison.csv").open(
        newline="", encoding="utf-8"
    ) as stream:
        row = next(csv.DictReader(stream))
    assert summary["paired_rows"] == 1
    assert row["control_run_id"] == "control-run"
    assert row["candidate_run_id"] == "candidate-run"
    assert "bear_01_control_return" in row
