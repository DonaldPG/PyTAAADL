from __future__ import annotations

from dataclasses import replace
from datetime import date, datetime
import csv
import json

import numpy as np
import pandas as pd
import pytest
import torch

from pytaaadl_rl import full_history
from pytaaadl_rl.baselines import lexicographic_top_k
from pytaaadl_rl.config import load_config
from pytaaadl_rl.data import MarketDataError, MarketPanel
from pytaaadl_rl.environment import AccountingError
from pytaaadl_rl.features import build_monthly_decision
from pytaaadl_rl.policy import StockSelectionPolicy
from pytaaadl_rl.splits import PseudoPricePanel
from pytaaadl_rl.training import ReinforceTrainer, TrainingConfig


@pytest.fixture
def history_panel(tmp_path):
    dates = tuple(value.date() for value in pd.bdate_range("2018-01-01", periods=700))
    symbols = tuple(f"S{index:02d}" for index in range(17))
    time = np.arange(len(dates))[:, None]
    rates = np.linspace(0.0001, 0.001, len(symbols))[None, :]
    prices = 20 * np.exp(time * rates)
    prices[296:302, :3] = prices[295, :3]
    return MarketPanel(
        dates=dates, symbols=symbols, adjusted_close=prices,
        source_path=tmp_path / "synthetic", data_hash="synthetic",
        configured_symbols=symbols[:4],
    )


def test_eligibility_excludes_more_than_five_repeats_and_is_causal(history_panel):
    eligible = full_history._eligible_symbols
    assert len(eligible(history_panel, 299, 2, 1e-12)) == 17
    assert len(eligible(history_panel, 300, 2, 1e-12)) == 17
    assert len(eligible(history_panel, 301, 2, 1e-12)) == 14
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
    assert any("Retrospective repaired marks (memory only)" in label for label in labels)
    assert traded == pytest.approx([250_000, 300_000])
    assert bh == pytest.approx([250_000, 125_000])


def test_plot_adds_full_date_dynamic_exposure_to_main_axis(tmp_path, monkeypatch):
    from matplotlib.axes import Axes

    original_plot = Axes.plot
    dynamic_lines = []

    def capture_plot(ax, *args, **kwargs):
        if kwargs.get("label", "").startswith("Dynamic exposure"):
            dynamic_lines.append((np.asarray(args[0]), np.asarray(args[1])))
        return original_plot(ax, *args, **kwargs)

    monkeypatch.setattr(Axes, "plot", capture_plot)
    dates = [date(2020, 1, 1), date(2020, 1, 2), date(2020, 1, 3)]
    full_history._plot(
        tmp_path / "plot.png",
        dates,
        np.asarray([100_000.0, 110_000.0, 120_000.0]),
        np.asarray([100_000.0, 105_000.0, 110_000.0]),
        load_config(),
        "fixture",
        85,
        72,
        50.0,
        dynamic_exposure_values=[100_000.0, None, 90_000.0],
        dynamic_exposure_label=(
            "Dynamic exposure (fit 2002-2018; exploratory full history)"
        ),
    )

    assert len(dynamic_lines) == 1
    plotted_dates, plotted_values = dynamic_lines[0]
    np.testing.assert_array_equal(
        plotted_dates, np.asarray(dates, dtype="datetime64[D]")
    )
    assert plotted_values[[0, 2]] == pytest.approx([10_000.0, 9_000.0])
    assert np.isnan(plotted_values[1])


def test_full_history_report_aligns_dynamic_exposure_dates(tmp_path, monkeypatch):
    panel = MarketPanel(
        dates=(date(2020, 1, 1), date(2020, 1, 2), date(2020, 1, 3)),
        symbols=("AAA",),
        adjusted_close=np.asarray([[10.0], [11.0], [12.0]]),
        source_path=tmp_path / "synthetic",
        data_hash="synthetic",
    )
    monkeypatch.setattr(
        full_history,
        "_simulate_full_history",
        lambda *args, **kwargs: pytest.fail(
            "precomputed report should not rerun the traded backtest"
        ),
    )

    report = full_history.report_full_history(
        panel,
        load_config(),
        None,
        tmp_path,
        "fixture",
        85,
        72,
        render_plot=False,
        precomputed_result={
            "status": "completed",
            "seed": 85,
            "selected_epoch": 72,
            "train_score": 0.5,
            "beat_bh_percent": 50.0,
            "beat_BH_pct": 50.0,
            "months": [],
            "dates": ["2020-01-01", "2020-01-02", "2020-01-03"],
            "traded_values": [100_000.0, 110_000.0, 120_000.0],
            "bh_values": [100_000.0, 105_000.0, 110_000.0],
            "traded": {"final_value": 120_000.0},
            "bh": {"final_value": 110_000.0},
        },
        dynamic_exposure_values={
            date(2020, 1, 1): 100_000.0,
            date(2020, 1, 3): 90_000.0,
        },
        dynamic_exposure_fit_end_year=2018,
        dynamic_cash_slot_fractions={
            date(2020, 1, 1): 1.0,
            date(2020, 1, 3): 3 / 11,
        },
    )

    saved = json.loads((tmp_path / report["data"]).read_text())
    assert saved["dynamic_exposure_values"] == [100_000.0, None, 90_000.0]
    assert saved["dynamic_exposure_fit_end_year"] == 2018
    assert saved["dynamic_exposure_exploratory_full_history"] is True
    assert saved["dynamic_cash_slot_fractions"] == [1.0, None, 3 / 11]


def test_plot_overlays_cash_slots_and_blue_dynamic_statistics(tmp_path, monkeypatch):
    from matplotlib.figure import Figure
    from matplotlib.offsetbox import AnnotationBbox, HPacker, TextArea

    figures = []
    original_savefig = Figure.savefig

    def capture_savefig(figure, *args, **kwargs):
        figures.append(figure)
        return original_savefig(figure, *args, **kwargs)

    monkeypatch.setattr(Figure, "savefig", capture_savefig)
    dates = [value.date() for value in pd.bdate_range("2000-01-03", periods=21 * 252)]
    index = np.arange(len(dates))
    traded = 100_000 * np.exp(0.0004 * index + 0.02 * np.sin(index / 10))
    dynamic = 100_000 * np.exp(0.0002 * index + 0.01 * np.sin(index / 20))
    cash = np.where(index < 250, 1.0, np.where(index < 500, 0.0, 3 / 11))
    full_history._plot(
        tmp_path / "plot.png", dates, traded, traded * 0.9,
        load_config(), "fixture", 0, 1, None,
        dynamic_exposure_values=dynamic,
        dynamic_cash_slot_fractions=cash,
    )

    figure = figures[0]
    main_ax, table_ax, histogram_ax = figure.axes[:3]
    upper_line = next(line for line in main_ax.lines if line.get_label() == "Dynamic exposure")
    cash_line = next(line for line in histogram_ax.lines if line.get_label().startswith("Cash slots"))
    np.testing.assert_array_equal(cash_line.get_ydata(), cash)
    np.testing.assert_array_equal(cash_line.get_xdata(), np.asarray(dates, dtype="datetime64[D]"))
    assert cash_line.get_drawstyle() == "steps-post"
    assert cash_line.get_color() == upper_line.get_color()
    assert histogram_ax.get_ylim() == pytest.approx((-0.015, 1.015))
    major_ticks = [
        tick for tick in histogram_ax.yaxis.get_major_ticks()
        if -0.015 <= tick.get_loc() <= 1.015
    ]
    minor_ticks = [
        tick for tick in histogram_ax.yaxis.get_minor_ticks()
        if -0.015 <= tick.get_loc() <= 1.015
    ]
    np.testing.assert_allclose(
        [tick.get_loc() for tick in major_ticks], np.linspace(0, 1, 11),
        atol=1e-15,
    )
    np.testing.assert_allclose(
        [tick.get_loc() for tick in minor_ticks], np.arange(0.05, 1, 0.1),
    )
    assert all(tick.gridline.get_visible() for tick in major_ticks + minor_ticks)

    paired = [artist for artist in table_ax.artists if isinstance(artist, AnnotationBbox)]
    assert len(paired) == 3 * len(full_history.REPORT_YEARS)
    assert isinstance(paired[0].offsetbox, HPacker)
    texts = paired[0].offsetbox.get_children()
    assert all(isinstance(text, TextArea) for text in texts)
    expected_black = full_history._period_metrics(traded, 20)[0]
    expected_blue = full_history._period_metrics(dynamic, 20)[0]
    assert [text.get_text() for text in texts] == [
        f"{expected_black:.2f}", " / ", f"{expected_blue:.2f}"
    ]
    assert [text.get_children()[0].get_color() for text in texts] == [
        "black", "black", upper_line.get_color()
    ]
    annual_text = paired[1].offsetbox.get_children()[-1].get_text()
    assert annual_text == f"{full_history._period_metrics(dynamic, 20)[1] * 100:.1f}%"
    renderer = figure.canvas.get_renderer()
    assert all(
        artist.get_window_extent(renderer).width
        < table_ax.tables[0][1, 1].get_window_extent(renderer).width
        for artist in paired
    )


@pytest.mark.parametrize(("train_score", "score_label"), [(0.85714, "0.857"), (0.0, "0.000")])
def test_plot_titles_holdings_and_legends_use_requested_layout(
    tmp_path, monkeypatch, train_score, score_label,
):
    from matplotlib.axes import Axes

    original_set_title = Axes.set_title
    original_legend = Axes.legend
    titles = []
    legends = []
    texts = []

    def capture_set_title(ax, label, *args, **kwargs):
        titles.append(label)
        return original_set_title(ax, label, *args, **kwargs)

    def capture_legend(ax, *args, **kwargs):
        legends.append(kwargs.get("loc"))
        return original_legend(ax, *args, **kwargs)

    monkeypatch.setattr(Axes, "set_title", capture_set_title)
    monkeypatch.setattr(Axes, "legend", capture_legend)
    original_text = Axes.text

    def capture_text(ax, x, y, text, *args, **kwargs):
        texts.append((x, y, text, kwargs))
        return original_text(ax, x, y, text, *args, **kwargs)

    monkeypatch.setattr(Axes, "text", capture_text)
    full_history._plot(
        tmp_path / "plot.png",
        [date(2026, 11, 2), date(2026, 12, 1)],
        np.array([100_000.0, 110_000.0]),
        np.array([100_000.0, 105_000.0]),
        load_config(),
        "3a1dfd600c956f75",
        1,
        89,
        42.1,
        beat_bh_period_percent=57.1,
        train_score=train_score,
        holdings=(date(2026, 12, 1), ("XOM", "GOOG", "AMZN")),
    )

    assert titles == [
        "Exploratory full-history backtest | run 3a1dfd600c956f75 | seed 1 "
        f"| epoch 89 | beat_BH 42.1% | beat_BH2 57.1% | train_score {score_label} | final $11,000"
    ]
    assert legends == ["upper left", "upper left"]
    holdings_text = next(item for item in texts if item[2].startswith("stock holdings"))
    assert holdings_text[0] == 0.015
    assert holdings_text[1] == 1e8
    assert holdings_text[2] == (
        "stock holdings 2026-12-01:\nXOM, GOOG, AMZN"
    )
    assert holdings_text[3]["fontsize"] >= 12


def test_plot_footer_fits_and_png_dimensions_are_constant(tmp_path, monkeypatch):
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure
    from PIL import Image

    tables = []
    saved = []
    original_table = Axes.table
    original_savefig = Figure.savefig

    def capture_table(ax, *args, **kwargs):
        table = original_table(ax, *args, **kwargs)
        tables.append(table)
        return table

    def capture_savefig(fig, *args, **kwargs):
        saved.append((fig, kwargs["bbox_inches"]))
        return original_savefig(fig, *args, **kwargs)

    monkeypatch.setattr(Axes, "table", capture_table)
    monkeypatch.setattr(Figure, "savefig", capture_savefig)
    full_history._plot(
        tmp_path / "plot.png", [date(2020, 1, 1), date(2020, 1, 2)],
        np.array([100_000.0, 422_365_329.0]), np.array([100_000.0, 105_000.0]),
        load_config(), "run", 0, 1, 50.0,
        summary=("development summary", "calibration summary", "best beat_BH2 summary"),
        json_path=tmp_path / ("long-directory-" * 20) / "report.json",
    )
    full_history._plot(
        tmp_path / "epoch.png", [date(2020, 1, 1), date(2020, 1, 2)],
        np.array([100_000.0, 110_000.0]), np.array([100_000.0, 105_000.0]),
        load_config(), "run", 0, 1, 50.0,
    )
    fig, bbox = saved[0]
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    footer = fig.texts[-1]
    footer_box = footer.get_window_extent(renderer)
    table_box = tables[0].get_window_extent(renderer)
    assert footer.get_text().splitlines()[:4] == [
        "full-history exploratory:", "development summary", "calibration summary",
        "best beat_BH2 summary",
    ]
    assert footer.get_fontfamily() == ["monospace"]
    assert len(footer.get_text().splitlines()) >= 5
    assert footer_box.y1 < table_box.y0
    assert footer_box.y0 > 0
    assert footer_box.x1 <= 0.92 * fig.bbox.width
    assert bbox.height == fig.get_figheight()
    with Image.open(tmp_path / "plot.png") as combined, Image.open(tmp_path / "epoch.png") as epoch:
        assert combined.size == epoch.size == (2400, 1800)
    assert "$42,236,533" in fig.axes[0].get_title()


def test_plot_adds_translucent_split_overlay_at_bottom(tmp_path, monkeypatch):
    from matplotlib.axes import Axes
    import matplotlib.dates as mdates
    from pytaaadl_rl.experiments import _split_masks, resolve_year_split, split_feature_masks

    original_add_patch = Axes.add_patch
    patches = []

    def capture_patch(ax, patch):
        patches.append(patch)
        return original_add_patch(ax, patch)

    monkeypatch.setattr(Axes, "add_patch", capture_patch)
    source_dates = tuple(
        value.date() for value in pd.bdate_range("2000-01-03", "2026-11-25")
    )
    panel = MarketPanel(
        dates=source_dates, symbols=("A",),
        adjusted_close=np.ones((len(source_dates), 1)),
        source_path=tmp_path / "synthetic", data_hash="synthetic",
    )
    config = load_config(overrides=[
        "training.train_start_year=2004", "training.train_end_year=2020",
        "training.val_start_year=2021", "training.val_end_year=2023",
    ])
    split = resolve_year_split(panel, config)
    train, validation, _ = _split_masks(panel, split=split, horizon=21)
    train_features, val_features = split_feature_masks(panel, split)
    overlay = (
        source_dates,
        full_history.split_overlay_masks(train, validation, train_features, val_features, 252),
    )
    dates = [value for value in source_dates if value.year >= 2002]
    values = np.linspace(100_000.0, 120_000.0, len(dates))
    full_history._plot(
        tmp_path / "split-overlay.png",
        dates,
        values,
        values * 0.95,
        config,
        "fixture",
        0,
        100,
        None,
        split_overlay=overlay,
    )

    split_patches = [
        patch for patch in patches
        if patch.get_label() != "_nolegend_"
        and patch.get_facecolor()[:3] != (0.0, 0.0, 0.0)
    ]
    assert split_patches
    alphas = {patch.get_label(): patch.get_alpha() for patch in split_patches}
    assert alphas["Training dates"] == 0.6
    assert alphas["Training context"] == 0.6
    assert alphas["Validation dates"] == 0.7
    assert alphas["Validation context"] == 0.7
    by_label = {patch.get_label(): patch for patch in split_patches}
    for label, start, end in (
        ("Training dates", date(2004, 1, 1), date(2020, 12, 3)),
        ("Training context", date(2003, 1, 14), date(2004, 1, 1)),
        ("Validation dates", date(2021, 1, 1), date(2024, 1, 1)),
        ("Validation context", date(2020, 1, 15), date(2021, 1, 1)),
    ):
        patch = by_label[label]
        assert patch.get_x() == mdates.date2num(start)
        assert patch.get_x() + patch.get_width() == mdates.date2num(end)
    assert all(patch.get_y() == 0.0 for patch in split_patches)
    assert all(patch.get_height() == 0.065 for patch in split_patches)
    assert {"Training dates", "Training context",
            "Validation dates", "Validation context"} <= {
        patch.get_label() for patch in split_patches
    }


def test_comparison_plot_displays_annualized_model_returns_and_20_year_metrics(
    tmp_path, monkeypatch,
):
    from matplotlib.axes import Axes
    import matplotlib.dates as mdates
    from matplotlib.figure import Figure

    original_table = Axes.table
    tables = []
    saved = []
    labels = []
    original_plot = Axes.plot
    original_savefig = Figure.savefig

    def capture_table(ax, *args, **kwargs):
        table = original_table(ax, *args, **kwargs)
        tables.append((kwargs["colLabels"], kwargs["cellText"], table))
        return table

    def capture_plot(ax, *args, **kwargs):
        labels.append(kwargs["label"])
        return original_plot(ax, *args, **kwargs)

    monkeypatch.setattr(Axes, "table", capture_table)
    monkeypatch.setattr(Axes, "plot", capture_plot)
    def capture_savefig(fig, *args, **kwargs):
        fig.canvas.draw()
        saved.append(fig)
        return original_savefig(fig, *args, **kwargs)

    monkeypatch.setattr(Figure, "savefig", capture_savefig)
    count = 20 * 252
    dates = [d.date() for d in pd.bdate_range("2000-01-03", periods=count + 1)]
    elapsed_years = np.arange(count + 1) / 252
    calibration = 100_000 * 1.10 ** elapsed_years
    development = 100_000 * 1.05 ** elapsed_years
    best_bh2 = 100_000 * 1.07 ** elapsed_years
    bh = 100_000 * 1.02 ** elapsed_years
    full_history._plot(
        tmp_path / "comparison.png", dates, calibration, bh,
        load_config(), "fixture", 0, 2, 50.0,
        development=development, development_epoch=69,
        best_beat_bh=best_bh2, best_beat_bh_epoch=10,
    )
    assert labels == [
        "BH", "Best calibration (epoch 2)", "Best development (epoch 69)",
        "Best beat_BH2 (epoch 10)",
    ]
    headers, rows, table = tables[0]
    assert headers == [
        "Period", "Cal\nSharpe", "Cal\nannual", "Cal\navg DD",
        "Dev\nSharpe", "Dev\nannual", "Dev\navg DD",
        "BH2\nSharpe", "BH2\nannual", "BH2\navg DD",
        "BH\nSharpe", "BH\nannual", "BH\navg DD",
    ]
    assert rows[0][0] == "20y"
    assert rows[0][2] == "10.0%"
    assert rows[0][5] == "5.0%"
    assert rows[0][8] == "7.0%"
    assert rows[0][11] == "2.0%"
    fig = saved[0]
    main_ax, table_ax, histogram_ax = fig.axes[:3]
    assert [line.get_xdata()[0] for line in table_ax.lines[:4]] == pytest.approx(
        [1 / 13, 4 / 13, 7 / 13, 10 / 13]
    )
    outer_edges = table_ax.lines[-4:]
    assert all(line.get_linewidth() == 2.0 for line in outer_edges)
    assert all(line.get_linewidth() > 1.5 for line in outer_edges)
    assert all(line.get_linewidth() > table[1, 1].get_linewidth() for line in table_ax.lines)
    assert table[1, 1].get_facecolor() != table[2, 1].get_facecolor()
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    for cell in table.get_celld().values():
        assert cell.get_text().get_color() == "black"
        assert cell.get_text().get_fontsize() == 9
        text_bounds = cell.get_text().get_window_extent(renderer)
        cell_bounds = cell.get_window_extent(renderer)
        assert cell_bounds.contains(text_bounds.x0, text_bounds.y0)
        assert cell_bounds.contains(text_bounds.x1, text_bounds.y1)
    assert histogram_ax.get_position().y1 == pytest.approx(main_ax.get_position().y0)
    assert table.get_window_extent(renderer).y1 < histogram_ax.get_window_extent(renderer).y0
    np.testing.assert_allclose(
        histogram_ax.yaxis.get_major_locator().tick_values(0, 1)[1:-1],
        np.arange(0, 1.01, 0.1),
    )
    np.testing.assert_allclose(
        histogram_ax.yaxis.get_minor_locator().tick_values(0, 1)[1:-1],
        np.arange(0, 1.01, 0.05),
    )
    assert isinstance(histogram_ax.xaxis.get_minor_locator(), mdates.YearLocator)
    major_ticks = histogram_ax.get_xticks()
    major_years = [mdates.num2date(tick).year for tick in major_ticks]
    assert len(major_years) >= 4
    assert all(year % 4 == 0 for year in major_years)
    assert all(right - left == 4 for left, right in zip(major_years, major_years[1:]))
    assert [label.get_text() for label in histogram_ax.get_xticklabels()] == [
        str(year) for year in major_years
    ]
    minor_years = [mdates.num2date(tick).year for tick in histogram_ax.get_xticks(minor=True)]
    assert all(year % 4 != 0 for year in minor_years)
    assert {2005, 2006, 2007} <= set(minor_years)
    for axes in (main_ax, histogram_ax):
        major_grid = axes.xaxis.get_major_ticks()[0].gridline
        minor_grid = axes.xaxis.get_minor_ticks()[0].gridline
        assert major_grid.get_visible() and minor_grid.get_visible()
        assert major_grid.get_linewidth() > minor_grid.get_linewidth()
        assert major_grid.get_alpha() > minor_grid.get_alpha()
    assert any(tick.gridline.get_visible() for tick in histogram_ax.xaxis.get_minor_ticks())
    assert any(tick.gridline.get_visible() for tick in histogram_ax.yaxis.get_minor_ticks())
    assert (tmp_path / "comparison.png").read_bytes().startswith(b"\x89PNG")


def test_best_beat_bh_tiebreaks_by_unrounded_final_value_then_earliest_epoch():
    reports = {
        1: {"beat_BH_pct": 50.0, "traded": {"final_value": 1_000.99}},
        2: {"beat_BH_pct": 75.0, "traded": {"final_value": 100.01}},
        3: {"beat_BH_pct": 75.0, "traded": {"final_value": 100.02}},
        4: {"beat_BH_pct": 75.0, "traded": {"final_value": 100.02}},
    }
    assert max(reports, key=lambda epoch: full_history._best_beat_bh_key(epoch, reports[epoch])) == 3


def test_train_score_requires_each_metric_strictly_above_its_threshold(monkeypatch):
    thresholds = (1.65, 0.50, -0.0725)
    monkeypatch.setattr(full_history, "_period_metrics", lambda *_args: (1.65, 0.51, None))
    assert full_history._train_score(np.ones(2), thresholds) == pytest.approx(1 / 3)
    monkeypatch.setattr(full_history, "_period_metrics", lambda *_args: (1.66, 0.50, -0.07))
    assert full_history._train_score(np.ones(2), thresholds) == pytest.approx(2 / 3)
    assert full_history._train_score(np.ones(2), (1.7, 0.4, -0.08)) == pytest.approx(2 / 3)


@pytest.mark.parametrize(("score", "created"), [(0.5, False), (0.51, True)])
def test_score_mode_plots_only_epochs_above_train_score_threshold(
    tmp_path, history_panel, monkeypatch, score, created,
):
    config = load_config()
    config = replace(
        config, strategy=replace(config.strategy, lookback_sessions=2, number_stocks=2),
    )
    plotted = []
    monkeypatch.setattr(full_history, "_plot", lambda *args, **kwargs: plotted.append((args[0], kwargs["train_score"])))
    monkeypatch.setattr(full_history, "_train_score", lambda _values, _thresholds: score)
    monkeypatch.setattr(
        full_history, "_predict_selection",
        lambda _trainer, _panel, _config, decision_date, fill_date, eligible, **_kwargs:
        lexicographic_top_k(eligible, 2, decision_date=decision_date, fill_date=fill_date),
    )
    result = full_history.report_full_history(
        history_panel, config, None, tmp_path, "fixture", 3, 7, render_plot="score",
    )
    assert result["plot_created"] is created
    assert result["train_score"] == score
    assert json.loads((tmp_path / result["data"]).read_text())["train_score"] == score
    assert plotted == ([(tmp_path / result["plot"], score)] if created else [])


def test_summary_table_aligns_columns_for_large_and_unavailable_values():
    report = {
        "traded": {"final_value": 3_301_620_819, "sharpe": 1.363},
        "bh": {"final_value": 3_305_761, "sharpe": 0.862},
        "beat_bh_percent": 42.9, "beat_BH_pct": 66.67,
    }
    missing = {
        **report, "traded": {"final_value": 425_559_831, "sharpe": None},
        "beat_bh_percent": None,
    }
    lines = full_history.format_full_history_summary_table((
        ("devel score", 46, 2, report),
        ("cali score", 46, 9, missing),
        ("beat_BH2", 46, 100, report),
        ("train_score", 46, 7, {**report, "train_score": 4 / 7}),
    ))
    assert lines == [
        "which best   seed  epoch   final traded  sharpe   final BH  sharpe      beat_BH  beat_BH2  train_score",
        "devel score    46      2  3,301,620,819   1.363  3,305,761   0.862        42.9%    66.67%            -",
        "cali score     46      9    425,559,831       -  3,305,761   0.862  unavailable    66.67%            -",
        "beat_BH2       46    100  3,301,620,819   1.363  3,305,761   0.862        42.9%    66.67%            -",
        "train_score    46      7  3,301,620,819   1.363  3,305,761   0.862        42.9%    66.67%        0.571",
    ]


@pytest.mark.parametrize("same_epoch", [False, True])
def test_combined_report_keeps_both_histories_and_one_benchmark(
    tmp_path, monkeypatch, same_epoch,
):
    data = {
        "dates": ["2020-01-02", "2020-01-03"],
        "traded_values": [100.0, 110.0], "bh_values": [100.0, 105.0],
        "traded": {"final_value": 110.0, "sharpe": 1.181},
        "bh": {"final_value": 105.0, "sharpe": 0.858}, "beat_bh_percent": 50.0,
        "beat_BH_pct": 57.1,
    }
    (tmp_path / "cal.json").write_text(json.dumps(data))
    dev_data = {
        **data, "traded_values": [100.0, 120.0],
        "traded": {"final_value": 120.0, "sharpe": None}, "beat_bh_percent": None,
        "beat_BH_pct": 66.7,
    }
    (tmp_path / "dev.json").write_text(json.dumps(dev_data))
    plotted = []
    monkeypatch.setattr(full_history, "_plot", lambda *args, **kwargs: plotted.append((args, kwargs)))
    cal = {"data": "cal.json", "plot": "comparison.png"}
    dev = cal if same_epoch else {"data": "dev.json", "plot": "dev.png"}
    epoch = 2 if same_epoch else 69
    full_history.combine_full_history_reports(
        tmp_path, cal, dev, load_config(), "fixture", 0, 2, epoch,
    )
    result = json.loads((tmp_path / "cal.json").read_text())
    assert result["development_comparison"]["epoch"] == epoch
    assert result["development_comparison"]["traded_values"] == (
        data["traded_values"] if same_epoch else dev_data["traded_values"]
    )
    np.testing.assert_array_equal(plotted[0][1]["development"], result["development_comparison"]["traded_values"])
    best_epoch = 2 if same_epoch else 69
    assert plotted[0][1]["best_beat_bh_epoch"] == best_epoch
    assert result["beat_BH2_comparison"]["epoch"] == best_epoch
    assert result["beat_BH2_comparison"]["beat_BH_pct"] == (
        data["beat_BH_pct"] if same_epoch else dev_data["beat_BH_pct"]
    )
    np.testing.assert_array_equal(
        plotted[0][1]["best_beat_bh"], result["beat_BH2_comparison"]["traded_values"]
    )
    np.testing.assert_array_equal(plotted[0][0][3], data["bh_values"])
    scored, dev_scored = ({**item, "train_score": 0.0} for item in (data, dev_data))
    assert plotted[0][1]["summary"] == full_history.format_full_history_summary_table((
        ("devel score", 0, epoch, scored if same_epoch else dev_scored),
        ("cali score", 0, 2, scored),
        ("beat_BH2", 0, best_epoch, scored if same_epoch else dev_scored),
        ("train_score", 0, best_epoch, scored if same_epoch else dev_scored),
    ))


def test_combined_report_rejects_mismatched_benchmark(tmp_path):
    common = {
        "dates": ["2020-01-02", "2020-01-03"],
        "traded_values": [100.0, 110.0], "traded": {"final_value": 110.0},
        "beat_bh_percent": 50.0, "beat_BH_pct": 57.1,
    }
    (tmp_path / "cal.json").write_text(json.dumps({**common, "bh_values": [100, 105]}))
    (tmp_path / "dev.json").write_text(json.dumps({**common, "bh_values": [100, 106]}))
    with pytest.raises(MarketDataError, match="BH values differ"):
        full_history.combine_full_history_reports(
            tmp_path, {"data": "cal.json", "plot": "plot.png"},
            {"data": "dev.json"}, load_config(), "fixture", 0, 2, 69,
        )
    assert not (tmp_path / "plot.png").exists()


@pytest.mark.parametrize("best_other", [False, True])
def test_other_epoch_histories_are_thin_unlabeled_and_checked(tmp_path, monkeypatch, best_other):
    data = {
        "dates": ["2020-01-02", "2020-01-03"],
        "traded_values": [100.0, 110.0], "bh_values": [100.0, 105.0],
        "traded": {"final_value": 110.0, "sharpe": 1.0},
        "bh": {"final_value": 105.0, "sharpe": 0.5}, "beat_bh_percent": 50.0,
        "beat_BH_pct": 57.1,
    }
    for epoch, name in enumerate(("cal", "dev", "other", "other2"), start=1):
        report_data = {
            **data, "selected_epoch": epoch,
            "beat_BH_pct": (
                75.0 if best_other and name == "other" else 50.0 if name == "other2" else 57.1
            ),
            "traded_values": [100.0, 110.0 + epoch if name != "other2" else 105.0],
            "traded": {"final_value": 110.0 + epoch if name != "other2" else 105.0, "sharpe": 1.0},
        }
        (tmp_path / f"{name}.json").write_text(json.dumps(report_data))
    reports = [
        {"data": f"{name}.json", "plot": f"{name}.png"}
        for name in ("cal", "dev", "other", "other2")
    ]
    from matplotlib.axes import Axes
    original_plot = Axes.plot
    lines = []

    def capture_plot(ax, *args, **kwargs):
        lines.append(kwargs)
        return original_plot(ax, *args, **kwargs)

    monkeypatch.setattr(Axes, "plot", capture_plot)
    full_history.combine_full_history_reports(
        tmp_path, reports[0], reports[1], load_config(), "run", 0, 1, 2,
        other_reports=reports[2:],
    )
    assert lines[0]["label"] == "_nolegend_"
    assert lines[0]["linewidth"] < 1
    selected_lines = lines[1:]
    assert [line["label"] for line in selected_lines] == [
        "BH", "Best calibration (epoch 1)", "Best development (epoch 2)",
        "Best beat_BH2 (epoch 3)", "Best train_score (epoch 3, 0.000)",
    ]
    assert selected_lines[-2]["color"] == "green"
    assert selected_lines[-2]["linewidth"] == 2
    assert selected_lines[-1]["color"] == "red"
    assert selected_lines[-1]["linewidth"] > 2
    comparison = json.loads((tmp_path / "cal.json").read_text())["beat_BH2_comparison"]
    assert comparison["epoch"] == 3
    assert comparison["traded_values"] == [100.0, 113.0]
    train = json.loads((tmp_path / "cal.json").read_text())["best_train_score_comparison"]
    assert train["epoch"] == 3 and train["source_data"] == "other.json"
    (tmp_path / "other.json").write_text(json.dumps({**data, "bh_values": [100, 106]}))
    with pytest.raises(MarketDataError, match="BH values"):
        full_history.combine_full_history_reports(
            tmp_path, reports[0], reports[1], load_config(), "run", 0, 1, 2,
            other_reports=reports[2:],
        )


def test_epoch_csv_contains_period_metrics_and_replaces_only_same_seed(tmp_path):
    count = 3 * 252
    elapsed = np.arange(count + 1) / 252
    model = (100_000 * 1.10 ** elapsed).tolist()
    bh = (100_000 * 1.02 ** elapsed).tolist()
    data = {
        "selected_epoch": 1, "traded_values": model, "bh_values": bh,
        "traded": {"final_value": model[-1]}, "bh": {"final_value": bh[-1]},
        "beat_bh_percent": 42.8, "beat_BH_pct": 57.1,
    }
    run_dir = tmp_path / "run-id"
    run_dir.mkdir()
    (run_dir / "epoch.json").write_text(json.dumps(data))
    reports = [{"data": "epoch.json", "plot": "epoch.png"}]
    config = load_config(overrides=[
        "strategy.lookback_sessions=126", "strategy.threshold_percent=1.5",
        "training.train_start_year=2004", "training.train_end_year=2020",
        "training.val_start_year=2021", "training.val_end_year=2023",
        "training.adaptive_threshold_enabled=true", "artifacts.epoch_backtest_plots=true",
    ])
    full_history.write_full_history_csv(run_dir, "run-id", 0, reports, 1, 1, config=config)
    full_history.write_full_history_csv(run_dir, "other-run", 0, reports, 1, 1, config=config)
    full_history.write_full_history_csv(run_dir, "run-id", 0, reports, 1, 2, config=config)
    with (tmp_path / "full-history-epochs.csv").open(newline="") as stream:
        reader = csv.DictReader(stream)
        rows = list(reader)
        fields = reader.fieldnames
    config_fields = [
        "lookback_sessions", "horizon_sessions", "threshold_percent",
        "minimum_selection_probability", "number_stocks",
        "withheld_stock_fraction", "fixed_withheld_symbols_path", "train_start_year",
        "train_end_year", "val_start_year", "val_end_year",
        "adaptive_threshold_enabled", "adaptive_threshold_increase",
        "adaptive_threshold_decrease", "adaptive_threshold_patience",
        "adaptive_threshold_minimum",
    ]
    assert fields == [
        "datetime_local", "run_id", "json_file", "backtest_plot_path", *config_fields,
        "seed", "epoch", "best_calibration", "best_development", "final_value",
        "bh_final_value", "beat_bh_percent", "beat_BH_pct", "train_score",
        *(
            f"{portfolio}_{metric}_{years}y"
            for portfolio in ("model", "bh") for years in full_history.REPORT_YEARS
            for metric in ("sharpe", "annualized_gain", "average_drawdown")
        ),
    ]
    assert len(rows) == 2
    row = next(item for item in rows if item["run_id"] == "run-id")
    assert row["run_id"] == "run-id" and row["json_file"] == "epoch.json"
    assert row["backtest_plot_path"] == str((run_dir / "epoch.png").resolve())
    for name in config_fields:
        source = config.strategy if hasattr(config.strategy, name) else config.training
        expected = getattr(source, name)
        assert row[name] == ("" if expected is None else str(expected))
    assert float(row["train_score"]) == full_history._train_score(
        np.asarray(model), config.artifacts.score_threshold_sharpe_gain_dd,
    )
    assert row["datetime_local"] and row["epoch"] == "1"
    assert datetime.strptime(row["datetime_local"], "%Y-%m-%d_%H-%M")
    assert row["best_calibration"] == "True" and row["best_development"] == "False"
    assert float(row["final_value"]) == model[-1]
    assert float(row["bh_final_value"]) == bh[-1]
    assert float(row["beat_bh_percent"]) == 42.8
    assert float(row["model_annualized_gain_3y"]) == pytest.approx(0.10)
    assert float(row["bh_annualized_gain_3y"]) == pytest.approx(0.02)
    assert float(row["model_average_drawdown_1y"]) == pytest.approx(0.0)
    assert row["model_sharpe_20y"] == row["bh_annualized_gain_5y"] == ""
    assert float(row["beat_BH_pct"]) == 57.1


def test_epoch_csv_prefixes_seed_for_fixed_withholding(tmp_path) -> None:
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    (run_dir / "epoch.json").write_text(
        json.dumps(
            {
                "selected_epoch": 1,
                "traded_values": [100.0, 110.0],
                "bh_values": [100.0, 105.0],
                "traded": {"final_value": 110.0},
                "bh": {"final_value": 105.0},
                "beat_bh_percent": 50.0,
                "beat_BH_pct": 0.0,
            }
        )
    )
    fixed = tmp_path / "fixed-withheld.txt"
    fixed.write_text("AAPL\n")
    base = load_config()
    config = replace(
        base,
        training=replace(
            base.training,
            fixed_withheld_symbols_path=fixed,
        ),
    )

    full_history.write_full_history_csv(
        run_dir,
        "fixed-run",
        23,
        [{"data": "epoch.json", "plot": "epoch.png"}],
        1,
        1,
        config=config,
    )

    with (tmp_path / "full-history-epochs.csv").open(newline="") as stream:
        row = next(csv.DictReader(stream))
    assert row["seed"] == "w_23"
    assert row["fixed_withheld_symbols_path"] == str(fixed)


def test_epoch_csv_migrates_legacy_rows_and_links_combined_plot(tmp_path):
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    data = {
        "selected_epoch": 1, "traded_values": [100.0, 110.0], "bh_values": [100.0, 105.0],
        "traded": {"final_value": 110.0}, "bh": {"final_value": 105.0},
        "beat_bh_percent": 50.0, "beat_BH_pct": 0.0,
    }
    (run_dir / "epoch.json").write_text(json.dumps(data))
    report = {"data": "epoch.json", "plot": "epoch.png"}
    config = load_config()
    path = tmp_path / "full-history-epochs.csv"
    full_history.write_full_history_csv(run_dir, "old", 0, [report], 1, 1, config=config)
    with path.open(newline="") as stream:
        old_row = next(csv.DictReader(stream))
    legacy_fields = [
        "datetime_local", "run_id", "json_file", "seed", "epoch", "best_calibration",
        "best_development", "final_value", "bh_final_value", "beat_bh_percent", "beat_BH_pct",
        *(
            f"{portfolio}_{metric}_{years}y"
            for years in full_history.REPORT_YEARS for portfolio in ("model", "bh")
            for metric in ("sharpe", "annualized_gain", "average_drawdown")
        ),
    ]
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=legacy_fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerow(old_row)
    full_history.write_full_history_csv(run_dir, "new", 0, [report], 1, 1, config=config)
    with path.open(newline="") as stream:
        old, new = list(csv.DictReader(stream))
    assert old["run_id"] == "old" and old["lookback_sessions"] == ""
    assert old["final_value"] == "110.0"
    assert old["train_score"] == "0.0"
    assert new["backtest_plot_path"] == ""
    combined = run_dir / "combined.png"
    full_history.write_full_history_csv(
        run_dir, "new", 0, [report], 1, 1, config=config, combined_plot=combined,
    )
    with path.open(newline="") as stream:
        old, new = list(csv.DictReader(stream))
    assert new["backtest_plot_path"] == str(combined.resolve())


def test_epoch_csv_migrates_rows_without_validation_years(tmp_path):
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    data = {
        "selected_epoch": 1, "traded_values": [100.0, 110.0], "bh_values": [100.0, 105.0],
        "traded": {"final_value": 110.0}, "bh": {"final_value": 105.0},
        "beat_bh_percent": 50.0, "beat_BH_pct": 0.0,
    }
    (run_dir / "epoch.json").write_text(json.dumps(data))
    report = {"data": "epoch.json", "plot": "epoch.png"}
    config = load_config()
    path = tmp_path / "full-history-epochs.csv"
    full_history.write_full_history_csv(run_dir, "old", 0, [report], 1, 1, config=config)
    with path.open(newline="") as stream:
        reader = csv.DictReader(stream)
        old_row = next(reader)
        previous_fields = [
            field for field in reader.fieldnames
            if field not in (
                "val_start_year", "val_end_year", "withheld_stock_fraction",
                "fixed_withheld_symbols_path", "train_score",
            )
        ]
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=previous_fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerow(old_row)
    full_history.write_full_history_csv(run_dir, "new", 0, [report], 1, 1, config=config)
    with path.open(newline="") as stream:
        old, new = list(csv.DictReader(stream))
    assert old["run_id"] == "old"
    assert old["train_start_year"] == old_row["train_start_year"]
    assert old["val_start_year"] == old["val_end_year"] == ""
    assert new["val_start_year"] == str(config.training.val_start_year)
    assert new["val_end_year"] == str(config.training.val_end_year)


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


@pytest.mark.parametrize("combined", [False, True])
def test_epoch_plots_use_their_own_histograms_and_keep_comparison_json(
    tmp_path, history_panel, monkeypatch, combined,
):
    config = load_config()
    config = replace(
        config,
        strategy=replace(config.strategy, lookback_sessions=2, number_stocks=2),
    )
    plotted = []
    original_plot = full_history._plot

    def capture_plot(*args, **kwargs):
        plotted.append((args, kwargs))
        original_plot(*args, **kwargs)

    def select(probability, panel, _config, decision_date, fill_date, eligible, **_kwargs):
        selection = lexicographic_top_k(
            eligible, 2, decision_date=decision_date, fill_date=fill_date,
        )
        return replace(
            selection, eligible_probabilities={symbol: probability for symbol in eligible},
        )

    monkeypatch.setattr(full_history, "_plot", capture_plot)
    monkeypatch.setattr(full_history, "_predict_selection", select)
    inputs = full_history.prepare_full_history_inputs(history_panel, config)
    reports = [
        full_history.report_full_history(
            history_panel, config, probability, tmp_path, "fixture", 3, epoch,
            prepared_inputs=inputs, target_threshold_percent=threshold,
        )
        for epoch, probability, threshold in ((1, 0.01, 0.5), (2, 0.9, 1.5))
    ]
    epoch_images = [(tmp_path / report["plot"]).read_bytes() for report in reports]
    combined_path = tmp_path / "full-history-seed-3-all-epochs.png"
    full_history.combine_full_history_reports(
        tmp_path, reports[0], reports[1], config, "fixture", 3, 1, 2,
        render_plot=combined, plot_path=combined_path if combined else None,
    )
    expected_names = [
        "full-history-seed-3-epoch-00001.png",
        "full-history-seed-3-epoch-00002.png",
    ]
    if combined:
        expected_names.append(combined_path.name)
        assert combined_path.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
        assert plotted[-1][1]["json_path"] == tmp_path / reports[0]["data"]
    assert sorted(path.name for path in tmp_path.glob("*.png")) == sorted(expected_names)
    assert len(plotted) == 2 + int(combined)
    assert [(tmp_path / report["plot"]).read_bytes() for report in reports] == epoch_images
    for (args, kwargs), report, epoch, probability, threshold in zip(
        plotted[:2], reports, (1, 2), (0.01, 0.9), (0.5, 1.5), strict=True,
    ):
        data = json.loads((tmp_path / report["data"]).read_text())
        assert args[0].name == report["plot"]
        assert args[7] == epoch
        assert kwargs["target_threshold_percent"] == threshold
        assert kwargs["probability_history"] == [
            (date.fromisoformat(month["fill_date"]), month["eligible_probabilities"])
            for month in data["months"]
        ]
        assert any(probability in values.values() for _, values in kwargs["probability_history"])
        assert (tmp_path / report["plot"]).read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
    assert json.loads((tmp_path / reports[0]["data"]).read_text())["development_comparison"]["epoch"] == 2


@pytest.mark.parametrize("same_epoch", [False, True])
def test_combined_plot_is_only_png_and_contains_both_summaries(
    tmp_path, history_panel, monkeypatch, same_epoch,
):
    from matplotlib.figure import Figure

    texts = []
    bounds = []
    original_text = Figure.text
    original_savefig = Figure.savefig

    def capture_text(figure, x, y, text, *args, **kwargs):
        texts.append((x, y, text))
        return original_text(figure, x, y, text, *args, **kwargs)

    def capture_savefig(figure, *args, **kwargs):
        figure.canvas.draw()
        renderer = figure.canvas.get_renderer()
        bounds.append((
            figure.axes[1].tables[0].get_window_extent(renderer),
            [text.get_window_extent(renderer) for text in figure.texts],
            figure.axes[0].get_position(),
            figure.axes[2].get_position(),
            [label.get_text() for label in figure.axes[2].get_yticklabels()],
            any(
                line.get_visible()
                for line in (
                    *figure.axes[2].get_xgridlines(),
                    *figure.axes[2].get_ygridlines(),
                )
            ),
            [
                (line.get_ydata()[0], line.get_linewidth(), line.get_label())
                for line in figure.axes[2].lines
            ],
        ))
        return original_savefig(figure, *args, **kwargs)

    traded_targets = []

    def select(_trainer, _panel, _config, decision_date, fill_date, eligible, **kwargs):
        traded_targets.append(tuple(eligible))
        return lexicographic_top_k(eligible, 2, decision_date=decision_date, fill_date=fill_date)

    monkeypatch.setattr(Figure, "text", capture_text)
    monkeypatch.setattr(Figure, "savefig", capture_savefig)
    monkeypatch.setattr(full_history, "_predict_selection", select)
    config = _report_config()
    inputs = full_history.prepare_full_history_inputs(history_panel, config)
    cal = full_history.report_full_history(
        history_panel, config, None, tmp_path, "fixture", 0, 39,
        prepared_inputs=inputs, render_plot=False,
    )
    dev = cal if same_epoch else full_history.report_full_history(
        history_panel, config, None, tmp_path, "fixture", 0, 69,
        prepared_inputs=inputs, render_plot=False,
    )
    assert list(tmp_path.glob("*.png")) == []
    full_history.combine_full_history_reports(
        tmp_path, cal, dev, config, "fixture", 0, 39, 39 if same_epoch else 69,
    )
    assert list(tmp_path.glob("*.png")) == [tmp_path / cal["plot"]]
    assert (tmp_path / cal["plot"]).read_bytes().startswith(b"\x89PNG")
    summary = next(item for item in texts if item[2].startswith("full-history exploratory:"))
    summary_lines = summary[2].splitlines()
    train_epoch = json.loads((tmp_path / cal["data"]).read_text())[
        "best_train_score_comparison"
    ]["epoch"]
    assert summary_lines[:6] == [
        "full-history exploratory:",
        *full_history.format_full_history_summary_table((
            ("devel score", 0, 39 if same_epoch else 69, dev),
            ("cali score", 0, 39, cal),
            ("beat_BH2", 0, 39, cal),
            ("train_score", 0, train_epoch, cal if train_epoch == 39 else dev),
        )),
    ]
    (
        table_bounds,
        (summary_bounds,),
        main_position,
        histogram_position,
        histogram_labels,
        histogram_grid_visible,
        histogram_lines,
    ) = bounds[0]
    assert table_bounds.y0 > summary_bounds.y1
    assert summary_bounds.y0 > 0
    assert all((tmp_path / report["data"]).exists() for report in (cal, dev))
    assert main_position.height == pytest.approx(0.49)
    assert histogram_position.height == pytest.approx(0.11)
    assert len(histogram_labels) <= 13
    assert histogram_grid_visible
    assert histogram_lines == [
        (
            config.strategy.minimum_selection_probability,
            1.5,
            "Minimum selection probability: "
            f"{config.strategy.minimum_selection_probability:g}",
        )
    ]
    created = next(line for line in summary_lines if line.startswith("Created (local): "))
    created = created.split(" | JSON: ", 1)[0]
    assert "(UTC)" not in created
    assert datetime.strptime(
        created.removeprefix("Created (local): "),
        "%Y-%m-%d_%H-%M",
    )
    metadata_path = summary[2]
    assert str((tmp_path / cal["data"]).resolve()) in metadata_path.replace("\n", "")
    assert not any("Parameters (JSON)" in item[2] for item in texts)


def test_monthly_risk_comparison_uses_zero_for_no_downside():
    metrics = full_history._risk_metrics(np.array([100.0, 110.0, 121.0]))
    assert metrics["profit"] == pytest.approx(0.21)
    assert metrics["sortino"] == 0.0
    assert metrics["average_drawdown"] == 0.0
    with_loss = full_history._risk_metrics(np.array([100.0, 110.0, 104.5]))
    assert with_loss["sortino"] == pytest.approx(0.5 * np.sqrt(252))
    assert with_loss["average_drawdown"] == pytest.approx(-0.05 / 3)
    assert full_history._risk_metrics(np.array([100.0, 100.0, 100.0]))["sharpe"] is None


def test_bh_candidates_require_valid_raw_quotes():
    eligible = tuple(f"X{index}" for index in range(20))
    raw = {symbol: 100.0 for symbol in eligible}
    raw["X19"] = float("nan")
    assert full_history._executable_bh_symbols(eligible, raw) == tuple(f"X{index}" for index in range(19))

    raw["X18"] = 0.0
    raw["X17"] = float("inf")
    assert full_history._executable_bh_symbols(eligible[:14], raw) == ()
    assert full_history._executable_bh_symbols(eligible, raw) == tuple(
        f"X{index}" for index in range(17)
    )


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
    result = full_history.report_full_history(
        panel, config, trainer, tmp_path, "fixture", 0, 3,
        target_threshold_percent=0.25,
    )
    report = json.loads((tmp_path / result["data"]).read_text())
    assert report["months"][0]["traded_symbols"] == ["S00", "S01"]
    assert len(report["months"][0]["eligible_probabilities"]) == 17
    assert len(report["months"][0]["eligible_logits"]) == 17
    assert all(
        probability == pytest.approx(
            min(1.0, max(0.0, report["months"][0]["eligible_logits"][symbol]))
        )
        for symbol, probability in report["months"][0]["eligible_probabilities"].items()
    )
    assert report["target_horizon_sessions"] == config.strategy.horizon_sessions
    assert report["target_threshold_percent"] == 0.25
    assert all(
        torch.equal(before[name], value)
        for name, value in trainer.model.state_dict().items()
    )


def test_probability_histogram_includes_clipped_endpoints():
    counts = full_history._bin_probabilities(
        [0.0, 0.0009, 0.001, 0.049, 0.05, 0.999, 1.0]
    )
    assert counts.tolist() == [4, 1] + [0] * 17 + [2]


def test_no_eligible_month_returns_explicit_status(tmp_path, synthetic_panel):
    result = full_history.report_full_history(
        synthetic_panel, load_config(), None, tmp_path, "fixture", 0, 1
    )
    assert result == {
        "status": "unavailable", "reason": "no month has 15 eligible stocks"
    }


@pytest.mark.filterwarnings("error::RuntimeWarning")
@pytest.mark.parametrize(("prices", "expected"), [
    ([np.nan, 10, np.nan, 12, np.nan], [10, 10, 11, 12, np.nan]),
    ([np.nan, 10, np.nan], [10, 10, np.nan]),
    ([np.nan, np.nan], [np.nan, np.nan]),
    ([10, 10, 10], [10, 10, 10]),
    ([], []),
])
def test_price_repairs_preserve_boundaries_shape_and_source(prices, expected):
    source = np.array(prices, dtype=float)
    before = source.copy()
    result, _ = full_history._repair_price_history(source)
    np.testing.assert_allclose(result, expected, equal_nan=True)
    np.testing.assert_array_equal(source, before)
    assert result.shape == source.shape
    assert not np.shares_memory(result, source)


@pytest.mark.filterwarnings("error::RuntimeWarning")
@pytest.mark.parametrize("with_gap", [False, True])
def test_despiking_keeps_gaps_from_poisoning_the_score(with_gap):
    expected = 100.0 + np.arange(100) * 0.1
    source = expected.copy()
    source[50] = 1050.0
    if with_gap:
        source[20] = np.nan
    result, counts = full_history._repair_price_history(source)
    np.testing.assert_allclose(result, expected)
    assert counts["spikes"] == 1
    assert counts["interpolated"] == (2 if with_gap else 1)


@pytest.mark.parametrize("value", [0, -1, np.inf])
def test_price_repairs_reject_invalid_observations(value):
    with pytest.raises(MarketDataError, match="positive or missing"):
        full_history._repair_price_history(np.array([10, value, np.nan]))


def _quote_panel(tmp_path, dates, quotes):
    return MarketPanel(
        tuple(date.fromisoformat(d) for d in dates), ("A",),
        np.array(quotes, dtype=float)[:, None], tmp_path / "synthetic", "synthetic",
    )


def test_resolver_uses_observed_month_end_not_future_interpolation(tmp_path):
    panel = _quote_panel(
        tmp_path, ["2024-01-05", "2024-01-30", "2024-01-31", "2024-02-01"],
        [10, np.nan, np.nan, 40],
    )
    repaired = np.array([10, 20, 30, 40], dtype=float)[:, None]
    calendar = full_history._price_calendar(panel, ())
    daily = full_history._resolve_prices(
        panel, repaired, 1, {"A": 1}, calendar, portfolio="traded", purpose="mark",
    )
    assert daily.prices["A"] == 20
    assert daily.fallbacks == []
    end = full_history._resolve_prices(
        panel, repaired, 2, {"A": 1}, calendar, portfolio="traded", purpose="mark",
    )
    assert end.prices["A"] == 10
    assert end.fallbacks[0]["source_date"] == "2024-01-05"
    final = replace(panel, dates=panel.dates[:2], adjusted_close=panel.adjusted_close[:2])
    partial = full_history._resolve_prices(
        final, repaired[:2], 1, {"A": 1}, full_history._price_calendar(final, ()),
        portfolio="bh", purpose="mark",
    )
    assert partial.prices["A"] == 10


def test_bridge_is_limited_to_paired_indexes_across_year_boundary(tmp_path):
    panel = _quote_panel(
        tmp_path, ["2023-12-29", "2024-01-02", "2024-01-03", "2024-01-04"],
        [10, np.nan, np.nan, np.nan],
    )
    calendar = full_history._price_calendar(panel, ((1, 2),))
    for index in (1, 2):
        resolved = full_history._resolve_prices(
            panel, panel.adjusted_close, index, {"A": 1}, calendar,
            portfolio="bh", purpose="mark",
        )
        assert resolved.prices["A"] == 10
        assert resolved.bridged == {"A"}
        assert resolved.fallbacks[0]["source_date"] == "2023-12-29"
    for index, allow in ((2, False), (3, True)):
        with pytest.raises(MarketDataError, match="no permitted observed quote"):
            full_history._resolve_prices(
                panel, panel.adjusted_close, index, {"A": 1}, calendar,
                portfolio="bh", purpose="mark", allow_bridge=allow,
            )


def test_one_session_month_bridge_uses_decision_month_anchor(tmp_path):
    panel = _quote_panel(
        tmp_path, ["2024-01-31", "2024-02-29", "2024-03-01", "2024-03-04"],
        [10, np.nan, np.nan, np.nan],
    )
    calendar = full_history._price_calendar(panel, ((1, 2), (2, 3)))
    bridged = full_history._resolve_prices(
        panel, panel.adjusted_close, 2, {"A": 1}, calendar,
        portfolio="traded", purpose="execution",
    )
    assert bridged.fallbacks[0]["source_date"] == "2024-01-31"
    with pytest.raises(MarketDataError, match="no permitted observed quote"):
        full_history._resolve_prices(
            panel, panel.adjusted_close, 3, {"A": 1}, calendar,
            portfolio="traded", purpose="execution",
        )


def test_resolver_never_uses_a_future_or_arbitrary_older_month_quote(tmp_path):
    panel = _quote_panel(
        tmp_path, ["2023-11-30", "2024-01-02", "2024-01-03", "2024-01-04"],
        [10, np.nan, np.nan, 40],
    )
    calendar = full_history._price_calendar(panel, ((1, 2),))
    with pytest.raises(MarketDataError, match="no permitted observed quote"):
        full_history._resolve_prices(
            panel, panel.adjusted_close, 1, {"A": 1}, calendar,
            portfolio="traded", purpose="execution",
        )
    resolved = full_history._resolve_prices(
        panel, panel.adjusted_close, 1, {}, calendar,
        portfolio="traded", purpose="execution",
    )
    assert np.isnan(resolved.prices["A"])
    assert not resolved.fallbacks


@pytest.mark.parametrize("fractional", [False, True])
def test_quantity_guards_allow_same_month_sells_but_not_stale_buys(fractional):
    guard = full_history._validate_report_quantities
    kwargs = {"portfolio": "bh" if fractional else "traded", "fill_date": date(2024, 1, 3), "fractional": fractional}
    guard({"A": 10}, {"A": 9}, {"A": np.nan}, set(), **kwargs)
    guard({"A": 10}, {"A": 10}, {"A": np.nan}, set(), **kwargs)
    with pytest.raises(MarketDataError, match="buy price: A"):
        guard({"A": 10}, {"A": 11}, {"A": np.nan}, set(), **kwargs)
    with pytest.raises(MarketDataError, match="buy price: A"):
        guard({}, {"A": 1e-15}, {"A": np.nan}, set(), **kwargs)
    with pytest.raises(MarketDataError, match="liquidation: A retained"):
        guard({"A": 10}, {"A": 1}, {"A": 10}, {"A"}, **kwargs)
    guard({"A": 10}, {}, {"A": np.nan}, {"A"}, **kwargs)


def test_fractional_quantity_guard_distinguishes_roundoff_from_an_increase():
    kwargs = {"portfolio": "bh", "fill_date": date(2024, 1, 3), "fractional": True}
    full_history._validate_report_quantities(
        {"A": 10}, {"A": 10 + 5e-12}, {"A": np.nan}, set(), **kwargs,
    )
    with pytest.raises(MarketDataError, match="buy price: A"):
        full_history._validate_report_quantities(
            {"A": 10}, {"A": 10 + 2e-11}, {"A": np.nan}, set(), **kwargs,
        )


@pytest.fixture
def liquidation_panel(tmp_path):
    warmup = tuple(d.date() for d in pd.bdate_range(end="2023-12-29", periods=254))
    dates = warmup + tuple(date.fromisoformat(d) for d in (
        "2024-01-02", "2024-01-03", "2024-01-10", "2024-01-30", "2024-01-31",
        "2024-02-01", "2024-02-02", "2024-02-05", "2024-02-06",
    ))
    symbols = tuple(f"S{i:02d}" for i in range(17))
    time = np.arange(len(dates))
    variation = 0.001 * ((time - 255) ** 2 % 7)
    prices = 80.0 + np.arange(17)[None, :] + time[:, None] * 0.2 + variation[:, None]
    prices[:, 0] = 74.5 + time * 0.1 + variation
    prices[256, 0] = 110.0
    prices[257:261, 0] = np.nan
    prices[261:, 0] = [120.0, 121.0]
    return MarketPanel(dates, symbols, prices, tmp_path / "synthetic", "synthetic")


def _report_config(preprocess=True):
    config = load_config()
    return replace(
        config, data=replace(config.data, preprocess_backtest_prices=preprocess),
        strategy=replace(config.strategy, lookback_sessions=2, number_stocks=2),
        costs=replace(config.costs, commission_bps=0, slippage_bps=0, impact_bps=0),
    )


def test_missing_sale_price_uses_recorded_purchase_price(
    tmp_path, liquidation_panel, monkeypatch,
):
    prices = liquidation_panel.adjusted_close.copy()
    prices[256:261, 0] = np.nan
    panel = replace(liquidation_panel, adjusted_close=prices)
    fills = []
    original_rebalance = full_history.rebalance

    def capture_fill(state, selection, prices, **kwargs):
        result = original_rebalance(state, selection, prices, **kwargs)
        fills.append(result)
        return result

    monkeypatch.setattr(full_history, "rebalance", capture_fill)
    monkeypatch.setattr(
        full_history, "_predict_selection",
        lambda _trainer, _panel, _config, decision_date, fill_date, eligible, **_kwargs:
        lexicographic_top_k(eligible, 2, decision_date=decision_date, fill_date=fill_date),
    )
    result = full_history.report_full_history(
        panel, _report_config(False), None, tmp_path, "fixture", 0, 1, render_plot=False,
    )
    report = json.loads((tmp_path / result["data"]).read_text())
    assert fills[0].fills["S00"] == 100.0
    assert fills[1].fills["S00"] == 100.0
    assert "S00" not in fills[1].state.shares
    assert any(
        event["symbol"] == "S00"
        and event["purpose"] == "execution"
        and event["valuation_date"] == "2024-02-02"
        and event["source_date"] == "2024-01-03"
        and event["price"] == 100.0
        for event in report["price_fallbacks"]
    )


def test_missing_sale_uses_last_price_since_purchase_across_missing_month(
    tmp_path, liquidation_panel, monkeypatch,
):
    dates = liquidation_panel.dates[:256] + tuple(date.fromisoformat(d) for d in (
        "2024-03-01", "2024-03-04", "2024-03-05",
    ))
    matrix = liquidation_panel.adjusted_close[:259].copy()
    matrix[256:258, 0] = np.nan
    panel = replace(liquidation_panel, dates=dates, adjusted_close=matrix)
    fills = []
    original_rebalance = full_history.rebalance

    def capture_fill(state, selection, prices, **kwargs):
        result = original_rebalance(state, selection, prices, **kwargs)
        fills.append(result)
        return result

    monkeypatch.setattr(full_history, "rebalance", capture_fill)
    monkeypatch.setattr(
        full_history, "_predict_selection",
        lambda _trainer, _panel, _config, decision_date, fill_date, eligible, **_kwargs:
        lexicographic_top_k(eligible, 2, decision_date=decision_date, fill_date=fill_date),
    )
    result = full_history.report_full_history(
        panel, _report_config(False), None, tmp_path, "fixture", 0, 1, render_plot=False,
    )
    report = json.loads((tmp_path / result["data"]).read_text())
    assert fills[0].fills["S00"] == 100.0
    assert fills[1].fills["S00"] == 100.0
    assert "S00" not in fills[1].state.shares
    assert any(
        event["symbol"] == "S00" and event["purpose"] == "execution"
        and event["valuation_date"] == "2024-03-04"
        and event["source_date"] == "2024-01-03"
        and event["reason"] == "holding_period_liquidation"
        for event in report["price_fallbacks"]
    )


@pytest.mark.parametrize("preprocess", [False, True])
def test_both_portfolios_use_month_end_quote_then_liquidate_without_hdf_writes(
    tmp_path, liquidation_panel, monkeypatch, preprocess,
):
    source = tmp_path / "prices.h5"
    liquidation_panel.frame().to_hdf(source, key="SP500_Symbols")
    before_hdf = source.read_bytes()
    panel = MarketPanel.from_hdf5(source)
    before_prices = panel.adjusted_close.copy()
    seen = []
    fills = []
    plotted = []
    original_rebalance = full_history.rebalance
    original_plot = full_history._plot

    def select(_trainer, raw_panel, _config, decision_date, fill_date, eligible, **kwargs):
        assert raw_panel is panel
        decision_index = panel.dates.index(decision_date)
        expected = build_monthly_decision(
            panel, decision_index, 2, eligible_symbols=eligible,
        )
        np.testing.assert_array_equal(
            kwargs["prepared_decision"].feature_tensor, expected.feature_tensor,
        )
        seen.append((decision_date, eligible, kwargs["portfolio_state"].account_value))
        return lexicographic_top_k(eligible, 2, decision_date=decision_date, fill_date=fill_date)

    def capture_fill(state, selection, prices, **kwargs):
        result = original_rebalance(state, selection, prices, **kwargs)
        fills.append(result)
        return result

    def capture_plot(path, dates, traded, bh, *args, **kwargs):
        plotted.append((traded.copy(), bh.copy()))
        original_plot(path, dates, traded, bh, *args, **kwargs)

    monkeypatch.setattr(full_history, "_predict_selection", select)
    monkeypatch.setattr(full_history, "rebalance", capture_fill)
    monkeypatch.setattr(full_history, "_plot", capture_plot)
    result = full_history.report_full_history(
        panel, _report_config(preprocess), None, tmp_path, "fixture", 0, 1,
    )
    report = json.loads((tmp_path / result["data"]).read_text())
    assert fills[0].fills["S00"] == 100.0
    assert fills[0].state.shares["S00"] == 500
    assert fills[1].fills["S00"] == 110.0
    assert "S00" not in fills[1].state.shares
    assert "S00" in seen[0][1] and "S00" not in seen[1][1]
    assert seen[1][2] == fills[0].state.account_value
    assert report["months"][1]["bh_holdings"] == 16
    month_end = report["dates"].index("2024-01-31")
    state = fills[0].state
    expected_traded = state.cash + 500 * 110 + state.shares["S01"] * panel.adjusted_close[258, 1]
    assert report["traded_values"][month_end] == pytest.approx(expected_traded)
    bh_shares = 100_000 / 17 / panel.adjusted_close[255]
    assert report["bh_values"][month_end] == pytest.approx(
        bh_shares[0] * 110 + np.dot(bh_shares[1:], panel.adjusted_close[258, 1:])
    )
    assert report["price_preprocessing"]["enabled"] is preprocess
    for portfolio in ("traded", "bh"):
        events = [e for e in report["price_fallbacks"] if e["portfolio"] == portfolio]
        assert any(
            e["valuation_date"] == "2024-01-31" and e["source_date"] == "2024-01-10"
            and e["price"] == 110 and e["reason"] == "same_month" for e in events
        )
        assert any(
            e["valuation_date"] == "2024-02-02" and e["purpose"] == "execution"
            and e["source_date"] == "2024-01-10"
            and e["reason"] == "month_boundary_liquidation" for e in events
        )
        if not preprocess:
            assert any(
                e["valuation_date"] == "2024-02-01" and e["purpose"] == "mark"
                and e["reason"] == "month_boundary_liquidation" for e in events
            )
    np.testing.assert_array_equal(plotted[0][0], report["traded_values"])
    np.testing.assert_array_equal(plotted[0][1], report["bh_values"])
    np.testing.assert_array_equal(panel.adjusted_close, before_prices)
    assert panel.adjusted_close.flags.writeable is False
    assert source.read_bytes() == before_hdf
    assert not {"adjusted_close", "repaired_prices", "quote_history"} & report.keys()
    assert (tmp_path / result["plot"]).read_bytes().startswith(b"\x89PNG")


@pytest.mark.parametrize("column", [0, 16])
def test_fill_quote_does_not_filter_traded_eligibility_or_authorize_bh_purchase(
    tmp_path, liquidation_panel, monkeypatch, column,
):
    from pytaaadl_rl.baselines import no_trade

    prices = liquidation_panel.adjusted_close.copy()
    prices[255, column] = np.nan
    panel = replace(liquidation_panel, adjusted_close=prices)
    repaired, _ = full_history._report_price_matrix(panel, True)
    assert np.isfinite(repaired[255, column])

    traded_targets = []

    def select(_trainer, _panel, _config, decision_date, fill_date, eligible, **kwargs):
        traded_targets.append(tuple(eligible))
        return no_trade(
            eligible, 2, decision_date=decision_date, fill_date=fill_date
        )

    monkeypatch.setattr(full_history, "_predict_selection", select)
    if column == 16:
        bh_targets = []
        original_rebalance_bh = full_history._rebalance_fractional_bh

        def capture_bh(cash, shares, symbols, prices, cost_rate):
            bh_targets.append(tuple(symbols))
            return original_rebalance_bh(cash, shares, symbols, prices, cost_rate)

        monkeypatch.setattr(full_history, "_rebalance_fractional_bh", capture_bh)
    report_stem = "long-aaaaaaaaaaaaaaaa-seed-1-epoch-00001.pt__inverse-bbbbbbbbbbbbbbbb-seed-2-epoch-00002.pt"
    report = full_history.report_full_history(
        panel,
        _report_config(),
        None,
        tmp_path,
        "fixture",
        0,
        1,
        report_stem=report_stem,
    )
    assert report["status"] == "completed"
    assert report["plot"] == f"{report_stem}.png"
    assert report["data"] == f"{report_stem}.json"
    symbol = f"S{column:02d}"
    assert traded_targets
    assert symbol in traded_targets[0]
    assert all(symbol not in target for target in traded_targets[1:])
    if column == 16:
        assert bh_targets
        assert all(symbol not in target for target in bh_targets)


def test_raw_observed_fill_remains_executable_when_despiking_flags_it(
    tmp_path, liquidation_panel, monkeypatch,
):
    prices = liquidation_panel.adjusted_close.copy()
    prices[255, 0] = 1000.0
    panel = replace(liquidation_panel, adjusted_close=prices)
    repaired, metadata = full_history._report_price_matrix(panel, True)
    assert repaired[255, 0] != 1000.0
    assert metadata["repair_counts"]["S00"]["spikes"] > 0
    fills = []
    original = full_history.rebalance

    def select(_trainer, _panel, _config, decision_date, fill_date, eligible, **kwargs):
        return lexicographic_top_k(eligible, 2, decision_date=decision_date, fill_date=fill_date)

    def capture(state, selection, quotes, **kwargs):
        result = original(state, selection, quotes, **kwargs)
        fills.append(result)
        return result

    monkeypatch.setattr(full_history, "_predict_selection", select)
    monkeypatch.setattr(full_history, "rebalance", capture)
    result = full_history.report_full_history(panel, _report_config(), None, tmp_path, "fixture", 0, 1)
    assert result["status"] == "completed"
    assert fills[0].fills["S00"] == 1000.0
    assert fills[0].state.shares["S00"] == 50


def test_report_rejects_retention_after_a_provisional_boundary_mark(
    tmp_path, liquidation_panel, monkeypatch,
):
    def retain(_trainer, _panel, _config, decision_date, fill_date, eligible, **kwargs):
        return lexicographic_top_k(
            ("S00", "S01"), 2, decision_date=decision_date, fill_date=fill_date,
        )

    monkeypatch.setattr(full_history, "_predict_selection", retain)
    with pytest.raises(MarketDataError, match="liquidation: S00 retained"):
        full_history.report_full_history(
            liquidation_panel, _report_config(False), None, tmp_path, "fixture", 0, 1,
        )
    assert not list(tmp_path.glob("full-history*"))


def test_clean_report_is_identical_with_preprocessing_enabled_or_disabled(
    tmp_path, history_panel, monkeypatch,
):
    time = np.arange(len(history_panel.dates))[:, None]
    panel = replace(
        history_panel, adjusted_close=20 * np.exp(time * np.linspace(0.0001, 0.001, 17)[None, :]),
    )

    def select(_trainer, _panel, _config, decision_date, fill_date, eligible, **kwargs):
        return lexicographic_top_k(eligible, 2, decision_date=decision_date, fill_date=fill_date)

    monkeypatch.setattr(full_history, "_predict_selection", select)
    reports = []
    for seed, enabled in enumerate((False, True)):
        result = full_history.report_full_history(panel, _report_config(enabled), None, tmp_path, "fixture", seed, 1)
        reports.append(json.loads((tmp_path / result["data"]).read_text()))
    for key in (
        "dates", "traded_values", "bh_values", "traded", "bh",
        "beat_bh_percent", "beat_BH_pct", "months",
    ):
        assert reports[0][key] == reports[1][key]
    assert not reports[0]["price_fallbacks"] and not reports[1]["price_fallbacks"]
    assert all(not any(counts.values()) for counts in reports[1]["price_preprocessing"]["repair_counts"].values())


@pytest.mark.parametrize("lookback", [1, 2, 21, 252])
@pytest.mark.parametrize("kind", ["random", "constant", "scaled"])
def test_vectorized_monthly_features_match_scalar_exact_windows(tmp_path, lookback, kind):
    rng = np.random.default_rng(31)
    count = 252 + lookback + 1
    prices = 100 * np.exp(np.cumsum(rng.normal(0.0002, 0.01, (count, 4)), axis=0))
    if kind == "constant":
        prices[:] = 100
    elif kind == "scaled":
        prices *= np.array([1e-6, 1, 1000, 1e6])[None, :]
    panel = MarketPanel(
        tuple(d.date() for d in pd.bdate_range("2019-01-01", periods=count)),
        ("A", "B", "C", "D"), prices, tmp_path / "synthetic", "synthetic",
    )
    index = 252 + lookback - 1
    for eligible in (("D", "A", "C"), (), panel.symbols):
        before = build_monthly_decision(panel, index, lookback, eligible_symbols=eligible)
        after = full_history._vectorized_monthly_decision(panel, index, lookback, eligible)
        assert before.eligible_symbols == after.eligible_symbols
        assert before.decision_date == after.decision_date
        assert before.fill_date == after.fill_date
        assert after.feature_tensor.shape == (len(eligible), lookback, 9)
        assert after.feature_tensor.dtype == np.float64
        np.testing.assert_allclose(after.feature_tensor, before.feature_tensor, rtol=1e-12, atol=1e-12)
    future = prices.copy()
    future[index + 1:] *= 100
    changed = replace(panel, adjusted_close=future)
    np.testing.assert_array_equal(
        full_history._vectorized_monthly_decision(panel, index, lookback, panel.symbols).feature_tensor,
        full_history._vectorized_monthly_decision(changed, index, lookback, panel.symbols).feature_tensor,
    )


def test_vectorized_builder_rejects_invalid_history_and_warmup(history_panel):
    matrix = history_panel.adjusted_close.copy()
    matrix[20, 0] = np.nan
    panel = replace(history_panel, adjusted_close=matrix)
    with pytest.raises(MarketDataError, match="invalid feature history"):
        full_history._vectorized_monthly_decision(panel, 503, 252, ("S00",))
    for index, eligible in ((502, ("S00",)), (503, ("S00", "S00")), (503, ("MISSING",))):
        with pytest.raises(MarketDataError, match="invalid explicit eligibility"):
            full_history._vectorized_monthly_decision(panel, index, 252, eligible)
    full_history._vectorized_monthly_decision(panel, 503, 252, ("S01",))


def test_vectorized_builder_matches_scalar_inverse_price_features(history_panel):
    pseudo = PseudoPricePanel.from_inverse_returns(history_panel)
    index = 503
    eligible = ("S00", "S01", "S02")

    scalar = build_monthly_decision(
        history_panel,
        index,
        252,
        eligible_symbols=eligible,
        feature_prices=pseudo.prices,
    )
    vectorized = full_history._vectorized_monthly_decision(
        history_panel,
        index,
        252,
        eligible,
        feature_prices=pseudo.prices,
    )

    assert scalar.eligible_symbols == vectorized.eligible_symbols
    np.testing.assert_allclose(
        vectorized.feature_tensor, scalar.feature_tensor, rtol=1e-12, atol=1e-12
    )


def test_shared_inputs_reuse_daily_features_without_caching_portfolio_state(
    tmp_path, history_panel, monkeypatch,
):
    config = _report_config()
    inputs = full_history.prepare_full_history_inputs(history_panel, config)
    calls = []
    original = full_history._vectorized_monthly_decision

    def capture(*args):
        calls.append(args[1])
        return original(*args)

    monkeypatch.setattr(full_history, "_vectorized_monthly_decision", capture)

    def select(_trainer, _panel, _config, decision_date, fill_date, eligible, **kwargs):
        return lexicographic_top_k(eligible, 2, decision_date=decision_date, fill_date=fill_date)

    monkeypatch.setattr(full_history, "_predict_selection", select)
    first = full_history.report_full_history(
        history_panel, config, None, tmp_path, "fixture", 0, 2, prepared_inputs=inputs,
    )
    first_calls = len(calls)
    assert first_calls > 0
    second = full_history.report_full_history(
        history_panel, config, None, tmp_path, "fixture", 0, 69, prepared_inputs=inputs,
    )
    assert len(calls) == first_calls
    a = json.loads((tmp_path / first["data"]).read_text())
    b = json.loads((tmp_path / second["data"]).read_text())
    assert a["traded_values"] == b["traded_values"]
    assert a["bh_values"] == b["bh_values"]
    assert inputs.features.shape == (*history_panel.shape, 9)
    with pytest.raises(MarketDataError, match="do not match"):
        full_history.report_full_history(
            history_panel, _report_config(False), None, tmp_path, "fixture", 0, 1,
            prepared_inputs=inputs,
        )
    changed_limit = replace(
        config, strategy=replace(config.strategy, maximum_repeated_sessions_per_month=1),
    )
    with pytest.raises(MarketDataError, match="do not match"):
        full_history.report_full_history(
            history_panel, changed_limit, None, tmp_path, "fixture", 0, 1,
            prepared_inputs=inputs,
        )
