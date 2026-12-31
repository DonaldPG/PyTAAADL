from dataclasses import replace
from datetime import date
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from pytaaadl_rl import exposure_experiment
from pytaaadl_rl.config import load_config
from pytaaadl_rl.data import MarketDataError, MarketPanel
from pytaaadl_rl.exposure import EXPOSURE_FEATURE_NAMES, OrdinalExposureController


def _snapshot(decision_date: date, feature_value: float):
    features = [0.0] * len(EXPOSURE_FEATURE_NAMES)
    features[EXPOSURE_FEATURE_NAMES.index("inverse_beats_long_fraction")] = feature_value
    return exposure_experiment.DualScoreSnapshot(
        decision_date=decision_date,
        fill_date=decision_date,
        eligible_symbols=(),
        long_logits={},
        inverse_logits={},
        long_selection=None,
        inverse_selection=None,
        features=tuple(features),
    )


def test_fit_controller_purges_targets_filled_after_fit_cutoff(monkeypatch):
    snapshots = (
        _snapshot(date(2006, 11, 1), 0.25),
        _snapshot(date(2006, 12, 1), 0.75),
        _snapshot(date(2007, 1, 3), 0.50),
    )
    outcomes = {
        date(2006, 11, 1): {
            "next_fill_date": "2006-12-01",
            "next_month_return": 0.1,
            "mean_daily_drawdown": -0.02,
        },
        date(2006, 12, 1): {
            "next_fill_date": "2007-01-03",
            "next_month_return": 0.2,
            "mean_daily_drawdown": -0.03,
        },
        date(2007, 1, 3): {
            "next_fill_date": "2007-02-01",
            "next_month_return": 0.3,
            "mean_daily_drawdown": -0.04,
        },
    }
    captured = {}
    targets = SimpleNamespace(
        labels=np.asarray([0]),
        cut_points=np.asarray([0.5]),
    )

    def fake_fit_targets(returns, drawdowns, *, levels):
        captured["returns"] = tuple(returns)
        captured["drawdowns"] = tuple(drawdowns)
        return targets

    def fake_controller_fit(cls, features, labels, *, levels, regularization=1.0):
        captured["features"] = features.copy()
        return object()

    monkeypatch.setattr(exposure_experiment, "fit_ordinal_targets", fake_fit_targets)
    monkeypatch.setattr(
        OrdinalExposureController, "fit", classmethod(fake_controller_fit)
    )

    exposure_experiment._fit_controller(
        snapshots,
        outcomes,
        exposure_experiment.ExposureSplit(2002, 2006, 2007, 2009),
    )

    assert captured["returns"] == (0.1,)
    assert captured["drawdowns"] == (-0.02,)
    assert captured["features"].shape == (1, len(EXPOSURE_FEATURE_NAMES))
    assert captured["features"][0, EXPOSURE_FEATURE_NAMES.index(
        "inverse_beats_long_fraction"
    )] == 0.25


def test_evaluation_labels_use_fit_cut_points_and_purge_crossing_outcomes():
    snapshots = (
        _snapshot(date(2009, 11, 2), 0.25),
        _snapshot(date(2009, 12, 1), 0.75),
    )
    outcomes = {
        date(2009, 11, 2): {
            "next_fill_date": "2009-12-01",
            "next_month_return": 0.1,
            "mean_daily_drawdown": -0.02,
        },
        date(2009, 12, 1): {
            "next_fill_date": "2010-01-04",
            "next_month_return": 0.2,
            "mean_daily_drawdown": -0.03,
        },
    }

    class LowestClassController:
        def decide(self, features):
            return np.zeros(len(features), dtype=np.int64), np.ones(
                (len(features), 2), dtype=np.float64
            ) / 2

    labels, metrics = exposure_experiment._evaluate_controller_targets(
        snapshots,
        outcomes,
        exposure_experiment.ExposureSplit(2002, 2006, 2007, 2009),
        LowestClassController(),
        np.asarray([0.0, 0.2]),
        np.asarray([-0.1, 0.0]),
        np.asarray([0.5]),
    )

    assert tuple(labels) == (date(2009, 11, 2),)
    assert metrics["controller_eval_month_count"] == 1


def test_truncated_panel_excludes_all_dates_after_development_cutoff():
    panel = MarketPanel(
        dates=(
            date(2023, 12, 28),
            date(2023, 12, 29),
            date(2024, 1, 2),
        ),
        symbols=("AAA", "BBB"),
        adjusted_close=np.asarray(
            [[10.0, 20.0], [11.0, 21.0], [12.0, 22.0]]
        ),
        source_path=Path("synthetic.h5"),
        data_hash="synthetic",
    )

    development = exposure_experiment._truncate_panel(panel, 2023)

    assert development.dates == (date(2023, 12, 28), date(2023, 12, 29))
    assert development.adjusted_close.shape == (2, 2)


def test_exploratory_curve_fits_through_2018_and_spans_full_panel(monkeypatch):
    panel = MarketPanel(
        dates=(date(2002, 1, 2), date(2026, 1, 2)),
        symbols=("AAA",),
        adjusted_close=np.asarray([[10.0], [20.0]]),
        source_path=Path("synthetic.h5"),
        data_hash="synthetic",
    )
    fit_splits = []
    application_splits = []

    monkeypatch.setattr(
        exposure_experiment,
        "_score_history",
        lambda *args, **kwargs: ((), {}, {}, 0, ()),
    )

    def fake_fit_controller(snapshots, outcomes, split):
        fit_splits.append(split)
        return object(), np.asarray([]), np.asarray([]), np.asarray([]), np.asarray([]), 0.5

    def fake_simulate(
        panel, config, snapshots, split, selector, portfolio_name, mark_prices,
    ):
        application_splits.append(split)
        return exposure_experiment.PortfolioPath(
            dates=panel.dates,
            values=np.asarray([100.0, 120.0]),
            decisions=(),
            execution_failures=0,
            price_fallbacks=(),
        )

    monkeypatch.setattr(exposure_experiment, "_fit_controller", fake_fit_controller)
    monkeypatch.setattr(exposure_experiment, "_simulate_portfolio", fake_simulate)

    path = exposure_experiment._exploratory_dynamic_path(
        panel,
        object(),
        object(),
        object(),
        object(),
        panel.adjusted_close,
    )

    assert fit_splits == [exposure_experiment.EXPOSURE_SPLITS[-1]]
    assert fit_splits[0].fit_end_year == 2018
    assert application_splits == [
        exposure_experiment.ExposureSplit(2002, 2018, 2002, 2026)
    ]
    assert dict(zip(path.dates, path.values, strict=True)) == {
        date(2002, 1, 2): 100.0, date(2026, 1, 2): 120.0,
    }


def test_cash_slot_history_changes_only_on_fill_and_starts_in_cash():
    path = exposure_experiment.PortfolioPath(
        dates=(date(2020, 1, 1), date(2020, 1, 2), date(2020, 1, 3), date(2020, 1, 6)),
        values=np.asarray([100.0, 100.0, 101.0, 102.0]),
        decisions=(
            {"fill_date": "2020-01-02", "cash_slot_fraction": 3 / 11},
            {"fill_date": "2020-01-06", "cash_slot_fraction": 0.0},
        ),
        execution_failures=0,
        price_fallbacks=(),
    )

    assert exposure_experiment._cash_slot_history(path) == {
        date(2020, 1, 1): 1.0,
        date(2020, 1, 2): 3 / 11,
        date(2020, 1, 3): 3 / 11,
        date(2020, 1, 6): 0.0,
    }


def test_summary_schema_is_stable_across_splits_with_different_stress_windows():
    paths = {}
    dates = (date(2007, 1, 2), date(2008, 1, 2), date(2009, 1, 2))
    for name in (
        "dynamic",
        "fixed_long",
        "bh",
        "constant_0_slots",
        "long_inverse_rule",
    ):
        paths[name] = exposure_experiment.PortfolioPath(
            dates=dates,
            values=np.asarray([100.0, 101.0, 102.0]),
            decisions=(),
            execution_failures=0,
            price_fallbacks=(),
        )
    controller = OrdinalExposureController(
        levels=12,
        regularization=1.0,
        feature_mean=np.zeros(1),
        feature_scale=np.ones(1),
        threshold_models=(),
    )

    first, _ = exposure_experiment._summarize_split(
        exposure_experiment.ExposureSplit(2002, 2006, 2007, 2009),
        paths,
        controller,
        [1] * 12,
        0,
        0.5,
    )
    second, _ = exposure_experiment._summarize_split(
        exposure_experiment.ExposureSplit(2002, 2010, 2011, 2015),
        paths,
        controller,
        [1] * 12,
        0,
        0.5,
    )

    assert set(first) == set(second)
    assert "constant_0_slots_2007_2008_return" in first


def test_checkpoint_catalog_reads_selected_run_seed_epoch_rows(tmp_path):
    catalog = tmp_path / "selected.csv"
    catalog.write_text(
        "run_id,seed,epoch\n"
        "aaaaaaaaaaaaaaaa,3,7\n"
        "bbbbbbbbbbbbbbbb,5,11\n",
        encoding="utf-8",
    )

    assert exposure_experiment.read_checkpoint_catalog(catalog) == (
        exposure_experiment.ExposureCheckpoint("aaaaaaaaaaaaaaaa", 3, 7),
        exposure_experiment.ExposureCheckpoint("bbbbbbbbbbbbbbbb", 5, 11),
    )

    catalog.write_text(
        "run_id,seed,epoch\naaaaaaaaaaaaaaaa,3,7\naaaaaaaaaaaaaaaa,3,7\n",
        encoding="utf-8",
    )
    with pytest.raises(MarketDataError, match="duplicate checkpoint catalog"):
        exposure_experiment.read_checkpoint_catalog(catalog)


def test_pairwise_sweep_runs_every_catalog_pair_and_writes_pair_metadata(
    tmp_path, monkeypatch,
):
    long_models = (
        exposure_experiment.ExposureCheckpoint("aaaaaaaaaaaaaaaa", 3, 7),
        exposure_experiment.ExposureCheckpoint("bbbbbbbbbbbbbbbb", 5, 11),
    )
    inverse_models = (
        exposure_experiment.ExposureCheckpoint("cccccccccccccccc", 9, 13),
    )
    details = {}
    for model in (*long_models, *inverse_models):
        checkpoint_path = tmp_path / f"{model.run_id}-seed-{model.seed}-epoch-{model.epoch:05d}.pt"
        checkpoint_path.write_bytes(b"fixture")
        details[model] = (
            SimpleNamespace(run_id=model.run_id),
            object(),
            checkpoint_path,
        )
    monkeypatch.setattr(
        exposure_experiment,
        "_catalog_checkpoint_details",
        lambda _root, model, **_kwargs: details[model],
    )
    monkeypatch.setattr(exposure_experiment, "_validate_model_pair", lambda *_args: None)
    calls = []

    def fake_run(long_run, inverse_run, **kwargs):
        calls.append((Path(long_run).name, Path(inverse_run).name, kwargs))
        return {
            "run_id": f"result-{len(calls)}",
            "output_directory": str(kwargs["output_root"]),
            "epoch_plot_count": 1,
            "epoch_plot_files": [str(kwargs["output_root"] / "pair.png")],
            "split_count": 5,
            "snapshot_count": 250,
            "matched_score_pair_count": 1000,
            "holdout_evaluated": False,
        }

    monkeypatch.setattr(
        exposure_experiment, "run_dual_exposure_feasibility", fake_run
    )
    result = exposure_experiment.run_dual_exposure_sweep(
        tmp_path / "long",
        tmp_path / "inverse",
        long_models,
        inverse_models,
        output_root=tmp_path / "sweep",
    )

    assert len(calls) == 2
    assert [(long_id, inverse_id) for long_id, inverse_id, _ in calls] == [
        ("aaaaaaaaaaaaaaaa", "cccccccccccccccc"),
        ("bbbbbbbbbbbbbbbb", "cccccccccccccccc"),
    ]
    assert all(call[2]["plot_all_long_epochs"] is False for call in calls)
    assert result["pair_count"] == 2
    assert result["plot_count"] == 2
    assert result["pairs"][0]["long_model"]["checkpoint_filename"].endswith(".pt")
    assert result["pairs"][0]["inverse_model"]["checkpoint_filename"].endswith(".pt")
    assert (tmp_path / "sweep" / "sweep-manifest.json").is_file()


def test_completed_pair_manifest_resolves_plot_paths_and_checks_files(tmp_path):
    pair_dir = tmp_path / "pair"
    run_dir = pair_dir / "run-id"
    run_dir.mkdir(parents=True)
    (run_dir / "pair.png").write_bytes(b"png")
    manifest_path = run_dir / "run-manifest.json"
    manifest_path.write_text(
        '{"status":"completed","run_id":"run-id",'
        '"files":["pair.png"],"split_count":5,"snapshot_count":10,'
        '"matched_score_pair_count":20,"locked_holdout_evaluated":false,'
        '"long_model":{},"inverse_model":{}}',
        encoding="utf-8",
    )

    result = exposure_experiment._result_from_pair_manifest(manifest_path)

    assert result["epoch_plot_files"] == [str(run_dir / "pair.png")]
    assert result["output_directory"] == str(run_dir)
    (run_dir / "pair.png").unlink()
    with pytest.raises(MarketDataError, match="missing files"):
        exposure_experiment._result_from_pair_manifest(manifest_path)


@pytest.mark.parametrize("changed_curve", [False, True])
def test_replot_preserves_curves_and_rejects_changed_reconstruction(
    tmp_path, monkeypatch, changed_curve,
):
    root = tmp_path / "sweep"
    run = root / "pair" / "run"
    run.mkdir(parents=True)
    report_path = run / "full-history__pair.json"
    plot_path = report_path.with_suffix(".png")
    plot_path.write_bytes(b"original")
    original = {
        "status": "completed", "seed": 3, "selected_epoch": 7,
        "dates": ["2020-01-01", "2020-01-02"],
        "traded_values": [100.0, 120.0], "bh_values": [100.0, 105.0],
        "dynamic_exposure_values": [100.0, 110.0],
        "dynamic_exposure_fit_end_year": 2018,
        "traded": {}, "bh": {}, "months": [],
        "train_score": 0.5, "beat_bh_percent": 50.0, "beat_BH_pct": 50.0,
    }
    report_path.write_text(json.dumps(original))
    manifest_path = run / "run-manifest.json"
    manifest_path.write_text(json.dumps({
        "status": "completed", "files": [plot_path.name, report_path.name],
        "input_hashes": {
            "long_checkpoint": "checkpoint", "inverse_checkpoint": "checkpoint",
            "full_history_panel": "panel",
        },
    }))
    (root / "sweep-manifest.json").write_text(json.dumps({
        "status": "completed",
        "pairs": [{
            "output_directory": str(run), "epoch_plot_count": 1,
            "epoch_plot_files": [str(plot_path)],
            "long_model": {"run_id": "a" * 16, "seed": 3, "epoch": 7},
            "inverse_model": {"run_id": "b" * 16, "seed": 9, "epoch": 13},
        }],
    }))
    config = load_config()
    config = replace(config, strategy=replace(config.strategy, number_stocks=11))
    inverse_config = replace(
        config, strategy=replace(config.strategy, price_mode="inverse_daily_returns"),
    )
    panel = MarketPanel(
        (date(2020, 1, 1), date(2020, 1, 2)), ("AAA",),
        np.asarray([[10.0], [11.0]]), tmp_path / "synthetic", "panel",
    )
    monkeypatch.setattr(
        exposure_experiment, "_load_frozen_model",
        lambda _run, run_id, *_args: (
            config if run_id == "a" * 16 else inverse_config,
            None, {}, "checkpoint",
        ),
    )
    monkeypatch.setattr(exposure_experiment, "load_market_panel", lambda *_a, **_kw: panel)
    monkeypatch.setattr(
        exposure_experiment, "_report_price_matrix", lambda *_a: (panel.adjusted_close, {}),
    )
    monkeypatch.setattr(exposure_experiment, "_full_history_split_overlay", lambda *_a: None)
    monkeypatch.setattr(
        exposure_experiment, "_exploratory_dynamic_path",
        lambda *_a: exposure_experiment.PortfolioPath(
            panel.dates, np.asarray([100.0, 111.0 if changed_curve else 110.0]),
            ({"fill_date": "2020-01-02", "cash_slot_fraction": 3 / 11},),
            0, (),
        ),
    )
    if changed_curve:
        with pytest.raises(MarketDataError, match="differ from the original"):
            exposure_experiment.replot_dual_exposure_sweep(root, tmp_path, tmp_path)
        assert json.loads(report_path.read_text()) == original
        assert plot_path.read_bytes() == b"original"
    else:
        result = exposure_experiment.replot_dual_exposure_sweep(root, tmp_path, tmp_path)
        assert result["plot_count"] == 1
        saved = json.loads(report_path.read_text())
        for key in ("dates", "traded_values", "bh_values", "dynamic_exposure_values"):
            assert saved[key] == original[key]
        assert saved["dynamic_cash_slot_fractions"] == [1.0, 3 / 11]
        assert plot_path.read_bytes().startswith(b"\x89PNG")
        manifest = json.loads(manifest_path.read_text())
        assert manifest["plot_rendering"]["version"] == 2
        assert "full-history__pair-monthly-decisions.csv" in manifest["files"]
        monkeypatch.setattr(
            exposure_experiment, "_exploratory_dynamic_path",
            lambda *_a: pytest.fail("saved full-history cash slots should be reused"),
        )
        exposure_experiment.replot_dual_exposure_sweep(root, tmp_path, tmp_path)
