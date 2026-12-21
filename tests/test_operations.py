from __future__ import annotations

from dataclasses import replace
from datetime import datetime
from hashlib import sha256
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch

from pytaaadl_rl.artifacts import (
    RunManifest,
    append_event,
    file_sha256,
    load_manifest,
    new_run,
    run_lock,
    save_manifest,
)
from pytaaadl_rl import cli
from pytaaadl_rl.cli import build_parser
from pytaaadl_rl.config import (
    ConfigError,
    config_dict,
    config_from_dict,
    load_config,
    write_config_toml,
)
from pytaaadl_rl.data import (
    MarketDataError,
    MarketPanel,
    audit_market_panel,
    load_market_panel,
    panel_with_price_mode,
)
from pytaaadl_rl.features import FeatureNormalizer
from pytaaadl_rl.policy import StockSelectionPolicy
from pytaaadl_rl.environment import PortfolioState
from pytaaadl_rl import experiments
from pytaaadl_rl import evaluation
from pytaaadl_rl.experiments import load_trainer_checkpoint
from pytaaadl_rl.training import ReinforceTrainer, TrainingConfig, TrainingDecision


def _config(tmp_path: Path):
    source = tmp_path / "experiment.toml"
    source.write_text(
        """
[data]
hdf5_path = "market.h5"
symbols_path = "symbols.txt"

[artifacts]
root = "runs"
""".strip(),
        encoding="utf-8",
    )
    return load_config(source)


def test_config_rejects_unknown_keys_and_resolves_relative_paths(tmp_path) -> None:
    config = _config(tmp_path)
    assert config.data.hdf5_path == (tmp_path / "market.h5").resolve()
    assert config.artifacts.root == (tmp_path / "runs").resolve()
    source = tmp_path / "bad.toml"
    source.write_text("[strategy]\nunknown = 1\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="unknown config key"):
        load_config(source)
    source.write_text("[costs]\nfractional_shares = true\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="must be false"):
        load_config(source)


def test_fixed_withheld_symbols_config_resolves_and_round_trips(tmp_path) -> None:
    fixed = tmp_path / "fixed-withheld.txt"
    fixed.write_text("AAPL\nMSFT\n")
    source = tmp_path / "experiment.toml"
    source.write_text(
        """
[data]
hdf5_path = "market.h5"
symbols_path = "symbols.txt"

[training]
fixed_withheld_symbols_path = "fixed-withheld.txt"

[artifacts]
root = "runs"
""".strip()
    )

    config = load_config(source)
    assert config.training.fixed_withheld_symbols_path == fixed.resolve()
    destination = tmp_path / "round-trip.toml"
    write_config_toml(config, destination)
    assert load_config(destination).training == config.training

    source.write_text(
        """
[training]
fixed_withheld_symbols_path = "missing.txt"
""".strip()
    )
    with pytest.raises(ConfigError, match="existing file"):
        load_config(source)


def test_fixed_withheld_symbols_are_included_in_total_sample(
    synthetic_panel, tmp_path
) -> None:
    fixed = tmp_path / "fixed-withheld.txt"
    fixed.write_text("AAPL\nMSFT\n")
    fixed_symbols = experiments.load_fixed_withheld_symbols(
        fixed, synthetic_panel.universe_symbols
    )

    first = experiments.choose_withheld_symbols(
        synthetic_panel, 0.75, 23, fixed_symbols
    )
    second = experiments.choose_withheld_symbols(
        synthetic_panel, 0.75, 23, fixed_symbols
    )

    assert first == second
    assert len(first) == 3
    assert set(fixed_symbols) <= set(first)

    duplicate = tmp_path / "duplicate.txt"
    duplicate.write_text("AAPL\nAAPL\n")
    with pytest.raises(MarketDataError, match="duplicates"):
        experiments.load_fixed_withheld_symbols(
            duplicate, synthetic_panel.universe_symbols
        )
    unknown = tmp_path / "unknown.txt"
    unknown.write_text("UNKNOWN\n")
    with pytest.raises(MarketDataError, match="unknown symbols"):
        experiments.load_fixed_withheld_symbols(
            unknown, synthetic_panel.universe_symbols
        )
    with pytest.raises(MarketDataError, match="exceeds"):
        experiments.choose_withheld_symbols(
            synthetic_panel, 0.25, 23, fixed_symbols
        )


def test_relative_score_config_defaults_round_trips_and_is_strict(tmp_path) -> None:
    config = _config(tmp_path)
    assert config.training.relative_score_weight == 0.0
    enabled = replace(
        config,
        training=replace(config.training, relative_score_weight=0.1),
    )
    destination = tmp_path / "round-trip.toml"
    write_config_toml(enabled, destination)
    loaded = load_config(destination)
    assert loaded.training.relative_score_weight == 0.1
    old_payload = config_dict(enabled)
    old_payload["training"].pop("relative_score_weight")
    assert config_from_dict(old_payload).training.relative_score_weight == 0.0

    for value in ("-0.1", "nan", "inf", "true"):
        source = tmp_path / "invalid.toml"
        source.write_text(f"[training]\nrelative_score_weight = {value}\n")
        with pytest.raises(ConfigError, match="nonnegative|finite|numeric"):
            load_config(source)


def test_inverse_price_mode_defaults_round_trips_and_is_strict(tmp_path) -> None:
    config = _config(tmp_path)
    assert config.strategy.price_mode == "raw"
    enabled = replace(
        config,
        strategy=replace(config.strategy, price_mode="inverse_daily_returns"),
    )
    destination = tmp_path / "inverse.toml"
    write_config_toml(enabled, destination)
    assert load_config(destination).strategy.price_mode == "inverse_daily_returns"
    old_payload = config_dict(enabled)
    old_payload["strategy"].pop("price_mode")
    assert config_from_dict(old_payload).strategy.price_mode == "raw"

    source = tmp_path / "invalid.toml"
    source.write_text('[strategy]\nprice_mode = "short"\n')
    with pytest.raises(ConfigError, match="price_mode must be"):
        load_config(source)


def test_inverse_price_panel_uses_reciprocal_factors_and_resets_after_missing() -> None:
    dates = pd.bdate_range("2024-01-02", periods=4)
    raw = np.asarray(
        [
            [100.0, 50.0],
            [101.2, 49.0],
            [np.nan, 49.98],
            [99.5, 50.98],
        ]
    )
    panel = MarketPanel(
        dates=tuple(value.date() for value in dates),
        symbols=("A", "B"),
        adjusted_close=raw,
        source_path=__file__,
        data_hash="fixture",
    )

    transformed = panel_with_price_mode(panel, "inverse_daily_returns")

    assert transformed.price_mode == "inverse_daily_returns"
    assert transformed.adjusted_close[0].tolist() == [100.0, 100.0]
    assert transformed.adjusted_close[1, 0] == pytest.approx(100.0 / 1.012)
    assert transformed.adjusted_close[1, 1] == pytest.approx(100.0 / 0.98)
    assert np.isnan(transformed.adjusted_close[2, 0])
    assert transformed.adjusted_close[3, 0] == 100.0
    raw_returns = raw[1:] / raw[:-1] - 1.0
    inverse_returns = (
        transformed.adjusted_close[1:]
        / transformed.adjusted_close[:-1]
        - 1.0
    )
    valid = np.isfinite(raw_returns)
    np.testing.assert_allclose(
        inverse_returns[valid],
        1.0 / (1.0 + raw_returns[valid]) - 1.0,
        rtol=1e-12,
        atol=1e-12,
    )
    np.testing.assert_array_equal(
        panel.adjusted_close,
        raw,
    )


def test_inverse_price_panel_supports_raw_gains_above_one_hundred_percent() -> None:
    panel = MarketPanel(
        dates=tuple(pd.bdate_range("2024-01-02", periods=2).date),
        symbols=("A",),
        adjusted_close=np.asarray([[100.0], [200.0]]),
        source_path=__file__,
        data_hash="fixture",
    )

    transformed = panel_with_price_mode(panel, "inverse_daily_returns")
    assert transformed.adjusted_close[:, 0] == pytest.approx([100.0, 50.0])


def test_backtest_preprocessing_config_is_optional_and_strict(tmp_path):
    assert _config(tmp_path).data.preprocess_backtest_prices is True
    source = tmp_path / "plot.toml"
    source.write_text("[data]\npreprocess_backtest_prices = false\n")
    assert load_config(source).data.preprocess_backtest_prices is False
    assert load_config(source, overrides=["data.preprocess_backtest_prices=true"]).data.preprocess_backtest_prices
    for value in ('"true"', "1", "0.0"):
        source.write_text(f"[data]\npreprocess_backtest_prices = {value}\n")
        with pytest.raises(ConfigError, match="must be boolean"):
            load_config(source)


def test_backtest_plot_config_defaults_round_trips_and_is_strict(tmp_path):
    config = _config(tmp_path)
    assert config.artifacts.seed_backtest_plot is True
    assert config.artifacts.epoch_backtest_plots == "score"
    source = tmp_path / "plot.toml"
    source.write_text("[artifacts]\nseed_backtest_plot = false\nepoch_backtest_plots = true\n")
    enabled = load_config(source)
    assert enabled.artifacts.seed_backtest_plot is False
    assert enabled.artifacts.epoch_backtest_plots is True
    assert load_config(source, overrides=["artifacts.epoch_backtest_plots=false"]).artifacts.epoch_backtest_plots is False
    assert load_config(source, overrides=["artifacts.epoch_backtest_plots=score"]).artifacts.epoch_backtest_plots == "score"
    destination = tmp_path / "round-trip.toml"
    write_config_toml(enabled, destination)
    assert load_config(destination).artifacts == enabled.artifacts
    scored = replace(enabled, artifacts=replace(enabled.artifacts, epoch_backtest_plots="score"))
    write_config_toml(scored, destination)
    assert load_config(destination).artifacts == scored.artifacts
    payload = config_dict(enabled)
    assert config_from_dict(payload).artifacts.epoch_backtest_plots is True
    assert config_from_dict(payload).artifacts.seed_backtest_plot is False
    payload["artifacts"].pop("epoch_backtest_plots")
    payload["artifacts"].pop("seed_backtest_plot")
    assert config_from_dict(payload).artifacts.epoch_backtest_plots == "score"
    assert config_from_dict(payload).artifacts.seed_backtest_plot is True
    for key in ("seed_backtest_plot", "epoch_backtest_plots"):
        for value in ('"true"', "1", "0.0"):
            source.write_text(f"[artifacts]\n{key} = {value}\n")
            with pytest.raises(ConfigError, match="must be boolean"):
                load_config(source)


def test_train_score_config_round_trips_and_validates(tmp_path):
    source = tmp_path / "score.toml"
    source.write_text(
        "[artifacts]\nscore_threshold_sharpe_gain_dd = [1.7, 0.4, -0.08]\n"
        "score_min_train_score = 0.6\n"
    )
    config = load_config(source)
    assert config.artifacts.score_threshold_sharpe_gain_dd == (1.7, 0.4, -0.08)
    assert config.artifacts.score_min_train_score == 0.6
    destination = tmp_path / "round-trip.toml"
    write_config_toml(config, destination)
    assert load_config(destination).artifacts == config.artifacts
    payload = config_dict(config)
    assert config_from_dict(payload).artifacts == config.artifacts
    payload["artifacts"].pop("score_threshold_sharpe_gain_dd")
    payload["artifacts"].pop("score_min_train_score")
    defaults = config_from_dict(payload).artifacts
    assert defaults.score_threshold_sharpe_gain_dd == (1.65, 0.5, -0.0725)
    assert defaults.score_min_train_score == 0.5
    for text in (
        "score_threshold_sharpe_gain_dd = [1.65, 0.5]",
        'score_threshold_sharpe_gain_dd = [1.65, "0.5", -0.07]',
        "score_min_train_score = 1.5",
    ):
        source.write_text(f"[artifacts]\n{text}\n")
        with pytest.raises(ConfigError):
            load_config(source)


def test_cli_help_lists_operational_commands() -> None:
    help_text = build_parser().format_help()
    assert "audit" in help_text
    assert "train" in help_text
    assert "evaluate" in help_text
    assert "recommend" in help_text
    assert "report" in help_text
    assert "sample-configs" in help_text


@pytest.mark.parametrize("folder", [None, Path("prove_above_p55")])
def test_train_artifact_root_is_beneath_configured_base(
    tmp_path, monkeypatch, folder,
) -> None:
    config_path = tmp_path / "experiment.toml"
    config_path.write_text(
        """
[data]
hdf5_path = "market.h5"
symbols_path = "symbols.txt"

[artifacts]
root = "../pyTAAA_runs/rl-mode"
""".strip(),
        encoding="utf-8",
    )
    args = build_parser().parse_args([
        "train", "--config", str(config_path),
        *([] if folder is None else ["--artifact-root", str(folder)]),
    ])
    captured = {}
    monkeypatch.setattr(
        cli, "train_run", lambda config, **kwargs: captured.setdefault("config", config) or {}
    )

    cli._train(args)

    base = (tmp_path.parent / "pyTAAA_runs").resolve()
    expected_name = folder if folder is not None else Path("rl-mode")
    assert captured["config"].artifacts.root == base / expected_name


@pytest.mark.parametrize("folder", [Path("/tmp/artifacts"), Path("..")])
def test_train_artifact_root_cannot_escape_configured_base(
    tmp_path, monkeypatch, folder,
) -> None:
    args = build_parser().parse_args([
        "train", "--config", str(tmp_path / "missing.toml"),
        "--artifact-root", str(folder),
    ])
    config = _config(tmp_path)
    monkeypatch.setattr(cli, "_resolved", lambda _args: config)
    with pytest.raises(ConfigError, match="artifact-root"):
        cli._train(args)


def test_synthetic_audit_reports_coverage_and_repeat_exclusions(tmp_path) -> None:
    dates = pd.date_range("2024-01-02", periods=10, freq="B")
    pd.DataFrame(
        [[100.0, 20.0]] + [[100.0, 20.0 + index ** 2] for index in range(1, 10)],
        index=dates.strftime("%Y-%m-%d"),
        columns=["AAPL", "MSFT"],
    ).to_hdf(tmp_path / "market.h5", key="SP500_Symbols")
    symbols = tmp_path / "symbols.txt"
    symbols.write_text("AAPL\nMSFT\nMISSING\n", encoding="utf-8")
    panel = load_market_panel(
        tmp_path / "market.h5",
        symbols_path=symbols,
    )

    audit = audit_market_panel(panel, symbols)

    assert audit["shape"] == [10, 2]
    assert audit["missing_from_hdf5"] == ["MISSING"]
    assert audit["coverage_summary"]["minimum_coverage"] == 1.0
    assert audit["repeated_price_exclusions_summary"] == {
        "stock_month_count": 1,
        "unique_symbols": 1,
        "unique_months": 1,
        "maximum_repeat_sessions": 9,
        "maximum_allowed": 5,
        "top_symbols": [("AAPL", 1)],
        "top_months": [("2024-01", 1)],
    }


def test_artifacts_duplicate_and_stale_lock_recovery(tmp_path) -> None:
    config = _config(tmp_path)
    run_dir, manifest = new_run(config, {"hdf5": "a", "symbols": "b"})
    assert json.loads((run_dir / "manifest.json").read_text())["run_id"] == manifest.run_id
    with pytest.raises(Exception, match="duplicate run ID"):
        new_run(config, {"hdf5": "a", "symbols": "b"})
    (run_dir / ".lock.json").write_text(
        '{"pid": 99999999, "created_at": "2024-01-01T00:00:00Z"}',
        encoding="utf-8",
    )
    with run_lock(run_dir, recover_stale=True):
        assert (run_dir / ".lock.json").is_file()
    assert not (run_dir / ".lock.json").exists()


def test_manifest_and_event_timestamps_use_local_minute_format(tmp_path) -> None:
    config = _config(tmp_path)
    run_dir, manifest = new_run(config, {"hdf5": "a", "symbols": "b"})
    save_manifest(run_dir, manifest)
    append_event(run_dir, {"event": "test"})

    saved = json.loads((run_dir / "manifest.json").read_text())
    event = json.loads((run_dir / "events.jsonl").read_text().splitlines()[0])
    for timestamp in (saved["created_at"], saved["updated_at"], event["timestamp"]):
        assert datetime.strptime(timestamp, "%Y-%m-%d_%H-%M")


def test_training_manifest_records_resolved_auto_device(tmp_path, monkeypatch) -> None:
    config = _config(tmp_path)
    monkeypatch.setattr(experiments, "load_market_panel", lambda *args, **kwargs: None)
    monkeypatch.setattr(experiments, "_input_hashes", lambda _config: {})

    def stop_after_manifest(*args, **kwargs):
        raise RuntimeError("stop after manifest")

    monkeypatch.setattr(experiments, "run_lock", stop_after_manifest)
    with pytest.raises(RuntimeError, match="stop after manifest"):
        experiments.train_run(config)
    manifests = list(config.artifacts.root.glob("*/manifest.json"))
    assert len(manifests) == 1
    manifest = json.loads(manifests[0].read_text())
    assert manifest["resolved_config"]["training"]["device"] == str(
        experiments.resolve_device("auto")
    )


def test_progress_metrics_use_net_account_values_and_zero_risk_free_rate() -> None:
    results = [
        SimpleNamespace(
            account_value_after=value,
            selection=SimpleNamespace(fill_date=pd.Timestamp(date).date()),
            status="SELECTED",
            reward=None,
        )
        for value, date in [(99.0, "2021-01-04"), (110.0, "2021-02-02"), (105.0, "2021-03-02")]
    ]
    metrics = evaluation._progress_metrics(results, 100.0)
    returns = np.array([0.10, 105.0 / 110.0 - 1.0])
    assert metrics["terminal_account_value"] == 105.0
    assert "stock_sleeve" not in metrics
    assert metrics["monthly_returns"] == pytest.approx(returns)
    assert metrics["sharpe_ratio"] == pytest.approx(
        returns.mean() / returns.std(ddof=1) * np.sqrt(12.0)
    )
    for item in results:
        item.account_value_after = 100.0
    assert evaluation._progress_metrics(results, 100.0)["sharpe_ratio"] is None


def test_backtest_uses_repeat_excluded_reward_prices(tmp_path, monkeypatch) -> None:
    dates = pd.to_datetime(["2020-01-02", "2020-01-03", "2020-02-03", "2020-02-04"])
    panel = MarketPanel(
        dates=tuple(value.date() for value in dates),
        symbols=("A",),
        adjusted_close=np.array([[10.0], [10.0], [15.0], [15.0]]),
        source_path=tmp_path / "synthetic",
        data_hash="synthetic",
    )
    monkeypatch.setattr(
        MarketPanel, "repeated_price_month_exclusions",
        lambda self, **kwargs: {(2020, 1, "A"): 6},
    )
    from pytaaadl_rl.environment import run_monthly_backtest
    from pytaaadl_rl.baselines import lexicographic_top_k

    results = run_monthly_backtest(
        panel,
        lambda decision, fill, eligible: lexicographic_top_k(
            eligible, 1, decision_date=decision, fill_date=fill
        ),
        initial_account_value=100.0,
        number_stocks=1, commission_bps=0.0, slippage_bps=0.0,
        eligibility_function=lambda _index: ("A",),
    )
    assert results[0].reward == pytest.approx(0.0)
    assert "stock_sleeve" not in evaluation.account_metrics(results, 100.0)


@pytest.mark.parametrize("risk_metric", ["sortino", "sharpe"])
@pytest.mark.parametrize("epochs", [100, 100000])
def test_training_progress_formats_aligned_display_values(risk_metric, epochs) -> None:
    policy = {
        "terminal_account_value": 116318.15,
        "sharpe_ratio": 1.167544289937077,
        "sortino_ratio": 1.267544289937077,
        "execution_data_unavailable": 0,
    }
    basket = {
        "terminal_account_value": 117045.57,
        "sharpe_ratio": 1.1995992713358585,
        "sortino_ratio": 1.2995992713358585,
        "execution_data_unavailable": 0,
    }

    row = experiments._training_table_row(
        seed=0,
        epoch=1,
        epochs=epochs,
        policy_metrics=policy,
        benchmark_metrics=basket,
        beat_basket=True,
        new_high_risk=True,
        new_best_value_risk=True,
        risk_metric=risk_metric,
        calibration_value=12345.6789,
        new_best_calibration=True,
    )

    assert "116,318" in row
    assert ("1.268" if risk_metric == "sortino" else "1.168") in row
    assert "117,045" in row
    assert ("1.300" if risk_metric == "sortino" else "1.200") in row
    assert "12,345" in row
    header = experiments._training_table_header(epochs=epochs, risk_metric=risk_metric)
    assert "stock_sortino" not in header
    assert "invested/cash" not in header
    assert "unavailable" not in header
    assert "validation" not in header
    assert "window" not in header
    assert row.split()[2] == "116,318"
    assert "0/0" not in row
    lines = header.splitlines()
    assert len(lines) == 5
    assert all(len(line) == len(row) for line in lines)
    assert len(row) <= 140
    assert lines[-1].split() == [
        "-" * width for _, width in experiments._training_table_columns(epochs, risk_metric)
    ]
    offset = 0
    for label, width in experiments._training_table_columns(epochs, risk_metric):
        assert "\n".join(
            line[offset:offset + width].strip()
            for line in lines[:-1] if line[offset:offset + width].strip()
        ) == label
        offset += width + 2
    assert row.split()[-4:] == ["x", "x", "x", "x"]
    assert experiments._formatted_progress_metrics(policy, basket) == {
        "policy_value": "116,318",
        "policy_sortino": "1.268",
        "basket_value": "117,045",
        "basket_sortino": "1.300",
        "unavailable_fills": "0/0",
    }


def test_relabel_training_decisions_preserves_features(tmp_path) -> None:
    dates = pd.bdate_range("2020-01-01", periods=30)
    prices = np.column_stack(
        [
            np.linspace(100.0, 130.0, len(dates)),
            np.linspace(100.0, 105.0, len(dates)),
        ]
    )
    panel = MarketPanel(
        dates=tuple(value.date() for value in dates),
        symbols=("A", "B"),
        adjusted_close=prices,
        source_path=tmp_path / "synthetic",
        data_hash="synthetic",
    )
    pseudo = experiments.PseudoPricePanel.from_market_panel(
        panel, np.ones(len(dates), dtype=bool)
    )
    decision = TrainingDecision(
        stock_features=torch.randn(2, 3, 9),
        global_context=torch.zeros(3),
        labels=torch.zeros(2),
        label_mask=torch.ones(2, dtype=torch.bool),
        reward=0.0,
        symbols=("A", "B"),
        fill_date=dates[1].date(),
    )

    relabeled = experiments.relabel_training_decisions(
        (decision,),
        panel,
        pseudo,
        horizon_sessions=5,
        threshold_percent=2.0,
    )[0]

    assert relabeled.stock_features is decision.stock_features
    assert relabeled.symbols == decision.symbols
    assert relabeled.fill_date == decision.fill_date
    assert relabeled.labels.tolist() != decision.labels.tolist()
    assert relabeled.horizon_gains.shape == (2,)
    expected = prices[6] / prices[1] - 1.0
    torch.testing.assert_close(
        relabeled.horizon_gains,
        torch.from_numpy(expected),
    )


def test_relabel_training_decisions_rejects_invalid_active_prices(
    tmp_path,
) -> None:
    dates = pd.bdate_range("2020-01-01", periods=12)
    prices = np.full((len(dates), 2), 100.0)
    panel = MarketPanel(
        dates=tuple(value.date() for value in dates),
        symbols=("A", "B"),
        adjusted_close=prices,
        source_path=tmp_path / "synthetic",
        data_hash="synthetic",
    )
    pseudo = replace(
        experiments.PseudoPricePanel.from_market_panel(panel),
        prices=np.where(
            np.arange(len(dates))[:, None] == 6,
            np.array([[0.0, 100.0]]),
            prices,
        ),
    )
    decision = TrainingDecision(
        stock_features=torch.zeros((2, 2, 9)),
        global_context=torch.zeros(3),
        labels=torch.zeros(2),
        label_mask=torch.ones(2, dtype=torch.bool),
        reward=0.0,
        symbols=("A", "B"),
        fill_date=dates[1].date(),
    )

    with pytest.raises(MarketDataError, match="invalid active fill or endpoint price"):
        experiments.relabel_training_decisions(
            (decision,), panel, pseudo, horizon_sessions=5, threshold_percent=2.0
        )


def test_build_training_decisions_skips_invalid_active_prices_with_reason(
    synthetic_panel,
) -> None:
    from pytaaadl_rl.features import monthly_decision_indexes
    from pytaaadl_rl.splits import PseudoPricePanel

    panel = synthetic_panel
    decision_index, _ = next(
        pair for pair in monthly_decision_indexes(panel) if pair[0] >= 260
    )
    permitted = np.zeros(len(panel.dates), dtype=bool)
    permitted[decision_index - 260 : decision_index + 80] = True
    config = replace(
        load_config(),
        strategy=replace(
            load_config().strategy, lookback_sessions=2, horizon_sessions=21
        ),
    )
    pseudo = PseudoPricePanel.from_market_panel(panel, permitted)
    with pytest.warns(RuntimeWarning, match="skipping training decision"):
        baseline, baseline_metadata = experiments.build_training_decisions(
            panel,
            config,
            pseudo=pseudo,
            permitted=permitted,
            withheld=(),
        )
    target_metadata = next(
        row for row in baseline_metadata
        if row["decision_date"] == panel.dates[decision_index].isoformat()
    )
    target_decision = baseline[
        baseline_metadata.index(target_metadata)
    ]
    invalid_prices = pseudo.prices.copy()
    fill_index = panel.dates.index(
        pd.Timestamp(target_metadata["fill_date"]).date()
    )
    invalid_prices[
        fill_index, panel.symbols.index(target_decision.symbols[0])
    ] = 0.0
    invalid_pseudo = replace(pseudo, prices=invalid_prices)

    with pytest.warns(RuntimeWarning, match="skipping training decision"):
        decisions, metadata = experiments.build_training_decisions(
            panel,
            config,
            pseudo=invalid_pseudo,
            permitted=permitted,
            withheld=(),
        )

    assert all(
        row["fill_date"] != panel.dates[fill_index].isoformat()
        for row in metadata
    )
    assert decisions or metadata == []


def test_adaptive_threshold_uses_improvement_and_decline_schedule(tmp_path) -> None:
    config = replace(
        _config(tmp_path),
        training=replace(
            load_config(tmp_path / "experiment.toml").training,
            adaptive_threshold_enabled=True,
            adaptive_threshold_increase=0.1,
            adaptive_threshold_decrease=0.05,
            adaptive_threshold_patience=6,
            adaptive_threshold_minimum=0.0,
            adaptive_threshold_maximum=2.0,
        ),
    )
    assert experiments._initial_threshold_percent(config) == 0.0

    increased = experiments._adaptive_threshold_update(
        current_threshold=0.5,
        policy_risk=1.5,
        basket_risk=1.2,
        best_policy_risk=1.4,
        epochs_since_high=0,
        config=config,
    )
    assert increased[:4] == (0.6, 1.5, 0, True)
    assert increased[4] == "new_policy_risk_high_and_beat_basket"

    decreased = experiments._adaptive_threshold_update(
        current_threshold=0.5,
        policy_risk=1.0,
        basket_risk=1.2,
        best_policy_risk=1.5,
        epochs_since_high=5,
        config=config,
    )
    assert decreased[:4] == (0.45, 1.5, 0, False)
    assert decreased[4] == "no_new_policy_risk_high"

    reset_by_high = experiments._adaptive_threshold_update(
        current_threshold=0.5,
        policy_risk=1.4,
        basket_risk=1.5,
        best_policy_risk=1.3,
        epochs_since_high=5,
        config=config,
    )
    assert reset_by_high == (0.5, 1.4, 0, True, None)


def test_progress_comparison_uses_full_basket_and_historical_policy_features(
    tmp_path, monkeypatch
) -> None:
    dates = pd.bdate_range("2019-01-01", "2021-03-31")
    values = np.column_stack(
        [100.0 + np.arange(len(dates)) * slope for slope in (0.1, 0.2, 0.3)]
    )
    values += 0.001 * (np.arange(len(dates))[:, None] ** 2 % 7)
    values[dates < "2020-12-01", 2] = np.nan
    repeated = np.flatnonzero((dates >= "2020-12-01") & (dates <= "2020-12-10"))
    values[repeated, 2] = 100.0
    panel = MarketPanel(
        dates=tuple(value.date() for value in dates),
        symbols=("A", "B", "C"),
        adjusted_close=values,
        source_path=tmp_path / "synthetic",
        data_hash="synthetic",
    )
    config = _config(tmp_path)
    config = replace(
        config,
        strategy=replace(config.strategy, lookback_sessions=2),
        costs=replace(config.costs, commission_bps=0.0, slippage_bps=0.0),
    )
    mask = np.array([value.year == 2021 for value in panel.dates])
    basket_symbols = []
    original = evaluation.eligible_universe_equal_weight

    def capture(eligible_symbols, **kwargs):
        basket_symbols.append(tuple(eligible_symbols))
        return original(eligible_symbols, **kwargs)

    monkeypatch.setattr(evaluation, "eligible_universe_equal_weight", capture)
    decisions, basket = evaluation.prepare_progress_backtests(
        panel, config, mask, np.zeros(len(mask), dtype=bool)
    )
    january, february, march = sorted(decisions)
    assert basket_symbols[0] == ("A", "B")
    assert basket_symbols[1] == ("A", "B", "C")
    assert decisions[february].eligible_symbols == ("A", "B")
    assert basket["first_fill_date"] == decisions[january].fill_date.isoformat()
    assert basket["last_fill_date"] == decisions[march].fill_date.isoformat()
    prices = panel.adjusted_close
    january_index = panel.dates.index(decisions[january].fill_date)
    february_index = panel.dates.index(decisions[february].fill_date)
    march_index = panel.dates.index(decisions[march].fill_date)
    january_shares = np.floor(50000.0 / prices[january_index, :2])
    january_cash = 100000.0 - float(january_shares @ prices[january_index, :2])
    february_value = january_cash + float(january_shares @ prices[february_index, :2])
    february_shares = np.floor((february_value / 3.0) / prices[february_index])
    february_cash = february_value - float(february_shares @ prices[february_index])
    expected_terminal = february_cash + float(february_shares @ prices[march_index])
    assert basket["terminal_account_value"] == pytest.approx(expected_terminal)
    assert len(basket["monthly_returns"]) == 2
    assert basket["execution_data_unavailable"] == 0
    trainer = ReinforceTrainer(
        StockSelectionPolicy(),
        TrainingConfig(device="cpu", number_stocks=config.strategy.number_stocks),
    )
    before = trainer.checkpoint_hash()
    policy = evaluation.progress_policy_backtest(trainer, panel, config, mask, decisions)
    assert trainer.checkpoint_hash() == before
    assert policy["first_fill_date"] == basket["first_fill_date"]
    assert policy["last_fill_date"] == basket["last_fill_date"]


def test_inference_ranks_clipped_scores_after_scoping_eligible_symbols(
    tmp_path, synthetic_panel, monkeypatch
) -> None:
    config = _config(tmp_path)
    config = replace(config, strategy=replace(config.strategy, number_stocks=2))
    trainer = ReinforceTrainer(StockSelectionPolicy(), TrainingConfig(device="cpu"))
    monkeypatch.setattr(
        trainer.model, "forward_logits",
        lambda features, context: torch.tensor([20.0, 30.0, 24.0, 28.0]),
    )
    decision = SimpleNamespace(
        eligible_symbols=synthetic_panel.symbols,
        feature_tensor=np.zeros((4, 4, 9), dtype=np.float32),
    )
    selection = evaluation._predict_selection(
        trainer, synthetic_panel, config, synthetic_panel.dates[1],
        synthetic_panel.dates[2], ("AAPL", "NVDA", "TSLA"),
        prepared_decision=decision,
    )
    assert selection.ordered_symbols == ("AAPL", "NVDA")
    assert selection.probabilities == (1.0, 1.0)
    empty_selection = evaluation._predict_selection(
        trainer, synthetic_panel, config, synthetic_panel.dates[1],
        synthetic_panel.dates[2], (), prepared_decision=decision,
    )
    assert empty_selection.all_cash


@pytest.mark.parametrize("unavailable_fills", [(0, 0), (2, 0), (0, 3)])
def test_training_emits_epoch_inference_comparison(
    tmp_path, synthetic_panel, monkeypatch, capsys, unavailable_fills
) -> None:
    config = _config(tmp_path)
    config = replace(
        config,
        training=replace(
            config.training, device="cpu", seeds=(0,), seed=0, epochs=1,
            withheld_stock_fraction=0.0,
        ),
    )
    decision = TrainingDecision(
        stock_features=torch.randn(2, 3, 9),
        global_context=torch.zeros(3),
        labels=torch.tensor([1.0, 0.0]),
        label_mask=torch.ones(2, dtype=torch.bool),
        reward=0.01,
    )
    metadata = {
        "decision_date": "2020-01-02",
        "endpoint_date": "2020-01-03",
        "next_fill_date": "2020-02-04",
    }
    mask = np.ones(len(synthetic_panel.dates), dtype=bool)
    monkeypatch.setattr(experiments, "load_market_panel", lambda *args, **kwargs: synthetic_panel)
    monkeypatch.setattr(experiments, "_input_hashes", lambda config: {})
    monkeypatch.setattr(
        experiments,
        "resolve_year_split",
        lambda *_args, **_kwargs: experiments._legacy_manifest_split(
            synthetic_panel,
            config,
            validation_year=2020,
            locked_years=(2021, 2022),
        ),
    )
    monkeypatch.setattr(experiments, "_split_masks", lambda *args, **kwargs: (mask, mask, ~mask))
    monkeypatch.setattr(
        experiments, "build_training_decisions",
        lambda *args, **kwargs: ([decision, decision], [metadata, metadata]),
    )
    benchmark = {"terminal_account_value": 105.0, "sharpe_ratio": 0.5, "execution_data_unavailable": 0}
    policy = {"terminal_account_value": 110.0, "sharpe_ratio": 1.0, "execution_data_unavailable": 0}
    policy["execution_data_unavailable"], benchmark["execution_data_unavailable"] = unavailable_fills
    benchmark["sortino_ratio"] = 0.6
    policy["sortino_ratio"] = 1.1
    monkeypatch.setattr(
        evaluation,
        "prepare_progress_backtests",
        lambda *args, **kwargs: ({}, benchmark),
    )
    monkeypatch.setattr(evaluation, "progress_policy_backtest", lambda *args: policy)
    monkeypatch.setattr(
        ReinforceTrainer, "evaluate_calibration",
        lambda *args, **kwargs: {
            "terminal_account_value": 100.0, "sortino_ratio": 1.0,
            "sharpe_ratio": 1.0, "portfolio_return": 0.0,
            "probability_bce": 0.5, "selection_coverage": 1.0,
            "decision_count": 1,
        },
    )

    output = experiments.train_run(config)
    events_path = Path(output["artifact_dir"]) / "events.jsonl"
    events = [json.loads(line) for line in events_path.read_text().splitlines()]
    progress = next(item for item in events if item["event"] == "epoch_backtest")
    calibration = next(
        item for item in events if item["event"] == "calibration_checkpoint"
    )
    assert progress["epoch"] == 1
    assert progress["seed"] == 0
    assert progress["role"] == "development_validation"
    assert progress["validation_year"] == 2020
    assert progress["risk_free_rate"] == 0.0
    assert progress["policy"] == policy
    assert progress["equal_weight_benchmark"] == benchmark
    assert progress["display"] == {
        "policy_value": "110",
        "policy_sortino": "1.100",
        "basket_value": "105",
        "basket_sortino": "0.600",
        "unavailable_fills": f"{unavailable_fills[0]}/{unavailable_fills[1]}",
    }
    assert calibration["selected"] is True
    assert calibration["decision_count"] == 1
    assert "portfolio_return" in calibration
    assert "sharpe_ratio" in calibration
    assert "probability_bce" in calibration
    assert "selection_coverage" in calibration
    assert output["metrics"]["seed_metrics"]["0"]["selected_epoch"] == 1
    captured = capsys.readouterr()
    assert "validation window 2020" in captured.err
    assert "unavailable" not in captured.out
    warning = "warning: seed=0 epoch=1 unavailable fills"
    if any(unavailable_fills):
        assert (
            f"{warning} (policy/basket)={unavailable_fills[0]}/{unavailable_fills[1]}"
        ) in captured.err
    else:
        assert warning not in captured.err
    assert f"artifact_dir: {(Path(output['artifact_dir'])).resolve()}" in captured.out
    assert "training:" in captured.out
    assert "seed" in captured.out
    assert "policy_value=110" not in captured.err
    assert "policy_value=110" not in captured.out
    assert progress["beat_basket"] is True
    assert progress["new_high_risk"] is True
    assert progress["new_best_value_risk"] is True
    assert progress["calibration_score"] == 100.0
    assert progress["new_best_calibration"] is True
    assert "calibration" in captured.out and "score" in captured.out


@pytest.mark.parametrize(
    ("risk", "expected"),
    [(4.0, 200.0), (0.25, 50.0), (0.0, 0.0), (-4.0, -200.0), (None, None)],
)
def test_sortino_score_uses_signed_square_root(risk, expected) -> None:
    assert experiments._value_risk_score(100.0, risk, "sortino") == expected


def test_calibration_sortino_score_compresses_risk_but_sharpe_is_unchanged() -> None:
    def metrics(value, risk):
        return {
            "terminal_account_value": value, "sortino_ratio": risk,
            "sharpe_ratio": risk, "portfolio_return": 0.0,
            "probability_bce": 1.0, "selection_coverage": 1.0,
        }

    higher_value = metrics(200.0, 1.0)
    higher_risk = metrics(100.0, 3.0)
    assert experiments._calibration_score(higher_value, "sortino") > (
        experiments._calibration_score(higher_risk, "sortino")
    )
    assert experiments._calibration_score(higher_value, "sharpe") < (
        experiments._calibration_score(higher_risk, "sharpe")
    )


@pytest.mark.parametrize("risk_metric", ["sortino", "sharpe"])
@pytest.mark.parametrize("mode", [
    "normal", "resume", "legacy", "missing_epoch", "undefined_calibration",
    "mixed_calibration", "mixed_resume", "undefined_development", "unavailable_report",
    "epoch_plots", "both_plots", "score_plots", "no_plots",
])
def test_training_saves_every_epoch_and_selects_calibration_and_development_highs(
    tmp_path, synthetic_panel, monkeypatch, capsys, risk_metric, mode
) -> None:
    config = _config(tmp_path)
    config = replace(
        config,
        artifacts=replace(
            config.artifacts,
            seed_backtest_plot=mode not in {"epoch_plots", "no_plots"},
            epoch_backtest_plots=(
                "score" if mode == "score_plots"
                else mode in {"epoch_plots", "both_plots"}
            ),
        ),
        training=replace(
            config.training, device="cpu",
            seeds=(0, 1) if mode in {"mixed_calibration", "mixed_resume"} else (0,),
            seed=0, epochs=6,
            withheld_stock_fraction=0.5, risk_metric=risk_metric,
        ),
    )
    decision = TrainingDecision(
        stock_features=torch.randn(2, 3, 9),
        global_context=torch.zeros(3),
        labels=torch.tensor([1.0, 0.0]),
        label_mask=torch.ones(2, dtype=torch.bool),
        reward=0.01,
    )
    metadata = {
        "decision_date": "2020-01-02",
        "endpoint_date": "2020-01-03",
        "next_fill_date": "2020-02-04",
    }
    mask = np.ones(len(synthetic_panel.dates), dtype=bool)
    monkeypatch.setattr(experiments, "load_market_panel", lambda *args, **kwargs: synthetic_panel)
    monkeypatch.setattr(experiments, "_input_hashes", lambda config: {})
    monkeypatch.setattr(
        experiments,
        "resolve_year_split",
        lambda *_args, **_kwargs: experiments._legacy_manifest_split(
            synthetic_panel,
            config,
            validation_year=2020,
            locked_years=(2021, 2022),
        ),
    )
    monkeypatch.setattr(experiments, "_split_masks", lambda *args, **kwargs: (mask, mask, ~mask))
    monkeypatch.setattr(
        experiments, "build_training_decisions",
        lambda *args, **kwargs: ([decision, decision], [metadata, metadata]),
    )
    def train_step(trainer, *_args):
        with torch.no_grad():
            next(trainer.model.parameters()).add_(1.0)
        return SimpleNamespace(loss=1.0, probability_bce=1.0, policy_gradient=1.0, grad_norm=1.0)

    monkeypatch.setattr(ReinforceTrainer, "train_episodes", train_step)
    from pytaaadl_rl import full_history
    reported = []
    combined = []

    shared = []
    prepared = []
    original_prepare = full_history.prepare_full_history_inputs

    def prepare(*args, **kwargs):
        prepared.append(True)
        return original_prepare(*args, **kwargs)

    monkeypatch.setattr(full_history, "prepare_full_history_inputs", prepare)

    def report(
        _panel, _config, trainer, run_dir, _run_id, seed, epoch, *,
        prepared_inputs, render_plot, target_threshold_percent, split_overlay,
    ):
        assert render_plot == (
            "score" if mode == "score_plots" else mode in {"epoch_plots", "both_plots"}
        )
        assert split_overlay[0] == synthetic_panel.dates
        np.testing.assert_array_equal(split_overlay[1][0], mask)
        assert isinstance(target_threshold_percent, float)
        if mode == "unavailable_report" and epoch == 4:
            return {"status": "unavailable", "reason": "missing prices"}
        shared.append(prepared_inputs)
        manifest = json.loads((run_dir / "manifest.json").read_text())
        record = next(
            item for item in manifest["checkpoints"]
            if item["seed"] == seed and item["epoch"] == epoch
        )
        checkpoint = torch.load(run_dir / record["path"], map_location="cpu", weights_only=False)
        for key, value in trainer.model.state_dict().items():
            assert torch.equal(value.cpu(), checkpoint["model_state_dict"][key])
        reported.append(epoch)
        return {
            "status": "completed", "plot": f"{epoch}.png", "data": f"{epoch}.json",
            "traded": {"final_value": 1827885651.34 + epoch, "sharpe": 1.238},
            "bh": {"final_value": 3240255.93, "sharpe": 0.858},
            "beat_bh_percent": 50.0,
            "beat_BH_pct": 75.0 if epoch in (4, 5) else 50.0,
            "train_score": 0.6 if epoch == 5 else 0.1,
            "plot_created": render_plot is True or (render_plot == "score" and epoch == 5),
        }

    monkeypatch.setattr(full_history, "report_full_history", report)

    def combine(_run_dir, calibration, development, _config, _run_id, seed, cal_epoch,
                dev_epoch, *, other_reports, split_overlay, render_plot, plot_path):
        assert render_plot == (mode != "epoch_plots")
        assert plot_path == (
            None if mode == "epoch_plots" else _run_dir / f"full-history-seed-{seed}-all-epochs.png"
        )
        overlay_dates, overlay_masks = split_overlay
        assert overlay_dates == synthetic_panel.dates
        np.testing.assert_array_equal(overlay_masks[0], mask)
        np.testing.assert_array_equal(overlay_masks[2], mask)
        combined.append((calibration["data"], development["data"], seed, cal_epoch, dev_epoch,
                         [item["data"] for item in other_reports]))

    monkeypatch.setattr(full_history, "combine_full_history_reports", combine)
    csv_reports = []
    monkeypatch.setattr(
        full_history, "write_full_history_csv",
        lambda _dir, _run, seed, reports, cal, dev, **kwargs:
        csv_reports.append((seed, [item["data"] for item in reports], cal, dev)),
    )
    calibration_scores = iter(
        [1, 2, 100, 100, 100, 1, 1] if mode in {"resume", "legacy", "missing_epoch"}
        else [1, 2, 100, 100, 100, 1] * (
            3 if mode == "mixed_resume" else 2 if mode == "mixed_calibration" else 1
        )
    )
    def calibration(trainer, *args, **kwargs):
        score = next(calibration_scores)
        undefined = mode == "undefined_calibration" or (
            mode in {"mixed_calibration", "mixed_resume"} and trainer.config.seed == 0
        )
        return {
            "terminal_account_value": float(score),
            "sortino_ratio": None if undefined else 1.0,
            "sharpe_ratio": None if undefined else 1.0,
            "portfolio_return": 0.0, "probability_bce": 1.0,
            "selection_coverage": 1.0,
        }
    monkeypatch.setattr(ReinforceTrainer, "evaluate_calibration", calibration)
    benchmark = {
        "terminal_account_value": 105.0, "sharpe_ratio": 0.5,
        "sortino_ratio": 0.5, "execution_data_unavailable": 0,
    }
    values = [
        (100.0, None), (110.0, 1.0), (100.0, 1.0),
        (120.0, 1.0), (999.0, None), (130.0, 1.0),
    ]
    if mode in {"resume", "legacy", "missing_epoch"}:
        values = values[:3] + [None] + values[3:]
    elif mode == "undefined_development":
        values = [(100.0, None)] * 6
    elif mode == "mixed_calibration":
        values *= 2
    elif mode == "mixed_resume":
        values = values + values[:3] + [None] + values[3:]
    values_and_risks = iter(values)
    def backtest(*args):
        result = next(values_and_risks)
        if result is None:
            raise KeyboardInterrupt
        value, risk = result
        return {
            "terminal_account_value": value, "sharpe_ratio": 2.0,
            "sortino_ratio": 2.0, f"{risk_metric}_ratio": risk,
            "execution_data_unavailable": 0,
        }
    monkeypatch.setattr(
        evaluation,
        "prepare_progress_backtests",
        lambda *args, **kwargs: ({}, benchmark),
    )
    monkeypatch.setattr(evaluation, "progress_policy_backtest", backtest)

    if mode in {"undefined_calibration", "mixed_calibration", "mixed_resume"}:
        if mode == "mixed_resume":
            with pytest.raises(KeyboardInterrupt):
                experiments.train_run(config)
            run_dir = next(config.artifacts.root.iterdir())
            output = experiments.train_run(config, resume=run_dir.name)
        else:
            output = experiments.train_run(config)
        run_dir = Path(output["artifact_dir"])
        manifest = json.loads((run_dir / "manifest.json").read_text())
        assert "withheld_symbols" not in manifest["split"]
        for seed in config.training.seeds:
            expected_withheld = list(
                experiments.choose_withheld_symbols(
                    synthetic_panel, config.training.withheld_stock_fraction, seed
                )
            )
            assert (
                output["metrics"]["seed_metrics"][str(seed)]["withheld_symbols"]
                == expected_withheld
            )
            assert all(
                item["withheld_symbols"] == expected_withheld
                for item in manifest["checkpoints"]
                if item["seed"] == seed
            )
        first_records = [item for item in manifest["checkpoints"] if item["seed"] == 0]
        assert [item["epoch"] for item in first_records] == list(range(1, 7))
        assert not any(item["selected"] for item in first_records)
        assert manifest["software_status"] == "completed"
        skipped = output["metrics"]["seed_metrics"]["0"]
        assert skipped["status"] == "skipped"
        assert "no checkpoint with a finite calibration score" in skipped["reason"]
        assert output["metrics"]["final_loss"] is None
        events = [json.loads(line) for line in (run_dir / "events.jsonl").read_text().splitlines()]
        assert any(item["event"] == "seed_skipped" and item["seed"] == 0 for item in events)
        captured = capsys.readouterr()
        assert "no checkpoint with a finite calibration score" in captured.err
        header = experiments._training_table_header(
            epochs=config.training.epochs, risk_metric=risk_metric
        )
        sections = captured.out.split("training:\n" + header + "\n")
        expected_seeds = [0, 1, 1] if mode == "mixed_resume" else list(config.training.seeds)
        assert len(sections) == len(expected_seeds) + 1
        for section, seed in zip(sections[1:], expected_seeds, strict=True):
            assert section.splitlines()[0].split()[0] == str(seed)
        loaded_manifest = load_manifest(run_dir)
        with pytest.raises(experiments.ArtifactError, match="no checkpoint with a finite calibration score"):
            experiments.load_trainer_checkpoint(run_dir, loaded_manifest, seed=0)
        if mode in {"mixed_calibration", "mixed_resume"}:
            assert output["metrics"]["seed_metrics"]["1"]["selected_epoch"] == 3
            assert output["metrics"]["aggregate"]["mean_final_loss"] == 1.0
            assert [item["epoch"] for item in manifest["checkpoints"] if item["seed"] == 1] == list(range(1, 7))
        else:
            assert output["metrics"]["aggregate"]["mean_final_loss"] is None
        return
    if mode in {"resume", "legacy", "missing_epoch"}:
        with pytest.raises(KeyboardInterrupt):
            experiments.train_run(config)
        run_dir = next(config.artifacts.root.iterdir())
        if mode == "legacy":
            manifest_path = run_dir / "manifest.json"
            legacy_manifest = json.loads(manifest_path.read_text())
            for record in legacy_manifest["checkpoints"]:
                record.pop("checkpoint_policy")
            manifest_path.write_text(json.dumps(legacy_manifest))
            with pytest.raises(experiments.ArtifactError, match="selection policy is incompatible"):
                experiments.train_run(config, resume=run_dir.name)
            assert json.loads(manifest_path.read_text())["software_status"] == "running"
            return
        if mode == "missing_epoch":
            manifest_path = run_dir / "manifest.json"
            interrupted_manifest = json.loads(manifest_path.read_text())
            interrupted_manifest["checkpoints"] = [
                record for record in interrupted_manifest["checkpoints"] if record["epoch"] != 2
            ]
            manifest_path.write_text(json.dumps(interrupted_manifest))
            with pytest.raises(experiments.ArtifactError, match="missing or has duplicate"):
                experiments.train_run(config, resume=run_dir.name)
            return
        output = experiments.train_run(config, resume=run_dir.name)
    else:
        output = experiments.train_run(config)
    run_dir = Path(output["artifact_dir"])
    manifest = json.loads((run_dir / "manifest.json").read_text())
    assert "withheld_symbols" not in manifest["split"]
    for seed in config.training.seeds:
        expected_withheld = list(
            experiments.choose_withheld_symbols(
                synthetic_panel, config.training.withheld_stock_fraction, seed
            )
        )
        assert (
            output["metrics"]["seed_metrics"][str(seed)]["withheld_symbols"]
            == expected_withheld
        )
        assert all(
            item["withheld_symbols"] == expected_withheld
            for item in manifest["checkpoints"]
            if item["seed"] == seed
        )
    if mode == "unavailable_report":
        assert reported == [1, 2, 3]
        assert not combined
        assert csv_reports == [(0, ["1.json"], 3, 6), (0, ["2.json"], 3, 6), (0, ["3.json"], 3, 6)]
        assert "epoch 4: missing prices" in output["metrics"]["seed_metrics"]["0"]["full_history"]["reason"]
        assert "best beat_BH2:" not in capsys.readouterr().out
        return
    if mode == "undefined_development":
        assert [item["epoch"] for item in manifest["checkpoints"]] == list(range(1, 7))
        assert output["metrics"]["seed_metrics"]["0"]["selected_epoch"] == 3
        assert "no checkpoint with a finite development score" in (
            output["metrics"]["seed_metrics"]["0"]["full_history"]["reason"]
        )
        return
    if mode == "no_plots":
        assert not prepared and not reported and not combined and not csv_reports
        assert output["metrics"]["seed_metrics"]["0"]["selected_epoch"] == 3
        assert output["metrics"]["seed_metrics"]["0"]["full_history"]["status"] == "skipped"
        assert "full-history report skipped" in capsys.readouterr().out
        return
    events = [json.loads(line) for line in (run_dir / "events.jsonl").read_text().splitlines()]
    progress = [item for item in events if item["event"] == "epoch_backtest"]
    expected_highs = [False, True, False, True, False, True]
    assert [item["new_best_value_risk"] for item in progress] == expected_highs
    assert [item["new_best_calibration"] for item in progress] == [
        True, True, True, False, False, False,
    ]
    expected_epochs = list(range(1, 7))
    assert [item["epoch"] for item in manifest["checkpoints"]] == expected_epochs
    assert [item["policy_value_risk"] for item in manifest["checkpoints"]] == [
        None, 110.0, 100.0, 120.0, None, 130.0,
    ]
    assert [item["selected"] for item in manifest["checkpoints"]] == [
        False, False, True, False, False, False,
    ]
    assert output["metrics"]["seed_metrics"]["0"]["selected_epoch"] == 3
    assert output["metrics"]["seed_metrics"]["0"]["best_development_epoch"] == 6
    assert output["metrics"]["seed_metrics"]["0"]["best_beat_BH2_epoch"] == 5
    assert output["metrics"]["seed_metrics"]["0"]["best_beat_BH2"] == 75.0
    assert reported == expected_epochs
    assert len(prepared) == 1
    assert all(value is shared[0] for value in shared)
    assert combined == [("3.json", "6.json", 0, 3, 6, ["1.json", "2.json", "4.json", "5.json"])]
    if mode == "both_plots":
        assert output["metrics"]["seed_metrics"]["0"]["full_history"]["combined_plot"] == (
            "full-history-seed-0-all-epochs.png"
        )
    elif mode != "epoch_plots":
        assert output["metrics"]["seed_metrics"]["0"]["full_history"]["plot"] == (
            "full-history-seed-0-all-epochs.png"
        )
    expected_csv_reports = [
        (0, [f"{epoch}.json"], 3, 6) for epoch in expected_epochs
    ]
    if mode != "epoch_plots" and mode != "both_plots":
        expected_csv_reports.append((0, [f"{epoch}.json" for epoch in expected_epochs], 3, 6))
    assert csv_reports == expected_csv_reports
    # Score mode keeps calibration, development, beat_BH2, best-score, and latest epochs.
    retained = [3, 5, 6] if mode == "score_plots" else expected_epochs
    assert sorted(path.name for path in (run_dir / "checkpoints").glob("*.pt")) == [
        f"seed-0-epoch-{epoch:05d}.pt" for epoch in retained
    ]
    assert [item["epoch"] for item in manifest["checkpoints"] if item.get("pruned")] == (
        [1, 2, 4] if mode == "score_plots" else []
    )
    stdout = capsys.readouterr().out
    progress_total = len(expected_epochs) + 1
    assert (
        f"full-history: seed=0 [{'#' * 0}{'-' * 24}] "
        f"0/{progress_total} preparing"
    ) in stdout
    assert (
        f"full-history: seed=0 [{'#' * 24}] "
        f"{progress_total}/{progress_total} complete"
    ) in stdout
    assert "full-history: seed=0 " + "[" in stdout
    rows = [line for line in stdout.splitlines() if line.strip().startswith("0  ")]
    assert len(rows) == 6
    assert rows[2].split()[6] == "100"
    summary = stdout.split("full-history exploratory:\n", 1)[1].splitlines()[:5]
    assert [line.split() for line in summary] == [
        ["which", "best", "seed", "epoch", "final", "traded", "sharpe", "final", "BH", "sharpe", "beat_BH", "beat_BH2", "train_score"],
        ["devel", "score", "0", "6", "1,827,885,657", "1.238", "3,240,255", "0.858", "50.0%", "50.00%", "0.100"],
        ["cali", "score", "0", "3", "1,827,885,654", "1.238", "3,240,255", "0.858", "50.0%", "50.00%", "0.100"],
        ["beat_BH2", "0", "5", "1,827,885,656", "1.238", "3,240,255", "0.858", "50.0%", "75.00%", "0.600"],
        ["train_score", "0", "5", "1,827,885,656", "1.238", "3,240,255", "0.858", "50.0%", "75.00%", "0.600"],
    ]


@pytest.mark.parametrize("skipped_seed", [0, 1])
def test_evaluation_handles_skipped_seed(tmp_path, synthetic_panel, monkeypatch, skipped_seed) -> None:
    config = _config(tmp_path)
    config = replace(config, training=replace(config.training, seed=0, seeds=(0, 1)))
    run_dir, manifest = new_run(config, {})
    manifest.software_status = "completed"
    manifest.metrics = {
        "seed_metrics": {
            str(skipped_seed): {"status": "skipped", "reason": "no finite calibration score"}
        }
    }
    manifest.split = {"validation_year": 2020, "locked_holdout": [2021, 2022]}
    save_manifest(run_dir, manifest)
    if skipped_seed == 0:
        with pytest.raises(RuntimeError, match="cannot evaluate primary seed: no finite calibration score"):
            evaluation.evaluate_run(config.artifacts.root, manifest.run_id)
        return

    mask = np.ones(len(synthetic_panel.dates), dtype=bool)
    monkeypatch.setattr(evaluation, "_panel_from_config", lambda _config: synthetic_panel)
    monkeypatch.setattr(evaluation, "_split_masks", lambda *args, **kwargs: (mask, mask, ~mask))
    monkeypatch.setattr(
        evaluation, "load_trainer_checkpoint",
        lambda _dir, _manifest, *, seed: (None, {"epoch": 1}) if seed == 0
        else pytest.fail("skipped seed was loaded"),
    )
    monkeypatch.setattr(
        evaluation, "run_monthly_backtest",
        lambda *args, **kwargs: [SimpleNamespace(status="ok")],
    )
    monkeypatch.setattr(
        evaluation, "account_metrics",
        lambda *args: {"terminal_account_value": 123.0},
    )
    output = evaluation.evaluate_run(config.artifacts.root, manifest.run_id)
    assert list(output["per_seed"]) == ["0"]
    assert output["aggregate"]["median_terminal_account_value"] == 123.0


def test_checkpoint_loader_prefers_selected_seed_checkpoint(tmp_path) -> None:
    config = replace(
        _config(tmp_path),
        training=replace(load_config(tmp_path / "experiment.toml").training, device="cpu"),
    )
    run_dir, manifest = new_run(config, {"hdf5": "a", "symbols": "b"})
    first = ReinforceTrainer(
        StockSelectionPolicy(),
        TrainingConfig(seed=0, device="cpu"),
    )
    first_payload = first.checkpoint()
    first_payload["config_hash"] = sha256(
        json.dumps(config_dict(config), sort_keys=True).encode("utf-8")
    ).hexdigest()
    first_parameter = next(
        iter(first_payload["model_state_dict"].values())
    ).clone()
    first_path = run_dir / "checkpoints" / "seed-0-epoch-00001.pt"
    torch.save(first_payload, first_path)
    manifest.checkpoints.append(
        {
            "path": "checkpoints/" + first_path.name,
            "epoch": 1,
            "seed": 0,
            "sha256": file_sha256(first_path),
            "selected": True,
        }
    )

    with torch.no_grad():
        for parameter in first.model.parameters():
            parameter.add_(1.0)
    latest_path = run_dir / "checkpoints" / "seed-0-epoch-00002.pt"
    latest_payload = first.checkpoint()
    latest_payload["config_hash"] = first_payload["config_hash"]
    torch.save(latest_payload, latest_path)
    manifest.checkpoints.append(
        {
            "path": "checkpoints/" + latest_path.name,
            "epoch": 2,
            "seed": 0,
            "sha256": file_sha256(latest_path),
            "selected": False,
        }
    )

    loaded, payload = load_trainer_checkpoint(run_dir, manifest)

    assert payload["model_state_dict"].keys() == first_payload["model_state_dict"].keys()
    torch.testing.assert_close(
        next(loaded.model.parameters()).cpu(),
        first_parameter,
    )


def test_legacy_manifest_and_checkpoint_load_for_inference(tmp_path) -> None:
    config = replace(
        _config(tmp_path),
        strategy=replace(_config(tmp_path).strategy, number_stocks=2),
        training=replace(
            load_config(tmp_path / "experiment.toml").training,
            seed=23,
            seeds=(23,),
            device="cpu",
        ),
    )
    legacy_resolved = config_dict(config)
    legacy_resolved["training"].pop("relative_score_weight")
    for key in (
        "train_start_year",
        "train_end_year",
        "val_start_year",
        "val_end_year",
        "validation_lookback_policy",
    ):
        legacy_resolved["training"].pop(key)
    legacy_hash = sha256(
        json.dumps(legacy_resolved, sort_keys=True).encode("utf-8")
    ).hexdigest()
    run_dir = tmp_path / "runs" / "legacy-run"
    checkpoint_path = run_dir / "checkpoints" / "epoch-00001.pt"
    checkpoint_path.parent.mkdir(parents=True)
    fixture = Path(__file__).parent / "fixtures" / "pre_relative_score_checkpoint.pt"
    payload = torch.load(fixture, map_location="cpu", weights_only=False)
    payload["config_hash"] = legacy_hash
    torch.save(payload, checkpoint_path)
    manifest = RunManifest(
        schema_version=1,
        run_id="legacy-run",
        resolved_config=legacy_resolved,
        input_hashes={},
        git_commit="pre-relative-score",
        git_dirty=False,
        source_tree_hash="pre-relative-score",
        software_status="completed",
        checkpoints=[
            {
                "path": "checkpoints/epoch-00001.pt",
                "epoch": 1,
                "seed": 23,
                "sha256": file_sha256(checkpoint_path),
            }
        ],
    )

    trainer, loaded = load_trainer_checkpoint(run_dir, manifest, seed=23)

    assert trainer.config.relative_score_weight == 0.0
    assert "relative_score_weight" not in loaded["config"]
    torch.testing.assert_close(
        next(trainer.model.parameters()).cpu(),
        next(iter(payload["model_state_dict"].values())),
    )


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="MPS unavailable")
def test_gpu_checkpoint_loads_for_inference_on_gpu_and_cpu(tmp_path, monkeypatch) -> None:
    config = _config(tmp_path)
    config = replace(config, training=replace(config.training, device="mps"))
    run_dir, manifest = new_run(config, {"hdf5": "a", "symbols": "b"})
    trainer = ReinforceTrainer(StockSelectionPolicy(), TrainingConfig(device="mps"))
    payload = trainer.checkpoint()
    payload["config_hash"] = sha256(
        json.dumps(config_dict(config), sort_keys=True).encode("utf-8")
    ).hexdigest()
    path = run_dir / "checkpoints" / "seed-0-epoch-00001.pt"
    torch.save(payload, path)
    manifest.checkpoints.append(
        {"path": "checkpoints/" + path.name, "epoch": 1, "seed": 0, "sha256": file_sha256(path)}
    )

    loaded, _ = load_trainer_checkpoint(run_dir, manifest)
    assert loaded.device.type == "mps"
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    loaded_cpu, _ = load_trainer_checkpoint(run_dir, manifest)
    assert loaded_cpu.device.type == "cpu"
    torch.testing.assert_close(
        next(loaded.model.parameters()).cpu(), next(loaded_cpu.model.parameters())
    )


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "mps",
            marks=pytest.mark.skipif(
                not torch.backends.mps.is_available(), reason="MPS unavailable"
            ),
        ),
    ],
)
def test_recommend_is_read_only_and_uses_saved_checkpoint(
    tmp_path, synthetic_panel, monkeypatch, device
) -> None:
    from pytaaadl_rl import evaluation

    config = replace(_config(tmp_path), strategy=replace(
        load_config(tmp_path / "experiment.toml").strategy,
        minimum_selection_probability=0.0,
        lookback_sessions=2,
    ))
    run_dir = tmp_path / "runs" / "recommend-run"
    run_dir.mkdir(parents=True)
    manifest = RunManifest(
        schema_version=1,
        run_id="recommend-run",
        resolved_config={
            "data": {
                "hdf5_path": str(config.data.hdf5_path),
                "symbols_path": str(config.data.symbols_path),
                "hdf5_key": config.data.hdf5_key,
            },
            "strategy": {
                "lookback_sessions": 2,
                "horizon_sessions": 21,
                "threshold_percent": 2.0,
                "minimum_selection_probability": 0.0,
                "number_stocks": 2,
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
                "seed": 0,
                "seeds": [0],
                "device": "cpu",
                "validation_year": 0,
                "withheld_stock_fraction": 0.0,
                "epochs": 1,
                "batch_size": 1,
                "learning_rate": 0.0003,
                "probability_loss_weight": 1.0,
                "l2_weight": 0.00001,
                "discount_factor": 0.99,
                "baseline_update_rate": 0.01,
                "gradient_clip_norm": 5.0,
                "deterministic": True,
                "split_mode": "leave-year-out",
            },
            "artifacts": {"root": str(tmp_path / "runs"), "holdout_approved": False},
        },
        input_hashes={},
        git_commit="fixture",
        git_dirty=False,
        source_tree_hash="fixture",
        software_status="completed",
        split={"training_last_decision": "2020-01-31"},
    )
    save_manifest(run_dir, manifest)
    trainer = ReinforceTrainer(
        StockSelectionPolicy(),
        TrainingConfig(seed=0, number_stocks=2, device=device),
        normalizer=FeatureNormalizer.fit(np.ones((1, 2, 9), dtype=np.float32)),
    )
    monkeypatch.setattr(evaluation, "_panel_from_config", lambda _config: synthetic_panel)
    monkeypatch.setattr(
        evaluation, "load_trainer_checkpoint", lambda *_args: (trainer, {"epoch": 1})
    )
    as_of = synthetic_panel.dates[400]

    output = evaluation.recommend(
        tmp_path / "runs",
        "recommend-run",
        as_of,
        PortfolioState(
            cash=100000.0,
            shares={},
            account_value=100000.0,
        ),
    )

    assert output["as_of"] == as_of.isoformat()
    assert output["number_stocks"] == 2
    assert output["status"] in {"SELECTED", "ALL_CASH"}
    assert "advisory" in output
