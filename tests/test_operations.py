from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from pytaaadl_rl.artifacts import (
    RunManifest,
    new_run,
    run_lock,
    save_manifest,
)
from pytaaadl_rl.cli import build_parser
from pytaaadl_rl.config import ConfigError, load_config
from pytaaadl_rl.data import audit_market_panel, load_market_panel
from pytaaadl_rl.features import FeatureNormalizer
from pytaaadl_rl.policy import StockSelectionPolicy
from pytaaadl_rl.environment import PortfolioState
from pytaaadl_rl.training import ReinforceTrainer, TrainingConfig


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


def test_cli_help_lists_operational_commands() -> None:
    help_text = build_parser().format_help()
    assert "audit" in help_text
    assert "train" in help_text
    assert "evaluate" in help_text
    assert "recommend" in help_text
    assert "report" in help_text
    assert "sample-configs" in help_text


def test_synthetic_audit_reports_coverage_and_repeat_exclusions(tmp_path) -> None:
    dates = pd.date_range("2024-01-02", periods=10, freq="B")
    pd.DataFrame(
        [[100.0, 20.0]] + [[100.0, 20.0 + index] for index in range(1, 10)],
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


def test_recommend_is_read_only_and_uses_saved_checkpoint(
    tmp_path, synthetic_panel, monkeypatch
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
        TrainingConfig(seed=0, number_stocks=2),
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
