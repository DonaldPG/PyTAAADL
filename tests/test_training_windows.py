from __future__ import annotations

from dataclasses import replace
from datetime import date
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from pytaaadl_rl.artifacts import (
    append_event,
    atomic_write_json,
    canonical_json,
    canonical_run_identity,
    new_run,
    save_manifest,
)
from pytaaadl_rl.config import (
    ConfigError,
    config_dict,
    config_from_dict,
    load_config,
    write_config_toml,
)
from pytaaadl_rl.data import MarketDataError, MarketPanel
from pytaaadl_rl.evaluation import report_run
from pytaaadl_rl.experiments import (
    SplitWindow,
    _split_masks,
    build_training_decisions,
    resolve_year_split,
    split_feature_masks,
    validation_decision_mask,
    validation_history_skips,
)
from pytaaadl_rl.features import monthly_decision_indexes
from pytaaadl_rl.full_history import split_overlay_masks
from pytaaadl_rl.splits import PseudoPricePanel


def test_json_artifacts_are_indented_but_canonical_and_events_stay_compact(
    tmp_path: Path,
) -> None:
    value = {"z": [1, {"name": "caf\u00e9"}], "a": True}
    path = tmp_path / "manifest.json"
    atomic_write_json(path, value)
    text = path.read_text(encoding="utf-8")
    assert text == (
        '{\n  "a": true,\n  "z": [\n    1,\n    {\n'
        '      "name": "caf\\u00e9"\n    }\n  ]\n}\n'
    )
    assert json.loads(text) == value
    assert canonical_json(value) == b'{"a":true,"z":[1,{"name":"caf\\u00e9"}]}'

    event = {"event": "test", "timestamp": "fixed", "data": value}
    append_event(tmp_path, event)
    assert (tmp_path / "events.jsonl").read_bytes() == canonical_json(event) + b"\n"


def test_json_artifact_rejects_nonfinite_values_without_replacing_file(
    tmp_path: Path,
) -> None:
    path = tmp_path / "manifest.json"
    path.write_text('{"existing":true}\n', encoding="utf-8")
    with pytest.raises(ValueError):
        atomic_write_json(path, {"invalid": float("nan")})
    assert path.read_text(encoding="utf-8") == '{"existing":true}\n'


@pytest.fixture
def calendar_panel(tmp_path: Path) -> MarketPanel:
    dates = pd.bdate_range("2000-01-03", "2025-12-31")
    sessions = np.arange(len(dates), dtype=np.float64)
    prices = np.column_stack(
        (
            100.0 * np.exp(sessions * 0.0001),
            80.0 * np.exp(sessions * -0.00004),
        )
    )
    return MarketPanel(
        dates=tuple(value.date() for value in dates),
        symbols=("A", "B"),
        adjusted_close=prices,
        source_path=tmp_path / "synthetic.h5",
        data_hash="synthetic-calendar",
    )


def _explicit_config(**changes):
    training = {
        "train_start_year": 2004,
        "train_end_year": 2020,
        "val_start_year": 2021,
        "val_end_year": 2023,
    }
    training.update(changes)
    return load_config(
        overrides=[f"training.{name}={value}" for name, value in training.items()]
    )


def test_walk_forward_defaults_and_attached_toml_round_trip(tmp_path: Path) -> None:
    defaults = load_config()
    project = load_config("configs/rl-experiment.toml")
    attached = load_config("configs/rl-experiment-rsp7.toml")

    assert defaults.training.split_mode == "walk-forward"
    assert defaults.training.validation_lookback_policy == "overlap"
    assert project.training.split_mode == "walk-forward"
    assert (
        project.training.train_start_year,
        project.training.train_end_year,
        project.training.val_start_year,
        project.training.val_end_year,
    ) == (2004, 2020, 2021, 2023)
    assert attached.training.split_mode == "walk-forward"
    assert attached.training.validation_year == 0
    assert (
        attached.training.train_start_year,
        attached.training.train_end_year,
        attached.training.val_start_year,
        attached.training.val_end_year,
        attached.training.validation_lookback_policy,
    ) == (2004, 2020, 2021, 2023, "overlap")

    destination = tmp_path / "round-trip.toml"
    write_config_toml(attached, destination)
    loaded = load_config(destination)
    assert loaded.training == attached.training


def test_config_rejects_partial_and_conflicting_year_bounds() -> None:
    with pytest.raises(ConfigError, match="all four"):
        load_config(overrides=["training.train_start_year=2004"])

    with pytest.raises(ConfigError, match="cannot be combined"):
        _explicit_config(validation_year=2021)

    with pytest.raises(ConfigError, match="must be an integer"):
        load_config(
            overrides=[
                "training.train_start_year=2004",
                "training.train_end_year=2020",
                "training.val_start_year=2021",
                "training.val_end_year=2023.0",
            ]
        )

    with pytest.raises(ConfigError, match="overlap"):
        load_config(overrides=["training.validation_lookback_policy=\"none\""])


def test_explicit_bounds_resolve_and_keep_target_endpoints_in_training(
    calendar_panel: MarketPanel,
) -> None:
    config = replace(
        _explicit_config(),
        strategy=replace(
            _explicit_config().strategy,
            lookback_sessions=2,
            horizon_sessions=21,
        ),
    )
    split = resolve_year_split(calendar_panel, config)

    assert isinstance(split, SplitWindow)
    assert split.split_kind == "walk_forward"
    assert split.chronologically_unbiased
    assert (split.data_start_year, split.train_start_year, split.train_end_year) == (
        2000,
        2004,
        2020,
    )
    assert (split.val_start_year, split.val_end_year) == (2021, 2023)
    assert (split.locked_start_year, split.locked_end_year) == (2024, 2025)

    train_mask, validation_mask, holdout_mask = _split_masks(
        calendar_panel, split=split, horizon=21
    )
    assert not np.any(train_mask & validation_mask)
    assert not np.any(train_mask & holdout_mask)
    assert not np.any(validation_mask & holdout_mask)
    assert not train_mask[
        np.asarray([value.year >= split.val_start_year for value in calendar_panel.dates])
    ].any()

    training_features, validation_features = split_feature_masks(
        calendar_panel, split
    )
    year_2020 = np.asarray([value.year == 2020 for value in calendar_panel.dates])
    assert np.any(train_mask & year_2020)
    assert np.all(training_features[year_2020])
    assert np.all(validation_features[year_2020])

    pseudo = PseudoPricePanel.from_market_panel(calendar_panel, train_mask)
    decisions, metadata = build_training_decisions(
        calendar_panel,
        config,
        pseudo=pseudo,
        permitted=train_mask,
        feature_permitted=training_features,
        withheld=(),
    )
    assert decisions
    assert all(
        date.fromisoformat(item["decision_date"]).year <= split.train_end_year
        and date.fromisoformat(item["endpoint_date"]).year <= split.train_end_year
        for item in metadata
    )


@pytest.mark.parametrize("policy", ["overlap", "disjoint"])
def test_plot_overlay_uses_resolved_masks_and_permitted_context(
    calendar_panel: MarketPanel, policy: str,
) -> None:
    config = _explicit_config(validation_lookback_policy=f'"{policy}"')
    split = resolve_year_split(calendar_panel, config)
    train, validation, _ = _split_masks(calendar_panel, split=split, horizon=21)
    train_features, val_features = split_feature_masks(calendar_panel, split)
    plotted_train, train_context, plotted_validation, val_context = split_overlay_masks(
        train, validation, train_features, val_features, 252,
    )

    np.testing.assert_array_equal(plotted_train, train)
    np.testing.assert_array_equal(plotted_validation, validation)
    assert train_context.any()
    assert not np.any(train_context & ~train_features)
    assert not np.any(val_context & ~val_features)
    assert val_context.any() == (policy == "overlap")


@pytest.mark.parametrize(
    ("bounds", "message"),
    [
        (
            {
                "train_start_year": 2002,
            },
            "at least data_start_year",
        ),
        (
            {
                "train_start_year": 2020,
                "train_end_year": 2019,
            },
            "must not exceed",
        ),
        (
            {
                "train_end_year": 2021,
                "val_start_year": 2021,
            },
            "must be after",
        ),
        (
            {
                "val_end_year": 2024,
            },
            "before locked_start_year",
        ),
    ],
)
def test_explicit_bound_invariants_are_enforced(
    calendar_panel: MarketPanel, bounds: dict[str, int], message: str
) -> None:
    with pytest.raises(MarketDataError, match=message):
        resolve_year_split(calendar_panel, _explicit_config(**bounds))


def test_explicit_year_must_exist_in_loaded_panel(
    calendar_panel: MarketPanel,
) -> None:
    with pytest.raises(MarketDataError, match="does not exist"):
        resolve_year_split(
            calendar_panel,
            _explicit_config(val_end_year=2026),
        )


def test_legacy_single_year_and_non_temporal_diagnostic_resolution(
    calendar_panel: MarketPanel,
) -> None:
    config = load_config()
    automatic = resolve_year_split(calendar_panel, config)
    assert automatic == resolve_year_split(calendar_panel, config)
    assert automatic.split_kind == "legacy_single_year_walk_forward"

    diagnostic_config = replace(
        config,
        training=replace(
            config.training,
            split_mode="leave-year-out",
            validation_year=2021,
        ),
    )
    diagnostic = resolve_year_split(calendar_panel, diagnostic_config)
    assert diagnostic.split_kind == "non_temporal_diagnostic"
    assert not diagnostic.chronologically_unbiased
    train, validation, _holdout = _split_masks(
        calendar_panel, split=diagnostic, horizon=21
    )
    assert validation.any()
    assert any(
        train[index] and value.year > diagnostic.val_end_year
        for index, value in enumerate(calendar_panel.dates)
    )


def test_disjoint_validation_skips_insufficient_feature_history(
    calendar_panel: MarketPanel,
) -> None:
    overlap = resolve_year_split(calendar_panel, _explicit_config())
    overlap_train, overlap_validation, _ = _split_masks(
        calendar_panel, split=overlap, horizon=21
    )
    train_context, overlap_context = split_feature_masks(calendar_panel, overlap)
    assert np.any(overlap_train & overlap_context)
    assert validation_history_skips(
        calendar_panel, overlap_validation, overlap_context, 252
    )["count"] == 0

    disjoint_config = _explicit_config(
        validation_lookback_policy='"disjoint"',
    )
    disjoint = resolve_year_split(calendar_panel, disjoint_config)
    _train, validation, _holdout = _split_masks(
        calendar_panel, split=disjoint, horizon=21
    )
    _train_context, disjoint_context = split_feature_masks(
        calendar_panel, disjoint
    )
    years = np.asarray([value.year for value in calendar_panel.dates])
    assert np.array_equal(
        disjoint_context,
        (years >= disjoint.val_start_year) & (years <= disjoint.val_end_year),
    )
    skipped = validation_history_skips(
        calendar_panel, validation, disjoint_context, 252
    )
    assert skipped["count"] > 0
    assert skipped["reasons"] == {
        "insufficient_in_window_feature_history": skipped["count"]
    }
    effective = validation_decision_mask(
        calendar_panel, validation, disjoint_context, 252
    )
    assert len(monthly_decision_indexes(calendar_panel, effective)) < len(
        monthly_decision_indexes(calendar_panel, validation)
    )


def test_run_identity_includes_explicit_bounds_and_split_mode() -> None:
    base = _explicit_config()
    different_bounds = _explicit_config(val_end_year=2022)
    diagnostic = replace(
        base,
        training=replace(base.training, split_mode="leave-year-out"),
    )
    base_id = canonical_run_identity(base, {})["run_id"]
    assert canonical_run_identity(different_bounds, {})["run_id"] != base_id
    assert canonical_run_identity(diagnostic, {})["run_id"] != base_id


def test_old_manifests_infer_overlap_and_leave_year_out(tmp_path: Path) -> None:
    current = config_dict(load_config())
    for key in (
        "train_start_year",
        "train_end_year",
        "val_start_year",
        "val_end_year",
        "validation_lookback_policy",
        "split_mode",
    ):
        current["training"].pop(key)
    legacy = config_from_dict(current)
    legacy = replace(
        legacy,
        artifacts=replace(legacy.artifacts, root=tmp_path / "runs"),
    )
    assert legacy.training.validation_lookback_policy == "overlap"
    assert legacy.training.split_mode == "leave-year-out"

    run_dir, manifest = new_run(legacy, {})
    manifest.software_status = "completed"
    manifest.split = {"mode": "leave-year-out", "validation_year": 2021}
    save_manifest(run_dir, manifest)
    report = report_run(legacy.artifacts.root, manifest.run_id)
    assert report["split"]["split_kind"] == "non_temporal_diagnostic"
    assert report["split"]["chronologically_unbiased"] is False
    assert "NON-TEMPORAL DIAGNOSTIC" in report["warning"]
