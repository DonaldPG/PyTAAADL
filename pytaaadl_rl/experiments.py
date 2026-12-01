"""Operational run construction and bounded REINFORCE execution."""

from __future__ import annotations

from dataclasses import replace
from datetime import date
from hashlib import sha256
import json
import random
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch

from .artifacts import (
    ArtifactError,
    RunManifest,
    append_event,
    atomic_torch_save,
    file_sha256,
    new_run,
    run_lock,
    save_manifest,
)
from .config import ExperimentConfig, config_dict, write_config_toml
from .data import MarketDataError, MarketPanel, load_market_panel
from .features import (
    FeatureNormalizer,
    MonthlyDecision,
    build_monthly_decision,
    monthly_decision_indexes,
)
from .policy import StockSelectionPolicy
from .splits import PseudoPricePanel, contiguous_segments
from .training import (
    LossBreakdown,
    ReinforceTrainer,
    TrainingConfig,
    TrainingDecision,
)


def complete_years(panel: MarketPanel) -> tuple[int, ...]:
    """Find complete calendar years represented near both calendar boundaries."""
    by_year: dict[int, set[int]] = {}
    dates_by_year: dict[int, list[date]] = {}
    for value in panel.dates:
        by_year.setdefault(value.year, set()).add(value.month)
        dates_by_year.setdefault(value.year, []).append(value)
    return tuple(
        year
        for year in sorted(by_year)
        if by_year[year] == set(range(1, 13))
        and dates_by_year[year][0].month == 1
        and dates_by_year[year][0].day <= 7
        and dates_by_year[year][-1].month == 12
        and dates_by_year[year][-1].day >= 25
    )


def resolve_year_split(
    panel: MarketPanel, config: ExperimentConfig
) -> tuple[int, tuple[int, int], tuple[int, ...]]:
    years = complete_years(panel)
    if len(years) < 3:
        raise MarketDataError(
            "at least three complete years are required for development and holdout"
        )
    y2 = years[-1]
    locked = (y2 - 1, y2)
    if locked[0] not in years:
        raise MarketDataError("the two locked holdout years must both be complete")
    development = tuple(year for year in years[:-2] if year < locked[0])
    if not development:
        raise MarketDataError("no complete development validation year")
    requested = config.training.validation_year
    if requested == 0:
        rng = random.Random(config.training.seed)
        validation_year = rng.choice(development)
    elif requested not in development:
        raise MarketDataError(
            f"validation_year {requested} is not an eligible development year"
        )
    else:
        validation_year = requested
    return validation_year, locked, development


def choose_withheld_symbols(
    panel: MarketPanel, fraction: float, seed: int
) -> tuple[str, ...]:
    universe = list(panel.universe_symbols)
    count = int(round(len(universe) * fraction))
    rng = random.Random(seed)
    return tuple(sorted(rng.sample(universe, min(count, len(universe)))))


def _split_masks(
    panel: MarketPanel,
    *,
    validation_year: int,
    locked_years: tuple[int, int],
    horizon: int,
    split_mode: str = "leave-year-out",
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    train = np.zeros(len(panel.dates), dtype=bool)
    validation = np.zeros(len(panel.dates), dtype=bool)
    holdout = np.zeros(len(panel.dates), dtype=bool)
    for index, value in enumerate(panel.dates):
        validation[index] = value.year == validation_year
        holdout[index] = value.year in locked_years
        train[index] = not validation[index] and not holdout[index]
    # Purge an H-session neighborhood around the excluded ranges at both ends.
    for role in (validation, holdout):
        indexes = np.flatnonzero(role)
        if indexes.size:
            train[max(0, int(indexes[0]) - horizon) : min(
                len(train), int(indexes[-1]) + horizon + 1
            )] = False
    if split_mode == "walk-forward":
        validation_indexes = np.flatnonzero(validation)
        if validation_indexes.size:
            train[int(validation_indexes[0]) :] = False
    elif split_mode != "leave-year-out":
        raise ValueError(f"unsupported split_mode={split_mode!r}")
    return train, validation, holdout


def build_training_decisions(
    panel: MarketPanel,
    config: ExperimentConfig,
    *,
    pseudo: PseudoPricePanel,
    permitted: np.ndarray,
    withheld: Sequence[str],
) -> tuple[tuple[TrainingDecision, ...], list[dict[str, Any]]]:
    decisions: list[TrainingDecision] = []
    metadata: list[dict[str, Any]] = []
    pairs = monthly_decision_indexes(panel, permitted)
    segment_lookup = {
        index: number
        for number, segment in enumerate(pseudo.segments)
        for index in range(segment.start, segment.stop + 1)
    }
    repeated_exclusions = panel.repeated_price_month_exclusions(
        maximum_repeated_sessions=config.strategy.maximum_repeated_sessions_per_month,
        atol=config.strategy.repeat_return_atol,
    )
    threshold = config.strategy.threshold_percent / 100.0
    for pair_index, (decision_index, fill_index) in enumerate(pairs):
        endpoint = fill_index + config.strategy.horizon_sessions
        if endpoint >= len(panel.dates):
            continue
        if not permitted[decision_index : endpoint + 1].all():
            continue
        monthly = build_monthly_decision(
            panel,
            decision_index,
            config.strategy.lookback_sessions,
            permitted_sessions=permitted,
            withheld_symbols=withheld,
            maximum_repeated_sessions_per_month=config.strategy.maximum_repeated_sessions_per_month,
            repeat_return_atol=config.strategy.repeat_return_atol,
        )
        next_pair = pairs[pair_index + 1] if pair_index + 1 < len(pairs) else None
        if (
            next_pair is None
            or segment_lookup[fill_index] != segment_lookup[next_pair[1]]
        ):
            continue
        eligible_symbols = monthly.eligible_symbols
        reward_excluded_symbols = tuple(
            symbol
            for symbol in eligible_symbols
            if any(
                (
                    session_date.year,
                    session_date.month,
                    symbol,
                )
                in repeated_exclusions
                for session_date in panel.dates[fill_index : endpoint + 1]
            )
        )
        if not eligible_symbols:
            continue
        positions = {
            symbol: panel.symbols.index(symbol) for symbol in eligible_symbols
        }
        active_fills = np.asarray(
            [
                pseudo.prices[fill_index, positions[symbol]]
                for symbol in eligible_symbols
            ]
        )
        active_endpoints = np.asarray(
            [
                pseudo.prices[endpoint, positions[symbol]]
                for symbol in eligible_symbols
            ]
        )
        if (
            not np.isfinite(active_fills).all()
            or not np.isfinite(active_endpoints).all()
            or np.any(active_fills <= 0)
            or np.any(active_endpoints <= 0)
        ):
            continue
        labels = np.asarray(
            (active_endpoints / active_fills - 1.0) >= threshold,
            dtype=np.float32,
        )
        if not np.isfinite(labels).all():
            # The active endpoint is unavailable, so this month is incomplete.
            continue
        next_fill = next_pair[1]
        fill_prices = {
            symbol: float(pseudo.prices[fill_index, column])
            for column, symbol in enumerate(panel.symbols)
            if np.isfinite(pseudo.prices[fill_index, column])
            and pseudo.prices[fill_index, column] > 0
        }
        next_fill_prices = {
            symbol: float(pseudo.prices[next_fill, column])
            for column, symbol in enumerate(panel.symbols)
            if np.isfinite(pseudo.prices[next_fill, column])
            and pseudo.prices[next_fill, column] > 0
        }
        decisions.append(
            TrainingDecision(
                stock_features=torch.from_numpy(
                    monthly.feature_tensor.astype(np.float32)
                ),
                global_context=torch.tensor([1.0, 1.0, 0.0], dtype=torch.float32),
                labels=torch.from_numpy(labels),
                label_mask=torch.tensor(
                    [
                        symbol not in reward_excluded_symbols
                        for symbol in eligible_symbols
                    ],
                    dtype=torch.bool,
                ),
                reward=0.0,
                symbols=eligible_symbols,
                eligible_fraction=(
                    len(eligible_symbols) / max(1, len(panel.universe_symbols))
                ),
                fill_date=panel.dates[fill_index],
                next_fill_date=panel.dates[next_fill],
                fill_prices=fill_prices,
                next_fill_prices=next_fill_prices,
                segment=segment_lookup[fill_index],
                reward_excluded_symbols=reward_excluded_symbols,
            )
        )
        metadata.append(
            {
                "decision_date": monthly.decision_date.isoformat(),
                "fill_date": monthly.fill_date.isoformat(),
                "endpoint_date": panel.dates[endpoint].isoformat(),
                "eligible_count": len(eligible_symbols),
                "segment": segment_lookup[fill_index],
                "next_fill_date": panel.dates[next_fill].isoformat(),
            }
        )
    return tuple(decisions), metadata


def _input_hashes(config: ExperimentConfig) -> dict[str, str]:
    return {
        "hdf5": file_sha256(config.data.hdf5_path),
        "symbols": file_sha256(config.data.symbols_path),
    }


def _episode_groups(
    decisions: Sequence[TrainingDecision],
) -> tuple[tuple[TrainingDecision, ...], ...]:
    episodes: list[tuple[TrainingDecision, ...]] = []
    current: list[TrainingDecision] = []
    previous: int | None = None
    for decision in decisions:
        if previous is not None and decision.segment != previous and current:
            episodes.append(tuple(current))
            current = []
        current.append(decision)
        previous = decision.segment
    if current:
        episodes.append(tuple(current))
    return tuple(episodes)


def train_run(
    config: ExperimentConfig,
    *,
    resume: str | None = None,
    recover_lock: bool = False,
    recover_failed: bool = False,
) -> dict[str, Any]:
    panel = load_market_panel(
        config.data.hdf5_path,
        key=config.data.hdf5_key,
        symbols_path=config.data.symbols_path,
    )
    hashes = _input_hashes(config)
    run_dir, manifest = new_run(
        config,
        hashes,
        resume=resume,
        recover_lock=recover_lock,
        recover_failed=recover_failed,
    )
    if run_dir != config.artifacts.root / manifest.run_id:
        raise ArtifactError("run path escaped artifact root")
    with run_lock(run_dir, recover_stale=recover_lock):
        try:
            manifest.software_status = "running"
            append_event(run_dir, {"event": "training_started"})
            save_manifest(run_dir, manifest)
            write_config_toml(config, run_dir / "config.toml")
            validation_year, locked_years, development_years = resolve_year_split(
                panel, config
            )
            train_mask, validation_mask, holdout_mask = _split_masks(
                panel,
                validation_year=validation_year,
                locked_years=locked_years,
                horizon=config.strategy.horizon_sessions,
                split_mode=config.training.split_mode,
            )
            withheld = choose_withheld_symbols(
                panel,
                config.training.withheld_stock_fraction,
                config.training.seed,
            )
            pseudo = PseudoPricePanel.from_market_panel(panel, train_mask)
            training, training_meta = build_training_decisions(
                panel, config, pseudo=pseudo, permitted=train_mask, withheld=withheld
            )
            if not training:
                raise MarketDataError(
                    "no eligible training decisions remain after split and warmup"
                )
            split_at = max(1, int(len(training) * 0.8))
            calibration_start = split_at
            if split_at >= len(training):
                # A small synthetic run may have one decision in calibration.
                split_at = max(1, len(training) - 1)
                calibration_start = split_at
            strict_train = training[:split_at]
            if not strict_train or calibration_start >= len(training):
                raise MarketDataError("nonempty calibration slice could not be formed")
            normalizer = FeatureNormalizer.fit(
                [decision.stock_features for decision in strict_train]
            )
            trainer_config = TrainingConfig(
                learning_rate=config.training.learning_rate,
                probability_loss_weight=config.training.probability_loss_weight,
                l2_weight=config.training.l2_weight,
                gradient_clip_norm=config.training.gradient_clip_norm,
                batch_size=config.training.batch_size,
                discount_factor=config.training.discount_factor,
                baseline_rate=config.training.baseline_update_rate,
                minimum_selection_probability=config.strategy.minimum_selection_probability,
                number_stocks=config.strategy.number_stocks,
                seed=config.training.seed,
                deterministic=config.training.deterministic,
                device=config.training.device,
                initial_account_value=config.costs.initial_account_value,
                commission_bps=config.costs.commission_bps,
                slippage_bps=config.costs.slippage_bps,
                impact_bps=config.costs.impact_bps,
                convolution_mode=config.training.convolution_mode,
            )
            config_hash = sha256(
                json.dumps(config_dict(config), sort_keys=True).encode("utf-8")
            ).hexdigest()
            seed_metrics: dict[str, dict[str, float | int]] = {}
            primary_loss = None
            all_seeds = tuple(dict.fromkeys(config.training.seeds))
            for seed in all_seeds:
                seed_config = replace(trainer_config, seed=seed)
                trainer = ReinforceTrainer(
                    StockSelectionPolicy(config.training.convolution_mode),
                    seed_config,
                    normalizer=normalizer,
                )
                start_epoch = 0
                if resume:
                    records = [
                        item
                        for item in manifest.checkpoints
                        if int(item.get("seed", config.training.seed)) == seed
                    ]
                    if records:
                        checkpoint_record = max(
                            records, key=lambda item: item["epoch"]
                        )
                        checkpoint_path = run_dir / str(checkpoint_record["path"])
                        if (
                            file_sha256(checkpoint_path)
                            != checkpoint_record["sha256"]
                        ):
                            raise ArtifactError("checkpoint manifest hash mismatch")
                        payload = _load_checkpoint(checkpoint_path)
                        if payload.get("config_hash") != config_hash:
                            raise ArtifactError(
                                "checkpoint config hash is incompatible"
                            )
                        trainer.load_checkpoint(payload)
                        random.setstate(payload["python_rng_state"])
                        np.random.set_state(payload["numpy_rng_state"])
                        torch.set_rng_state(payload["torch_rng_state"])
                        if torch.cuda.is_available():
                            torch.cuda.set_rng_state_all(
                                payload["cuda_rng_states"]
                            )
                        start_epoch = int(payload["epoch"])
                last_loss = None
                for epoch in range(start_epoch + 1, config.training.epochs + 1):
                    last_loss = trainer.train_episodes(
                        _episode_groups(strict_train)
                    )
                    checkpoint = trainer.checkpoint()
                    checkpoint.update(
                        {
                            "epoch": epoch,
                            "seed": seed,
                            "config_hash": config_hash,
                            "python_rng_state": random.getstate(),
                            "numpy_rng_state": np.random.get_state(),
                            "torch_rng_state": torch.get_rng_state(),
                            "cuda_rng_states": (
                                torch.cuda.get_rng_state_all()
                                if torch.cuda.is_available()
                                else []
                            ),
                            "scheduler_state_dict": None,
                            "run_id": manifest.run_id,
                        }
                    )
                    checkpoint_name = f"seed-{seed}-epoch-{epoch:05d}.pt"
                    atomic_torch_save(
                        checkpoint, run_dir / "checkpoints" / checkpoint_name
                    )
                    checkpoint_hash = file_sha256(
                        run_dir / "checkpoints" / checkpoint_name
                    )
                    manifest.checkpoints.append(
                        {
                            "path": f"checkpoints/{checkpoint_name}",
                            "epoch": epoch,
                            "seed": seed,
                            "sha256": checkpoint_hash,
                        }
                    )
                    save_manifest(run_dir, manifest)
                    append_event(
                        run_dir,
                        {
                            "event": "checkpoint_saved",
                            "epoch": epoch,
                            "seed": seed,
                        },
                    )
                if last_loss is None:
                    record = max(
                        (
                            item
                            for item in manifest.checkpoints
                            if int(item.get("seed", seed)) == seed
                        ),
                        key=lambda item: item["epoch"],
                    )
                    last_payload = _load_checkpoint(
                        run_dir / str(record["path"])
                    )
                    last_bce = float(
                        manifest.metrics.get("seed_metrics", {})
                        .get(str(seed), {})
                        .get("final_probability_bce", 0.0)
                    )
                    last_loss = LossBreakdown(
                        loss=torch.tensor(0.0),
                        policy_gradient=torch.tensor(0.0),
                        probability_bce=torch.tensor(last_bce),
                        l2=torch.tensor(0.0),
                        grad_norm=0.0,
                        baseline=float(last_payload["baseline"]),
                        actions=(),
                        advantages=torch.empty(0),
                    )
                seed_metrics[str(seed)] = {
                    "final_loss": float(last_loss.loss),
                    "final_probability_bce": float(last_loss.probability_bce),
                    "final_policy_gradient": float(last_loss.policy_gradient),
                    "training_decisions": len(strict_train),
                }
                if seed == config.training.seed:
                    primary_loss = last_loss
            manifest.split = {
                "mode": config.training.split_mode,
                "validation_year": validation_year,
                "locked_holdout": list(locked_years),
                "withheld_symbols": list(withheld),
                "development_years": list(development_years),
                "train_sessions": int(train_mask.sum()),
                "validation_sessions": int(validation_mask.sum()),
                "holdout_sessions": int(holdout_mask.sum()),
                "training_decisions": len(strict_train),
                "calibration_decisions": len(training) - split_at,
                "training_first_decision": training_meta[0]["decision_date"],
                "training_last_decision": training_meta[split_at - 1]["decision_date"],
                "training_last_information_date": max(
                    max(
                        training_meta[index]["endpoint_date"],
                        training_meta[index]["next_fill_date"],
                    )
                    for index in range(split_at)
                ),
                "embargo_sessions": config.strategy.horizon_sessions,
            }
            manifest.metrics = {
                "seed_metrics": seed_metrics,
                "aggregate": {
                    "mean_final_loss": float(
                        np.mean([item["final_loss"] for item in seed_metrics.values()])
                    ),
                    "median_final_loss": float(
                        np.median([item["final_loss"] for item in seed_metrics.values()])
                    ),
                },
                "final_loss": (
                    float(primary_loss.loss) if primary_loss is not None else 0.0
                ),
                "final_probability_bce": (
                    float(primary_loss.probability_bce)
                    if primary_loss is not None
                    else 0.0
                ),
                "final_policy_gradient": (
                    float(primary_loss.policy_gradient)
                    if primary_loss is not None
                    else 0.0
                ),
                "training_decisions": len(strict_train),
            }
            manifest.software_status = "completed"
            manifest.economic_assessment = "not_assessed"
            manifest.error = None
            save_manifest(run_dir, manifest)
            append_event(run_dir, {"event": "training_completed"})
            return {
                "run_id": manifest.run_id,
                "artifact_dir": str(run_dir),
                "metrics": manifest.metrics,
                "split": manifest.split,
            }
        except Exception as exc:
            manifest.software_status = "failed"
            manifest.error = f"{type(exc).__name__}: {exc}"
            save_manifest(run_dir, manifest)
            append_event(run_dir, {"event": "training_failed", "error": manifest.error})
            raise


def _latest_checkpoint(run_dir: Path) -> Path:
    paths = sorted((run_dir / "checkpoints").glob("epoch-*.pt"))
    if not paths:
        raise ArtifactError("running run has no compatible checkpoint")
    return paths[-1]


def _load_checkpoint(path: Path) -> dict[str, Any]:
    try:
        payload = torch.load(path, map_location="cpu", weights_only=False)
    except Exception as exc:
        raise ArtifactError(f"corrupt checkpoint {path}: {exc}") from exc
    if not isinstance(payload, dict):
        raise ArtifactError("checkpoint payload is not a mapping")
    return payload


def load_trainer_checkpoint(
    run_dir: str | Path,
    manifest: RunManifest,
    *,
    seed: int | None = None,
) -> tuple[ReinforceTrainer, dict[str, Any]]:
    from .config import config_from_dict

    if manifest.run_id != Path(run_dir).name:
        raise ArtifactError("manifest run ID does not match directory")
    if not manifest.checkpoints:
        raise ArtifactError("run has no checkpoints")
    config = config_from_dict(manifest.resolved_config)
    selected_seed = config.training.seed if seed is None else seed
    trainer = ReinforceTrainer(
        StockSelectionPolicy(config.training.convolution_mode),
        TrainingConfig(
            learning_rate=config.training.learning_rate,
            probability_loss_weight=config.training.probability_loss_weight,
            l2_weight=config.training.l2_weight,
            gradient_clip_norm=config.training.gradient_clip_norm,
            batch_size=config.training.batch_size,
            discount_factor=config.training.discount_factor,
            baseline_rate=config.training.baseline_update_rate,
            minimum_selection_probability=config.strategy.minimum_selection_probability,
            number_stocks=config.strategy.number_stocks,
            seed=selected_seed,
            deterministic=config.training.deterministic,
            device="cpu",
            initial_account_value=config.costs.initial_account_value,
            commission_bps=config.costs.commission_bps,
            slippage_bps=config.costs.slippage_bps,
            impact_bps=config.costs.impact_bps,
            convolution_mode=config.training.convolution_mode,
        ),
    )
    primary_records = [
        item
        for item in manifest.checkpoints
        if int(item.get("seed", config.training.seed)) == selected_seed
    ]
    if not primary_records:
        raise ArtifactError(f"run has no checkpoint for seed {selected_seed}")
    checkpoint_record = max(primary_records, key=lambda item: int(item["epoch"]))
    checkpoint_path = Path(run_dir) / str(checkpoint_record["path"])
    if file_sha256(checkpoint_path) != checkpoint_record["sha256"]:
        raise ArtifactError("checkpoint hash mismatch")
    payload = _load_checkpoint(checkpoint_path)
    config_hash = sha256(
        json.dumps(config_dict(config), sort_keys=True).encode("utf-8")
    ).hexdigest()
    if payload.get("config_hash") != config_hash:
        raise ArtifactError("checkpoint config hash mismatch")
    trainer.load_checkpoint(payload)
    return trainer, payload
