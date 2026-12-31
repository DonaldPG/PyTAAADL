"""JSON-first command-line interface for the experimental RL workflow."""

from __future__ import annotations

import argparse
from dataclasses import replace
from datetime import date
import json
from pathlib import Path
import random
import sys
from typing import Any, Sequence
import numpy as np

from .artifacts import ArtifactError
from .config import ConfigError, load_config, write_config_toml
from .data import MarketDataError, audit_market_panel, load_market_panel
from .environment import AccountingError
from .evaluation import BASELINES, evaluate_run, recommend, report_run, run_baseline
from .environment import PortfolioState
from .experiments import complete_years, train_run


class CLIError(Exception):
    def __init__(self, message: str, exit_code: int) -> None:
        super().__init__(message)
        self.exit_code = exit_code


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="pytaaadl-rl",
        description="Experimental reinforcement-learning stock selection.",
    )
    commands = parser.add_subparsers(dest="command", required=True)

    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--config", required=True, help="strict experiment TOML")
    common.add_argument(
        "--set",
        dest="overrides",
        action="append",
        default=[],
        metavar="section.key=value",
        help="explicit resolved config override; repeatable",
    )

    audit = commands.add_parser("audit", parents=[common], help="audit input data")
    audit.set_defaults(handler=_audit)

    baseline = commands.add_parser(
        "backtest-baseline", parents=[common], help="backtest a deterministic baseline"
    )
    baseline.add_argument("--baseline", required=True, choices=BASELINES)
    baseline.set_defaults(handler=_baseline)

    train = commands.add_parser("train", parents=[common], help="train a policy run")
    train.add_argument(
        "--artifact-root",
        type=Path,
        metavar="NAME",
        help=(
            "artifact folder name beneath the configured artifact root's parent; "
            "defaults to the configured root"
        ),
    )
    train.add_argument("--resume", metavar="RUN_ID")
    train.add_argument("--recover-lock", action="store_true")
    train.add_argument("--recover-failed", action="store_true")
    train.set_defaults(handler=_train)

    evaluate = commands.add_parser("evaluate", help="evaluate a completed run")
    _artifact_run_args(evaluate)
    evaluate.add_argument("--include-holdout", action="store_true")
    evaluate.set_defaults(handler=_evaluate)

    recommendation = commands.add_parser(
        "recommend", help="produce an as-of deterministic recommendation"
    )
    _artifact_run_args(recommendation)
    recommendation.add_argument("--as-of", required=True, type=date.fromisoformat)
    recommendation.add_argument(
        "--portfolio",
        required=True,
        type=Path,
        help=(
            'JSON object with {"cash": number, '
            '"shares": {"SYMBOL": integer}, "prior_turnover": number}'
        ),
    )
    recommendation.set_defaults(handler=_recommend)

    report = commands.add_parser("report", help="generate run report JSON")
    _artifact_run_args(report)
    report.set_defaults(handler=_report)

    exposure = commands.add_parser(
        "exposure-feasibility",
        help="run the preregistered dual-score exposure feasibility study",
    )
    exposure.add_argument("--long-run", required=True, type=Path)
    exposure.add_argument("--inverse-run", required=True, type=Path)
    exposure.add_argument("--output-root", type=Path)
    exposure.set_defaults(handler=_exposure_feasibility)

    exposure_sweep = commands.add_parser(
        "exposure-sweep",
        help="run a Cartesian sweep from long and inverse checkpoint CSV catalogs",
    )
    exposure_sweep.add_argument("--long-root", required=True, type=Path)
    exposure_sweep.add_argument("--inverse-root", required=True, type=Path)
    exposure_sweep.add_argument("--long-catalog", required=True, type=Path)
    exposure_sweep.add_argument("--inverse-catalog", required=True, type=Path)
    exposure_sweep.add_argument("--output-root", required=True, type=Path)
    exposure_sweep.set_defaults(handler=_exposure_sweep)

    exposure_replot = commands.add_parser(
        "exposure-replot", help="refresh completed exposure-sweep plots without changing curves",
    )
    exposure_replot.add_argument("--long-root", required=True, type=Path)
    exposure_replot.add_argument("--inverse-root", required=True, type=Path)
    exposure_replot.add_argument("--output-root", required=True, type=Path)
    exposure_replot.set_defaults(handler=_exposure_replot)

    samples = commands.add_parser(
        "sample-configs", help="create reproducible sampled concrete configurations"
    )
    samples.add_argument("--base", required=True, type=Path)
    samples.add_argument("--count", required=True, type=int)
    samples.add_argument("--output", required=True, type=Path)
    samples.set_defaults(handler=_sample_configs)
    return parser


def _artifact_run_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--artifact-root", required=True, type=Path)
    parser.add_argument("--run", required=True, dest="run_id")


def _resolved(args: argparse.Namespace):
    return load_config(args.config, overrides=args.overrides)


def _audit(args: argparse.Namespace) -> dict[str, Any]:
    config = _resolved(args)
    panel = load_market_panel(
        config.data.hdf5_path,
        key=config.data.hdf5_key,
        symbols_path=config.data.symbols_path,
    )
    return audit_market_panel(
        panel,
        config.data.symbols_path,
        maximum_repeated_sessions=config.strategy.maximum_repeated_sessions_per_month,
        repeat_return_atol=config.strategy.repeat_return_atol,
    )


def _baseline(args: argparse.Namespace) -> dict[str, Any]:
    return run_baseline(_resolved(args), args.baseline)


def _train(args: argparse.Namespace) -> dict[str, Any]:
    config = _resolved(args)
    if args.artifact_root is not None:
        requested = args.artifact_root.expanduser()
        if requested.is_absolute():
            raise ConfigError("--artifact-root must be a relative folder name")
        base = config.artifacts.root.parent
        root = (base / requested).resolve()
        if root == base or not root.is_relative_to(base):
            raise ConfigError(
                "--artifact-root must name a folder beneath "
                f"the configured artifact base: {base}"
            )
        config = replace(
            config,
            artifacts=replace(
                config.artifacts,
                root=root,
            ),
        )
    return train_run(
        config,
        resume=args.resume,
        recover_lock=args.recover_lock,
        recover_failed=args.recover_failed,
    )


def _evaluate(args: argparse.Namespace) -> dict[str, Any]:
    return evaluate_run(
        args.artifact_root, args.run_id, include_holdout=args.include_holdout
    )


def _recommend(args: argparse.Namespace) -> dict[str, Any]:
    try:
        raw = json.loads(args.portfolio.read_text(encoding="utf-8"))
        if set(raw) != {"cash", "shares", "prior_turnover"}:
            raise ValueError(
                "portfolio JSON must contain exactly cash, shares, and prior_turnover"
            )
        cash = float(raw["cash"])
        shares = dict(raw["shares"])
        prior_turnover = float(raw["prior_turnover"])
        if not np.isfinite(prior_turnover) or prior_turnover < 0:
            raise ValueError("prior_turnover must be finite and nonnegative")
        portfolio = PortfolioState(
            cash=cash,
            shares=shares,
            account_value=cash,
        )
    except (OSError, json.JSONDecodeError, TypeError, KeyError, ValueError) as exc:
        raise ConfigError(f"invalid portfolio JSON: {exc}") from exc
    return recommend(
        args.artifact_root,
        args.run_id,
        args.as_of,
        portfolio,
        prior_turnover,
    )


def _report(args: argparse.Namespace) -> dict[str, Any]:
    return report_run(args.artifact_root, args.run_id)


def _exposure_feasibility(args: argparse.Namespace) -> dict[str, Any]:
    from .exposure_experiment import run_dual_exposure_feasibility

    return run_dual_exposure_feasibility(
        args.long_run,
        args.inverse_run,
        output_root=args.output_root,
    )


def _exposure_sweep(args: argparse.Namespace) -> dict[str, Any]:
    from .exposure_experiment import (
        read_checkpoint_catalog,
        run_dual_exposure_sweep,
    )

    return run_dual_exposure_sweep(
        args.long_root,
        args.inverse_root,
        read_checkpoint_catalog(args.long_catalog),
        read_checkpoint_catalog(args.inverse_catalog),
        output_root=args.output_root,
    )


def _exposure_replot(args: argparse.Namespace) -> dict[str, Any]:
    from .exposure_experiment import replot_dual_exposure_sweep

    return replot_dual_exposure_sweep(
        args.output_root, args.long_root, args.inverse_root,
    )


def _sample_configs(args: argparse.Namespace) -> dict[str, Any]:
    if args.count < 1:
        raise ConfigError("count must be positive")
    base = load_config(args.base)
    panel = load_market_panel(
        base.data.hdf5_path,
        key=base.data.hdf5_key,
        symbols_path=base.data.symbols_path,
    )
    years = complete_years(panel)[:-2]
    if not years:
        raise MarketDataError("base data has no complete development years")
    output = args.output.expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    rng = random.Random(base.training.seed)
    created: list[str] = []
    for index in range(args.count):
        strategy = replace(
            base.strategy,
            lookback_sessions=rng.choice((20, 40, 60, 120, 252)),
            horizon_sessions=rng.choice((5, 21, 42)),
            threshold_percent=rng.choice((-2.0, 0.0, 1.0, 2.0, 3.0, 5.0)),
            number_stocks=rng.choice((3, 5, 7, 10, 15, 20)),
        )
        training = replace(
            base.training,
            validation_year=rng.choice(years),
            withheld_stock_fraction=rng.choice((0.10, 0.20, 0.30)),
            convolution_mode=rng.choice(("causal", "same")),
        )
        sampled = replace(base, strategy=strategy, training=training)
        destination = output / f"sample-{index + 1:04d}.toml"
        write_config_toml(sampled, destination)
        created.append(str(destination))
    return {"count": len(created), "configs": created}


def _emit(value: dict[str, Any], command: str, run_id: str | None) -> None:
    json.dump(
        {
            "status": "success",
            "command": command,
            "run_id": run_id,
            "data": value,
            "error": None,
        },
        sys.stdout,
        sort_keys=True,
        allow_nan=False,
    )
    sys.stdout.write("\n")
    print(f"{command}: success", file=sys.stderr)


def _failure(command: str, exc: BaseException, exit_code: int) -> None:
    message = str(exc) or type(exc).__name__
    json.dump(
        {
            "status": "error",
            "command": command,
            "run_id": None,
            "data": None,
            "error": message,
        },
        sys.stdout,
        sort_keys=True,
        allow_nan=False,
    )
    sys.stdout.write("\n")
    print(f"{command}: {message}", file=sys.stderr)


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        result = args.handler(args)
        _emit(result, args.command, result.get("run_id"))
        return 0
    except (FileNotFoundError, MarketDataError) as exc:
        _failure(args.command, exc, 3)
        return 3
    except (ConfigError, ValueError) as exc:
        _failure(args.command, exc, 2)
        return 2
    except AccountingError as exc:
        _failure(args.command, exc, 5)
        return 5
    except (ArtifactError, RuntimeError) as exc:
        _failure(args.command, exc, 4)
        return 4
    except Exception as exc:
        _failure(args.command, exc, 4)
        return 4


if __name__ == "__main__":
    raise SystemExit(main())
