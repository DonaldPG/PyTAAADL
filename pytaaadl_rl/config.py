"""Strict TOML configuration for the experimental RL package."""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields, is_dataclass, replace
from math import isfinite
from pathlib import Path
import tomllib
from typing import Any, Mapping, Sequence


class ConfigError(ValueError):
    """The requested experiment configuration is invalid."""


@dataclass(frozen=True, slots=True)
class DataConfig:
    hdf5_path: Path
    symbols_path: Path
    hdf5_key: str = "SP500_Symbols"
    preprocess_backtest_prices: bool = True


@dataclass(frozen=True, slots=True)
class StrategyConfig:
    lookback_sessions: int = 252
    horizon_sessions: int = 21
    threshold_percent: float = 2.0
    minimum_selection_probability: float = 0.5
    number_stocks: int = 7
    weighting: str = "equal"
    maximum_repeated_sessions_per_month: int = 5
    repeat_return_atol: float = 1e-12


@dataclass(frozen=True, slots=True)
class CostsConfig:
    initial_account_value: float = 100000.0
    commission_bps: float = 10.0
    slippage_bps: float = 5.0
    impact_bps: float = 0.0
    fractional_shares: bool = False


@dataclass(frozen=True, slots=True)
class TrainingRuntimeConfig:
    seed: int = 0
    seeds: tuple[int, ...] = (0, 1, 2, 3, 4)
    device: str = "auto"
    convolution_mode: str = "causal"
    validation_year: int = 0
    train_start_year: int = 0
    train_end_year: int = 0
    val_start_year: int = 0
    val_end_year: int = 0
    validation_lookback_policy: str = "overlap"
    withheld_stock_fraction: float = 0.20
    fixed_withheld_symbols_path: Path | None = None
    epochs: int = 100
    batch_size: int = 16
    learning_rate: float = 0.0003
    probability_loss_weight: float = 1.0
    relative_score_weight: float = 0.0
    l2_weight: float = 0.00001
    discount_factor: float = 0.99
    baseline_update_rate: float = 0.01
    gradient_clip_norm: float = 5.0
    deterministic: bool = True
    split_mode: str = "walk-forward"
    risk_metric: str = "sortino"
    risk_adjusted_objective_weight: float = 1.0
    adaptive_threshold_enabled: bool = False
    adaptive_threshold_increase: float = 0.1
    adaptive_threshold_decrease: float = 0.05
    adaptive_threshold_patience: int = 6
    adaptive_threshold_minimum: float = 0.0
    adaptive_threshold_maximum: float = 2.0
    exposure_mode: str = "fixed"
    exposure_entropy_weight: float = 0.01
    exposure_policy_weight: float = 1.0
    exposure_inference_mode: str = "argmax"
    exposure_minimum_probability: float = 0.0


@dataclass(frozen=True, slots=True)
class ArtifactsConfig:
    root: Path
    holdout_approved: bool = False
    seed_backtest_plot: bool = True
    epoch_backtest_plots: bool | str = "score"
    score_threshold_sharpe_gain_dd: tuple[float, float, float] = (1.65, 0.5, -0.0725)
    score_min_train_score: float = 0.5
    regime_windows_path: Path | None = None


@dataclass(frozen=True, slots=True)
class ExperimentConfig:
    data: DataConfig
    strategy: StrategyConfig
    costs: CostsConfig
    training: TrainingRuntimeConfig
    artifacts: ArtifactsConfig

    @property
    def config_toml_path(self) -> Path | None:
        return getattr(self, "_source_path", None)


DEFAULTS = {
    "data": {
        "hdf5_path": "../pyTAAA_data/SP500/symbols/SP500_Symbols_.hdf5",
        "symbols_path": "../pyTAAA_data/SP500/symbols/SP500_Symbols.txt",
        "hdf5_key": "SP500_Symbols",
        "preprocess_backtest_prices": True,
    },
    "strategy": asdict(
        StrategyConfig()
    ),
    "costs": asdict(CostsConfig()),
    "training": asdict(TrainingRuntimeConfig()),
    "artifacts": {
        "root": "../pyTAAA_runs/rl-mode",
        "holdout_approved": False,
        "seed_backtest_plot": True,
        "epoch_backtest_plots": "score",
        "score_threshold_sharpe_gain_dd": (1.65, 0.5, -0.0725),
        "score_min_train_score": 0.5,
        "regime_windows_path": None,
    },
}

_SECTIONS = {
    "data": DataConfig,
    "strategy": StrategyConfig,
    "costs": CostsConfig,
    "training": TrainingRuntimeConfig,
    "artifacts": ArtifactsConfig,
}
_CREDENTIAL_FRAGMENTS = ("password", "secret", "token", "credential", "api_key")


def _unknown_keys(section: str, values: Mapping[str, Any]) -> set[str]:
    allowed = {item.name for item in fields(_SECTIONS[section])}
    return set(values) - allowed


def _coerce_value(section: str, name: str, value: Any) -> Any:
    dataclass_type = _SECTIONS[section]
    expected = {
        item.name: item.type for item in fields(dataclass_type)
    }[name]
    if name in {"fixed_withheld_symbols_path", "regime_windows_path"} and value is None:
        return None
    if name in {
        "hdf5_path",
        "symbols_path",
        "fixed_withheld_symbols_path",
        "root",
        "regime_windows_path",
    }:
        if not isinstance(value, str):
            raise ConfigError(f"{section}.{name} must be a path string")
        return Path(value)
    if name == "seeds":
        if not isinstance(value, (list, tuple)) or not value:
            raise ConfigError("training.seeds must be a nonempty integer list")
        if any(isinstance(item, bool) or not isinstance(item, int) for item in value):
            raise ConfigError("training.seeds must contain only integers")
        return tuple(value)
    if name == "score_threshold_sharpe_gain_dd":
        if not isinstance(value, (list, tuple)) or len(value) != 3:
            raise ConfigError(f"{section}.{name} must be a list of three numbers")
        if any(isinstance(item, bool) or not isinstance(item, (int, float)) for item in value):
            raise ConfigError(f"{section}.{name} must contain only numbers")
        if not all(isfinite(item) for item in value):
            raise ConfigError(f"{section}.{name} must contain finite numbers")
        return tuple(float(item) for item in value)
    if name == "epoch_backtest_plots":
        if not isinstance(value, bool) and value != "score":
            raise ConfigError(f"{section}.{name} must be boolean or 'score'")
        return value
    if name in {
        "fractional_shares",
        "holdout_approved",
        "seed_backtest_plot",
        "deterministic",
        "adaptive_threshold_enabled",
        "preprocess_backtest_prices",
    }:
        if not isinstance(value, bool):
            raise ConfigError(f"{section}.{name} must be boolean")
        return value
    if name in {
        "hdf5_key",
        "weighting",
        "device",
        "split_mode",
        "convolution_mode",
        "risk_metric",
        "validation_lookback_policy",
        "exposure_mode",
        "exposure_inference_mode",
    }:
        if not isinstance(value, str) or not value:
            raise ConfigError(f"{section}.{name} must be a nonempty string")
        return value
    if name in {
        "lookback_sessions",
        "horizon_sessions",
        "number_stocks",
        "seed",
        "validation_year",
        "train_start_year",
        "train_end_year",
        "val_start_year",
        "val_end_year",
        "epochs",
        "batch_size",
        "maximum_repeated_sessions_per_month",
        "adaptive_threshold_patience",
    }:
        if isinstance(value, bool) or not isinstance(value, int):
            raise ConfigError(f"{section}.{name} must be an integer")
        return value
    if isinstance(value, bool):
        raise ConfigError(f"{section}.{name} must be numeric")
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise ConfigError(f"{section}.{name} must be numeric") from exc
    if not isfinite(result):
        raise ConfigError(f"{section}.{name} must be finite")
    return result


def parse_set_override(raw: str) -> tuple[str, str, Any]:
    if "=" not in raw:
        raise ConfigError(f"override must be key=value: {raw!r}")
    dotted, text = raw.split("=", 1)
    parts = dotted.split(".")
    if len(parts) != 2 or parts[0] not in _SECTIONS:
        raise ConfigError(f"override key must be section.field: {dotted!r}")
    section, name = parts
    if name not in {item.name for item in fields(_SECTIONS[section])}:
        raise ConfigError(f"unknown config key: {dotted}")
    try:
        import json

        value = json.loads(text)
    except ValueError:
        value = text
    return section, name, value


def load_config(
    path: str | Path | None = None,
    *,
    overrides: Sequence[str] = (),
) -> ExperimentConfig:
    """Load, validate, and resolve a strict configuration.

    Paths are resolved against the TOML directory, never the process cwd.
    """
    if path is None:
        base = Path.cwd()
        parsed: dict[str, Any] = {}
    else:
        source = Path(path).expanduser().resolve()
        if not source.is_file():
            raise ConfigError(f"config file not found: {source}")
        base = source.parent
        try:
            with source.open("rb") as stream:
                parsed = tomllib.load(stream)
        except tomllib.TOMLDecodeError as exc:
            raise ConfigError(f"invalid TOML: {exc}") from exc
    unknown_sections = set(parsed) - set(_SECTIONS)
    if unknown_sections:
        raise ConfigError(f"unknown config section(s): {', '.join(sorted(unknown_sections))}")
    resolved: dict[str, dict[str, Any]] = {
        section: dict(values) for section, values in DEFAULTS.items()
    }
    for section, values in parsed.items():
        if not isinstance(values, dict):
            raise ConfigError(f"config section {section} must be a table")
        unknown = _unknown_keys(section, values)
        if unknown:
            raise ConfigError(
                f"unknown config key(s) in [{section}]: {', '.join(sorted(unknown))}"
            )
        if section == "training" and "seeds" in values:
            values["seeds"] = tuple(values["seeds"])
        resolved[section].update(values)
    for raw in overrides:
        section, name, value = parse_set_override(raw)
        resolved[section][name] = value
    coerced: dict[str, Any] = {}
    for section, values in resolved.items():
        kwargs = {
            name: _coerce_value(section, name, value)
            for name, value in values.items()
        }
        if section == "data":
            kwargs["hdf5_path"] = (base / kwargs["hdf5_path"]).resolve()
            kwargs["symbols_path"] = (base / kwargs["symbols_path"]).resolve()
        elif section == "training" and kwargs["fixed_withheld_symbols_path"] is not None:
            kwargs["fixed_withheld_symbols_path"] = (
                base / kwargs["fixed_withheld_symbols_path"]
            ).resolve()
        elif section == "artifacts":
            kwargs["root"] = (base / kwargs["root"]).resolve()
            if kwargs["regime_windows_path"] is not None:
                kwargs["regime_windows_path"] = (
                    base / kwargs["regime_windows_path"]
                ).resolve()
        coerced[section] = _SECTIONS[section](**kwargs)
    config = ExperimentConfig(**coerced)
    validate_config(config)
    return config


def validate_config(config: ExperimentConfig) -> None:
    strategy, costs, training = config.strategy, config.costs, config.training
    for name, value in (
        ("lookback_sessions", strategy.lookback_sessions),
        ("horizon_sessions", strategy.horizon_sessions),
        ("number_stocks", strategy.number_stocks),
        ("epochs", training.epochs),
        ("batch_size", training.batch_size),
        ("adaptive_threshold_patience", training.adaptive_threshold_patience),
    ):
        if value < 1:
            raise ConfigError(f"{name} must be positive")
    if not 0.0 <= config.artifacts.score_min_train_score <= 1.0:
        raise ConfigError("score_min_train_score must be in [0, 1]")
    if not 0.0 <= strategy.minimum_selection_probability <= 1.0:
        raise ConfigError("minimum_selection_probability must be in [0, 1]")
    if strategy.maximum_repeated_sessions_per_month < 0:
        raise ConfigError("maximum_repeated_sessions_per_month cannot be negative")
    if strategy.repeat_return_atol < 0:
        raise ConfigError("repeat_return_atol must be nonnegative")
    if strategy.weighting != "equal":
        raise ConfigError("only strategy.weighting='equal' is supported")
    if costs.fractional_shares:
        raise ConfigError("costs.fractional_shares must be false")
    if costs.initial_account_value <= 0:
        raise ConfigError("initial_account_value must be positive")
    if min(costs.commission_bps, costs.slippage_bps, costs.impact_bps) < 0:
        raise ConfigError("transaction-cost basis points must be nonnegative")
    if not 0.0 <= training.withheld_stock_fraction < 1.0:
        raise ConfigError("withheld_stock_fraction must be in [0, 1)")
    if (
        training.fixed_withheld_symbols_path is not None
        and not training.fixed_withheld_symbols_path.is_file()
    ):
        raise ConfigError(
            "fixed_withheld_symbols_path must reference an existing file"
        )
    if not all(
        value >= 0
        for value in (
            training.probability_loss_weight,
            training.relative_score_weight,
            training.l2_weight,
        )
    ):
        raise ConfigError("loss weights must be nonnegative")
    if training.learning_rate <= 0 or training.gradient_clip_norm <= 0:
        raise ConfigError("learning rate and gradient clip norm must be positive")
    if not 0.0 <= training.discount_factor <= 1.0:
        raise ConfigError("discount_factor must be in [0, 1]")
    if not 0.0 <= training.baseline_update_rate <= 1.0:
        raise ConfigError("baseline_update_rate must be in [0, 1]")
    if training.validation_year < 0 or training.validation_year > 9999:
        raise ConfigError("validation_year must be zero or a calendar year")
    bounds = (
        training.train_start_year,
        training.train_end_year,
        training.val_start_year,
        training.val_end_year,
    )
    if any(value < 0 or value > 9999 for value in bounds):
        raise ConfigError("training year bounds must be zero or calendar years")
    if any(bounds) and not all(bounds):
        raise ConfigError("all four explicit training and validation year bounds are required")
    if all(bounds) and training.validation_year:
        raise ConfigError(
            "validation_year cannot be combined with explicit year bounds"
        )
    if training.adaptive_threshold_minimum > training.adaptive_threshold_maximum:
        raise ConfigError(
            "adaptive threshold minimum cannot exceed maximum"
        )
    if (
        training.adaptive_threshold_increase < 0
        or training.adaptive_threshold_decrease < 0
    ):
        raise ConfigError("adaptive threshold adjustments cannot be negative")
    if training.split_mode not in {"leave-year-out", "walk-forward"}:
        raise ConfigError("split_mode must be leave-year-out or walk-forward")
    if training.validation_lookback_policy not in {"overlap", "disjoint"}:
        raise ConfigError(
            "validation_lookback_policy must be overlap or disjoint"
        )
    if training.risk_metric not in {"sortino", "sharpe"}:
        raise ConfigError("risk_metric must be sortino or sharpe")
    if training.risk_adjusted_objective_weight < 0:
        raise ConfigError("risk_adjusted_objective_weight cannot be negative")
    if training.exposure_mode not in {"fixed", "learned"}:
        raise ConfigError("training.exposure_mode must be fixed or learned")
    if training.exposure_inference_mode != "argmax":
        raise ConfigError(
            "training.exposure_inference_mode must be argmax"
        )
    for name, value in (
        ("exposure_entropy_weight", training.exposure_entropy_weight),
        ("exposure_policy_weight", training.exposure_policy_weight),
        ("exposure_minimum_probability", training.exposure_minimum_probability),
    ):
        if not isfinite(value) or value < 0:
            raise ConfigError(f"{name} must be finite and nonnegative")
    if training.exposure_minimum_probability > 1:
        raise ConfigError("exposure_minimum_probability must be in [0, 1]")
    if (
        config.artifacts.regime_windows_path is not None
        and not config.artifacts.regime_windows_path.is_file()
    ):
        raise ConfigError("regime_windows_path must reference an existing file")
    if training.convolution_mode not in {"causal", "same"}:
        raise ConfigError("convolution_mode must be causal or same")
    if any(seed < 0 for seed in training.seeds) or training.seed < 0:
        raise ConfigError("random seeds must be nonnegative")
    if training.seed not in training.seeds:
        raise ConfigError("training.seed must be included in training.seeds")
    if config.data.hdf5_key.startswith("/"):
        # The adapter normalizes this itself; rejecting it keeps manifests canonical.
        raise ConfigError("hdf5_key must not start with '/'")


def config_dict(config: ExperimentConfig) -> dict[str, Any]:
    """Return a JSON-safe, credential-minimized resolved configuration."""
    result: dict[str, Any] = {}
    for section_name in _SECTIONS:
        section = getattr(config, section_name)
        values: dict[str, Any] = {}
        for key, value in asdict(section).items():
            if any(fragment in key.lower() for fragment in _CREDENTIAL_FRAGMENTS):
                raise ConfigError(f"credential-like config key rejected: {key}")
            values[key] = str(value) if isinstance(value, Path) else value
        result[section_name] = values
    if isinstance(result["training"].get("seeds"), tuple):
        result["training"]["seeds"] = list(result["training"]["seeds"])
    result["artifacts"]["score_threshold_sharpe_gain_dd"] = list(
        result["artifacts"]["score_threshold_sharpe_gain_dd"]
    )
    return result


def config_from_dict(values: Mapping[str, Any]) -> ExperimentConfig:
    """Reconstruct a resolved manifest configuration with compatible defaults."""
    if set(values) != set(_SECTIONS):
        raise ConfigError(
            f"config sections do not match schema: {sorted(set(values))}"
        )
    built: dict[str, Any] = {}
    for section, dataclass_type in _SECTIONS.items():
        raw = values[section]
        if not isinstance(raw, Mapping):
            raise ConfigError(f"resolved config section {section} is invalid")
        unknown = _unknown_keys(section, raw)
        if unknown:
            raise ConfigError(f"unknown resolved config key(s) in {section}")
        resolved = {**DEFAULTS[section], **raw}
        if section == "training" and "split_mode" not in raw:
            resolved["split_mode"] = "leave-year-out"
        kwargs = {
            name: _coerce_value(section, name, value)
            for name, value in resolved.items()
        }
        # Paths in manifests are already absolute; no second TOML-relative pass.
        built[section] = dataclass_type(**kwargs)
    config = ExperimentConfig(**built)
    validate_config(config)
    return config


def write_config_toml(config: ExperimentConfig, path: str | Path) -> None:
    """Write the small supported schema without an external TOML dependency."""
    lines: list[str] = []
    for section, values in config_dict(config).items():
        lines.append(f"[{section}]")
        for key, value in values.items():
            if value is None:
                continue
            if isinstance(value, bool):
                rendered = str(value).lower()
            elif isinstance(value, str):
                rendered = '"' + value.replace("\\", "\\\\").replace('"', '\\"') + '"'
            elif isinstance(value, (list, tuple)):
                rendered = "[" + ", ".join(str(item) for item in value) + "]"
            else:
                rendered = str(value)
            lines.append(f"{key} = {rendered}")
        lines.append("")
    Path(path).write_text("\n".join(lines), encoding="utf-8")
