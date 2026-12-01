"""Deterministic data and backtest foundations for the RL experiment."""

from .data import MarketPanel, canonical_symbol, load_market_panel
from .environment import (
    PortfolioState,
    StepResult,
    mark_to_market,
    rebalance,
    run_monthly_backtest,
)
from .selection import ProbabilityPrediction, Selection, select_probabilities
from .policy import (
    SharedTemporalCNN,
    SampledAction,
    StockSelectionPolicy,
    sample_plackett_luce,
)
from .training import (
    LossBreakdown,
    ReinforceTrainer,
    TrainingConfig,
    TrainingDecision,
    masked_bce,
    return_to_go,
    training_smoke_test,
)

__all__ = [
    "MarketPanel",
    "PortfolioState",
    "ProbabilityPrediction",
    "Selection",
    "StepResult",
    "LossBreakdown",
    "ReinforceTrainer",
    "SampledAction",
    "SharedTemporalCNN",
    "StockSelectionPolicy",
    "TrainingConfig",
    "TrainingDecision",
    "canonical_symbol",
    "load_market_panel",
    "masked_bce",
    "mark_to_market",
    "rebalance",
    "run_monthly_backtest",
    "return_to_go",
    "sample_plackett_luce",
    "select_probabilities",
    "training_smoke_test",
]
