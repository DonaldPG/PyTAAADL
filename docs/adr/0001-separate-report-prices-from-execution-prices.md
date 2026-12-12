# Separate report prices from execution prices

Status: Draft

Missing or suspect historical prices can make exploratory full-history
portfolio charts difficult to interpret. We allow retrospective price repair
for report valuations, but use raw prices for stock selection and trade
execution; existing holdings may use an explicitly recorded, bounded
held-position fallback when an observed price is unavailable. This keeps
exploratory charts useful without treating future-informed repairs as
executable prices, at the cost of valuations and execution prices sometimes
differing and some reports remaining unavailable.

The resulting report is not an independent holdout test or an investable
backtest. See the [full-history report description](../../README.md#exploratory-full-history-report)
and the [original price-repair plan](../plans/2026-12-01__temporary-plot-price-preprocessing.md).
