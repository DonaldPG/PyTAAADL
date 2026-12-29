# Tactical asset allocation

This glossary describes the language used by PyTAAADL's experimental
stock-selection research. It is a draft and is not financial advice.

## Language

### Market data and selection

**Market panel**:
The collection of adjusted stock prices and symbols loaded for an experiment,
spanning the dates present in the source data. The **training slice**,
**lookback**, and **horizon** use portions of that date range; they do not
define the panel's overall range.

**Universe**:
The stocks available for consideration in an experiment. This matches the contents of the hdf file used for training. Typically either S&P 500 or Nasdaq 100, and the member stocks change over time.

**Eligible stock**:
A stock that satisfies the applicable history, data-quality, and withholding
rules for a **decision date**.

**Withheld symbol**:
A stock symbol excluded from training for a particular **seed**. A fixed
withheld symbol is included in that seed's withheld set before any remaining
symbols are sampled.
_Avoid_: Holdout stock

**Decision date**:
The session on which the policy observes available history and selects stocks
for the next **fill date**.

**Fill date**:
The session on which a decision's trades are executed; it follows the
**decision date**.

**Lookback**:
The historical price context used to construct features known by a
**decision date**.

**Horizon**:
The number of sessions from a **fill date** to the endpoint used to evaluate a
stock's future gain.

**Selection score**:
The clipped raw model score used to determine whether a stock qualifies for
selection; qualifying stocks are ranked by their unclipped raw scores.
_Avoid_: Sigmoid probability

**Exposure level**:
The number of conceptual portfolio slots assigned to stocks by a
learned-exposure action. The remaining slots are cash. Supported levels are
zero through `number_stocks`.

**Fixed mode**:
The legacy action behavior in which stochastic training samples stocks from
positive probabilities and deterministic inference independently applies
`minimum_selection_probability`.

**Learned exposure mode**:
The optional joint action that stochastically samples an exposure level and
then conditionally samples stocks without replacement. Deterministic inference
uses the highest-probability supported exposure level.

**Repeated-price exclusion**:
An exclusion based on unusually many flat or repeated absolute price changes
in a stock-month, used as a heuristic for possible filled-in prices. The
pattern alone does not establish a quote's provenance.

### Data periods and evaluation

**Training slice**:
The training decisions used to fit the policy and its feature normalizer,
within the training years set by `train_start_year` and `train_end_year` when
those settings are specified.
It excludes **calibration**, validation, and **locked holdout** decisions, but
may use earlier prices as **lookback** context.

**Calibration**:
Evaluation on later decisions within the training window, after the
**training slice**, used to select the default inference **checkpoint**.
It is separate from **development validation** and the **locked holdout**.

**Development validation**:
Evaluation on a designated development period used to compare checkpoints
and guide research, separate from the **locked holdout**.
_Avoid_: Final test

**Walk-forward split**:
A chronological split in which training precedes the development-validation
period.

**Leave-year-out split**:
A robustness diagnostic that excludes a development year from training but can
train on later years; it is not a chronological deployment-like evaluation.

**Locked holdout**:
The final two complete years in the **market panel**, reserved for an
approved, frozen, clean-source evaluation.
_Avoid_: Development validation, withheld symbols

**Exploratory full-history report**:
A historical checkpoint report that can include training, validation,
withheld-symbol, and **locked holdout** dates. It is not an independent holdout
test and must not be used to tune a locked candidate.
_Avoid_: Holdout evaluation

### Portfolio and prices

**Slot budget**:
The amount of portfolio value set aside for each stock slot at the
**fill date**, calculated by dividing the portfolio value by the chosen number
of stocks. The stock price determines how many whole shares fit in that amount;
transaction costs may reduce the final share count, and any remainder stays
in cash.

**Raw price**:
The price loaded from the **market panel**, distinct from a retrospective
**repaired price**. A raw price may itself have been filled before it entered
the panel.

**Repaired price**:
A retrospectively repaired price used to estimate portfolio value in an
**exploratory full-history report**, not a price used to buy a stock.
_Avoid_: Execution price

**Held-position fallback**:
An explicitly recorded use of a prior valid quote to value an existing
holding or model its sale when a current quote is unavailable.

**Full-history BH benchmark**:
An equal-weight portfolio rebalanced monthly across eligible, executable
stocks in an **exploratory full-history report**. Despite its label, it is not
a static buy-and-hold portfolio.
_Avoid_: Static buy-and-hold

### Training and model selection

**Seed**:
The random-state identity for a training run's model initialization, action
sampling, and deterministic **withheld symbol** assignment.

**Epoch**:
One pass over the strict training decisions for one **seed**.

**Episode**:
A simulated trading period that starts with cash and no stocks, then carries
the portfolio through successive monthly decisions. It ends when those
decisions end or permitted price history has a gap; a new episode starts with
cash again. An epoch can contain one or more episodes.

**Monthly reward**:
The portfolio's cost-aware log return from the post-trade value to the next
pre-trade value.

**Checkpoint**:
A saved model state from a particular **seed** and **epoch**. Calibration and
development validation may select different checkpoints.
