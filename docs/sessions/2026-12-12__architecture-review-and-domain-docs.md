# Architecture review and domain documentation session

Date: 2026-12-12

## Architecture work

- Reviewed full-history reporting and deepened its simulation while preserving
  the reporting interface and shared preparation.
- Unified repeated-price eligibility around flat prices and repeated absolute
  price changes, including linear ramps. The exclusion remains a heuristic,
  not proof that source prices were filled.
- Preserved decision-time causality: missing future prices do not change an
  earlier selection. For a held position without a usable sale price, the
  exploratory report can record a bounded fallback to an observed price from
  the holding period; new purchases still require a raw fill price.
- Deferred withheld-symbol selection as a separate architecture candidate.
- Committed the work as `592b03d`, fast-forwarded it into
  `experiment/rl-mode`, and pushed the branch.

## Validation

- The final automated suite passed 237 tests, including repeated flat prices,
  linear ramps, transitions between flat prices and ramps, and changing slopes.
- The user ran training tests manually and reported that they worked properly.
- The subsequent glossary and ADR changes are documentation only.

## Domain documentation

- Created a draft [glossary](../../GLOSSARY.md) at the repository root, the
  location configured for the Matt Pocock skills.
- Clarified the market panel, training slice, calibration, slot budget, raw
  and repaired prices, and episode. The user manually edited the universe
  and episode definitions.
- The universe wording should be reviewed separately: the configured symbol
  list can restrict the loaded panel, and historical point-in-time index
  membership is not established by the current data.
- Drafted three ADRs:
  - [Separate report prices from execution prices](../adr/0001-separate-report-prices-from-execution-prices.md)
  - [Use chronological validation with historical context](../adr/0002-use-chronological-validation-with-historical-context.md)
  - [Separate the locked holdout from exploratory reports](../adr/0003-separate-locked-holdout-from-exploratory-reports.md)

## State and next steps

- The glossary and ADRs remain drafts for review.
- Existing local experiment configurations, generated reports and plots, and
  cleanup scripts were intentionally kept out of the architecture commit.
  Preserve them when committing future work.
- Full-history reports remain exploratory, including when they show holdout
  dates; they are not independent holdout tests or financial advice.
