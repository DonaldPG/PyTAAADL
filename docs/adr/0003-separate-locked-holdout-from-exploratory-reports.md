# Separate the locked holdout from exploratory reports

Status: Draft

Full-history reports help inspect model behavior across market periods, but
viewing and tuning against those results can compromise an independent test.
We reserve the final two complete panel years for a locked holdout evaluation
of an approved, frozen, clean-source run, while allowing clearly labeled
exploratory reports to include those dates. Such reports are not independent
holdout evaluations and must not be used to tune a locked candidate; the
trade-off is useful historical visibility without treating it as final proof
of performance.

See the [current architecture](../rl-architecture.md) and
[full-history report description](../../README.md#exploratory-full-history-report).
