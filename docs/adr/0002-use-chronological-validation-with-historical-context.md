# Use chronological validation with historical context

Status: Draft

Validation needs enough earlier price history to make realistic decisions, but
training on future outcomes would undermine a chronological evaluation. We
default to walk-forward splits and permit validation features to use earlier
history, while keeping training targets and account transitions from crossing
into validation. A disjoint-lookback option remains available, but it can skip
early validation decisions; leave-year-out remains a non-temporal diagnostic,
not a deployment-like evaluation.

See the [chronological training windows session](../sessions/2026-12-03__chronological-training-windows-and-legacy-archive.md)
and [current architecture](../rl-architecture.md).
