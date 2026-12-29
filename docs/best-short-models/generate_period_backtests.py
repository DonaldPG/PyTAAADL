from __future__ import annotations

import json
from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np

from pytaaadl_rl.full_history import _risk_metrics


REPORT_DIR = Path(__file__).resolve().parent
REPO_ROOT = REPORT_DIR.parents[1]
ARTIFACT_ROOT = REPO_ROOT.parent / (
    "pyTAAA_runs/best-short-models-recreated-20261228-183530"
)
MODELS = (
    (1, "19d142eca68e6353", 31, 7),
    (2, "0b8dbf2b7747e745", 74, 3),
    (3, "f6517e9fc747e30d", 1, 37),
    (4, "39c84772e1d26a80", 81, 91),
    (5, "0e5a872c49ea24fa", 25, 96),
    (6, "0c576d81909780ec", 61, 88),
    (7, "9ab67162d025cd98", 26, 82),
    (8, "a415f5153dad9965", 27, 35),
    (9, "2f8012413f23094c", 61, 44),
    (10, "07f9ed6d7613aa47", 22, 10),
)
PERIODS = (
    ("2007-2008", 2007, 2008),
    ("2015", 2015, 2015),
    ("2021-2022", 2021, 2022),
)


def _period_values(
    dates: list[str], values: list[float], start_year: int, end_year: int,
) -> tuple[np.ndarray, np.ndarray]:
    indexes = [
        index
        for index, value in enumerate(dates)
        if start_year <= int(value[:4]) <= end_year
    ]
    selected_dates = np.asarray(
        [np.datetime64(dates[index], "D") for index in indexes]
    )
    selected_values = np.asarray(
        [values[index] for index in indexes], dtype=float,
    )
    return selected_dates, selected_values


def main() -> None:
    assets = REPORT_DIR / "assets"
    assets.mkdir(exist_ok=True)
    summaries = []

    for rank, run_id, seed, epoch in MODELS:
        report_path = (
            ARTIFACT_ROOT / run_id /
            f"full-history-seed-{seed}-epoch-{epoch:05d}.json"
        )
        data = json.loads(report_path.read_text(encoding="utf-8"))
        figure, axes = plt.subplots(1, 3, figsize=(18, 5), constrained_layout=True)
        period_metrics = {}

        for axis, (label, start_year, end_year) in zip(axes, PERIODS, strict=True):
            dates, traded = _period_values(
                data["dates"], data["traded_values"], start_year, end_year,
            )
            _, benchmark = _period_values(
                data["dates"], data["bh_values"], start_year, end_year,
            )
            traded_plot = traded / traded[0] * 10_000.0
            benchmark_plot = benchmark / benchmark[0] * 10_000.0
            metrics = _risk_metrics(traded)
            period_metrics[label] = (
                float(metrics["sharpe"]), float(metrics["sortino"]),
            )
            axis.plot(
                dates, benchmark_plot, color="#c62828", linewidth=1.5,
                label="Benchmark",
            )
            axis.plot(
                dates, traded_plot, color="#1565c0", linewidth=1.7,
                label="Model",
            )
            axis.set_title(
                f"{label}\nSharpe {metrics['sharpe']:.3f} | "
                f"Sortino {metrics['sortino']:.3f}"
            )
            axis.axhline(10_000.0, color="#808080", linewidth=0.7)
            axis.grid(alpha=0.25)
            axis.xaxis.set_major_locator(mdates.AutoDateLocator())
            axis.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
            axis.tick_params(axis="x", rotation=25)
            axis.set_ylabel("Normalized account value")
            axis.legend(loc="best", fontsize="small")

        figure.suptitle(
            f"Rank {rank} period backtests | run {run_id} | "
            f"seed {seed} | epoch {epoch}",
            fontsize=14,
        )
        output = assets / (
            f"rank-{rank:02d}-{run_id}-period-backtest-"
            f"seed-{seed}-epoch-{epoch:05d}.png"
        )
        figure.savefig(output, dpi=150)
        plt.close(figure)

        averages = [
            np.mean([period_metrics[label][index] for label, _, _ in PERIODS])
            for index in (0, 1)
        ]
        summaries.append({
            "rank": rank,
            "run_id": run_id,
            "seed": seed,
            "epoch": epoch,
            "period_metrics": period_metrics,
            "average_sharpe": float(averages[0]),
            "average_sortino": float(averages[1]),
            "overall": float(np.mean(averages)),
        })

    (assets / "period-backtest-metrics.json").write_text(
        json.dumps(summaries, indent=2) + "\n", encoding="utf-8",
    )


if __name__ == "__main__":
    main()
