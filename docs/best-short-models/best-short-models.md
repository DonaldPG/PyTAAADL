# Best Short-Only Models

The table contains the top 10 distinct parameter combinations in the ranked
short-only workbook. Rows were deduplicated by the workbook's parameter fields
in columns E-U, retaining the first row for each tuple because the workbook is
ordered by its best-ranked epoch. The requested
`logs/short-only_runs.xlsx` path was absent; the equivalent local workbook used
for this report was
`../pyTAAA_runs/rl-mode-short-only/full-history-epochs.xlsx`.

All figures are exploratory full-history backtests and can include locked-holdout
dates. They are not independent holdout tests. `inverse_daily_returns` is a
positive reciprocal-price research proxy, not a true short account, and does
not model margin, borrow availability, borrow fees, or short liquidation. These
results are experimental and educational, not financial advice, and do not
guarantee future performance.

[recreate_best_short_runs.sh](recreate_best_short_runs.sh) recreates one seed
through the listed target epoch and replaces the matching report assets with
plots from fresh, timestamped run directories. The completed recreation
artifacts are under
`../pyTAAA_runs/best-short-models-recreated-20261228-183530/<run-id>/`.
Each run includes its `config.toml`, manifest, checkpoints, metrics, and
`full-history-seed-<seed>-epoch-<epoch>.json`.

All ten recreated runs match their original displayed metrics. At full
precision, some traded account-value histories differ by at most
`7.45e-9`, which is floating-point/serialization noise. Recreated PNG hashes
differ because the plots embed the new run IDs and timestamps.

## Ranked workbook selection

| Rank | Original<br>run | Original<br>plot | Recreated<br>run | Recreated<br>plot | Match | Seed | Best<br>epoch | Lookback | Train<br>years | Validation<br>years | Final<br>value | BH final<br>value | Beat BH<br>% | 20y<br>Sharpe | 20y annualized<br>gain | 20y average<br>drawdown | Train<br>score | Workbook<br>sum2 |
| ---: | --- | --- | --- | --- | --- | ---: | ---: | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | `e50ab376cb6115f2` | [PNG](assets/rank-01-e50ab376cb6115f2-full-history-seed-31-epoch-00007.png) | `19d142eca68e6353` | [PNG](assets/rank-01-19d142eca68e6353-full-history-seed-31-epoch-00007.png) | Yes | 31 | 7 | 252 | 2007-2010 | 2019-2023 | $26,206,862 | $2,281,953 | 95.24% | 0.291 | 4.18% | -69.55% | 0.190 | 45,050 |
| 2 | `e9d88605992a3664` | [PNG](assets/rank-02-e9d88605992a3664-full-history-seed-74-epoch-00003.png) | `0b8dbf2b7747e745` | [PNG](assets/rank-02-0b8dbf2b7747e745-full-history-seed-74-epoch-00003.png) | Yes | 74 | 3 | 189 | 2007-2008 | 2022-2023 | $27,654,480 | $2,081,544 | 95.24% | 0.291 | 4.34% | -77.10% | 0.095 | 46,150 |
| 3 | `bf098fc187abfc53` | [PNG](assets/rank-03-bf098fc187abfc53-full-history-seed-1-epoch-00037.png) | `f6517e9fc747e30d` | [PNG](assets/rank-03-f6517e9fc747e30d-full-history-seed-1-epoch-00037.png) | Yes | 1 | 37 | 252 | 2007-2008 | 2022-2023 | $21,957,294 | $2,281,953 | 85.71% | 0.270 | 3.15% | -78.78% | 0.048 | 47,500 |
| 4 | `e9d88605992a3664` | [PNG](assets/rank-04-e9d88605992a3664-full-history-seed-81-epoch-00091.png) | `39c84772e1d26a80` | [PNG](assets/rank-04-39c84772e1d26a80-full-history-seed-81-epoch-00091.png) | Yes | 81 | 91 | 189 | 2007-2008 | 2022-2023 | $20,912,761 | $2,081,544 | 95.24% | 0.325 | 5.32% | -71.55% | 0.143 | 47,600 |
| 5 | `e9d88605992a3664` | [PNG](assets/rank-05-e9d88605992a3664-full-history-seed-25-epoch-00096.png) | `0e5a872c49ea24fa` | [PNG](assets/rank-05-0e5a872c49ea24fa-full-history-seed-25-epoch-00096.png) | Yes | 25 | 96 | 189 | 2007-2008 | 2022-2023 | $33,402,249 | $2,081,544 | 95.24% | 0.326 | 5.46% | -76.40% | 0.095 | 48,550 |
| 6 | `e9d88605992a3664` | [PNG](assets/rank-06-e9d88605992a3664-full-history-seed-61-epoch-00088.png) | `0c576d81909780ec` | [PNG](assets/rank-06-0c576d81909780ec-full-history-seed-61-epoch-00088.png) | Yes | 61 | 88 | 189 | 2007-2008 | 2022-2023 | $32,765,115 | $2,081,544 | 95.24% | 0.384 | 7.67% | -75.17% | 0.048 | 48,750 |
| 7 | `e9d88605992a3664` | [PNG](assets/rank-07-e9d88605992a3664-full-history-seed-26-epoch-00082.png) | `9ab67162d025cd98` | [PNG](assets/rank-07-9ab67162d025cd98-full-history-seed-26-epoch-00082.png) | Yes | 26 | 82 | 189 | 2007-2008 | 2022-2023 | $34,067,438 | $2,081,544 | 90.48% | 0.339 | 5.87% | -78.64% | 0.048 | 49,700 |
| 8 | `e9d88605992a3664` | [PNG](assets/rank-08-e9d88605992a3664-full-history-seed-27-epoch-00035.png) | `a415f5153dad9965` | [PNG](assets/rank-08-a415f5153dad9965-full-history-seed-27-epoch-00035.png) | Yes | 27 | 35 | 189 | 2007-2008 | 2022-2023 | $24,284,277 | $2,081,544 | 90.48% | 0.331 | 5.58% | -75.80% | 0.048 | 51,750 |
| 9 | `0514d1c2e4a68702` | [PNG](assets/rank-09-0514d1c2e4a68702-full-history-seed-61-epoch-00044.png) | `2f8012413f23094c` | [PNG](assets/rank-09-2f8012413f23094c-full-history-seed-61-epoch-00044.png) | Yes | 61 | 44 | 252 | 2007-2008 | 2022-2023 | $12,828,235 | $2,281,953 | 95.24% | 0.133 | -0.13% | -74.34% | 0.190 | 52,600 |
| 10 | `0514d1c2e4a68702` | [PNG](assets/rank-10-0514d1c2e4a68702-full-history-seed-22-epoch-00010.png) | `07f9ed6d7613aa47` | [PNG](assets/rank-10-07f9ed6d7613aa47-full-history-seed-22-epoch-00010.png) | Yes | 22 | 10 | 252 | 2007-2008 | 2022-2023 | $29,501,968 | $2,281,953 | 85.71% | 0.329 | 5.50% | -78.68% | 0.048 | 53,000 |

Shared parameters: 21-session horizon, 1% threshold, 0.10 minimum selection
probability, 11 stocks, 20% withholding, adaptive threshold enabled
(increase 0.01, decrease 0.005, patience 6, minimum 0), causal convolution,
walk-forward splits, equal weighting, and a $10,000,000 initial account.

## Three-period backtests

The completed runs were backtested over the daily full-history series for
2007-2008, 2015, and 2021-2022. Sharpe uses the sample standard deviation of
daily returns; Sortino uses the root-mean-square downside deviation. Both
are annualized with `sqrt(252)`, matching the project's full-history metric
definition. Each period's model and benchmark curves are independently
normalized to $10,000.

The recreated artifacts contain PyTorch checkpoint files with a `.pt`
extension. They do not contain TorchScript `.ts` files. The checkpoint listed
below is the selected target-epoch model for each run.

**Overall result:** rank 4, run `39c84772e1d26a80`, seed 81, epoch 91 is the
best model under an equal-weight aggregate of the six ratios: average Sharpe
`1.550`, average Sortino `1.640`, and mean of all six ratios `1.595`.
Rank 4 has the highest average Sharpe; rank 6 has the highest average Sortino
(`1.649`). The aggregate breaks the criterion tie by averaging the three
Sharpe and three Sortino values together.

| Rank | Recreated<br>run | Seed | Epoch | 2007-2008<br>Sharpe / Sortino | 2015<br>Sharpe / Sortino | 2021-2022<br>Sharpe / Sortino | Average<br>Sharpe | Average<br>Sortino | Six-ratio<br>mean | Period<br>plot |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 1 | `19d142eca68e6353` | 31 | 7 | 1.351 / 1.421 | 0.609 / 0.547 | 0.716 / 0.688 | 0.892 | 0.885 | 0.889 | [PNG](assets/rank-01-19d142eca68e6353-period-backtest-seed-31-epoch-00007.png) |
| 2 | `0b8dbf2b7747e745` | 74 | 3 | 1.598 / 1.658 | 0.110 / 0.080 | 1.273 / 1.033 | 0.994 | 0.923 | 0.959 | [PNG](assets/rank-02-0b8dbf2b7747e745-period-backtest-seed-74-epoch-00003.png) |
| 3 | `f6517e9fc747e30d` | 1 | 37 | 1.391 / 1.592 | 1.419 / 1.497 | 1.149 / 1.197 | 1.320 | 1.428 | 1.374 | [PNG](assets/rank-03-f6517e9fc747e30d-period-backtest-seed-1-epoch-00037.png) |
| **4** | **`39c84772e1d26a80`** | **81** | **91** | **1.445 / 1.602** | **2.082 / 2.154** | **1.123 / 1.164** | **1.550** | **1.640** | **1.595** | [PNG](assets/rank-04-39c84772e1d26a80-period-backtest-seed-81-epoch-00091.png) |
| 5 | `0e5a872c49ea24fa` | 25 | 96 | 1.614 / 1.806 | 1.712 / 1.735 | 1.095 / 0.936 | 1.474 | 1.492 | 1.483 | [PNG](assets/rank-05-0e5a872c49ea24fa-period-backtest-seed-25-epoch-00096.png) |
| 6 | `0c576d81909780ec` | 61 | 88 | 1.545 / 1.763 | 1.868 / 1.979 | 1.184 / 1.204 | 1.532 | 1.649 | 1.591 | [PNG](assets/rank-06-0c576d81909780ec-period-backtest-seed-61-epoch-00088.png) |
| 7 | `9ab67162d025cd98` | 26 | 82 | 1.542 / 1.741 | 1.734 / 1.784 | 1.339 / 1.370 | 1.538 | 1.632 | 1.585 | [PNG](assets/rank-07-9ab67162d025cd98-period-backtest-seed-26-epoch-00082.png) |
| 8 | `a415f5153dad9965` | 27 | 35 | 1.611 / 1.805 | 1.688 / 1.759 | 1.314 / 1.356 | 1.538 | 1.640 | 1.589 | [PNG](assets/rank-08-a415f5153dad9965-period-backtest-seed-27-epoch-00035.png) |
| 9 | `2f8012413f23094c` | 61 | 44 | 0.794 / 0.854 | 1.254 / 0.982 | 0.740 / 0.641 | 0.929 | 0.826 | 0.878 | [PNG](assets/rank-09-2f8012413f23094c-period-backtest-seed-61-epoch-00044.png) |
| 10 | `07f9ed6d7613aa47` | 22 | 10 | 1.637 / 1.822 | 1.764 / 1.809 | 1.232 / 1.260 | 1.544 | 1.631 | 1.587 | [PNG](assets/rank-10-07f9ed6d7613aa47-period-backtest-seed-22-epoch-00010.png) |

The full-precision results are in
[period-backtest-metrics.json](assets/period-backtest-metrics.json), and the
plots can be regenerated with
[generate_period_backtests.py](generate_period_backtests.py).

### Model files and varying parameters

| Rank | `.pt` checkpoint location | Lookback | Train years | Validation years | Seed / epoch |
| ---: | --- | ---: | --- | --- | --- |
| 1 | `../pyTAAA_runs/best-short-models-recreated-20261228-183530/19d142eca68e6353/checkpoints/seed-31-epoch-00007.pt` | 252 | 2007-2010 | 2019-2023 | 31 / 7 |
| 2 | `../pyTAAA_runs/best-short-models-recreated-20261228-183530/0b8dbf2b7747e745/checkpoints/seed-74-epoch-00003.pt` | 189 | 2007-2008 | 2022-2023 | 74 / 3 |
| 3 | `../pyTAAA_runs/best-short-models-recreated-20261228-183530/f6517e9fc747e30d/checkpoints/seed-1-epoch-00037.pt` | 252 | 2007-2008 | 2022-2023 | 1 / 37 |
| 4 | `../pyTAAA_runs/best-short-models-recreated-20261228-183530/39c84772e1d26a80/checkpoints/seed-81-epoch-00091.pt` | 189 | 2007-2008 | 2022-2023 | 81 / 91 |
| 5 | `../pyTAAA_runs/best-short-models-recreated-20261228-183530/0e5a872c49ea24fa/checkpoints/seed-25-epoch-00096.pt` | 189 | 2007-2008 | 2022-2023 | 25 / 96 |
| 6 | `../pyTAAA_runs/best-short-models-recreated-20261228-183530/0c576d81909780ec/checkpoints/seed-61-epoch-00088.pt` | 189 | 2007-2008 | 2022-2023 | 61 / 88 |
| 7 | `../pyTAAA_runs/best-short-models-recreated-20261228-183530/9ab67162d025cd98/checkpoints/seed-26-epoch-00082.pt` | 189 | 2007-2008 | 2022-2023 | 26 / 82 |
| 8 | `../pyTAAA_runs/best-short-models-recreated-20261228-183530/a415f5153dad9965/checkpoints/seed-27-epoch-00035.pt` | 189 | 2007-2008 | 2022-2023 | 27 / 35 |
| 9 | `../pyTAAA_runs/best-short-models-recreated-20261228-183530/2f8012413f23094c/checkpoints/seed-61-epoch-00044.pt` | 252 | 2007-2008 | 2022-2023 | 61 / 44 |
| 10 | `../pyTAAA_runs/best-short-models-recreated-20261228-183530/07f9ed6d7613aa47/checkpoints/seed-22-epoch-00010.pt` | 252 | 2007-2008 | 2022-2023 | 22 / 10 |

### Complete shared parameters

| Section | Parameters |
| --- | --- |
| Data | HDF5 `../pyTAAA_data/SP500/symbols/SP500_Symbols_.hdf5`; symbols `../pyTAAA_data/SP500/symbols/SP500_Symbols.txt`; key `SP500_Symbols`; retrospective backtest-price preprocessing enabled |
| Strategy | `inverse_daily_returns`; horizon 21; threshold 1.0%; minimum selection probability 0.10; 11 stocks; equal weighting; maximum 5 repeated sessions/month; repeat-return tolerance `1e-12` |
| Costs | Initial account $10,000,000; commission 10 bps; slippage 5 bps; impact 0 bps; whole shares only |
| Training | One seed per run; MPS; causal convolution; `validation_year = 0`; train start 2007; validation end 2023; overlap validation lookback; 20% withheld; batch 16; learning rate 0.0003; BCE probability weight 1.0; RankNet weight 0.1; L2 `1e-5`; discount 0.99; baseline update 0.01; gradient clip 5.0; deterministic; walk-forward; Sortino risk; risk-objective weight 1.0 |
| Adaptive threshold | Enabled; increase 0.01; decrease 0.005; patience 6; minimum 0.0; maximum 2.0 |
| Artifacts | Holdout approval false; seed and per-epoch plots enabled; score thresholds `[1.65, 0.5, -0.0725]`; minimum retained score 0.5 |

## Three-period plot gallery

### Rank 1: seed 31, epoch 7

![Rank 1 period backtest](assets/rank-01-19d142eca68e6353-period-backtest-seed-31-epoch-00007.png)

### Rank 2: seed 74, epoch 3

![Rank 2 period backtest](assets/rank-02-0b8dbf2b7747e745-period-backtest-seed-74-epoch-00003.png)

### Rank 3: seed 1, epoch 37

![Rank 3 period backtest](assets/rank-03-f6517e9fc747e30d-period-backtest-seed-1-epoch-00037.png)

### Rank 4: seed 81, epoch 91

![Rank 4 period backtest](assets/rank-04-39c84772e1d26a80-period-backtest-seed-81-epoch-00091.png)

### Rank 5: seed 25, epoch 96

![Rank 5 period backtest](assets/rank-05-0e5a872c49ea24fa-period-backtest-seed-25-epoch-00096.png)

### Rank 6: seed 61, epoch 88

![Rank 6 period backtest](assets/rank-06-0c576d81909780ec-period-backtest-seed-61-epoch-00088.png)

### Rank 7: seed 26, epoch 82

![Rank 7 period backtest](assets/rank-07-9ab67162d025cd98-period-backtest-seed-26-epoch-00082.png)

### Rank 8: seed 27, epoch 35

![Rank 8 period backtest](assets/rank-08-a415f5153dad9965-period-backtest-seed-27-epoch-00035.png)

### Rank 9: seed 61, epoch 44

![Rank 9 period backtest](assets/rank-09-2f8012413f23094c-period-backtest-seed-61-epoch-00044.png)

### Rank 10: seed 22, epoch 10

![Rank 10 period backtest](assets/rank-10-07f9ed6d7613aa47-period-backtest-seed-22-epoch-00010.png)

## Full-history backtest plots

### Rank 1: seed 31, epoch 7

Original (`e50ab376cb6115f2`):
![Rank 1 original backtest](assets/rank-01-e50ab376cb6115f2-full-history-seed-31-epoch-00007.png)

Recreated (`19d142eca68e6353`, match):
![Rank 1 recreated backtest](assets/rank-01-19d142eca68e6353-full-history-seed-31-epoch-00007.png)

### Rank 2: seed 74, epoch 3

Original (`e9d88605992a3664`):
![Rank 2 original backtest](assets/rank-02-e9d88605992a3664-full-history-seed-74-epoch-00003.png)

Recreated (`0b8dbf2b7747e745`, match):
![Rank 2 recreated backtest](assets/rank-02-0b8dbf2b7747e745-full-history-seed-74-epoch-00003.png)

### Rank 3: seed 1, epoch 37

Original (`bf098fc187abfc53`):
![Rank 3 original backtest](assets/rank-03-bf098fc187abfc53-full-history-seed-1-epoch-00037.png)

Recreated (`f6517e9fc747e30d`, match):
![Rank 3 recreated backtest](assets/rank-03-f6517e9fc747e30d-full-history-seed-1-epoch-00037.png)

### Rank 4: seed 81, epoch 91

Original (`e9d88605992a3664`):
![Rank 4 original backtest](assets/rank-04-e9d88605992a3664-full-history-seed-81-epoch-00091.png)

Recreated (`39c84772e1d26a80`, match):
![Rank 4 recreated backtest](assets/rank-04-39c84772e1d26a80-full-history-seed-81-epoch-00091.png)

### Rank 5: seed 25, epoch 96

Original (`e9d88605992a3664`):
![Rank 5 original backtest](assets/rank-05-e9d88605992a3664-full-history-seed-25-epoch-00096.png)

Recreated (`0e5a872c49ea24fa`, match):
![Rank 5 recreated backtest](assets/rank-05-0e5a872c49ea24fa-full-history-seed-25-epoch-00096.png)

### Rank 6: seed 61, epoch 88

Original (`e9d88605992a3664`):
![Rank 6 original backtest](assets/rank-06-e9d88605992a3664-full-history-seed-61-epoch-00088.png)

Recreated (`0c576d81909780ec`, match):
![Rank 6 recreated backtest](assets/rank-06-0c576d81909780ec-full-history-seed-61-epoch-00088.png)

### Rank 7: seed 26, epoch 82

Original (`e9d88605992a3664`):
![Rank 7 original backtest](assets/rank-07-e9d88605992a3664-full-history-seed-26-epoch-00082.png)

Recreated (`9ab67162d025cd98`, match):
![Rank 7 recreated backtest](assets/rank-07-9ab67162d025cd98-full-history-seed-26-epoch-00082.png)

### Rank 8: seed 27, epoch 35

Original (`e9d88605992a3664`):
![Rank 8 original backtest](assets/rank-08-e9d88605992a3664-full-history-seed-27-epoch-00035.png)

Recreated (`a415f5153dad9965`, match):
![Rank 8 recreated backtest](assets/rank-08-a415f5153dad9965-full-history-seed-27-epoch-00035.png)

### Rank 9: seed 61, epoch 44

Original (`0514d1c2e4a68702`):
![Rank 9 original backtest](assets/rank-09-0514d1c2e4a68702-full-history-seed-61-epoch-00044.png)

Recreated (`2f8012413f23094c`, match):
![Rank 9 recreated backtest](assets/rank-09-2f8012413f23094c-full-history-seed-61-epoch-00044.png)

### Rank 10: seed 22, epoch 10

Original (`0514d1c2e4a68702`):
![Rank 10 original backtest](assets/rank-10-0514d1c2e4a68702-full-history-seed-22-epoch-00010.png)

Recreated (`07f9ed6d7613aa47`, match):
![Rank 10 recreated backtest](assets/rank-10-07f9ed6d7613aa47-full-history-seed-22-epoch-00010.png)
