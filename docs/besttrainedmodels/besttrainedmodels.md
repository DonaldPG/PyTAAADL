# Best Trained Models

The 17 entries retain the original workbook selection and order through row 65. Their values and plots below come from later recreated runs; the order is not a ranking of the recreated results.

Ranks identify the selected workbook entries. Local recreation configurations may differ from the versions tracked in this repository.

Values, including withholding fields and `train_score`, come from the recreated runs' full-history results. Training and validation year pairs are combined. A `w_` seed prefix records a fixed-withholding run.

Ranks 8 and 11 train for 26 epochs to permit full-history reporting; their workbook targets are epochs 2 and 22 respectively. The original manifest for rank 2 is unavailable, so its unlisted settings could not be verified against that run.

Each plot shows the listed recreated run, seed, and epoch. Plot account values are normalized to $10,000; table values use the configured initial account value.

These full-history results are exploratory and can include locked-holdout dates; they are not independent holdout tests. They are experimental and educational, not financial advice, and do not guarantee future performance.

The tracked recreation inputs are under [configs](./configs/). Run them from any
working directory with [recreate_best_runs.sh](./recreate_best_runs.sh). The
script resolves the repository root and passes each config's absolute path to
the CLI, while each TOML resolves its data and artifact paths relative to its
own location.

| Rank | Datetime | Run<br>ID | JSON<br>file | Backtest<br>plot | Lookback<br>sessions | Horizon<br>sessions | Threshold<br>% | Minimum<br>selection<br>probability | Stocks | Withheld<br>stock<br>fraction | Fixed withheld<br>symbols path | Train<br>years | Validation<br>years | Adaptive<br>threshold | Increase | Decrease | Patience | Minimum | Seed | Epoch | Final<br>value | Train<br>score |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 2026-12-11_02-27 | `170bff87b465f2dd` | `full-history-seed-42-epoch-00013.json` | [full-history-seed-42-epoch-00013.png](assets/170bff87b465f2dd-full-history-seed-42-epoch-00013.png) | 252 | 21 | 1 | 0.0002 | 11 | 0.5 |  | 2010-2013 | 2019-2023 | true | 0.01 | 0.005 | 6 | 0 | 42 | 13 | 4,226,034,422 | 0.905 |
| 2 | 2026-12-11_02-29 | `28ddc5dacca59e5a` | `full-history-seed-46-epoch-00003.json` | [full-history-seed-46-epoch-00003.png](assets/28ddc5dacca59e5a-full-history-seed-46-epoch-00003.png) | 252 | 21 | 2 | 0.0002 | 11 | 0.5 | docs/besttrainedmodels/fixed_withheld_symbols.txt | 2007-2008 | 2019-2023 | true | 0.01 | 0.005 | 6 | 0 | w_46 | 3 | 998,853,287 | 0.571 |
| 3 | 2026-12-11_02-32 | `63c9190e07b8e5e7` | `full-history-seed-46-epoch-00003.json` | [full-history-seed-46-epoch-00003.png](assets/63c9190e07b8e5e7-full-history-seed-46-epoch-00003.png) | 252 | 21 | 2 | 0.0002 | 11 | 0.2 |  | 2007-2008 | 2019-2023 | true | 0.01 | 0.005 | 6 | 0 | 46 | 3 | 2,029,527,264 | 0.810 |
| 4 | 2026-12-11_02-34 | `f27d80c00e454938` | `full-history-seed-46-epoch-00004.json` | [full-history-seed-46-epoch-00004.png](assets/f27d80c00e454938-full-history-seed-46-epoch-00004.png) | 252 | 21 | 1 | 0.0002 | 11 | 0.5 |  | 2007-2008 | 2019-2023 | true | 0.01 | 0.005 | 6 | 0 | 46 | 4 | 1,813,289,461 | 0.810 |
| 5 | 2026-12-11_02-51 | `d35826cc188e97c1` | `full-history-seed-85-epoch-00072.json` | [full-history-seed-85-epoch-00072.png](assets/d35826cc188e97c1-full-history-seed-85-epoch-00072.png) | 252 | 21 | 3 | 0.0002 | 11 | 0.5 |  | 2007-2013 | 2019-2023 | true | 0.01 | 0.005 | 6 | 0 | 85 | 72 | 4,302,663,451 | 0.762 |
| 6 | 2026-12-11_03-08 | `8a9c6a4ab965b3ef` | `full-history-seed-85-epoch-00072.json` | [full-history-seed-85-epoch-00072.png](assets/8a9c6a4ab965b3ef-full-history-seed-85-epoch-00072.png) | 252 | 21 | 1 | 0.0002 | 11 | 0.5 |  | 2007-2013 | 2019-2023 | true | 0.01 | 0.005 | 6 | 0 | 85 | 72 | 4,154,652,203 | 0.714 |
| 7 | 2026-12-11_03-12 | `4e259f516b3e1a1e` | `full-history-seed-46-epoch-00004.json` | [full-history-seed-46-epoch-00004.png](assets/4e259f516b3e1a1e-full-history-seed-46-epoch-00004.png) | 252 | 21 | 2 | 0.0002 | 11 | 0.2 |  | 2010-2013 | 2019-2023 | true | 0.01 | 0.005 | 6 | 0 | 46 | 4 | 2,551,759,809 | 0.714 |
| 8 | 2026-12-11_03-18 | `df2d763fa3bae04b` | `full-history-seed-46-epoch-00002.json` | [full-history-seed-46-epoch-00002.png](assets/df2d763fa3bae04b-full-history-seed-46-epoch-00002.png) | 252 | 21 | 1 | 0.0002 | 11 | 0.5 |  | 2010-2013 | 2019-2023 | true | 0.01 | 0.005 | 6 | 0 | 46 | 2 | 2,101,023,741 | 0.714 |
| 9 | 2026-12-11_03-22 | `9857c222795a7dd2` | `full-history-seed-46-epoch-00004.json` | [full-history-seed-46-epoch-00004.png](assets/9857c222795a7dd2-full-history-seed-46-epoch-00004.png) | 252 | 21 | 1 | 0.0002 | 11 | 0.5 |  | 2007-2013 | 2019-2023 | true | 0.01 | 0.005 | 6 | 0 | 46 | 4 | 2,387,410,879 | 0.714 |
| 10 | 2026-12-11_03-26 | `9ff43c22adead868` | `full-history-seed-42-epoch-00014.json` | [full-history-seed-42-epoch-00014.png](assets/9ff43c22adead868-full-history-seed-42-epoch-00014.png) | 252 | 21 | 2 | 0.0002 | 11 | 0.2 |  | 2007-2008 | 2019-2023 | true | 0.01 | 0.005 | 6 | 0 | 42 | 14 | 2,502,059,672 | 0.667 |
| 11 | 2026-12-11_03-33 | `837fb6cc73185181` | `full-history-seed-46-epoch-00022.json` | [full-history-seed-46-epoch-00022.png](assets/837fb6cc73185181-full-history-seed-46-epoch-00022.png) | 252 | 21 | 3 | 0.0002 | 11 | 0.5 |  | 2010-2013 | 2019-2023 | true | 0.01 | 0.005 | 6 | 0 | 46 | 22 | 1,464,855,973 | 0.619 |
| 12 | 2026-12-11_03-37 | `eb6251aa9e315f2d` | `full-history-seed-46-epoch-00006.json` | [full-history-seed-46-epoch-00006.png](assets/eb6251aa9e315f2d-full-history-seed-46-epoch-00006.png) | 252 | 21 | 2 | 0.0002 | 11 | 0.2 |  | 2007-2013 | 2019-2023 | true | 0.01 | 0.005 | 6 | 0 | 46 | 6 | 1,848,376,604 | 0.667 |
| 13 | 2026-12-11_03-48 | `ddfffc99c12dc97a` | `full-history-seed-25-epoch-00047.json` | [full-history-seed-25-epoch-00047.png](assets/ddfffc99c12dc97a-full-history-seed-25-epoch-00047.png) | 252 | 21 | 2 | 0.0002 | 11 | 0.2 |  | 2010-2013 | 2019-2023 | true | 0.01 | 0.005 | 6 | 0 | 25 | 47 | 3,998,039,279 | 0.619 |
| 14 | 2026-12-11_03-53 | `30055170101e1520` | `full-history-seed-42-epoch-00012.json` | [full-history-seed-42-epoch-00012.png](assets/30055170101e1520-full-history-seed-42-epoch-00012.png) | 252 | 21 | 2 | 0.0002 | 11 | 0.2 |  | 2010-2013 | 2019-2023 | true | 0.01 | 0.005 | 6 | 0 | 42 | 12 | 1,310,788,031 | 0.619 |
| 15 | 2026-12-11_04-01 | `24107ee94126a50c` | `full-history-seed-23-epoch-00040.json` | [full-history-seed-23-epoch-00040.png](assets/24107ee94126a50c-full-history-seed-23-epoch-00040.png) | 252 | 21 | 1 | 0.0002 | 11 | 0.5 |  | 2007-2008 | 2019-2023 | true | 0.01 | 0.005 | 6 | 0 | 23 | 40 | 2,731,086,189 | 0.571 |
| 16 | 2026-12-11_04-04 | `88d51dbe45f568c8` | `full-history-seed-46-epoch-00006.json` | [full-history-seed-46-epoch-00006.png](assets/88d51dbe45f568c8-full-history-seed-46-epoch-00006.png) | 252 | 21 | 3 | 0.0002 | 11 | 0.5 |  | 2007-2008 | 2019-2023 | true | 0.01 | 0.005 | 6 | 0 | 46 | 6 | 810,945,620 | 0.619 |
| 17 | 2026-12-11_04-14 | `7cd1df6239c07ca1` | `full-history-seed-23-epoch-00036.json` | [full-history-seed-23-epoch-00036.png](assets/7cd1df6239c07ca1-full-history-seed-23-epoch-00036.png) | 252 | 21 | 2 | 0.0002 | 11 | 0.2 |  | 2007-2013 | 2019-2023 | true | 0.01 | 0.005 | 6 | 0 | 23 | 36 | 1,027,629,574 | 0.619 |
