#!/usr/bin/env bash
set -euo pipefail

dry_run=false
if [[ ${1:-} == "--dry-run" ]]; then
  dry_run=true
elif [[ $# -gt 0 ]]; then
  echo "Usage: $0 [--dry-run]" >&2
  exit 2
fi

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo_root="$(cd "$script_dir/../.." && pwd)"
assets_dir="$script_dir/assets"
artifact_root_name="best-short-models-recreated-$(date +%Y%m%d-%H%M%S)"
temp_config="$(mktemp "$repo_root/.best-short-model-XXXXXX")"
trap 'rm -f "$temp_config"' EXIT

cd "$repo_root"
mkdir -p "$assets_dir"

# Rank|lookback sessions|train end year|validation start year|seed|target epoch
runs=(
  "1|252|2010|2019|31|7"
  "2|189|2008|2022|74|3"
  "3|252|2008|2022|1|37"
  "4|189|2008|2022|81|91"
  "5|189|2008|2022|25|96"
  "6|189|2008|2022|61|88"
  "7|189|2008|2022|26|82"
  "8|189|2008|2022|27|35"
  "9|252|2008|2022|61|44"
  "10|252|2008|2022|22|10"
)

for entry in "${runs[@]}"; do
  IFS='|' read -r rank lookback train_end val_start seed epoch <<<"$entry"
  printf -v rank_label "%02d" "$rank"
  printf -v epoch_label "%05d" "$epoch"

  cat >"$temp_config" <<EOF
[data]
hdf5_path = "../pyTAAA_data/SP500/symbols/SP500_Symbols_.hdf5"
symbols_path = "../pyTAAA_data/SP500/symbols/SP500_Symbols.txt"
hdf5_key = "SP500_Symbols"
preprocess_backtest_prices = true

[strategy]
price_mode = "inverse_daily_returns"
lookback_sessions = $lookback
horizon_sessions = 21
threshold_percent = 1.0
minimum_selection_probability = 0.10
number_stocks = 11
weighting = "equal"
maximum_repeated_sessions_per_month = 5
repeat_return_atol = 1e-12

[costs]
initial_account_value = 10000000.0
commission_bps = 10.0
slippage_bps = 5.0
impact_bps = 0.0
fractional_shares = false

[training]
seed = $seed
seeds = [$seed]
device = "auto"
convolution_mode = "causal"
validation_year = 0
train_start_year = 2007
train_end_year = $train_end
val_start_year = $val_start
val_end_year = 2023
validation_lookback_policy = "overlap"
withheld_stock_fraction = 0.20
epochs = $epoch
batch_size = 16
learning_rate = 0.0003
probability_loss_weight = 1.0
relative_score_weight = 0.1
l2_weight = 0.00001
discount_factor = 0.99
baseline_update_rate = 0.01
gradient_clip_norm = 5.0
deterministic = true
split_mode = "walk-forward"
risk_metric = "sortino"
risk_adjusted_objective_weight = 1.0
adaptive_threshold_enabled = true
adaptive_threshold_increase = 0.01
adaptive_threshold_decrease = 0.005
adaptive_threshold_patience = 6
adaptive_threshold_minimum = 0.0
adaptive_threshold_maximum = 2.0

[artifacts]
root = "../pyTAAA_runs/rl-mode-short-only"
holdout_approved = false
seed_backtest_plot = true
epoch_backtest_plots = true
score_threshold_sharpe_gain_dd = [1.65, 0.5, -0.0725]
score_min_train_score = 0.5
EOF

  if [[ "$dry_run" == true ]]; then
    uv run python -c \
      'from pathlib import Path; from pytaaadl_rl.config import load_config; import sys; load_config(Path(sys.argv[1])); print("validated", sys.argv[1])' \
      "$temp_config"
    continue
  fi

  echo "Recreating rank $rank: seed $seed, target epoch $epoch"
  result="$(
    uv run pytaaadl-rl train \
      --config "$temp_config" \
      --artifact-root "$artifact_root_name" \
      --set training.device=auto
  )"
  printf '%s\n' "$result"
  run_id="$(
    printf '%s\n' "$result" |
      uv run python -c '
import json
import sys

for line in reversed(sys.stdin.readlines()):
    try:
        payload = json.loads(line)
    except json.JSONDecodeError:
        continue
    if (
        isinstance(payload, dict)
        and payload.get("status") == "success"
        and payload.get("run_id")
    ):
        print(payload["run_id"])
        break
else:
    raise SystemExit("training output did not contain a successful JSON record")
'
  )"
  plot="$repo_root/../pyTAAA_runs/$artifact_root_name/$run_id/full-history-seed-$seed-epoch-$epoch_label.png"
  [[ -f "$plot" ]] || {
    echo "Expected plot was not created: $plot" >&2
    exit 1
  }
  install -m 0644 "$plot" \
    "$assets_dir/rank-$rank_label-$run_id-full-history-seed-$seed-epoch-$epoch_label.png"
done

if [[ "$dry_run" == true ]]; then
  echo "Validated all 10 recreation configurations"
else
  echo "Recreated plots were copied to $assets_dir"
fi
