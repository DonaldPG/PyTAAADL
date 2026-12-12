#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")"

# Workbook rank order, through (8d4db1668adf8ad8, 23).
configs=(
  rl-experiment-best_01.toml
  rl-experiment-best_02.toml
  rl-experiment-best_03.toml
  rl-experiment-best_04.toml
  rl-experiment-best_05.toml
  rl-experiment-best_06.toml
  rl-experiment-best_07.toml
  rl-experiment-best_08.toml
  rl-experiment-best_09.toml
  rl-experiment-best_10.toml
  rl-experiment-best_11.toml
  rl-experiment-best_12.toml
  rl-experiment-best_13.toml
  rl-experiment-best_14.toml
  rl-experiment-best_15.toml
  rl-experiment-best_16.toml
  rl-experiment-best_17.toml
)

for i in $(seq -w 1 17); do
  expected="rl-experiment-best_$i.toml"
  [[ -f "$expected" ]] || { echo "Missing $expected" >&2; exit 1; }
  [[ " ${configs[*]} " == *" $expected "* ]] || { echo "$expected is not listed" >&2; exit 1; }
done

for config in "${configs[@]}"; do
  echo "Training from $config"
  uv run pytaaadl-rl train \
    --config "$config" \
    --set training.device=auto
done
