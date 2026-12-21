#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")"

# Workbook rank order, through (8d4db1668adf8ad8, 23).
configs=(
  toml_best_2/rl-experiment-best_01.toml
  toml_best_2/rl-experiment-best_02.toml
  toml_best_2/rl-experiment-best_03.toml
  toml_best_2/rl-experiment-best_04.toml
  toml_best_2/rl-experiment-best_05.toml
  toml_best_2/rl-experiment-best_06.toml
  toml_best_2/rl-experiment-best_07.toml
  toml_best_2/rl-experiment-best_08.toml
  toml_best_2/rl-experiment-best_09.toml
  toml_best_2/rl-experiment-best_10.toml
  toml_best_2/rl-experiment-best_11.toml
  toml_best_2/rl-experiment-best_12.toml
  toml_best_2/rl-experiment-best_13.toml
  toml_best_2/rl-experiment-best_14.toml
  toml_best_2/rl-experiment-best_15.toml
  toml_best_2/rl-experiment-best_16.toml
  toml_best_2/rl-experiment-best_17.toml
)

for i in $(seq -w 1 17); do
  expected="toml_best_2/rl-experiment-best_$i.toml"
  [[ -f "$expected" ]] || { echo "Missing $expected" >&2; exit 1; }
  [[ " ${configs[*]} " == *" $expected "* ]] || { echo "$expected is not listed" >&2; exit 1; }
done

for config in "${configs[@]}"; do
  echo "Training from $config"
  uv run pytaaadl-rl train \
    --config "$config" \
    --set training.device=auto
done
