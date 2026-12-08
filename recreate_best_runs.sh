#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")"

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
)

for config in "${configs[@]}"; do
  echo "Training from $config"
  uv run pytaaadl-rl train \
    --config "$config" \
    --set training.device=auto
done