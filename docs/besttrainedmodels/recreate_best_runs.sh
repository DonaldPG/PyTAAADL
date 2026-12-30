#!/usr/bin/env bash
set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo_root="$(cd "$script_dir/../.." && pwd)"
cd "$repo_root"

configs=("$script_dir"/configs/rl-experiment-best_*.toml)

if [[ ! -e "${configs[0]}" ]]; then
  echo "No recreation configs found in $script_dir/configs" >&2
  exit 1
fi

for config in "${configs[@]}"; do
  echo "Training from $config"
  uv run pytaaadl-rl train \
    --config "$config" \
    --set training.device=auto
done
