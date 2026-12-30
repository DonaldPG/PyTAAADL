#!/usr/bin/env bash

set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_root"

splits_file="configs/learnable-exposure/splits.json"
control_config="configs/learnable-exposure/control.toml"
candidate_config="configs/learnable-exposure/candidate.toml"
run_root="$(cd "$repo_root/.." && pwd)/pyTAAA_runs"
control_root="$run_root/learnable-exposure-control"
candidate_root="$run_root/learnable-exposure-candidate"
comparison_root="$run_root/learnable-exposure-comparison"
timestamp="$(date +%Y%m%d-%H%M%S)"
log_root="$repo_root/logs/learnable-exposure-$timestamp"
summary_file="$log_root/run-pairs.tsv"

mkdir -p "$log_root"
printf 'split\tcontrol_run_id\tcandidate_run_id\tcomparison_dir\n' > "$summary_file"

if [[ $# -gt 0 ]]; then
    for split_id in "$@"; do
        case "$split_id" in
            01|02|03|04|05) ;;
            *)
                echo "Unknown split ID: $split_id" >&2
                echo "Expected one or more of: 01 02 03 04 05" >&2
                exit 2
                ;;
        esac
    done
    requested_splits=" $* "
else
    requested_splits=" 01 02 03 04 05 "
fi

extract_run_id() {
    local log_file="$1"
    local run_id

    run_id="$(
        sed -nE 's/.*"run_id": "([0-9a-f]{16})".*/\1/p' "$log_file" |
            tail -n 1
    )"
    if [[ -z "$run_id" ]]; then
        echo "Could not find a training run ID in $log_file" >&2
        return 1
    fi
    printf '%s\n' "$run_id"
}

run_training() {
    local split_id="$1"
    local role="$2"
    local config_file="$3"
    local train_start_year="$4"
    local train_end_year="$5"
    local val_start_year="$6"
    local val_end_year="$7"
    local log_file="$log_root/split-${split_id}-${role}.log"

    echo
    echo "=== Split $split_id: training $role ==="
    uv run pytaaadl-rl train \
        --config "$config_file" \
        --set "training.train_start_year=$train_start_year" \
        --set "training.train_end_year=$train_end_year" \
        --set "training.val_start_year=$val_start_year" \
        --set "training.val_end_year=$val_end_year" \
        2>&1 | tee "$log_file"

    RUN_ID="$(extract_run_id "$log_file")"
}

while IFS=$'\t' read -r split_id train_start train_end val_start val_end; do
    if [[ "$requested_splits" != *" $split_id "* ]]; then
        continue
    fi

    run_training \
        "$split_id" control "$control_config" \
        "$train_start" "$train_end" "$val_start" "$val_end"
    control_run_id="$RUN_ID"

    run_training \
        "$split_id" candidate "$candidate_config" \
        "$train_start" "$train_end" "$val_start" "$val_end"
    candidate_run_id="$RUN_ID"
    comparison_dir="$comparison_root/split-$split_id"

    echo
    echo "=== Split $split_id: comparing $control_run_id to $candidate_run_id ==="
    uv run pytaaadl-rl compare-exposure \
        --control-run-dir "$control_root/$control_run_id" \
        --candidate-run-dir "$candidate_root/$candidate_run_id" \
        --output "$comparison_dir" \
        2>&1 | tee "$log_root/split-${split_id}-comparison.log"

    printf '%s\t%s\t%s\t%s\n' \
        "$split_id" "$control_run_id" "$candidate_run_id" "$comparison_dir" \
        >> "$summary_file"
done < <(
    uv run --frozen python - "$splits_file" <<'PY'
import json
import sys

with open(sys.argv[1], encoding="utf-8") as source:
    payload = json.load(source)

for split in payload["splits"]:
    print(
        split["id"],
        split["train_start_year"],
        split["train_end_year"],
        split["val_start_year"],
        split["val_end_year"],
        sep="\t",
    )
PY
)

echo
echo "Completed requested splits."
echo "Run summary: $summary_file"
cat "$summary_file"
