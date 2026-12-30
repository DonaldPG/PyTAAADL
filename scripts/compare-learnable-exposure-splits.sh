#!/usr/bin/env bash

set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_root"

run_root="$(cd "$repo_root/.." && pwd)/pyTAAA_runs"
control_root="$run_root/learnable-exposure-control"
candidate_root="$run_root/learnable-exposure-candidate"
comparison_root="$run_root/learnable-exposure-comparison"
splits_file="configs/learnable-exposure/splits.json"
timestamp="$(date +%Y%m%d-%H%M%S)"
log_root="$repo_root/logs/compare-learnable-exposure-$timestamp"
summary_file="$log_root/comparison-summary.tsv"
pairs_file="$log_root/run-pairs.tsv"

mkdir -p "$log_root"
printf 'split\tcontrol_run_id\tcandidate_run_id\tguardrail_passing_rows\tstatus\n' \
    > "$summary_file"

uv run --frozen python - "$splits_file" "$control_root" "$candidate_root" \
    > "$pairs_file" <<'PY'
import json
import sys
from pathlib import Path

splits_path = Path(sys.argv[1])
roots = {"control": Path(sys.argv[2]), "candidate": Path(sys.argv[3])}
with splits_path.open(encoding="utf-8") as source:
    splits = json.load(source)["splits"]

completed = {role: [] for role in roots}
for role, root in roots.items():
    for manifest_path in root.glob("*/manifest.json"):
        with manifest_path.open(encoding="utf-8") as source:
            manifest = json.load(source)
        if manifest.get("software_status") != "completed":
            continue
        split = manifest.get("split", {})
        completed[role].append((
            manifest_path.parent.name,
            (
                split.get("train_start_year"),
                split.get("train_end_year"),
                split.get("val_start_year"),
                split.get("val_end_year"),
            ),
            manifest.get("updated_at", ""),
        ))

for split in splits:
    key = (
        split["train_start_year"],
        split["train_end_year"],
        split["val_start_year"],
        split["val_end_year"],
    )
    matches = {}
    for role in roots:
        matching = sorted(
            (item for item in completed[role] if item[1] == key),
            key=lambda item: item[2],
            reverse=True,
        )
        matches[role] = matching[0][0] if len(matching) == 1 else "-"
    print(split["id"], matches["control"], matches["candidate"], sep="\t")
PY

while IFS=$'\t' read -r split_id control_run candidate_run; do
    if [[ "$control_run" == "-" || "$candidate_run" == "-" ]]; then
        echo "Split $split_id: no unique completed control/candidate pair; skipped"
        printf '%s\t%s\t%s\t\tmissing-pair\n' \
            "$split_id" "$control_run" "$candidate_run" >> "$summary_file"
        continue
    fi

    output="$comparison_root/split-$split_id"
    echo
    echo "=== Split $split_id: comparing $control_run to $candidate_run ==="
    uv run pytaaadl-rl compare-exposure \
        --control-run-dir "$control_root/$control_run" \
        --candidate-run-dir "$candidate_root/$candidate_run" \
        --output "$output" \
        2>&1 | tee "$log_root/split-$split_id.log"

    guardrail_rows="$(
        uv run --frozen python - "$output/paired-comparison.json" <<'PY'
import json
import sys

with open(sys.argv[1], encoding="utf-8") as source:
    print(json.load(source)["guardrail_passing_rows"])
PY
    )"
    printf '%s\t%s\t%s\t%s\tcompleted\n' \
        "$split_id" "$control_run" "$candidate_run" "$guardrail_rows" \
        >> "$summary_file"
done < "$pairs_file"

echo
echo "Comparison summary: $summary_file"
cat "$summary_file"
