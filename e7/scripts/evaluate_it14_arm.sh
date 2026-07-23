#!/bin/bash
# Mandatory calibrated tail endpoints for one completed it14 arm, with optional
# full promotion guardrails. All evidence stays in the ignored run directory.
set -euo pipefail

repo_root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
cd "$repo_root"
source e7/scripts/it14_common.sh

if [[ $# -lt 1 || $# -gt 2 ]]; then
  echo "usage: bash e7/scripts/evaluate_it14_arm.sh RUN_NAME [--full]" >&2
  exit 2
fi
run_name=$1
full=0
if [[ $# -eq 2 ]]; then
  [[ "$2" == "--full" ]] || { echo "unknown argument: $2" >&2; exit 2; }
  full=1
fi
if [[ ! "$run_name" =~ ^it14_(screening|inferential)_[01]{3}_s[0-9]+$ ]]; then
  echo "RUN_NAME does not match the frozen it14 naming contract: $run_name" >&2
  exit 2
fi

it14_preflight
run_dir="e7/runs/$run_name"
ckpt="$run_dir/checkpoints/step_20000_final.pt"
[[ -f "$ckpt" ]] || { echo "missing completed checkpoint: $ckpt" >&2; exit 1; }

tmp_root=${TMPDIR:-/data/fast/tmp/darkstar-it14}
mkdir -p "$tmp_root"
mount_target=$(findmnt -T "$tmp_root" -n -o TARGET)
if [[ "$mount_target" != "/data/fast" ]]; then
  echo "it14 bulk temp must be on /data/fast (got mount $mount_target for $tmp_root)" >&2
  exit 2
fi
export TMPDIR=$tmp_root

echo "evaluating $run_name with frozen calibrator and fixed 192-view-per-N panel"
conda run -n darkstar python -m e7.eval_nll \
  --ckpt "$ckpt" --bank "$IT14_BANK" --n 8 64 128 512 --views 192 \
  --calibrator "$IT14_CALIBRATOR" \
  >"$run_dir/it14_nll_calibrated.jsonl" 2>&1

conda run -n darkstar python -m e7.eval_tail_alloc \
  --ckpt "$ckpt" --bank "$IT14_BANK" --views "$IT14_TAIL_VIEWS" \
  --m 20000 --boot 5000 --rep 0 --calibrator "$IT14_CALIBRATOR" \
  --json "$run_dir/it14_tail.json" \
  >"$run_dir/it14_tail.log" 2>&1

if [[ "$full" -eq 0 ]]; then
  echo "mandatory endpoints complete: $run_dir/it14_tail.json"
  exit 0
fi

it14_check_hash "$IT14_RETRIEVAL_REFERENCE" \
  "$IT14_RETRIEVAL_REFERENCE_SHA256" "it12 retrieval reference"

conda run -n darkstar python -m e7.eval_probe_audit \
  --ckpt "$ckpt" --bank "$IT14_BANK" --views 256 \
  >"$run_dir/it14_probe_audit.log" 2>&1
conda run -n darkstar python -m e7.eval_base_alone \
  --ckpt "$ckpt" --bank "$IT14_BANK" \
  >"$run_dir/it14_base_alone.log" 2>&1
conda run -n darkstar python -m e7.eval_struct_ablation \
  --ckpt "$ckpt" --bank "$IT14_BANK" --views 8 \
  >"$run_dir/it14_struct_ablation.log" 2>&1
conda run -n darkstar python -m e7.eval_leakage \
  --ckpt "$ckpt" --bank "$IT14_BANK" --n 64 512 --views 192 \
  >"$run_dir/it14_leakage.log" 2>&1
conda run -n darkstar python -m e7.eval_retrieval_probe \
  --ckpt12 "$IT14_RETRIEVAL_REFERENCE" --ckpt13 "$ckpt" \
  --bank "$IT14_BANK" --out "$run_dir/it14_retrieval_probe.json" \
  >"$run_dir/it14_retrieval_probe.log" 2>&1

echo "full promotion guardrails complete for $run_name"
