#!/bin/bash
# Pre-registered it14 2x2x2 tail-mechanism factorial.
#
# Arm bits are ABC:
#   A: hard(0) / soft(1) capacity supervision
#   B: K=1(0) / K=2(1) kernels per slot
#   C: S2=96(0) / S2=192(1) fine slots
#
# Safe default is a dry run of all 8 arms x blocked seeds 0/1/2.
# Add --execute to launch; add --screening for seed 0 only.
set -euo pipefail
set -f

repo_root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
cd "$repo_root"
source e7/scripts/it13_common.sh
source e7/scripts/it14_common.sh

execute=0
screening=0
selected_arm=""
per_n=48

usage() {
  echo "usage: bash e7/scripts/run_it14_factorial.sh [--execute] [--screening] [--arm ABC] [--per-n N]"
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --execute)
      execute=1
      shift
      ;;
    --screening)
      screening=1
      shift
      ;;
    --arm)
      [[ $# -ge 2 ]] || { usage >&2; exit 2; }
      selected_arm=$2
      shift 2
      ;;
    --per-n)
      [[ $# -ge 2 ]] || { usage >&2; exit 2; }
      per_n=$2
      shift 2
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "unknown argument: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

[[ "$per_n" =~ ^[1-9][0-9]*$ ]] || { echo "--per-n must be a positive integer" >&2; exit 2; }
if [[ -n "$selected_arm" && ! "$selected_arm" =~ ^[01]{3}$ ]]; then
  echo "--arm must be a three-bit ABC code (000..111)" >&2
  exit 2
fi

it14_preflight

tmp_root=${TMPDIR:-/data/fast/tmp/darkstar-it14}
mkdir -p "$tmp_root"
mount_target=$(findmnt -T "$tmp_root" -n -o TARGET)
if [[ "$mount_target" != "/data/fast" ]]; then
  echo "it14 bulk temp must be on /data/fast (got mount $mount_target for $tmp_root)" >&2
  exit 2
fi

export TMPDIR=$tmp_root
export PYTORCH_ALLOC_CONF=expandable_segments:True,garbage_collection_threshold:0.8

arms=(000 001 010 011 100 101 110 111)
if [[ -n "$selected_arm" ]]; then
  arms=("$selected_arm")
fi
seeds=("${IT14_BLOCKED_SEEDS[@]}")
label="inferential"
if [[ "$screening" -eq 1 ]]; then
  seeds=(0)
  label="screening"
fi

echo "it14 $label factorial: arms=${arms[*]} seeds=${seeds[*]} per_n=$per_n execute=$execute"
echo "frozen calibrator=$IT14_CALIBRATOR sha256=$IT14_CALIBRATOR_SHA256"

if [[ "$execute" -eq 1 ]]; then
  for arm in "${arms[@]}"; do
    for seed in "${seeds[@]}"; do
      run_name="it14_${label}_${arm}_s${seed}"
      if [[ -e "e7/runs/$run_name" || -L "e7/runs/$run_name" ]]; then
        echo "refusing to overwrite existing it14 run: e7/runs/$run_name" >&2
        exit 1
      fi
    done
  done
fi

for arm in "${arms[@]}"; do
  a=${arm:0:1}
  b=${arm:1:1}
  c=${arm:2:1}
  cap_mode="hard"
  kernels=1
  s2=96
  [[ "$a" == "1" ]] && cap_mode="soft"
  [[ "$b" == "1" ]] && kernels=2
  [[ "$c" == "1" ]] && s2=192
  factor_args=(
    --cap-gate-mode "$cap_mode"
    --kernels "$kernels"
    --bands 6 24 "$s2"
    --slot-adaptive-exp 0.667 0.667 1.0
  )

  for seed in "${seeds[@]}"; do
    run_name="it14_${label}_${arm}_s${seed}"
    log_path="$tmp_root/${run_name}.log"
    echo "arm=$arm seed=$seed cap=$cap_mode K=$kernels S2=$s2 name=$run_name"
    if [[ "$execute" -eq 0 ]]; then
      printf '  %q' conda run -n darkstar python -m e7.train_e7
      printf ' %s' $IT13_ARGS
      printf ' %q' --ragged-per-n "$per_n" --mass-param fraction --struct-bound pred
      printf ' %q' --density-checkpoint
      printf ' %q' --warmup 1000 --p0 1000 --p1 3000 --p2 16000
      printf ' %q' --eval-every 500 --fig-every 2000
      printf ' %q' "${factor_args[@]}" --seed "$seed" --name "$run_name"
      printf ' > %q 2>&1\n' "$log_path"
      continue
    fi

    if ! conda run -n darkstar python -m e7.train_e7 $IT13_ARGS \
      --ragged-per-n "$per_n" --mass-param fraction --struct-bound pred \
      --density-checkpoint \
      --warmup 1000 --p0 1000 --p1 3000 --p2 16000 \
      --eval-every 500 --fig-every 2000 \
      "${factor_args[@]}" --seed "$seed" --name "$run_name" \
      >"$log_path" 2>&1; then
      echo "it14 arm $arm seed $seed failed; tail of $log_path:" >&2
      tail -50 "$log_path" >&2
      exit 1
    fi
    echo "completed arm=$arm seed=$seed log=$log_path"
    bash e7/scripts/evaluate_it14_arm.sh "$run_name"
  done
done
