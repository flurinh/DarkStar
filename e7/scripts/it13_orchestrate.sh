#!/bin/bash
# Resumable it13 factorial orchestrator: skips cells whose final ckpt exists,
# waits for any running train_e7 to free the GPU before launching the next.
cd /data/fast/projects/DarkStar
export PYTORCH_ALLOC_CONF=expandable_segments:True,garbage_collection_threshold:0.8
source e7/scripts/it13_common.sh
PN=${1:-48}
COMMON="--ragged-per-n $PN --warmup 250 --p0 250 --p1 750 --p2 1000 --eval-every 250 --fig-every 1000"

declare -A CELL
CELL[A_ctrl]="--base-mass-renorm"
CELL[B_mass]="--mass-param fraction"
CELL[C_bound]="--base-mass-renorm --struct-bound pred"
CELL[D_both]="--mass-param fraction --struct-bound pred"

for cell in A_ctrl B_mass C_bound D_both; do
  CKPT="e7/runs/it13_2k_$cell/checkpoints/step_2000_final.pt"
  if [[ -f "$CKPT" ]]; then echo "cell $cell: already complete, skip"; continue; fi
  while pgrep -f "train_e7 .*--name it13_2k" > /dev/null; do
    RUNNING=$(pgrep -af "train_e7 .*--name it13_2k" | grep -o "it13_2k_[A-Za-z_]*" | head -1)
    if [[ "$RUNNING" == "it13_2k_$cell" ]]; then break; fi   # our own cell already up
    sleep 60
  done
  if [[ -f "$CKPT" ]]; then echo "cell $cell: completed while waiting"; continue; fi
  if pgrep -f "train_e7 .*--name it13_2k_$cell" > /dev/null; then
    echo "cell $cell: adopting the running instance"
    while pgrep -f "train_e7 .*--name it13_2k_$cell" > /dev/null; do sleep 60; done
    echo "cell $cell: adopted instance exited"; continue
  fi
  echo "=== it13 2k cell $cell: ${CELL[$cell]} ==="
  conda run -n darkstar python -m e7.train_e7 $IT13_ARGS $COMMON ${CELL[$cell]} \
    --name it13_2k_$cell > /tmp/it13_2k_$cell.log 2>&1
  echo "cell $cell exited rc=$? — tail:"; tail -3 /tmp/it13_2k_$cell.log
done
echo "IT13 FACTORIAL DONE"
