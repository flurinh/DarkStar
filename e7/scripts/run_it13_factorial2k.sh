#!/bin/bash
# it13 Phase-3 causal smoke factorial (4 cells x 2k steps, sequential):
#   A control  = it12 semantics (amplitude + base-mass-renorm + gt bound)
#   B mass     = --mass-param fraction (structural N-hat mass), no renorm
#   C bound    = --struct-bound pred (detached code-predicted containment)
#   D both     = the it13 candidate
# Purpose: feasibility + early interaction (width collapse, N-hat mis-cal,
# structure escape, gradient-budget competition) — NOT late-effect attribution.
#   bash e7/scripts/run_it13_factorial2k.sh [per_n]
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
  echo "=== it13 2k cell $cell: ${CELL[$cell]} ==="
  conda run -n darkstar python -m e7.train_e7 $IT13_ARGS $COMMON ${CELL[$cell]} \
    --name it13_2k_$cell > /tmp/it13_2k_$cell.log 2>&1
  echo "cell $cell exited rc=$? — tail:"
  tail -3 /tmp/it13_2k_$cell.log
done
echo "IT13 FACTORIAL DONE"
