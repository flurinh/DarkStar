#!/bin/bash
# it13 full 20k: BOTH contract repairs (structural N̂ mass + predicted bound).
# Launch only after the 2k factorial bars clear (analyze_it13_factorial.sh).
#   bash e7/scripts/run_it13_full20k.sh [per_n]
cd /data/fast/projects/DarkStar
export PYTORCH_ALLOC_CONF=expandable_segments:True,garbage_collection_threshold:0.8
source e7/scripts/it13_common.sh
conda run -n darkstar python -m e7.train_e7 $IT13_ARGS --ragged-per-n ${1:-48} \
  --mass-param fraction --struct-bound pred \
  --warmup 1000 --p0 1000 --p1 3000 --p2 16000 \
  --eval-every 500 --fig-every 2000 \
  --name it13_full20k > /tmp/it13_full.log 2>&1
echo "IT13 FULL EXITED rc=$?"
