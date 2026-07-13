#!/bin/bash
# it13 D-config 2k smoke (repaired NLL). Usage: run_it13_smoke2k.sh <name> [per_n]
cd /data/fast/projects/DarkStar
export PYTORCH_ALLOC_CONF=expandable_segments:True,garbage_collection_threshold:0.8
source e7/scripts/it13_common.sh
NAME=${1:?run name}
conda run -n darkstar python -m e7.train_e7 $IT13_ARGS --ragged-per-n ${2:-48} \
  --mass-param fraction --struct-bound pred \
  --warmup 250 --p0 250 --p1 750 --p2 1000 \
  --eval-every 250 --fig-every 1000 \
  --name "$NAME" > /tmp/$NAME.log 2>&1
echo "SMOKE $NAME EXITED rc=$?"
