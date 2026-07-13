#!/bin/bash
# it13 factorial debug-bar analysis (plan Phase 3): per cell — trainer end-state,
# then deployment NLL/mass (bar: fraction cells ≈1.0 with train≡decode) and a
# quick structure-escape read on the 2k checkpoint.
cd /data/fast/projects/DarkStar
for cell in A_ctrl B_mass C_bound D_both; do
  RUN=e7/runs/it13_2k_$cell
  CKPT=$RUN/checkpoints/step_2000_final.pt
  [ -f "$CKPT" ] || { echo "== $cell: NO FINAL CKPT =="; continue; }
  echo "== $cell =="
  conda run -n darkstar python - "$RUN" << 'PY'
import json, sys
rows = [json.loads(l) for l in open(sys.argv[1] + "/metrics.jsonl")]
want = ("kl_0","kl_1","kl_2","mass_ratio_base","mass_cal","nll","struct_mmd",
        "struct_chamfer","so3_p999","rankme","mass_far","cons_0","cons_1")
last = {}
first = {}
for r in rows:
    for k in want:
        if k in r:
            last[k] = r[k]
            first.setdefault(k, r[k])
print(" trainer:", {k: round(v, 4) for k, v in sorted(last.items())})
print(" mass_ratio_base first->last:",
      round(first.get("mass_ratio_base", float("nan")), 4), "->",
      round(last.get("mass_ratio_base", float("nan")), 4))
PY
  echo " deployment NLL/mass (bar: B/D mass_ratio ~1.0):"
  conda run -n darkstar python -m e7.eval_nll --ckpt "$CKPT" --bank data/bank_galaxy10k.pt --n 64 512 --views 32 2>/dev/null | sed 's/^/   /'
  echo " struct escape (cascade arm, trained bound mode):"
  conda run -n darkstar python -m e7.eval_struct_ablation --ckpt "$CKPT" --bank data/bank_galaxy10k.pt --n 64 512 --views 4 2>/dev/null | grep -E '"init": "cascade"' | sed 's/^/   /'
done
echo "ANALYSIS DONE"
