#!/usr/bin/env bash
# Full post-run verification ladder for an e7 checkpoint (iteration protocol step 3->4).
#   bash e7/run_verification.sh e7/runs/<name>/checkpoints/step_XXXX_final.pt [BANK]
# BANK defaults to the legacy laminate bank; pass data/bank_galaxy10k.pt for
# galaxy/pyramid checkpoints (it12+) — the laminate ladder is NOT valid for them
# (it12 audit: wrong domain, legacy dense objective, laminate retrieval labels).
set -uo pipefail
CKPT="$1"
BANK="${2:-data/bank_e7big.pt}"
cd /data/fast/projects/DarkStar

if [[ "$BANK" == *galaxy* ]]; then
  echo "=== GALAXY/PYRAMID LADDER (it12 audit semantics; deployment composition) ==="
  echo "=== G1 deployment NLL + mass calibration (bar: mass_ratio ~1, no N-blowup) ==="
  conda run -n darkstar python -m e7.eval_nll --ckpt "$CKPT" --bank "$BANK" --n 8 64 128 512 --views 64
  NLL=$?
  echo "=== G2 corrected fixed probe (C_j direct, cap rescue, r2med/r2n) ==="
  conda run -n darkstar python -m e7.eval_probe_audit --ckpt "$CKPT" --bank "$BANK" --views 256 || true
  echo "=== G3 base-alone KL by (N, first_active) — the compensation alarm read ==="
  conda run -n darkstar python -m e7.eval_base_alone --ckpt "$CKPT" --bank "$BANK" || true
  echo "=== G4 info matrix (C_j rows + marginal deltas) ==="
  conda run -n darkstar python -m e7.eval_info_matrix --ckpt "$CKPT" --bank "$BANK" --n 8 64 128 512 \
    --out "$(dirname "$(dirname "$CKPT")")/info_matrix.json" || true
  echo "=== G5 same-galaxy cross-view retrieval (identity; headline N=512) ==="
  conda run -n darkstar python -m e7.eval_retrieval_galaxy --ckpt "$CKPT" --bank "$BANK" --galaxies 512 \
    | tee /tmp/e7_retr_galaxy.json
  RETR=$(conda run -n darkstar python - << 'PY'
import json
ok = 1
try:
    rows = [json.loads(l) for l in open("/tmp/e7_retr_galaxy.json") if l.strip()]
    top = [r for r in rows if r.get("n") == 512 and r.get("pool") == "meanstd"]
    ok = 0 if (top and top[0]["x_chance"] >= 10 and top[0]["p"] < 1e-6) else 1
except Exception:
    ok = 1
print(ok)
PY
)
  echo "=== G6 structure-trunk ablation grid (bound modes, shuffle, init-only) ==="
  conda run -n darkstar python -m e7.eval_struct_ablation --ckpt "$CKPT" --bank "$BANK" --views 8 || true
  echo "=== G7 T-E10/T-E11 trained-code probes (it14 gate) ==="
  conda run -n darkstar python -m e7.eval_leakage --ckpt "$CKPT" --bank "$BANK" --n 64 512 || true
  echo "=== learning curves ==="
  RUN_DIR="$(dirname "$(dirname "$CKPT")")"
  conda run -n darkstar python -m e7.viz_curves --run "$RUN_DIR" || true
  echo; echo "=== VERDICTS: nll=$NLL retrieval=$RETR (0=PASS; judge mass/base-alone/ablation tables manually) ==="
  exit $(( NLL != 0 || RETR != 0 ))
fi

echo "=== L7 cold reload + gate + L2 vs random-init ==="
conda run -n darkstar python -m e7.eval_checkpoint --ckpt "$CKPT" --bank data/bank_e7big.pt --batches 20
RELOAD=$?
echo "=== L8 same-laminate retrieval (seed-1 unseen views; headline N=64, also N=512) ==="
conda run -n darkstar python -m e7.eval_retrieval --ckpt "$CKPT" --bank data/bank_eval_views.pt --n 64 512
RETR=$?
echo "=== retrieval upper-bound sanity on TRAIN bank ==="
conda run -n darkstar python -m e7.eval_retrieval --ckpt "$CKPT" --bank data/bank_e7big.pt --n 64 || true
echo "=== alignment + latent-usage diagnostics (tables + HTML) ==="
conda run -n darkstar python -m e7.viz_alignment --ckpt "$CKPT" --bank data/bank_e7big.pt --n 8 64 512 --views 512
echo "=== deterministic density->graph decode (Lloyd quantization + FoF) ==="
conda run -n darkstar python -m e7.density_to_graph --ckpt "$CKPT" --bank data/bank_e7big.pt --n 64 512 --samples 16
echo "=== learning curves ==="
RUN_DIR="$(dirname "$(dirname "$CKPT")")"
conda run -n darkstar python -m e7.viz_curves --run "$RUN_DIR" || true
echo; echo "=== information matrix I(band, sigma | N) — shape-R2 per band-subset ==="
conda run -n darkstar python -m e7.eval_info_matrix --ckpt "$CKPT" --n 8 64 512 \
  --out "$(dirname "$(dirname "$CKPT")")/info_matrix.json" || true

echo "=== VERDICTS: reload=$RELOAD retrieval=$RETR (0=PASS) ==="
exit $(( RELOAD != 0 || RETR != 0 ))
