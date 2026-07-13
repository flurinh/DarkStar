# it13 shared args = it12 stack MINUS the cell-specific contract flags
# (--base-mass-renorm / --mass-param / --struct-bound are set per cell).
# See e7/specs/it13_contract_repair_plan.md Phase 3.
IT13_ARGS="--bank data/bank_galaxy10k.pt --ragged --n-lo 8 --n-hi 512
 --objective pyramid --compose transport --children 2 --child-alpha 2.0
 --kernels 1
 --physical-frame --frame-scale 15 --target-norm mass
 --bands 6 24 96 --region-sigmas 7.6 2.4 0.76 --target-sigmas 4.0 1.26 0.40
 --slot-adaptive-exp 0.667 0.667 1.0
 --band-gate-gamma 2.0 --cap-gate-eta 0.5 --cutoff 2.0 --edge-knn 3
 --band-tap 4 1 -1 --band-read-cutoffs 8.0 4.0 1.26 --band-phys-mask
 --gate-content weights
 --struct-objective anneal --struct-init cascade
 --encoder-depth 5 --encoder-arch mace --mace-channels 16 --encoder-cuet-layers 2
 --mace-bounded --width-sigmoid --slot-dim 320 --geo-dim 192 --c0e 64 --num-rbf 32
 --n-query 1024 --sinkhorn-iters 6 --pos-in-values --predict-centers
 --global-head 0.1 --struct-weight 0.5 --struct-steps 5 --struct-pair-budget 524288
 --lr 2e-4 --no-wandb --seed 0"
