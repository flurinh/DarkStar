# E7 — losses, monitors, and what is structural

A precise map of what is optimized, what is measured, and what is built into the
architecture (not optimized at all). Everything here reflects the current code.

## The training objective (all of it)

The **entire** training loss is per-band density reconstruction, in
`train_e7.phase0_step`:

```
L  =  Σ_j  w_j · ‖ ρ̂_{≤j}(Q)  −  KDE_{σ_j}(Q) ‖²          (density_l2_loss)
```

- **Q** — ~512 query points in the canonical frame (`sample_query`): jittered
  particle positions ⊕ uniform bbox fill.
- **KDE_{σ_j}(Q)** — the *target*: the true cloud smoothed to band *j*'s scale
  (`smoothed_target_density`), mass-normalized. This is the **cumulative low-pass**
  target — coarse band heavily smoothed (envelope), fine band lightly smoothed
  (detail). Both are non-negative, matching the non-negative kernel mixture.
- **ρ̂_{≤j}(Q)** — the prediction from **bands 0..j summed** (cumulative prefix,
  `eval_density`). Band *j* is scored on what bands 0..j−1 left → the fine band
  learns the **residual** = the multi-scale (coarse→fine) decomposition.
- **w_j** — per-band weight (`band_weight`).

Two knobs shape *how* the sum is taken:

- **Level-mask (nested decode).** With prob `level_mask_prob` (0.3) only the
  coarse prefix (j=0) is scored that step → the coarse band alone must be a valid
  rough reconstruction. This is what makes "decode from a coarse subset" work.
- **`w_mmd`** — an optional multi-σ MMD term on the density (`density_mmd_loss`),
  currently unused by `phase0_step` (L2 only); available if fine detail needs a
  distributional push.

That is the whole objective. No Chamfer, no Hungarian, no adversarial term.

## What is STRUCTURAL (a rule, not a loss)

The partition — **coverage** (every node owned, no empty slots) and **bounded
overlap** — is produced by the **Sinkhorn balanced optimal transport inside
`SpatialSlotAttention`** (`slots.sinkhorn_plan`), not by any penalty. Slot
marginals are balanced to `live/S`, node marginals to 1. Because the rule is
structural, the objective is *purely* density reconstruction.

- The **coarseness scale** per band, `σ = R·k^(−1/3)` (`LevelSpec.region_sigma`),
  is also a rule, not learned — it sets how big a region each band's slots own.
- (An earlier softmax-competition path needed `load_balance` + `entropy`
  penalties; that path and its losses were **removed** — Sinkhorn made them
  redundant.)

## What is a MONITOR (measured, never optimized)

Computed only in `evaluate_gate` under `@torch.no_grad` — they never touch the
gradient (optimizing them would re-introduce the PCA/decorrelation trap, E7.md §F):

| monitor | meaning | in loss? |
|---|---|---|
| `rankme` | effective rank of the live slot codes (collapse check) | no |
| `slot_purity` | argmax partition vs coarse FPS regions (chance-normalized) | no |
| `slot_overlap` | histogram-intersection of slots' node distributions | no |
| `active_k` | # slots carrying > threshold mass | no |
| `so3_err` | ‖node_inv(Rx) − node_inv(x)‖∞ (equivariance) | no |
| `refl_flip_err` | ‖χ(Px) + χ(x)‖∞ (chirality flips) | no |
| `spread_j` | mean spatial extent of band *j*'s regions (scale separation) | no |

VICReg floors (`vicreg_var`/`vicreg_cov`) exist as stubs at weight 0 — they ramp
in only *after* the competition warms (E7.md §G), never as a shaping force.

## The Phase gate (`_gate_verdict`)

PASS requires: SO(3) `so3_err < 1e-3`, reflection `refl_flip_err < 1e-4`, every
band `purity ≥ 0.30`, and **scale separation** (coarse regions strictly larger
than finer: `spread_0 > spread_1 > …`). Averaged over 6 batches (single-batch is
noisy).

## Run it

```
python -m autoencoder.e7.train_e7 --phase 0 --steps 2000 --batch 48
```

## Where each piece lives

- objective + level-mask ...... `train_e7.phase0_step`
- density target (KDE) ........ `losses.smoothed_target_density`
- L2 / MMD .................... `losses.density_l2_loss`, `losses.density_mmd_loss`
- render density .............. `density_decoder.eval_density`
- primitive (aniso/iso) ....... `density_decoder.AdditiveDensityDecoder`
- coverage rule (Sinkhorn) .... `slots.sinkhorn_plan`, `slots.SpatialSlotAttention`
- monitors + gate ............. `losses.*`, `train_e7.evaluate_gate` / `_gate_verdict`
