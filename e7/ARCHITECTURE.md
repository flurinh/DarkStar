# ARCHITECTURE.md — E7 review: details, the good, the bad, the ugly

> **STATUS UPDATE (2026-07-06, DarkStar training program):** this review predates the
> training iterations. Since then: **T3 resolved** operationally (`--cutoff` flag +
> `preflight_degree.py` calibration → 6.5 Mpc on the DarkStar bank); **T2 mitigated**
> (`--cross-weight` leaks the finest target into band 0 — it2); the so3 gate now uses
> **p99.9** (the max statistic is a cutoff-boundary edge-flip artifact — measured, see
> ITERATIONS.md it1); **T6 floors** run gently-ramped without observed collapse.
> T1 (parity decode path) and T4 (scale normalization) remain open by design.
> Current mechanics/logic: **MODEL.md**. Run history & plans: **ITERATIONS.md**.

Static review (no code executed by the reviewers, except one finding
verified by running `sinkhorn_plan` in isolation). Two independent passes:
a close line-by-line read and a fresh-context adversarial agent;
findings below are the merged, cross-checked set. (A codex parallel
review was attempted but its auth token is expired — 401; run
`codex login` to restore it.)

> **STATUS (2026-07-04): bugs B0–B12 are FIXED in this DarkStar/e7 copy.**
> B0 (found at fix time): `types.py` was missing entirely from this copy
> while eight modules import it — the package could not import; restored
> from the fractal_autoencoder original along with `tests/`, `viz_html.py`
> and `viz_slots.py` (train_e7 imports viz_html). Verified after fixing:
> all 16 CPU tests pass, and an isolated `sinkhorn_plan` check confirms
> dead slots carry exactly zero mass with node marginals at 1.0 and
> balanced live-slot masses. Design tensions T1–T6 remain OPEN decisions.
> The fractal_autoencoder/e7 original is untouched.

## 1. What E7 is (as built, Phase 0/1)

Anchored slot autoencoder for cosmological point sets. Dataflow:

    pos [B,N,3]
      → compute_anchor            (full-cloud centroid + RMS scale; drift guard)
      → EquivariantEncoder        (0e invariants routing⊕physical, 0o pseudoscalars
                                   from RBF-shell triple products, 1o vectors,
                                   O(N) multipole moments)
      → canonical_frame           (PCA of anchored 2nd moment, det=+1 only,
                                   axis signs from 3rd moments, eigengap confidence)
      → SpatialSlotAttention ×L   (per band: FPS-seeded centers + content codes,
                                   Sinkhorn-balanced spatial k-means, K(N)∝N^(2/3)
                                   via keep_mask, coarse→fine region_sigma)
      → AdditiveDensityDecoder    (tiny shared trunk; per-slot Gaussians —
                                   iso/anisotropic/learned-field — summed)
    loss: per-band L2 of the cumulative prefix density vs unit-mean KDE targets,
          residual-detach boosting between bands; VICReg floors on codes (ramped);
          monitors (RankMe, purity, overlap, active-K, SO(3), reflection) never
          in the loss.

Key shapes: N∈[32,64] uniform per microbatch, bands kmax=(3,12), slot_dim 64,
queries 512 (jittered particles ⊕ bbox fill). Bank loader: `{N: [views,N,3]}`.

## 2. The Good

- **Failure-mode-first design.** Drift/collapse/smear each get a
  *structural* fix (shared anchor, balanced OT, banded targets), not a
  penalty. The E7.md/DESIGN.md/LOSSES.md documentation of *why* is
  genuinely unusual in quality — the pitfall tables read like a
  post-mortem written in advance.
- **Sinkhorn spatial slots are the right competition primitive.**
  Explicit centers + balanced assignment demonstrably beat softmax slot
  attention on this data (their own measured 0.96→0.17 overlap), and
  coverage-as-structure keeps the loss clean (density L2 only).
- **The frozen types.py contract** (keep_mask semantics, fixed shapes,
  AnchorContext threading) is real engineering: modules compile against
  interfaces, and the anchor-drift bug class is designed out (`anchor=`
  pass-through for future masked/JEPA callers).
- **Symmetry discipline**: proper-rotation-only frame with skew-resolved
  signs, bias-free odd pseudoscalar path with tanh, parity-labeled
  irreps backend with a pure-torch oracle and a real test suite
  (equivariance, reflection, permutation, degeneracy flags, decoder
  side-channel). The cuet/ref backend split with graceful fallback is
  clean.
- **Monitors-not-losses** (RankMe etc.) with the explicit "optimizing
  them re-introduces PCA" rationale — the single best design decision in
  the package.
- **The decoder is deliberately weak** (tiny trunk, few kernels, additive)
  so slots cannot be bypassed — correct instinct for slot autoencoders.

## 3. The Bad (design tensions, not bugs)

- **T1 — Parity now has no guaranteed decoder pathway.** The χ-gate
  (documented parity carrier) is hard-zeroed as a "leak fix"; chirality
  must ride through slot codes. But the codes are built as
  `LayerNorm(Linear(cat(node_inv, node_pseudo)))` — the biased Linear +
  LayerNorm mix the sign-carrying 0o channels with even channels,
  destroying the clean odd transformation law before the decoder ever
  sees it. Under reflection the canonical coords z-flip (frame is
  proper-only — intentional), so a mirrored input *requires* a
  parity-odd term in the decode; nothing structurally supplies one now.
  The reflection *audit* only checks the encoder χ flips — it cannot
  catch this. (Both reviewers, independently.)
- **T2 — Residual-detach boosting × non-negative kernels is locally
  infeasible.** Band j fits `target_j − detach(prefix)`; a fine-σ KDE is
  NOT pointwise ≥ the coarse-σ KDE (voids: coarse envelope overshoots),
  so the fine band faces negative residuals it cannot represent, and the
  detach prevents the coarse band from learning to leave room. Expect
  systematic void overdensity and fine bands that only sharpen peaks.
  Options: small weight of target_1 on band 0, signed fine kernels, or
  score band 0 against a max(target_0, target_1)-style envelope.
- **T3 — Fixed physical `cutoff=1.0`** for the encoder's neighbor
  features. Any data whose NN spacing differs from the tuned bank makes
  deg→0 (all local features die) or deg→N (everything is a neighbor).
  For multi-scale ambitions (galaxus tiers span 13 decades; DarkStar
  webs have NN≈2.15 Mpc) the cutoff must be scale-relative
  (× anchor.scale) or kNN-based.
- **T4 — anchor.scale normalization erases absolute extent.**
  `pos_can/scale` makes a 10 Mpc void patch and a 2 Mpc node knot look
  the same size. Fine for single-scale banks; wrong for data where
  extent is a feature. Freeze scale globally or append log(scale) to the
  invariants.
- **T5 — Mixed feature normalization.** `radial` is scale-normalized;
  `d_mean/d_min/d_max` are raw physical units (module docstring claims
  otherwise). Harmless single-scale, misleading contract, breaks
  transfer.
- **T6 — SlotSet.physical_slice is empty** `(slot_dim, slot_dim)` — so
  the VICReg floors, when ramped, whiten ALL slot-code columns including
  whatever encodes physical magnitudes, contradicting the §G exemption
  that is carefully enforced at node level and pinned in config/types.

## 4. The Ugly (bugs, ranked; file:line + fix)

- **B1 (critical) — Sinkhorn resurrects pruned slots; AdaSlot is a
  no-op.** `slots.py:40` masks dead slots *once before* the loop; the
  row-normalization `la − logsumexp(dim=2) + log_row` (slots.py:49)
  maps a constant −inf-ish row to exactly `log_row` — full target mass.
  From iteration 1 dead slots compete as live. **Empirically verified in
  isolation: with 3 of 6 slots pruned, every dead slot ended with the
  same mass as live ones (10/20 of node mass on "dead" slots).** With
  the shipped defaults (N≈48, n_ref=256) K is 2-of-3 coarse and ~4-of-12
  fine, so most provisioned slots are "dead" — i.e. the *measured*
  partition behavior includes this leak; active_k/overlap monitors are
  corrupted, and K(N)∝N^(2/3) never actually happened.
  *Fix (2 lines): re-apply the slot mask inside the loop after the row
  update, and before the final node-normalization.*
- **B2 (major) — LR schedule horizon never matches the run.**
  `_lr_at` uses `cfg.steps` (default 2000) but `main()` never sets
  `cfg.steps = total` (p0+p1+p2 = 1200 default): the cosine never
  decays below ~0.38·lr on default runs, and any run longer than 2000
  steps trains at lr≈0 beyond step 2000. *Fix: `cfg.steps = total`.*
- **B3 (major) — batch-element-0 sets K for the whole batch.**
  `slots.py:130` `n_live = int(nmask[0].sum())`. Safe only for
  uniform-N; silently wrong for the padded/masked batches the JEPA path
  explicitly anticipates. *Fix: per-row keep_mask or an assert.*
- **B4 (major) — the MMD term is dead and its log is faked.**
  `w_mmd=0.1` documented as part of the objective (config.py:86,
  LOSSES.md), but `phase0_step` never calls it and hardcodes
  `logs["mmd_0"] = 0.0` (train_e7.py:153) — a permanently-zero metric
  that looks converged. *Fix: wire it or delete it.*
- **B5 (major) — chi_gate contract drift.** `types.py:97` and the
  decoder docstring still describe the χ-gated offset as the parity
  carrier; `density_decoder.py:90` returns zeros, `chi_gate_dim` is
  accepted-but-unused, and a test asserts the zeros. Combined with T1
  this means the documented chirality mechanism does not exist. *Fix:
  docs + remove the dead knob + design a real slot-level parity path.*
- **B6 (minor) — dead config/paths:** `bank_cache` read by nothing;
  `unpack`'s `assign` branch unreachable (E7Sampler never provides it);
  `field_window` documented in config, not passed by model.py:46, and
  unused by the decoder body anyway; `cfg.amp` unused; `cfg.level0()`
  uncalled. *Fix: delete.*
- **B7 (minor) — gate labels are node-order dependent:**
  `coarse_spatial_labels` FPS starts at node 0 (train_e7.py:89) — the
  exact permutation bug `_fps_init` fixed for slots. Eval noise only.
- **B8 (minor) — nondeterministic eval:** slot content init draws
  `torch.randn` every forward including `evaluate_gate`; gate pass/fail
  varies for identical weights and perturbs the global RNG stream.
  *Fix: seeded/mean init in eval.*
- **B9 (minor) — `slot_overlap` ignores its `keep_mask` argument**
  (losses.py:158): dead slots (which, per B1, carry mass) are averaged
  into the gate metric.
- **B10 (minor) — `node_vec` shell moments skip the adjacency mask:**
  `_vectors` uses `_rbf_full` (no `adj`/self-pair masking, unlike the
  pseudoscalar path), so self-pairs and padded nodes contaminate vector
  features; latent while node_vec is unused and masks are all-True.
  `_shell_moments`' `deg_safe` arg is dead.
- **B11 (hygiene) — duplicated compute:** frame/eigh computed in
  `phase0_step` AND again inside `model.forward`; `evaluate_gate` runs
  twice back-to-back at phase boundaries that coincide with
  `eval_every`. *Fix: pass the frame in; `elif` the eval trigger.*
- **B12 (docs) — floor schedule contradicts the phase narrative:**
  `_PHASE_SPEC[2]` says the VICReg floor ramps in at Phase 2; the code
  fully ramps it by 10% of total steps (deep in Phase 0, deliberately
  per the inline comment). The smoke test only passes because it sets
  `floor_scale=1.0` manually.
- **Downgraded non-finding:** the `torch.linalg.eigh` degenerate-
  eigenvalue backward hazard is currently *inert* — positions don't
  require grad, so no gradient ever flows through the frame. It becomes
  live the moment anything upstream of `pos` is learned (JEPA predictors,
  learned augmentations); leave a `detach()` + comment there.

## 5. Improvement priorities

1. **Fix B1** (2 lines) and re-run the Phase-0 gate — every measured
   partition number (purity 0.73 / overlap 0.17) predates a working
   AdaSlot and will shift.
2. **Fix B2** (1 line) before any run longer than the defaults.
3. **Decide parity** (T1/B5): either restore a χ-gated odd decoder term
   fed by the 0o code channels (kept out of LayerNorm — route pseudo
   channels around `norm_in`, or use RMS-norm without bias on them), or
   explicitly descope chirality from the decode contract and update the
   docs/tests.
4. **Carve the slot-code physical slice** (T6) before ramping floors.
5. **Scale-relative cutoff + scale handling** (T3/T4) — required for any
   multi-scale or DarkStar-bank training: cutoff ∝ anchor.scale (or kNN),
   and freeze/feed the scale so absolute extent survives.
6. **Rethink the band-residual objective** (T2) when Phase 1 quality
   matters: the void-infeasibility will otherwise cap the fine band.
7. Hygiene: B4, B6–B12 in one cleanup PR; they're all mechanical.

DarkStar integration notes (context: the bank exporter feeds this model):
positions arrive in Mpc with NN≈2–3 Mpc and meaningful absolute extent —
set cutoff ≈ 2×r_link/scale-relative, freeze anchor.scale to a global
constant, and (later) extend node features with per-galaxy properties as
extra 0e routing channels; the per-class density-channel idea for making
class-coupled forces reconstruction-relevant is documented in DarkStar's
RESEARCH_LANDSCAPE.md §5.
