# ARM 3 — Unified σ-anneal structure trunk: integration spec (wf_9ebc6fd8)

User unification (2026-07-09): the trunk's T-step relaxation should BE a σ-anneal —
step t scored against the σ_t-smoothed GT field, σ descending along the band ladder
to ~0 (Laplace→Poisson slider), and at σ→0 the points are "sampled anchors": x_init
from the cascade's finest kernels instead of the information-free blob. This memo is
the integration spec: step↔level map, loss schedule, warm start, generative
interface, diff plan with anchors + T-battery, ranked open questions.

Code read: `e7/structure_decoder.py` (trunk + `_visible` curriculum + losses),
`e7/train_e7.py` prong 5 (lines 589–639) and the it10 composition (391–403),
`e7/CUMULATIVE_SPEC.md`, `e7/density_decoder.py` (`compose_cumulative`,
`smooth_mixture`, `mixture_mass`), `sigma/README.md` (§2–§5 + race), and
`sigma/analysis_race.py` (the proven anneal template).

## 0. Measured facts this spec stands on (`arm3_mmd_identity.py`, `arm3_extent.py`, fp64, CPU)

**C1 — the closed-form σ-MMD identity is exact.** With G_σ the *normalized*
3D Gaussian, the Gaussian convolution identity gives, for point sets x, g
(unit masses):

    ‖KDE_σ(x) − KDE_σ(g)‖²_{L²}
      = Σ_ij G_{σ√2}(x_i−x_j) + Σ_ij G_{σ√2}(g_i−g_j) − 2 Σ_ij G_{σ√2}(x_i−g_j)
      = (4πσ²)^{−3/2} · [E_xx + E_gg − 2E_xg],   E_ab = Σ_ij exp(−‖a_i−b_j‖²/(4σ²))

verified against brute-force 120³-grid integration: rel err **7.7e-15** at σ=0.05
(grid-resolution-limited 2.0e-7 at σ=0.15). No queries, no quadrature — two cdists
and an exp. The **relative form** L_rel = (E_xx+E_gg−2E_xg)/E_gg is c(σ)-free,
dimensionless, ∈[0,2] (measured: 0.0 at x=g bit-exact; 2.0000 for disjoint sets at
fine σ), and its denominator E_gg ≥ N (diagonal) — division always safe. Note
`losses.density_mmd_loss` (B4, unwired) is the query-sampled cousin; this is the
exact closed form and replaces it for the trunk.

**C2 — per-sample scales on `bank_galaxy10k.pt`** (200 views/N, bank units,
canonical = /frame_scale 15):

| N | median NN [p10,p90] | 0.3·NN | R_rms med [p10,p90] | octaves R_rms→0.3·NN | octaves from it11 base 0.3 |
|---|---|---|---|---|---|
| 8   | 0.390 [0.111,1.458] | 0.117 | 0.627 [0.199,2.399]  | 2.37 [2.00,2.93] | **+1.36** |
| 64  | 0.424 [0.148,1.054] | 0.127 | 1.546 [0.573,6.216]  | 3.61 [3.40,4.10] | +1.24 |
| 128 | 0.450 [0.190,1.077] | 0.135 | 2.340 [0.887,7.099]  | 4.06 [3.83,4.59] | +1.15 |
| 512 | 0.858 [0.442,1.331] | 0.257 | 15.05 [6.653,24.22]  | 5.90 [5.38,6.32] | **+0.22** |

Two consequences. (i) **σ_start must be extent-anchored, not ladder-anchored**: under
the running it11 user ladder (0.3/0.15/0.05 bank units) a base-σ start gives a
+0.22-octave anneal at N=512 — degenerate; the race that won (1.6→0.15 Mpc on
NN≈1.1 Mpc data = 3.4 octaves, start ≈1.45·NN, floor ≈0.14·NN, `sigma/README.md` E3:
matched 0.91 / RMSD 0.046 vs 0.25 / 0.336 cold) needs its octaves. R_rms-anchored
starts give healthy 2.4–5.9-octave spans at every N. (ii) NN is genuinely
**per-sample** (p10–p90 spans ~10× within an N — volume views), so the floor must be
per-sample, exactly as the prompt's `0.3·NN(sample)`.

**C3 — normalization precedent**: the race's annealed L2 multiplied the residual by
c(σ) = (2πσ²)^{3/2} (`analysis_race.py:41-42`) — per-σ amplitude normalization is
part of the proven recipe. L_rel above is the per-sample self-normalized version of
the same idea (cousin of `losses.density_l2_rel`).

## 1. STEP ↔ LEVEL MAP

Notation: nb bands, target σ ladder σ_0 > … > σ_{nb−1} (canonical units,
`spec.target_sigma`), per-sample `first_live(b)` (already computed in
`StructureDecoder.forward`), T = `struct_steps`.

**Split T into an unlock phase and a sub-crossover tail:**
`T_u = T − struct_tail_steps` (default tail 0 = current behavior).

**Read side (visibility) — UNCHANGED formula, new denominator.** `_visible` keeps
`k(t) = floor(t·nb/T_u)`, `max_band(b) = min(first_live(b)+k(t), nb−1)`; the only
diff is that the `_step` call site passes `T_u` instead of `T`
(`structure_decoder.py:236`). During the tail (t ≥ T_u) the formula saturates at
all-visible — exactly today's saturation semantics. Visibility stays a pure
function of {keep, band_tag, t} — **no GT enters the read side** (the schedule's
GT-derived quantities live in the loss only; see sanction note below).

**Score side (σ_t, per sample, [K,T], loss-side, no_grad).** Let
j(b,t) = min(first_live(b)+k(t), nb−1) be the newest visible band. Then:

- **Unlock dwell**: for each live band j, its dwell D(b,j) = {t < T_u : j(b,t)=j}
  is contiguous (k monotone). Within a dwell of length m, the i-th step scores at
  the geometric interpolation
  `σ = σ_hi(b,j) · (σ_lo(j)/σ_hi(b,j))^{(i+1)/m}` with
  `σ_lo(j) = σ_j`, `σ_hi(b,j) = σ_{j−1}` for j > first_live(b), and the **top
  anchor** `σ_hi(b,first_live) = max(struct_sigma_start_frac · anchor.scale(b)/frame_scale,
  σ_{first_live})`. Each dwell ends exactly at the band's own σ_j and starts one
  geometric notch below the previous band's σ — "band ≤ j(t) visible while scoring
  at σ_t within band j(t)'s octave", per-sample, for every first_live pattern.
  Samples with first_live > 0 saturate j early; their surplus steps fall into band
  nb−1's dwell and the interpolation simply stretches over the longer dwell.
- **Sub-crossover tail** (t ∈ [T_u, T)): all bands visible; σ anneals geometrically
  from σ_{nb−1} to `σ_end(b) = struct_sigma_floor_frac · NN(b)` (default 0.3;
  NN(b) = per-graph median NN spacing of the GT subset, computed no_grad from the
  same cdist(gt,gt) the loss needs anyway).
- **Global clamp**: `σ(b,t) ← max(σ(b,t), σ_end(b))` elementwise. This makes the
  schedule monotone non-increasing by construction AND absorbs the it11-ladder
  pathology (at N=512, σ_2 = 0.05 bank-u < 0.3·NN = 0.257: the fine dwells and the
  tail sit pinned at the floor — degenerate but safe and *correct*: never score
  below the resolvable scale; surfaced to the user as ladder feedback, §6-Q2).

**σ_start sanction.** anchor.scale (R_rms) is GT-derived but ALREADY enters the
trunk forward (`x0 = blob · 2·r_g`, train_e7.py:623-624) — it is part of the frame
contract, not a new leak. NN(b) is GT-derived and appears **only in the tail's loss
σ** — same sanction as the KDE targets (GT parameterizes the loss, never the
decoder's read path).

**Recommended geometry for unified runs** (CLI, defaults unchanged):
`struct_steps 9`, `struct_tail_steps 3` → T_u=6 = 2 steps/band at nb=3, ~1
score-draw per half-octave in the unlock and 3 tail steps covering the last
~1–2.4 octaves (C2). No σ jitter needed — the schedule itself sweeps σ densely,
unlike prong 1's single-σ-per-step draw.

## 2. LOSS SCHEDULE

Per step t (scored on traj[t], i.e. post-step positions, as today):

    L_t(b) = [E_xx(x_t) + E_gg − 2·E_xg(x_t)] / E_gg     at σ_t(b)   (L_rel, §0-C1)

- E_gg detached (GT constant); its cdist(g,g)² is computed once per prong-5 call
  and reused across all T steps and for NN(b). E_xx/E_xg need per-step cdists —
  the trunk step already pays O(N²) cdist, so this is the trunk's native
  complexity class.
- Full V-statistic (diagonals kept): the x-diagonal is the constant N, the
  off-diagonal x-terms are the anti-clumping repulsion, and L_t = 0 exactly at
  x = g. No log anywhere ⇒ no xlogy-style backward landmine; underflowed far pairs
  give exact-0 gradients (safe), asserted in T23.
- **What replaces (t+1)/T: uniform 1/T.** The ramp existed because every step was
  scored against the SAME terminal target (chamfer-to-GT), so early steps had to be
  discounted to not fight the coarse-first curriculum. Under the anneal each step
  has its OWN scale-matched target — the coarse steps' losses are the *correct*
  objective at their scale, not a noisy preview of the terminal one. L_rel's
  self-normalization does the per-σ amplitude equalization the race got from
  c(σ)-scaling (§0-C3). Fallback if debug shows late-step underweighting: a mild
  log-σ ramp — recorded, not shipped.

    L_struct = (1/T) Σ_t L_t
             + struct_terminal_chamfer · chamfer_canonical(x_T, g)
             + 0.5 · sorted_pairdist_mse(x_T, g)

- **Terminal chamfer stays** (default weight 1.0): race self-correction 2 — a
  finite-σ kernel objective is a COVERAGE objective; chamfer is the 1:1 placement
  polish at σ≈0. sorted-pairdist stays terminal-only, coefficient unchanged.
- **Detach semantics: keep full BPTT** (current behavior — step t's loss backprops
  through x_{t−1}; activation checkpointing already bounds memory to one step's
  pair tensors). Rationale: the race's anneal moved the SAME parameters through
  the whole schedule; long-horizon credit ("this point is mismatched at σ fine
  because it was routed to the wrong cluster at σ coarse") is exactly what the
  unification buys, and T≈9 is short. Ablation flag `struct_truncate_bptt`
  (default False) detaches x at step boundaries — the diffusion-style per-step
  denoiser variant, §6-Q5.
- **Pair budget**: MMD adds 2 gradient-carrying N² Grams/step (E_xx, E_xg). The MP
  pair features are ~(4F+num_rbf+1) ≈ 273 scalars/pair/layer × 2 layers; MMD adds
  ~2 scalars/pair/step ⇒ <0.4% pair-scalar overhead. The Grams live OUTSIDE the
  checkpoint segments (loss-side), all T retained until backward:
  K·T·2·N² ≈ 2·9·2·512²·4B ≈ **38 MB** at the budget point (K=2, N=512, T=9) —
  negligible vs the 24 GB envelope; `struct_pair_budget` accounting is unchanged
  (K·N² MP pairs remain the binding term). Chamfer's per-step cdist is dropped in
  exchange (deep chamfer → terminal-only), so net cdist count/step is +1.
- Unit masses (bank per-star masses stay out of the training path, same as the
  KDE contract) — mass-weighted MMD is closed-form too (w_i·w_j factors) but is a
  separate un-made decision, §6-Q7.

## 3. WARM START — "sampled anchors"

Flag `struct_init: "blob" | "cascade"` (default "blob" = current;
"cascade" asserts `compose == "transport"` — it needs `cums`).

- **Entry point**: `phase0_step_pyramid` prong 5. `cums[-1]` (finest cumulative,
  built at train_e7.py:402) is row-indexed by `gsel`:
  {means[gsel], weights·keep, prec_chol[gsel]} — a decoder-owned mixture built
  from {codes, ĉ, keep} only ⇒ **contract-v2 clean by construction** (strictly
  cleaner than the blob path, whose 2·r_g scale is GT-derived).
- **Deterministic quantizer** `quantize_mixture(mix_rows, n, spread=1.0)`:
  1. kernel masses m_k = w_k·(2π)^{3/2}/Πdiag(L_k) (the `mixture_mass` summand),
     keep-masked; p_k = m_k/Σm.
  2. **largest-remainder allocation**: n_k = floor(n·p_k) + top-(n−Σfloor) by
     fractional remainder, ties broken by kernel index (deterministic; Σn_k = n
     exactly — the "requested cardinality" contract, N never read from GT).
  3. placement: for kernel k with n_k > 0, z = `canonical_blob(n_k, spread)`
     (deterministic Fibonacci ball, already in structure_decoder), then
     x = μ_k + L_kᵀ⁻¹·z (`solve_triangular` — unit ball → 1σ Mahalanobis
     ellipsoid, matching the child-offset geometry of CUMULATIVE_SPEC §1).
  4. **`.detach()` the result** — v1 keeps the two arms' losses separated (and
     largest-remainder is non-differentiable anyway); straight-through coupling is
     §6-Q6.
  5. per-graph fallback: Σm_k ≤ 0 (all-dead keep) → blob for that row; log
     `struct_init_fallback_frac`.
- **Interaction with struct_max_graphs / n_sel / mixed-N**: unchanged — gsel is a
  uniform-N subset, the quantizer runs per selected graph (K ≤ 8 rows × M ~ 10²–10³
  kernels: trivial python loop, O(K·M)); the blob cache is bypassed (no cache
  needed — one call per step). n_sel < M (many kernels get 0 points) and
  n_sel > M both handled by step 2.
- The same quantizer is the natural eval-side density→points bridge
  (`density_to_graph` alternative) — out of scope for this diff.

## 4. GENERATIVE NOTE (interface only)

σ=0 admits two readings of "draw points from C_last". **Reconstruction (v1,
shipped)**: deterministic quantization — largest-remainder is the deterministic
rounding of the intensity to exactly-n points; same input ⇒ bit-same init ⇒ the
trunk is a deterministic readout (T25). **Generative (future flag
`struct_init_mode="sample"`, orthogonal to `struct_init`, requires "cascade")**:
treat C_last as a Poisson intensity — N ~ Poisson(∫C_last) (or fixed-N
multinomial over p_k), per-kernel Gaussian draws μ_k + L_kᵀ⁻¹·ξ with a seeded
`torch.Generator` argument for reproducibility. The annealed trunk then becomes a
deterministic transport of a stochastic init — a flow-style sampler with the
cascade as prior (the σ-study's "third object": the stochastic coarse→fine
cascade), and the σ-schedule doubles as its time axis. Nothing in the forward
signature changes; only the x_init source and an rng arg.

## 5. DIFF PLAN (ckpt-compat: every default = current behavior; **no new
parameters anywhere** — the unification is pure loss/schedule/init, state_dict
untouched)

1. **e7/config.py** (struct block, after line 158):
   `struct_score: str = "chamfer"` ("chamfer" legacy | "sigma_mmd" unified),
   `struct_sigma_start_frac: float = 0.5` (σ_start = frac·R_rms, clamped ≥ σ_{first_live}),
   `struct_sigma_floor_frac: float = 0.3` (σ_end = frac·NN(sample)),
   `struct_tail_steps: int = 0`,
   `struct_init: str = "blob"`,
   `struct_terminal_chamfer: float = 1.0`,
   `struct_truncate_bptt: bool = False`.
   `__post_init__` (after line 237): `struct_score ∈ {chamfer, sigma_mmd}`,
   `struct_init ∈ {blob, cascade}`, `struct_init == "cascade" ⇒ compose == "transport"`,
   `0 ≤ struct_tail_steps < struct_steps`, fracs > 0.
2. **e7/structure_decoder.py**:
   - `forward(..., unlock_steps: Optional[int] = None)` (line 197); `_step` passes
     `unlock_steps or T` to `_visible` (line 236). `None` ⇒ byte-identical.
   - module-level, after `sorted_pairdist_mse` (line 283):
     `mmd_rel_sigma(pred, gt_d2, sigma, node_mask) -> [B]` (closed-form L_rel;
     gt_d2 precomputed, E_gg under no_grad),
     `sigma_anneal_schedule(first_live, band_sigmas, T, T_u, sigma_start, sigma_end) -> [B,T]`
     (pure, §1 formulas), and
     `quantize_mixture(means, weights, prec_chol, keep, n, spread=1.0) -> [B,n,3]`
     (§3; duck-typed tensors — no density_decoder import, no cycle).
3. **e7/train_e7.py** prong 5 (589–639):
   - after `gt_pos` (line 615): `gt_d2 = torch.cdist(gt_pos, gt_pos)**2` (no_grad
     for NN; reused with grad-free semantics for E_gg), `nn_g` = per-graph median
     NN, `sig_sched` [K,T] via the helper (anchor.scale[gsel]/frame_scale as
     R_rms).
   - x0 (623–624): `struct_init == "cascade"` and `cums is not None` ⇒
     `quantize_mixture(rows of cums[-1] at gsel, n_sel).detach()`, else current
     blob·2r_g (and fallback per §3).
   - forward call (625–626): pass `unlock_steps = cfg.struct_steps − cfg.struct_tail_steps`.
   - loss block (627–634): `struct_score == "sigma_mmd"` ⇒ §2 expression; else the
     legacy block **byte-identical**.
   - logs: `struct_mmd_first/ struct_mmd_last`, `struct_sig_start/ struct_sig_end`
     (medians), `struct_init_fallback_frac`.
4. **e7/model.py / eval tools**: no change in v1 (trunk not in the decode path);
   `eval_checkpoint` strict reload unaffected (no new params).
5. **Tests — e7/tests/test_unified_trunk.py**, numbering continues CUMULATIVE_SPEC
   T13–T22 (§ theorems below): T23–T27 (+T28 optional).
6. **Docs**: MODEL.md prong-5 section + ITERATIONS.md entry; record the it11-ladder
   clamp behavior (§1) as user-visible ladder feedback.

### T-battery (T23+)

- **T23 — MMD identity.** Closed form == fp64 grid integral (rel ≤ 1e-6; measured
  7.7e-15 at σ=0.05, 120³ grid); L_rel(x=g) == 0 bit-exact; L_rel → 2 for disjoint
  sets at fine σ; forward+backward finite under `set_detect_anomaly` including
  far-pair exp underflow (grad exactly 0, never NaN); node_mask row masking exact.
- **T24 — anneal monotonicity + read/score consistency.** For every first_live
  pattern (0,1,2) and (T,T_u) combos: σ(b,t) non-increasing; during unlock
  σ(b,t) ∈ [σ_{j(b,t)}, σ_hi(b,j)] (score inside the newest visible band's
  octave, `_visible` cross-checked step by step); dwell ends exactly at σ_j; tail
  ends at max(floor, σ_end); global floor clamp engaged when σ_end > σ_{nb−1}
  (it11-ladder case) without breaking monotonicity; `unlock_steps=None` ⇒
  visibility bit-identical to current `_visible`.
- **T25 — warm-start cardinality + determinism.** Random mixtures (incl. n < #K,
  n > #K, zero-mass kernels): exactly n points; Σn_k == n (largest remainder);
  two calls bit-identical; dead-mixture row falls back to blob; points sit at ≤
  spread Mahalanobis radius of their kernel; requested-n contract (n never read
  from GT).
- **T26 — contract-v2 bit-independence.** Randomize encoder centers (harness of
  test_predicted_centers): x_init and full trunk output bit-identical; with
  struct_init="cascade", `grad(L_struct, density-head params)` is None (detached
  init) and `grad(L_struct, {codes, ĉ})` is not (the read path lives).
- **T27 — ckpt/behavior compat.** All-default cfg: prong-5 loss and every struct
  log byte-identical on a fixed seeded batch vs current main; `state_dict()` keys
  unchanged; `struct_score="sigma_mmd"` off-path adds zero params.
- **T28 (optional) — gradient geometry.** Coarse-σ MMD pull on a displaced
  cluster reaches ~σ (capture radius grows with σ); at σ_end the pull localizes —
  the σ-study's §4 statement pinned on the trunk's own loss.

## 6. OPEN QUESTIONS (ranked)

1. **Does the σ-schedule fight the claim/anchor-pull forces?** The anchor pull
   (`glue_scale`, structure_decoder.py:247–251) drags nodes toward the ĉ of
   claiming latents at EVERY step; in the tail (all bands visible) it is
   scale-blind while the loss demands sub-NN placement — kernels' ĉ are cluster
   centers, not stars, so the pull may plateau exactly where the race's anneal
   won. Candidate fix if the race arm sees it: gate `glue_scale` by σ_t/σ_0
   (needs σ_t in the forward — sanction-clean since it can be the structural
   schedule, not the NN-clamped one). Measure, don't guess.
2. **σ_start/σ_end under the it11 user ladder** (0.3/0.15/0.05 bank-u): floor
   clamp pins the fine dwells at N=512 (0.3·NN = 0.257 > σ_1, σ_2) — the trunk
   anneal is then almost pure extent→floor with the band octaves degenerate.
   Works, but the band↔step consistency story is vacuous there; on the derived
   ladder (4.0/1.26/0.40) all dwells are live. Feed back to the ladder decision
   (known judge conflict).
3. **NN(sample) estimation under mixed N / volume views**: per-view median NN has
   ~10× p10–p90 spread; median is the spec choice, but heavy-core views (N=8,
   p10 = 0.11) may want a robust quantile or a per-point adaptive bandwidth
   (per-pair σ_ij² = (σ_i²+σ_j²)/2 keeps the closed form — v2). Also the floor
   frac: prompt says 0.3, the winning race floor was 0.136·NN — treat 0.15–0.3 as
   the tuning range, default 0.3 (conservative: race floor was fit-to-convergence,
   the trunk gets T≈9 steps).
4. **struct_pair_budget at full O(N²) MMD**: negligible today (<0.4% pair scalars,
   38 MB retained Grams at the budget point) BUT only because the MP is already
   dense O(N²). If the trunk ever moves to sparse kNN MP to raise N, the dense
   MMD becomes the binding term — subsampled pairs or random-feature MMD is the
   escape hatch; keep `mmd_rel_sigma` isolated so it can be swapped.
5. **BPTT vs truncation** (`struct_truncate_bptt`): full BPTT is spec'd (§2);
   truncation makes each step a σ_t-denoiser (parallelizable, diffusion-like,
   maybe stabler at larger T) but severs the long-horizon placement credit the
   anneal exists for. Cheap ablation in the race arm.
6. **Warm-start gradient coupling**: v1 detaches x_init; straight-through (or
   soft-assignment) would let the structure loss sculpt the cascade's fine
   kernels — attractive (the "sampled anchors" become trainable anchors) but
   couples the arms' failure modes and needs its own purity theorem first.
7. **Mass-weighted MMD**: bank has exact per-star masses (BH 3–10%); identity
   extends trivially (w_i·w_j factors) but changes what "matched" means for the
   BH node — same un-made decision as mass-weighted KDE targets; decide once for
   both arms.
8. **Uniform step weights**: if 2k-debug shows the terminal steps under-trained,
   a log-σ ramp is the fallback (§2); also `struct_weight` (0.5) may need
   retuning since L_rel ∈ [0,2] vs chamfer's canonical-distance units — check the
   loss-share logs at 2k.

## Rollout

Per the iterative-design protocol: land flags + T23–T27 → toy race (arms 1/2 of
this fleet own the objective/warm-start races on the hierarchical galaxy-like toy,
seeds ≥ 2, fp64, ~2k Adam/arm) → 2k debug on galaxy bank with
`struct_score=sigma_mmd struct_init=cascade struct_steps=9 struct_tail_steps=3`
(watch: struct_mmd_last ↓, struct_chamfer ≤ legacy at matched step,
struct_init_fallback_frac ≈ 0, step-time ≤ 1.05× legacy) → 20k with the standard
bars. Defaults ship inert; it11 keeps running untouched.
