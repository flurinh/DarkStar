# it10 SPEC — cumulative/innovation composition via TRANSPORT (judge decision)

Judge synthesis of `m1_stationarity.md` + `m2_construction.md` (both raced,
both recommending transport). Verdict: **TRANSPORT — children-of-prefix-kernels
with softmax mass fractions, tanh Mahalanobis-bounded offsets, parent-relative
widths; base truncation per sample; one base mass anchor.** Signed-DoG rejected;
its two salvageable pieces (the exact zero-mass `dog_pair` construction and the
smooth-relu-is-the-only-R7-safe-clip result) are recorded here but not shipped.
Optional flags grafted from the memos: `child_centroid` (m1, default OFF),
`child_frac_floor` (m1 T18, default 0 = plain softmax), `disc_kernels` (m2
hybrid discovery, default 0). v1 ships pure transport; flags are the v2 dial.

## 0. Judge verification record (what I checked myself)

- **Unboundedness (m1 §2.1) confirmed against the REAL `e7.losses.density_kl`**
  (not the memo's reimplementation): λ=−10/−100/−1000 → loss −80.078/−170.078/
  −1070.078, gradient **+1** on pred (descent digs deeper). Silent (no NaN).
  Signed fields must never reach any log-scored prong ⇒ T19 guard.
- **Transport mass exactness (R1) confirmed through production functions**:
  3-level random cascade (6→24→96 kernels, random fractions/offsets/widths)
  through `mixture_mass`/`smooth_mixture`: rel error 0.0 (fp32), smoothing-
  invariance ≤ 1.2e-7. Script: `scratchpad/judge_checks.py`.
- **m2 race rerun (seed 0, all arms)** — the saved seed-0 JSON had been
  overwritten by the c=2 parity rerun; I reran `race_m2.py 0` (ARMS=ABC, C_B=4):
  reproduces the memo table to reported precision (A: KL1 .01196, KL2 .02308,
  clipped mass +8.81%, worst-neg −0.983, dwarf .0133; B: KL1 .000659, KL2
  .00609, dwarf .000270; C: KL0-of-C2 5.53e-5 — best coarse purity). Log:
  `scratchpad/race_m2_seed0_rerun.log`; regenerated `race_results_seed0.json`.
- **race_m1.py fairness audit**: DoG got 2× the kernels (48 vs 24), the
  best-of-class smooth rectifier, a free-signed arm without the concentric
  handicap, and w_neg ∈ {0,1,100}; same optimizer/steps/query stream. Fair.

### Refuted / corrected memo claims

1. **m1 §3.2 "∂L_total/∂θ_base = ∂L_base/∂θ_base exactly, independent of the
   innovation" — FALSE at e7 scale as stated.** True in the oracle-decoder toy
   (independent parameter sets → fingerprint 283.716026298127 bit-identical).
   In e7 the ENCODER trunk and the DECODER trunk are SHARED across bands
   (`model.py:66` one `AdditiveDensityDecoder`; one encoder feeding all band
   slot modules), so L_j gradients reach parameters that shape the base render.
   The purity theorem survives in the correct form: **structural for all
   band-local parameters and for the composition** (no coarse loss sees fine
   params; no fine loss sees prefix kernels), while shared-trunk coupling is
   ordinary multi-task interference — NOT the it8 laundering channel (no loss
   rewards degrading the base), but the fingerprint bit-identity will not hold.
   Consequence: T15 is amended (band-local params only) and **base-alone
   KL@σ_base is a mandatory run bar**, not just a nice-to-have.
2. **m2 §1b cost claim "147 vs the current views' 39×3=117 — comparable" —
   arithmetic wrong.** Current prong 1 renders each band once at its own σ:
   3+12+24 = 39 kernel·query products, not 117. True prong-1 ratio ≈ 147/39 =
   3.8× (c=4), NLL ratio 120/39 ≈ 3.1×. Still small vs encoder cost; c=3 gives
   111/39 ≈ 2.8×, and fraction pruning is mass-exact. Budget honestly for it.
3. **m2 §1b spec/race mismatch**: the memo's decoder spec (parent-relative
   widths `sg(diag L_p)·exp(tanh·log6)`, exact identity init) was NOT what the
   race ran — `race_m2.py:211` uses BAND-relative widths
   (`chol_from_raw(·, 1/SIG[lvl])`, init ratio 2.0) and non-identity init.
   Exact-identity init is therefore race-unverified. Decision: ship the
   parent-relative map (identity init is a testable theorem, T14, and the
   semigroup prong then starts at exactly 0), with the raced band-relative map
   as the documented fallback (`child_width_mode="band"`) if the 2k debug run
   shows width pathology.
4. **m1's "ONE anchor at the base" hides finite-weight slack**: m1's own toy
   base finished at mass/N = 1.1604 under the w=0.3 anchor. Under transport
   that 16% error propagates to EVERY level (structurally!). Mitigation in
   §2 prong 2b: keep the stiff anchor, log `mass_ratio_base` as a bar, and add
   the zero-query exact rescale flag (`base_mass_renorm`, detached scalar
   `(N/m_base).detach()` applied to base weights in the composition, default
   OFF in v1 — R1's "exactly calibratable at zero query cost" made literal).
5. **m1 §4 centroid flag as a purity device**: measured σ0 leak got WORSE with
   the constraint (4.0e-2 vs 2.7e-2 rel-L2) and fit cost +11%, because the
   free arm's "leak" was corrective (cum closer to GT at σ0). Kept ONLY as an
   interpretability flag, default OFF — never argue it as training safety.

### Confirmed memo claims (spot-checked, load-bearing)

- Transport wins at parameter parity (m2 B c=2, 360 params vs DoG 360 params:
  KL1 12×, dwarf 29×, zero negativity) — mechanism, not capacity.
- DoG clip-laundering (+8.8% phantom clipped mass invisible to the analytic
  mass anchor) and the penalty–discovery conflict (W_NEG×10 kills the dwarf,
  0.013→0.97, while worst-neg WORSENS −0.98→−2.25): reproduced in my rerun.
- Negativity penalties inert (digs live between queries; σ-study Q∝σ⁻³ wall).
- Lemma 1 (m1 §3.4) re-derived and accepted: any structurally-non-negative,
  Gaussian-closed signed innovation over the prefix is exactly transport with
  a "keep" child (negative parts must be scaled copies of prefix kernels with
  amplitude ≤ parent mass; a free negative Gaussian can always overshoot some
  point). "Signed vs transport" is a false dichotomy: transport IS the entire
  R2-safe region of the signed family. Signed-DoG buys nothing but the mine.

## 1. Decoder parameterization (a)

New modules on `AdditiveDensityDecoder` (e7/density_decoder.py), **constructed
only when `compose != "views"`** so pre-it10 checkpoints strict-load
byte-identically (ckpt-compat default = legacy views; `eval_checkpoint`'s cold
strict reload unaffected).

```python
# __init__ new args (defaults = legacy):
compose: str = "views"              # "views" | "transport"
children_per_kernel: int = 4        # c
child_offset_alpha: float = 2.0     # Mahalanobis reach α
child_frac_floor: float = 0.0       # f_min; 0 = plain softmax (v1)
child_centroid: bool = False        # m1 §4 flag; OFF
child_width_mode: str = "parent"    # "parent" (identity init) | "band" (raced fallback)
disc_kernels: int = 0               # m2 hybrid discovery; 0 = off (v1)
disc_mass_frac: float = 0.10        # β: hard budget Σ m_disc ≤ β·N per level

# modules (compose=="transport" only), h = max(slot_dim//2, 16):
self.parent_embed = nn.Linear(11, h)     # parent featurization φ_p
self.ctx_mix      = nn.Linear(h, h)      # slot-context mixing (reuses self.trunk)
self.child_frac   = nn.Linear(h, c)      # zeros init  → uniform fractions
self.child_off    = nn.Linear(h, 3*c)    # weight std 1e-2, bias 0 (symmetry break — T22)
self.child_prec   = nn.Linear(h, 6*c)    # zeros init  → identity widths
# + disc heads iff disc_kernels > 0 (v2): disc_mu / disc_mass / disc_prec
```

**Parent featurization φ_p (11 dims, all from the DETACHED prefix kernel p):**
`[log m_p, log diag L_p (3), offd(L_p)·σ_j (3), (μ_p − nearest live slot
center)/σ_{j-1} (3), σ_{j-1}/σ_j (1)]`. The σ-ratio feature is the base_sigma
conditioning that keeps the head shared across bands (R6, self-similar
grammar). Slot context: distance-gated mixing over the band-j live slots
(`a_ps = softmax_s(−‖μ_p − c_s‖²/2σ_{j-1}²)`, keep_mask-masked),
`ctx_p = Σ_s a_ps · trunk(codes_s)` (the EXISTING shared trunk),
`e_p = SiLU(parent_embed(φ_p) + ctx_mix(ctx_p))`.

**`refine(self, slots, parent_mix, sigma_prev, sigma_j) -> GaussianMixture`**
(new method; all parent tensors `.detach()` INSIDE — the sg[·] boundary):

```
f_p       = softmax_c(child_frac(e_p))                      # Σ_i f = 1  ⇒ R1 exact
            (if f_min>0:  f = (1 − c·f_min)·softmax + f_min)          # T18
u_i       = tanh(child_off(e_p))                            # (−1,1)^3 per child
μ_ci      = sg(μ_p) + α · solve_triangular(sg(L_p)ᵀ, u_i)   # parent Mahalanobis ball
            (if child_centroid: u_i ← u_i − Σ_k f_k u_k  BEFORE the solve)
diag L_ci = sg(diag L_p) · exp(tanh(raw_d)·log 6)           # ratio ∈ [1/6, 6]; raw0 = identity
offd L_ci = sg(offd L_p) + tanh(raw_o)/σ_j
w_ci      = f_i · sg(m_p) · Πdiag(L_ci)/(2π)^{3/2}          # weight FROM mass — calibration-free
keep_mask = parent's, expanded [B, S_p, K_p·c]              # dead parent ⇒ m_p=0 ⇒ inert children
```

Raw-zero init (off-head noise aside) ⇒ **C_j ≡ C_{j−1} exactly** (identity
containment, T14): the innovation is a refinement operator that grows from
zero; the semigroup residual starts at 0. Children are ordinary Gaussians ⇒
`smooth_mixture` (push-through Cholesky), `mixture_mass`,
`eval_density_ragged`, `eval_density` — **signatures and bodies unchanged**
(R4; race-verified through the production functions). Gradient health (R7):
softmax / tanh / exp(tanh·log6) everywhere — no clamp anywhere, no exact-zero
gradient anywhere; the only soft zone is f→0 pruning (revival grad ∝ f), which
is what `child_frac_floor` exists for (flip on if a debug run shows frozen
children; T18 pins the mechanics).

**Composition helper** (module-level, density_decoder.py):

```python
def compose_cumulative(decoder, slotsets, base_mixes, band_specs, first_active):
    # per band j:  C_j = cat_kernels( mass_gate(base_mixes[j], first_active == j),
    #                                 decoder.refine(slotsets[j], C_{j-1}, σ_{j-1}, σ_j) )
    # j = 0: C_0 = mass_gate(base_mixes[0], first_active == 0)
```

`mass_gate(mix, sel)` multiplies weights by `sel.to(dtype)[:, None, None]`
(exactly the keep_mask trick). Mechanics per sample b: for `first_active(b)==j`
the prefix C_{j−1} has all-zero mass ⇒ every child weight is 0 AND
gradient-inert (∂w_c/∂θ ∝ m_p = 0) ⇒ C_j = base_mixes[j] exactly — **the
per-sample base truncation with ONE refine call per band, no chain
enumeration, exact under mixed-N ragged batches (R5)**. For `first_active(b)<j`
the base half is gated to 0 ⇒ C_j = children(C_{j−1}). Bands j < first_active:
zero mass throughout. This IS the "masked cumsum over the band axis" — realized
as gate+concat on the kernel axis rather than an in-place cumsum, which is what
makes it exact and inert under raggedness. Kernel counts at bands (3,12,24),
c=4: K(C_0)=3, K(C_1)=12+3·4=24, K(C_2)=24+24·4=120.

Contiguity: the content gate `2·R_rms ≥ γ·σ_j` is monotone in j (σ_j
decreasing), so the active set is automatically the contiguous suffix
{j_min..nb−1}. The CAP gate (`cap_gate_eta`) gates SCORING only (§2 prong 1),
never the composition — you cannot mask a middle band out of the cumsum, but
you can decline to score it.

**Discovery flag (v2, `disc_kernels>0`)**: per band j, K_d kernels with masses
`β·N·sigmoid(raw)/K_d` (hard budget), prefix children scaled by the analytic
`s_j = (N − Σm_disc)/N` (renorm = implicit uniform transport; mass stays
exactly N; m2 measured NO relaundering — best coarse purity of all arms).
Turn on only if the real-bank dwarf-coverage probe (B5) regresses.

**Rejected-for-the-record (do not ship)**: signed-DoG. If ever revisited: the
exact zero-mass pair is `cat(pos, negate(smooth_mixture(pos, δ)))` with
`δ=√(σ_{j−1}²−σ_j²)`, and the ONLY R7-viable clip is the smooth-relu
`½(ρ+√(ρ²+δ²))` — but the clip-laundering exploit, the uncalibratable rectified
mass, and the penalty–discovery conflict are structural (both memos + my
rerun), and Lemma 1 says the safe subfamily is transport anyway.

## 2. Loss set replacing `phase0_step_pyramid`'s prongs (b)

Setup (train_e7.py, phase0_step_pyramid ~301): hoist `first_active` (currently
line 375) ABOVE prong 1; keep the per-band base renders `base_mixes[j] =
model.decoder(use[j], base_sigma=spec.region_sigma)` (existing line 358); add
`cums = compose_cumulative(model.decoder, use, base_mixes, model.band_specs,
first_active)`.

**Prong 1 — per-band cumulative KL (each band at ITS OWN σ; base scored
alone automatically since C_{j_min} = base render):** for each band j, draw
`σ ~ logU[σ_j/κ, σ_j·κ]` (unchanged jitter), and with the EXISTING xlogy-
floored expression (train_e7.py:410, byte-identical):

    λ_j(q) = eval_density_ragged(smooth_mixture(C_j, σ), q, qb) + ε,  ε = nll_eps
    t_j(q) = kde_target_ragged(pc, counts, q, qc, σ)
    KL_b   = Σ_q∈b [xlogy-floored t log(t/λ) − t + λ] / Σ_q∈b t
    L_1    = (pyr_kl/nb) Σ_j  Σ_b act_j(b)·KL_b / Σ_b act_j(b)

`act_j = keep_mask_j.any(1) & (cap_ok_j | first_active == j)` — the scoring
gates are UNCHANGED (including the audit guard that no sample loses every
band). Scale purity is now loss-topological: L_i for i<j is a function of C_i
only, and C_i contains no band-j head parameters; the prefix inside C_j is
detached ⇒ no gradient path from any band's loss into any coarser band's
kernels. (Shared encoder/decoder-trunk params legitimately train on all bands
— see §0.1; watch base-alone KL.)

**Prong 2 — Poisson NLL at sources, PLACEMENT-ONLY, on the finest cumulative:**

    ρ(x_i) = eval_density_ragged(C_last, pc, rb.batch) + ε
    L_2    = pyr_nll · mean_b[ −Σ_{i∈b} log ρ(x_i) / N_b ]

DELETE the detached per-view renorm `scl` (lines 440–442) and the `live`
mean-of-views division — transport removes the mass degree of freedom the
renorm existed to kill (∫C_last = m_base structurally; the innovation cannot
buy mass, and the prefix is detached so the log term cannot reach base mass
either). The audit-#2 sum-vs-views conflict is moot. No `+∫ρ` term: the mass
force lives entirely in 2b. `C_last` = finest band (its content gate is the
weakest; assert `first_active <= nb−1` coverage as today).

**Prong 2b — ONE mass anchor, at the base only:**

    m_base(b) = Σ_j 1[first_active(b)==j] · mixture_mass(base_mixes[j])(b)
    L_2b      = pyr_mass · mean_b (m_base/N_b − 1)²        (pyr_mass = 0.3, stiff)

Keep the per-level `mass_ratio_j` logs (lines 460–461) computed on `cums[j]` —
they MUST print 1.000 to fp32 for every j > j_min (free structural-regression
signal, T13's runtime shadow). Optional v2 flag `base_mass_renorm`: scale base
weights by `(N/m_base).detach()` inside the composition — makes cumulative
mass EXACTLY N at zero query cost (R1 literal); default OFF in v1 (the anchor
+ monitor suffice; flip on if mass_ratio_base drifts >2–3% at 20k).

**Prong 3 — semigroup consistency, demoted to near-structural monitor:**
same expression (lines 464–488, occupancy-corrected floor unchanged) but
between `smooth_mixture(cums[j], σ_j)` and `smooth_mixture(cums[j+1], σ_j)`.
Under identity init the residual starts at EXACTLY 0; growth measures
coarse-visible transport (bounded by α·parent-width offsets — the multipole
ladder). **Default `pyr_cons` 0.1 → 0.01.** Role: regularizer-strength alarm.
A RISING cons residual + flat base-alone KL = "the innovation is compensating
the base" — the early warning for the bounded-offset repair ceiling (m1 bx
probe: repair is capped at d_max; the remedy is base capacity, never a bigger
innovation).

**Prongs 4/5 (distill, global heads, VICReg floor, structure trunk):
untouched.**

Detach boundaries, exhaustively: (i) `refine` detaches parent means/precisions
/weights (the sg[·] of the composition); (ii) prong 2's C_last contains live
params of the FINEST band's heads only (all coarser content arrives detached
through the prefix); (iii) nothing else changes — the encoder and slot modules
receive gradients from their own band's prong-1 term exactly as today, plus
prong 2 for the finest band.

## 3. Mixed-N / base-truncation mechanics (c)

- `first_active` per sample from the EXISTING content gate (monotone ⇒
  contiguous suffix; no new config).
- Masked cumsum over the band axis = the `mass_gate` + `cat_kernels`
  construction of §1: exact for any mixed-N, mixed-j_min RaggedBatch; zero-mass
  kernels are inert in `eval_density_ragged` / `smooth_mixture` /
  `mixture_mass` AND gradient-inert for children (∂w_c/∂f = m_p = 0). No
  RaggedSampler / RaggedBatch / radius_edges changes (R5).
- Per-band active-sample reductions: prong 1 exactly as today (`am`-weighted
  mean over `act_j`); prong 2b reduces over samples with ANY active band.
- Cost at bands (3,12,24), c=4: prong-1 renders 147 kernel·query products/step
  vs 39 today (3.8×); NLL 120 vs 39 (3.1×) — honest numbers (§0.2). If the 2k
  debug step-time regresses >30%, drop to c=3 (111) or enable mass-exact
  fraction pruning at eval (drop f<τ, renormalize survivors: mass exact by
  construction; render change ≤ τ·m_p·supN).

## 4. Theorem battery T13+ (d) — `e7/tests/test_compose.py`

(T1–T12 = existing test_it9_math.py; numbering continues. All CPU, seeded.)

- **T13 — cumulative mass exactness (R1).** Random heads, mixed-N ragged
  batch, ALL j_min patterns: `mixture_mass(C_j) == mixture_mass(C_{j_min})`
  rel ≤ 1e-6 (fp32) / 1e-12 (fp64) at every level of a 3-level cascade;
  invariant under `smooth_mixture` at every σ (reuses T1); fraction pruning +
  renormalization preserves mass to the same tol. PASS = all three, and
  `Σ_i f_{p,i} = 1` per parent to 1e-7.
- **T14 — identity containment / refinement.** Raw-zero heads (offset-noise
  disabled): C_j pointwise equal to C_{j−1} (rel ≤ 1e-6 at 4096 points incl.
  tails); prong-1 L_j(init) − L_j(prefix) ≤ 1e-10; prong-3 residual == 0; one
  small GD step on band-j heads does not increase L_j. PASS = all four.
  (Also validates `child_width_mode="parent"` — the race-unverified piece.)
- **T15 — loss-topology purity, amended (the collapse guard, R3).**
  (a) autograd: `grad(L_i, band-j head params) is None/0` for all i<j;
  (b) `grad(L_base, any refine-head param) is None/0`; (c) L_base forward with
  vs without the innovation in the graph: bit-equal; (d) perturb band-j raw
  head params by ±1: L_i (i<j) bit-identical. EXPLICITLY EXCLUDED: shared
  encoder/decoder-trunk params (multi-task by design, §0.1) — asserted instead
  that they DO receive grads from both L_base and L_j (documents the caveat).
  PASS = (a)–(d) exact.
- **T16 — multipole leak ladder.** `child_centroid=True`: log-log slope of
  rel-L2 leak at σ_{j−1} vs offset scale ≥ 3.5; free transport 2.0 ± 0.3;
  ordering asserted. PASS = slopes + ordering.
- **T17 — positivity + NLL health (R2).** Transport cumulative ≥ 0 (exactly:
  min weight ≥ 0 asserted, min density ≥ 0 at 1e5 random points incl. far
  tails); `log(ρ+ε)` forward and backward finite under
  `torch.autograd.set_detect_anomaly(True)`. PASS = zero violations.
- **T18 — fraction-floor revival (R7).** With `child_frac_floor=f_min>0`:
  min child mass ≥ f_min·m_p for random raws; in a rigged suppressed-child
  scenario, ∂L_j/∂δ of the suppressed child ≥ 100× its plain-softmax value.
  PASS = both.
- **T19 — signed-field negative control + shipped guard.** Feeding a λ with a
  λ<0 region into the prong-1 expression yields loss that DECREASES as the dig
  deepens (finite-difference, reproducing §0 measurements); the shipped guard
  (`assert (weights*keep).min() >= 0` on any mixture entering `density_kl` /
  the NLL, debug-mode) fires on a negated-weight mixture. Pins WHY signed
  innovations are banned, the way T5 pins the it8 collapse.
- **T20 — truncation/ragged equivalence.** gate+concat `compose_cumulative`
  == per-sample sequential reference implementation on a mixed-N batch with
  j_min ∈ {0,1,2} present simultaneously: renders rel ≤ 1e-6 at every level;
  gated zero-mass kernels contribute exactly 0 to eval/smooth/mass and receive
  zero gradient. PASS = both.
- **T21 — checkpoint compatibility.** `compose="views"`: `state_dict()` keys
  identical to pre-it10; one full `phase0_step_pyramid` step byte-identical
  (loss + every logged scalar). PASS = exact.
- **T22 — child symmetry break.** Zero-init offset head ⇒ children of a parent
  coincide with IDENTICAL grads after 1 step (documents the lock); std-1e-2
  init ⇒ children diverge after 1 step. PASS = both observed.

## 5. Ordered code-change list (e)

1. **e7/config.py** — add `# it10: cumulative/innovation composition` block:
   `compose="views"`, `children_per_kernel=4`, `child_offset_alpha=2.0`,
   `child_frac_floor=0.0`, `child_centroid=False`, `child_width_mode="parent"`,
   `base_mass_renorm=False`, `disc_kernels=0`, `disc_mass_frac=0.10`; change
   `pyr_cons` default 0.1→0.01 **only under compose="transport"** (resolve in
   `__post_init__`; legacy views keeps 0.1). `__post_init__` asserts:
   `compose in ("views","transport")`, `children_per_kernel >= 2`,
   `child_width_mode in ("parent","band")`.
2. **e7/density_decoder.py** — `AdditiveDensityDecoder.__init__` (line 31):
   new args + transport modules gated on `compose!="views"`; new method
   `refine(...)` (after `forward`, ~line 107) per §1; module-level
   `compose_cumulative(...)` + `mass_gate(...)` + `cat_kernels(...)` helpers;
   debug-mode non-negative-weight guard helper (`assert_nonneg_mixture`).
3. **e7/train_e7.py** — `phase0_step_pyramid` (301): hoist `first_active`
   (375) above prong 1; build `cums`; prong 1 (381–417) scores
   `smooth_mixture(cums[j], sig)`; prong 2 (432–449) → C_last placement-only
   NLL, DELETE `scl`/`live`; prong 2b (454–459) → single base anchor, keep
   `mass_ratio_j` monitors on `cums[j]`; prong 3 (464–488) on adjacent `cums`.
4. **e7/model.py** — `decode_bands` (73–94): under `compose="transport"` route
   through `compose_cumulative`; `density_at_query[j]` becomes the CUMULATIVE
   C_j density (documented semantic change: eval_info_matrix off-diagonals
   become refinement curves — the intended reading).
5. **e7/eval_nll.py** — drop the mean-of-views mirror; score C_last. (probe.py,
   eval_info_matrix.py, viz_slots.py consume decode_bands output unchanged.)
6. **e7/tests/test_compose.py** — T13–T22 per §4.
7. **Docs** — MODEL.md §composition + ITERATIONS.md it10 entry (record the
   §0 refutations, especially the shared-trunk purity caveat).

## 6. Rollout (iterative-design protocol) + run bars

**v1 (now)**: pure transport — c=4, α=2.0, parent-relative widths, plain
softmax fractions, centroid OFF, discovery OFF, `pyr_cons=0.01`,
`pyr_mass=0.3`. 2k debug run at bands (3,12,24) (GPU ~26GB budget):
acceptance = (i) `mass_ratio_j ≡ 1.000` (fp32) for all j > j_min every step;
(ii) base-alone `kl_0` trajectory matches the views baseline within noise (the
shared-trunk caveat's empirical check); (iii) `kl_1`/`kl_2` ≤ views baseline at
matched step; (iv) `cons_j` starts ≈0 and stays < views' residual; (v)
step-time ≤ 1.3× views (else c=3 / pruning). Then 20k full with B1–B5 bars +
dwarf-coverage probe.

**v2 (upgrade path, flags already shipped)**: `disc_kernels=4,
disc_mass_frac=0.1` iff B5 dwarf coverage regresses (m2: robustifies discovery
3.4× on seed 1, no relaundering, best coarse purity); `child_frac_floor=0.01`
iff children freeze at f≈0 (T18 mechanics); `base_mass_renorm=True` iff
mass_ratio_base drifts >2–3%; `child_centroid=True` for RG-bookkeeping
studies only; `child_width_mode="band"` iff parent-relative widths misbehave
in debug (raced fallback).
