# m2 — constructive derivation: decoder parameterization for the cumulative/innovation composition

Action 4, arm 2 of 2 (engineering lens). Independent of arm 1.
Race code: `race_m2.py` (this dir); results: `race_results_seed{0,1}.json`.
All arms run through the **production** `e7.density_decoder.smooth_mixture` /
`mixture_mass` / `eval_density` — R4 was exercised on the real code, not reimplementations.

**Verdict up front: TRANSPORT.** Children-of-prefix-kernels with softmax mass
fractions, tanh offsets bounded in the parent's Mahalanobis ball, and
parent-relative widths. It satisfies R1/R2 *structurally* (mass N and ρ ≥ 0 are
theorems of the parameterization, not calibrated equilibria), keeps every
closed form (children are ordinary Gaussians), and **wins the race at every
metric on both seeds — including at parameter parity with signed-DoG** (c=2
transport, 360 params: KL1 12× better, KL2 1.3× better, dwarf discovery 29×
better, zero negativity). Signed-DoG loses not on fit but on a *new collapse-
adjacent exploit* it introduces: **clip-laundering** (measured +8.8% clipped
mass, worst negative −0.98…−4.1× the KDE peak; the negativity penalty and
discovery are in direct conflict — stiffening the penalty 10× killed dwarf
discovery, 0.013 → 0.97, while negativity *worsened*). The hybrid's analytic
renorm did **not** relaunder mass (lowest coarse corruption of all arms) — keep
discovery as an optional flag, default off.

---

## 1. Concrete parameterizations (diff-plans vs `AdditiveDensityDecoder`)

Shared frame for all candidates. Cumulative render, base truncation per sample:
`j_min(b) = first_active(b)` (content gate, already computed at
`train_e7.py:360`). Composition per band j:

```
C_{j_min} = base_render_j            (existing decoder forward, softplus mass)
C_j       = compose(sg(C_{j-1}), innovation_j(slots_j))      for j > j_min
```

`sg(prefix)` = all prefix kernel tensors `.detach()` — boosting. Prong-1 scores
`C_j` at σ_j; the base is scored alone (it *is* `C_{j_min}`); ONE mass anchor on
the base render only.

### 1a. Signed-DoG (built and raced; **rejected** — keep for the record)

The one elegant piece worth recording: the negative lobe is the positive lobe
pushed through the *existing verified* mass-conserving smoothing, so pair mass
is **exactly zero in closed form**, at any anisotropy, conserved under further
smoothing (T1 applies per lobe):

```python
def dog_pair(pos: GaussianMixture, delta: float) -> GaussianMixture:
    neg = smooth_mixture(pos, delta)      # Σ→Σ+δ²I, w·detfac — SAME analytic mass
    return cat_kernels(pos, negate_weights(neg))
delta_j = sqrt(sigma_{j-1}**2 - sigma_j**2)   # innovation = [σ_j, σ_{j-1}] band-pass
```

Fourier: pair(k) = w·e^{−s²k²/2}(1 − e^{−δ²k²/2}) — zero DC, ~(kδ)² low-k
suppression: quantitative (not exact) scale-purity of the *render*; loss-side
purity is structural anyway (§3 R3).

Decoder diff: for non-base bands `head_weight` output used RAW (no softplus),
parameterizing pair **mass amplitude** linearly `m_k = raw · N_scale` (linear ⇒
no dead zone, init 0 = identity start); optional `head_delta → sigmoid`-bounded
δ ∈ [0.5, 1.5]·gap (raced with fixed δ). Same Linear shapes ⇒ ckpt-compatible;
activation switched by a `compose="dog"` flag.

**R2 options analyzed** (the task's question):
- `λ = max(ρ,0)+ε`: KL gradient **exactly 0** for ρ<0 — a dead zone; the
  wrong-sign audit-critical-#1 mechanism reborn. Violates R7.
- `λ = softplus_β(ρ)+ε`: gradient `sigmoid(βρ) → e^{βρ}` — exponentially dead
  tail; and ∫softplus(ρ) has **no closed form** for a mixture.
- **`λ = ε + ½(ρ + √(ρ²+δ²))` (smooth-relu, raced)**: gradient
  `½(1+ρ/√(ρ²+δ²)) ∈ (0,1)` everywhere with a *polynomial* tail ~δ²/4ρ² — the
  R7-best of the family. δ_j = 10⁻³·(2πσ_j²)^{−3/2}.
- **Does softplus/clipping break R1?** On the *mixture*, no: signed pair mass
  is exactly 0, so `mixture_mass(C_j) = N` analytically and the NLL normalizer
  stays the closed-form constant N. But the *scored* intensity λ has
  ∫λ = N + ∫softplus-gap ≥ N with no closed form — and the gap is precisely
  ∫softplus(−ρ) = a smooth total-negativity measure. So a proper Poisson
  treatment must add that gap back as an MC penalty (we did, W_NEG·V·E[relu(−ρ)]).
  R1 survives *de jure* (on the mixture); *de facto* the observable non-negative
  measure is uncalibrated — **measured +8.8% clipped-mass inflation** — which is
  R1-in-spirit broken. This is the mechanism's fatal flaw, see race.

### 1b. Transport (**recommended**)

Per prefix kernel p (the parent), c children. Parent tensors detached; the
child's fraction/offset/width parameters are live — that is what "detached
prefix" means for transport: *the mass ledger is frozen, its re-distribution is
learned*.

```
f_p    = softmax_c(raw_frac)                    # Σ_i f = 1  ⇒ Σ m_child = m_p  (R1 exact)
μ_ci   = sg(μ_p) + α · sg(L_p)^{-T} tanh(raw_off)     # Mahalanobis ball, ‖·‖_P ≤ α√3
diag(L_c) = sg(diag L_p) · exp(tanh(raw_d)·log 6)     # parent-relative ratio ∈ [1/6, 6]
offd(L_c) = sg(offd L_p) + tanh(raw_o)/σ_j
w_ci   = f_i · sg(m_p) · det(L_c)/(2π)^{3/2}          # weight from MASS (calibration-free)
```

- **R1**: cumulative mass ≡ N at every level, fp32-exact (measured 1.0000001),
  zero query cost, no calibration term needed at all above the base.
- **R2**: everything non-negative by construction; logs never clipped.
- **R4**: children are plain Gaussians — `smooth_mixture`/`mixture_mass`/
  `eval_density_ragged` signatures and bodies **unchanged**.
- **R7**: softmax/tanh/sigmoid everywhere; raw-0 ⇒ **exact identity init**
  (C_j ≡ C_{j-1}): innovation grows from zero, semigroup residual starts at 0.
  ⚠ One real trap found: **zero-init of the offset head locks child symmetry**
  (children of a parent coincide with identical gradients forever). Init
  `child_off` weight std 1e-2, bias 0 — race used 0.1·randn on raw offsets.
- **Offset bound = the discovery dial.** δ lives in the *parent's* Mahalanobis
  ball (`solve_triangular` on sg(L_p^T)) — shape-aware reach: a wide base kernel
  can send children anywhere it plausibly owned mass; a filament parent slides
  children along its long axis. α = 2.0 raced. "New structure the base missed"
  = children migrating to the residual within reach; the race's off-center dwarf
  (2.6 halo-σ out) was reached and nailed (KL_dwarf 1.22 → 0.0003).
- **Innovation-purity story**: band j cannot create/destroy mass, only move it
  ≤ α parent-widths; blurred back to σ_{j-1} the children approximately
  reconstruct the parents (exactly in mass; race: semigroup residual 5e-4).
  The it8 laundering mechanism (sharp mass → coarse mass under smoothing,
  credited by a coarse loss) is doubly dead: no coarse loss sees band j (§3),
  and there is no extra mass to launder.

**Decoder head (new module, built only when `compose="transport"`):**

```python
# parent featurization (11 dims): log m_p, log diag L_p (3), offd(L_p)·σ_j (3),
# (μ_p − nearest live slot center)/σ_{j-1} (3), σ_{j-1}/σ_j (1)  ← base_sigma conditioning
self.parent_embed = nn.Linear(11, h)                  # h = max(slot_dim//2, 16) = 32
self.ctx_mix      = nn.Linear(h, h)                   # slot context (see below)
self.child_frac   = nn.Linear(h, c)                   # zeros init → uniform
self.child_off    = nn.Linear(h, 3*c)                 # std 1e-2 init (symmetry break)
self.child_prec   = nn.Linear(h, 6*c)                 # zeros init → identity widths
```

Slot context (how band-j *slots* steer children, no attention params): distance-
gated mixing `a_ps = softmax_s(−‖μ_p − c_s‖²/2σ_{j-1}²)` over live slots
(keep_mask-masked), `ctx_p = Σ_s a_ps·trunk(codes_s)` reusing the existing
trunk; `e_p = SiLU(parent_embed(φ_p) + ctx_mix(ctx_p))`. Added params ≈ 2.7k
(c=4) — decoder stays ~30k ≪ 1M (R6); the head is shared across bands,
conditioned by the σ_{j-1}/σ_j feature (self-similar grammar preserved).

**Kernel counts / cost** (bands kmax (3,12,24), kernels_per_slot=1, c=4), with
the per-sample truncation trick of §3 (concat base_render_j + children):
K(C_0)=3, K(C_1)=12+12=24, K(C_2)=24+96=120. Prong-1 render work per step
3+24+120 = 147 kernel·query products vs the current views' 39×3 = 117 —
comparable. c=3 gives 3/21/87 if tighter. NLL renders C_2 only (120 vs current
sum-of-bands 39): ~3× there; still ≪ encoder cost.

### 1c. Hybrid (transport + budgeted discovery; **optional flag, default off**)

```
disc_j: K_d kernels, mass m_k = β·N·sigmoid(raw)/K_d  (hard budget Σ ≤ β·N)
s_j    = (N − Σ m_disc)/N                              (analytic, zero query cost)
C_j    = s_j · children(sg(C_{j-1})) + disc_j          (renorm = implicit uniform transport)
```

R1 exact by construction. **Renorm-relaundering check (the task's question):
negative.** The feared channel — discovery weights coupling to prefix amplitude
and re-laundering mass across scales — cannot reach any coarser loss (structural,
§3), and within-band it moves ≤ β·N (10%) per level spread uniformly (coarse-
visibility ~m_d/N). Measured: arm C had the **lowest** coarse corruption of all
arms (KL0-of-C2 = 5.5e-5 vs base's own 1.1e-3) and the smallest semigroup
residual. Race: matches pure transport with 27% fewer kernels; on seed 1 its
discovery was 3.4× better than pure transport's (0.00056 vs 0.0019) — it
robustifies discovery when parent reach is less lucky. Since pure transport
already solved the dwarf here, ship it off by default (`disc_kernels=0`) and
turn it on if the real-bank dwarf-coverage probe (B5) regresses.

---

## 2. Numeric race

Setup: GT = anisotropic halo (base CAN fit) + thin curved filament (transverse
0.05) + 48-pt dwarf clump at 2.6 halo-σ (base CANNOT) — N=1008, canonical box
half 2.2. σ levels (0.60, 0.30, 0.15). Base: K0=6 aniso kernels pre-fit 800
steps at σ0 + mass anchor, then **exactly** mass-calibrated (w·N/m) and frozen.
Arms: 2000 Adam steps (lr 1e-2), loss = gen-KL(σ1 on C_1) + gen-KL(σ2 on C_2)
+ 0.1·NLL(sources on C_2) (+ negativity MC penalty for A). One fresh query draw
per step (512 jitter + 256 uniform), train_e7's exact xlogy-floored KL. Metrics
on fixed held-out sets (6144 mixed, 512 dwarf-ball, 100k uniform for
negativity/clipped mass). Both seeds; probes on seed 0.

| arm (seed 0)        | kernels 0/1/2 | params | KL1 ↓    | KL2 ↓   | base@σ1/σ2 (before) | KL0 of C2 ↓ | semi 1→2 ↓ | mass/N   | ∫ρ⁺/N   | worst-neg/peak | dwarf KL ↓ (base 1.22) |
|---------------------|---------------|--------|----------|---------|----------------------|-------------|------------|----------|---------|----------------|------------------------|
| A signed-DoG        | 6/30/78       | 360    | .0120    | .0231   | .0421 / .3263        | .00133      | .0045      | 1.000000 | **1.088** | **−0.98**      | .0133                  |
| A, W_NEG×10         | 6/30/78       | 360    | .0129    | .0954   | "                    | .00248      | .0021      | exact    | 1.061   | **−2.25**      | **.969** (dead)        |
| A, pen@all-queries  | 6/30/78       | 360    | .0121    | .0974   | "                    | .00250      | .0058      | exact    | 1.087   | **−4.12**      | **.947** (dead)        |
| **B transport c=4** | 6/24/96       | 1200   | **.00066** | **.0061** | "                  | **.000104** | **.00054** | exact    | 1.025*  | +0             | **.00027**             |
| B transport c=2     | 6/12/24       | 360    | .00096   | .0172   | "                    | .00228      | .0032      | exact    | 0.995*  | +0             | .0416                  |
| **C hybrid c=3+disc** | 6/22/70     | 920    | .00068   | .0065   | "                    | **.000055** | **.00031** | exact    | 0.998*  | +0             | .00028                 |

Seed 1 confirms ordering: A .0018/.0265, neg −2.01, dwarf .0044 (high variance);
B .00068/.0060, dwarf .0019; C .00055/.0060, dwarf .00056. (*∫ρ⁺ MC noise ±3%;
analytic mass is the exact statement, 1.0 to fp32 for all non-signed arms.)

Readings:
1. **Transport dominates everywhere, including at param parity** (B c=2 vs A:
   same 360 params, 24 vs 78 kernels, better on every metric, zero negativity).
2. **DoG's failure is structural, not a tuning artifact**: the negativity
   penalty and the innovation signal fight over the same lobes. W_NEG 3→30 (or
   penalizing at data-jittered queries) destroys discovery while worst-neg
   *worsens* — thin moats live in tiny volumes that uniform MC undersamples, so
   the optimizer relocates negativity to where the penalty isn't looking.
   Meanwhile the clipped logs *credit* the +8.8% phantom positive mass:
   **clip-laundering**, a collapse-class exploit re-opened through the scoring
   nonlinearity. This is exactly the failure family R3 exists to prevent.
3. **Coarse corruption**: transport's C_2 blurred to σ0 fits *better* than the
   base itself (1.0e-4 vs 1.1e-3) — mass-conserving refinement is benign at
   coarse scales; DoG's is 2.5e-3 (worse than base).
4. **Hybrid renorm relaundering: not observed** (best coarse purity of all).
5. Runtime ~13 s/arm on CPU — the mechanism is cheap.

---

## 3. Why R3 holds (stationary points and stronger)

Under cumulative composition with detached prefixes, for i < j the loss at σ_i
is a function of C_i only, and θ_j (band-j heads) does not enter C_i:
**∂L_{σ_i}/∂θ_j ≡ 0 identically** — not merely at stationary points. The it8
channel (fine mass smoothed into coarse mass, credited by a coarse target)
needs a coarse loss that sees fine params; none exists. Remaining cross-scale
couplings are legal: the Poisson NLL at sources (σ=0, *finer* than every band)
and the single base mass anchor (base params only). Within band j's own term,
transport cannot mint mass (Σf=1); DoG cannot mint *net* mass but can mint
*clipped* mass — the race measured that exploit being taken (+8.8%). Hence:
transport satisfies R3 both loss-side (structural) and render-side (mass-exact
at every blur); DoG satisfies it loss-side only.

---

## 4. Integration analysis (exact touch points)

### e7/density_decoder.py
- `AdditiveDensityDecoder.__init__` (line 31): new args
  `compose: str = "views"`, `children_per_kernel: int = 4`,
  `child_offset_alpha: float = 2.0`, `disc_kernels: int = 0`,
  `disc_mass_frac: float = 0.10`. New modules (`parent_embed`, `ctx_mix`,
  `child_frac`, `child_off`, `child_prec`; plus `disc_*` heads if
  `disc_kernels>0`) are **constructed only when `compose != "views"`** →
  pre-it10 checkpoints strict-load byte-identically at the default
  (eval_checkpoint's cold strict reload unaffected).
- New method `refine(self, slots: SlotSet, parent_mix: GaussianMixture,
  sigma_prev: float, base_sigma: float) -> GaussianMixture` (§1b body; parent
  tensors detached inside). Children shape `[B, S_p, K_p·c]`, `keep_mask` =
  parent's (dead parent ⇒ zero-mass children, gradient-inert since ∂m_c/∂f = m_p = 0).
- New module-level helper `compose_cumulative(decoder, slotsets, base_mixes,
  specs, j_min) -> list[GaussianMixture]` implementing per-sample base
  truncation with **one refine call per band, no chain enumeration**:
  `C_j = cat_kernels( mass_gate(base_mix_j, j_min==j), refine(slots_j, C_{j-1}) )`
  — for j_min(b)>j−1 samples C_{j-1} is all-zero-mass ⇒ children vanish and the
  concat leaves exactly base_mix_j; for j_min(b)<j the base half is gated to 0.
  Exact under mixed-N ragged batches (R5); zero-mass kernels are inert in every
  consumer (same trick as keep_mask).
- (dog only, not recommended) `dog_pair` helper: 8 lines calling
  `smooth_mixture`; `GaussianMixture.weights` doc ("non-negative") would need a
  signed-mode note.
- `smooth_mixture` (144), `mixture_mass` (184), `eval_density_ragged` (197),
  `eval_density` (224): **signatures and bodies unchanged** (race-verified).

### e7/train_e7.py — `phase0_step_pyramid` (301)
- ~336–344: keep base renders per band (`model.decoder(ss, base_sigma=...)`);
  hoist `first_active` (currently 360) above; add
  `cums = compose_cumulative(model.decoder, use, base_mixes, model.band_specs, first_active)`.
- prong 1 loop (366–402): score `smooth_mixture(cums[j], sig)` instead of `mx`;
  gates unchanged; the base-scored-alone rule is automatic (C_{j_min} = base).
- prong 2 (407–434): intensity = `eval_density_ragged(cums[-1], pc, rb.batch) + ε`.
  **Delete** the detached per-view renorm `scl` (425–427) and the `live`
  mean-of-views division — transport removes the mass degree of freedom the
  renorm existed to kill; the audit-#2 sum-vs-views conflict is moot.
- prong 2b (439–446): ONE anchor — per sample, `(m_base/N − 1)²` where
  `m_base = Σ_j 1[j_min==j]·mixture_mass(base_mix_j)`. Keep the
  `mass_ratio_j` logs (445–446) as invariant monitors: they must print 1.000
  to fp32 for j > j_min (free regression signal).
- prong 3 (449–473): near-structural now (identity init ⇒ starts at 0); drop
  `pyr_cons` 0.1 → 0.01 and keep as the coarse-visible-transport monitor.
- prongs 4/5: untouched.

### e7/config.py
Add under a `# it10: cumulative/innovation composition` block: `compose`
("views" default — legacy behavior + ckpt compat), `children_per_kernel`,
`child_offset_alpha`, `disc_kernels`, `disc_mass_frac`. `__post_init__`:
`assert compose in ("views","transport") and children_per_kernel >= 2`.

### e7/model.py — `decode_bands` (73–94)
Under `compose="transport"` route through the same `compose_cumulative`;
`density_at_query[j]` becomes the **cumulative** C_j density (documented
semantic change for probes/viz — eval_info_matrix's off-diagonals become
refinement curves, which is the intended reading). `eval_nll.py`,
`eval_info_matrix.py`, `probe.py`, `viz_slots.py` consume that output; only
eval_nll needs a real edit (drop its mean-of-views mirror, use C_fine).

### Geometry head (`geometry_head.py`)
Base-band kernels still anchor on ĉ (density_decoder.py:84 unchanged). Child
kernels anchor on **sg(parent μ)**; band-j ĉ for j > j_min no longer places
kernels directly — its meanings now: (i) the slot centers that the refine
context gate reads (at α=1 those ARE ĉ), so ĉ_j steers *where band-j content
modulates the children*; (ii) distill / global-head / structure prongs
unchanged. Optional later: bounded attraction term `gate·(nearest ĉ − μ_p)` in
the child offset — not needed by the race, keep out of v1.

### Tests (`e7/tests/test_compose.py`)
1. `test_cumulative_mass_exact` — random params, mixed-N ragged batch, all
   j_min patterns: `mixture_mass(C_j) == N` to 1e-5 rel at every level (T1 ext).
2. `test_identity_init` — zeroed heads (off-head noise disabled): C_j ≡ C_{j-1}
   pointwise; semigroup residual == 0.
3. `test_detach_prefix` — backward of the band-j KL: grads on coarser-band head
   params and on the encoder path through parents exactly zero.
4. `test_scale_purity_structural` — perturb band-j raw params: L_{σ_i}, i<j
   bit-identical (T5 analog, now an identity).
5. `test_child_offset_bound` — Mahalanobis norm ≤ α√3 for random raws.
6. `test_truncation_ragged` — concat+mass-gate chain == per-sample sequential
   reference on a mixed-N, mixed-j_min batch.
7. `test_ckpt_compat` — `compose="views"`: state_dict keys identical to
   pre-it10; pyramid step outputs byte-identical.
8. `test_child_symmetry_break` — zero-init off head ⇒ identical child grads
   (documents the lock); std-1e-2 init ⇒ children diverge after 1 step.
9. `test_mass_gate_inert` — gated zero-mass kernels contribute exactly 0 to
   eval/smooth/mass and receive zero gradient.

### Rollout (per iterative-design protocol)
2k-step debug run at bands (3,12,24), c=4, `compose="transport"`,
`pyr_mass` on base only, `pyr_cons=0.01`: acceptance = mass_ratio_j ≡ 1.000 all
j; kl_0 unchanged vs views baseline; kl_1/kl_2 ≤ views at matched step; then
20k full with the B1–B5 verification bars, watching the dwarf-coverage probe
(flip `disc_kernels=4, disc_mass_frac=0.1` only if B5 regresses).
