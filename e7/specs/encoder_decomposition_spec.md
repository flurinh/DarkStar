# it11 SPEC — encoder decomposition for latent reading (judge decision)

Adjudication of arms 1–6 (this dir). Decision: **staged hybrid.
v1 = "scale-anchored band reads": per-band depth-matched taps (arm 1) ⊕
per-band resolution-matched Euclidean KDE slices at the absolute ladder
(arm 4, kde vocabulary, octave-reach cutoffs) ⊕ per-band physical-bypass
mask ⊕ explicit scale conditioning (arm 5 covariate). Gate V2 = arm 5's
extent/content split, adopted with modifications. v2 (the research bet) =
arm 2's Sinkhorn-chained U-Net read for bands 0–1, with arm 4's sliced
mode as the cheaper fallback purity dial. Arm 3 (graph diffusion) is NOT
shipped: measured dominated by the Euclidean band-KDE reads on the
decoder-aligned targets; its negative result (Markov communities dead on
this domain) and its detach convention are retained. Arm 6's two-model
doctrine constrains everything to ladder-unit RULES, no kpc constants in
code.**

All arm memos, probe scripts, and raw JSONs are in this directory. The
decoder-side decision landed as `cumulative_spec.md` (TRANSPORT,
children-of-prefix, sg-detached prefix, per-sample base truncation) and is
already partially wired (`model.py decode_bands`, `e7/CUMULATIVE_SPEC.md`);
this spec is written to feed it.

## 0. Judge verification record (what I checked myself)

Random-init caveat applies to every benchmark number: these are
INFORMATION-AVAILABILITY probes (receptive field / construction), not
learned quality — every arm said so, and the 2k-debug trained-probe rerun
is mandatory before the 20k run.

1. **ARM 1 recompute** (12 views, seed 0, `arm1_results_judge12.json`):
   fine-octave capacity ordering CONFIRMED — OCT2 tapR .668 / tap2 .613 /
   tap5 .615 / tap0 .303; taps 2–5 informationally flat; depth-carried
   coarse leak into the fine read (tap0_h OCT0 .613 vs tap5_h .723,
   direction as memo). Headline magnitude is sample-dependent: **+0.05
   R² here vs +0.12 in the 48-view memo run** — quote the range. logR
   view-level probes are meaningless below ~48 views (R² ≈ −6) in this
   and the arm-3 rerun; 64-view logR cells stand unfalsified.
2. **ARM 2 recompute** (my 24-view rerun of `arm2_bench_capped.py`,
   `arm2_results_capped_judge24.json`): production-kmax purity CONFIRMED
   and stronger — L0k oct2 = **−0.09** (memo .212; baseline .656): the
   band-0 chained read is fully fine-blind at production budgets. Prices
   confirmed and slightly worse: halo retention 85% (memo 88%), oct0
   .766 (memo .873), **oct1 −0.16** (memo .339) — the mid-octave squeeze
   at K0=24 is real and worse than the memo's 64-view number; band 1
   must own oct1, and kmax is the dial.
3. **ARM 3 recompute** (16 views, `arm3_results_smoke16_judge.json`):
   purity structure CONFIRMED — BPgeo octave diag .466/.580/.596,
   off-diag mean .24, ratio 0.44 (memo 0.55, i.e. −45–56% leakage);
   dens_b0 oct0 .652 (memo .673); adjacent-octave overlap (b2→oct1 .549)
   is structural for any DoG ladder, as claimed.
4. **ARM 4 recompute** (exact rerun of `arm4_pure0.py`): reproduces
   BIT-EXACTLY — MC-kde/0: oct0 .971±.007, oct1 .548 (= the
   radius-granted floor .55), oct2 .496 (floor .48), logR −.03, halo
   .813 at N=512. The resolution-matching rule (F3) is the strongest
   single purity+capacity result in the campaign.
5. **ARM 5 recompute** (independent re-derivation of E, X, confusion,
   and prefix stats from `arm5_energy.npz` Grams —
   `scratchpad/arm5_judge_check.py`): EXACT — live fractions
   (N=512: 1.0/.959/.519), P(dead|ON) band 2 = .919/.872/.756/**.481**,
   disagreement .33/.82/.66/.17, content-prefix fraction .856/.935/.998/
   1.000 at N=8/64/128/512. The gate analysis is solid.
6. **ARM 6 arithmetic**: log10(1.0 Mpc / 4.0 kpc) = 2.4 dex band-center
   gap — confirmed; hierarchical splice verdict follows.
7. **Equivariance audits against the code** (equivariant_encoder.py,
   canonical_frame.py, slots.py, geometry_head.py):
   - Taps read the h stream only; every _MACELayer h-update input
     (A0, S0, |A1|², |V1|², A1·V1, vᵀTv, trT², trT³) is rotation-invariant
     and parity-EVEN (odd·odd products) ⇒ any tap is legal 0e. CONFIRMED.
   - Band-KDE slices: sums of exp(−d²/2s²) over radius neighborhoods +
     anchor-radius magnitude — E(3)-invariant, parity-even. CONFIRMED.
   - Arm 3's delta_j = x − P^K x: P row-stochastic ⇒ translation-
     invariant; index/coordinate commutation ⇒ 1o. Algebra correct (not
     shipped, recorded for v2).
   - Arm 2 chain: plan-weighted centroids/codes inherit the current
     stack's exact status; nothing new to prove. Canonical frame det=+1
     via forced e₃=e₁×e₂, signs from parity-invariant skew — arm 6's
     frame-contract claims match the code.
   - Arm 1 risk-2 check: SlotGeometryHead and GlobalHead consume
     codes+keep_mask ONLY (no node_vec) — coarse invariant-only taps
     lose nothing vs baseline. CONFIRMED.

### Refuted / corrected claims

1. **Arm 2 §"purity ceiling": "log R_rms is readable at R²≈.92 from ANY
   read — no encoder construction can silo the size channel" — FALSE in
   the strong form.** Arm 4's resolution-matched band-0 read (3 feats)
   measures logR R² = −0.03±0.18 at N=512 (my bit-exact rerun). The
   entanglement is real for any read carrying NN-spacing statistics
   (their L2 row), but a σ₀-smoothed-count vocabulary is essentially
   logR-blind at full N. Consequence kept: purity is still judged on
   structural targets; the size channel is provided EXPLICITLY (§3
   covariate), not smuggled.
2. **Arm 1 headline "+0.12 R² fine octave" — magnitude overstated as a
   constant**: +0.05 at 12 views/1 seed, +0.12 at 48 views/2 seeds.
   Direction robust. Also the deep-tap index choice (4 vs 2) is
   UNTESTABLE at init (taps 2–5 flat) — it is an RF prior, and the 2k
   A/B is load-bearing, not optional.
3. **Arm 2 "halo retention 88% / oct1 .339 at production budgets" —
   optimistic**: 85% / −0.16 at my rerun. The chain's mid-octave cost
   is the open risk that keeps it in v2.
4. **Arm 3 "the winning bundle is BP⊕geo⊕dens" (as the per-band read) —
   dominated**: arm 4's Euclidean resolution-matched counts beat it on
   the octave diagonal at both N (oct0 .971 vs .564/.673; oct1 .703 vs
   .583; oct2 .592 vs .606 ≈ tie) with 3 features, floor leakage, and
   exact absolute-σ anchoring (no v_step calibration risk). Graph
   diffusion is the wrong primitive for this domain's decoder-aligned
   KDE targets; its "first structural purity mechanism" priority claim
   is also void (arm 4 F3 and arm 1's gradient topology are structural
   too). Retained from arm 3: the Markov-community negative result, the
   BP_j = LP_j − sg(LP_{j−1}) detach convention (adopted in §2), and
   geometry-adaptive diffusion as a v2 option if Euclidean reads
   under-serve filamentary structure.
5. **Arm 2 clustpair ≈ .99 rows**: accepted as a co-membership artifact
   (|f_i−f_j| = 0 in shared cells), not leakage — but this also means
   the chain's pair-metrics cannot certify purity; use gcclump/oct2.
6. Not refuted but flagged PLAUSIBLE (not recomputed): arm 2's ARI .888
   (σ₁-cells vs gc/clump sub-groups); arm 3's Markov K_half table.

## 1. The unified benchmark table (N=512 primary; availability probes)

Rows = the read each BAND would consume; columns grouped by target scale.
"own" = diagonal capacity, "leak" = off-diagonal. Baselines vary per arm
(each ran its own feature set, 36–40d) — cross-arm comparisons are
within-probe-family; the judge recomputed the starred cells.

| scheme (band read) | oct0 own | oct1 own | oct2 own | fine→coarse leak (b0 read: oct2) | coarse→fine leak (b2 read: oct0) | logR @b0 / @b2 | comp4 | gcclump @b2 | cost | diff |
|---|---|---|---|---|---|---|---|---|---|---|
| CURRENT (all bands = final layer) | .79–.94 | .49–.63 | .52–.73 | = own (impure by construction) | = own | .38 / .38 (a1) | .41–.46 | .90 | — | 0 |
| ARM1 taps (4,1,−1) | .786 | .767 | .635 (tapR*) | unchanged (bypass) | .39 (tap0_h, −0.36) | .38 / ~0 routing | .38 | .81 | 0 | ~40 ln |
| ARM2 chain @prod kmax | .873 (.766*) | .339 (−.16*) | — (b2 = nodes) | **.212 (−.09*)** | n/a | .92 / .92 | .39 | .66 @b0 | −35% attn | ~150 ln |
| ARM3 BPgeo⊕dens | .673 | .583 | .606 | .234 | .132 | .565 / −.13 | .45 @b0 | .69 | ~ms | ~200 ln |
| ARM4 kde vocab (octave-reach) | **.971*** | **.703** | .592 (b2 keeps full stack: .731) | **.548 = floor*** | .327 (< target floor .47) | −.03* / — | .49 (concat) | .90 (F5 rule) | +5–10% | ~120 ln |
| **HYBRID v1 (1⊕4⊕5)** | .97 | .70 | .64–.73 | floor (kde) + gradient-pure (taps); deep-h availability leak remains until sliced/chain | .39 via tap −1 + floor kde | explicit covariate (sanctioned) | ≥.46 (shared stack kept) | .90 | +5–10% | ~320 ln incl. tests |

Weighted criteria scores (0–5; weights justified: purity and
scale-awareness carry the user's directive, buildability next because
it10 retraining is queued):

| criterion (weight) | a1 | a2 | a3 | a4 | hybrid v1 |
|---|---|---|---|---|---|
| structural scale-purity (.25) | 2.0 | 4.0 | 3.5 | 4.0 | 4.5 |
| scale-awareness of latents (.20) | 1.0 | 4.0 | 3.0 | 4.0 | 5.0 |
| equivariance (.10) | 5.0 | 4.0 | 5.0 | 5.0 | 5.0 |
| ragged/GPU cost @35k (.10) | 5.0 | 4.0 | 5.0 | 3.5 | 4.0 |
| buildability/ckpt (.15) | 5.0 | 2.5 | 4.0 | 4.5 | 4.0 |
| testability (.10) | 4.0 | 3.0 | 4.0 | 4.0 | 4.5 |
| decoder/truncation/two-model compat (.10) | 4.0 | 5.0 | 4.0 | 4.5 | 5.0 |
| **weighted total** | **3.25** | **3.78** | **3.88** | **4.18** | **4.58** |

Arm 2 loses v1 on buildability + the recomputed oct1 squeeze + the
trained-behavior gap (bottleneck with no raw fallback), NOT on merit —
it is the v2 bet precisely because its structure mirrors the transport
decoder tree. Arm 3 loses to arm 4 head-to-head (see refutation 4).

## 2. v1 DESIGN — scale-anchored band reads

Per band j, the slot content becomes (replacing the single shared
`content` at model.py:143 / train_e7.py:234,351):

```
content_j = concat[
  h_tap(j),          # shared h at depth band_tap[j]; band_tap=(4,1,-1)
                     #   -1 = post-featurizer routing (pre-MP)
  phys_mask_j,       # physical bypass, per-band column mask:
                     #   band 0: all 8; bands 1-2: local stats only
                     #   (drop broadcast |dip|,trace,|quad|) - config-gated,
                     #   default off for the A/B
  pseudo,            # 0o bypass, all bands (chirality is scale-free)
  kde_j,             # resolution-matched Euclidean band read (arm 4 F2+F3):
                     #   log1p Gaussian-smoothed counts at s in {sigma_j, sigma_{j-1}},
                     #   cutoff sigma_{j-1}; NO statistic with sub-sigma_j
                     #   resolution in bands 0..nb-2; band nb-1 masks the
                     #   existing cutoff-2.0 edge list (free) and keeps the
                     #   full shared stack (F5); band 0 adds log1p(anchor radius).
                     #   Innovation form: [logc_{sigma_j},
                     #   logc_{sigma_j} - sg(logc_{sigma_{j-1}})] - the sg
                     #   matches cumulative_spec's detached-prefix convention.
  scale_cond_j,      # log(2*R_rms / sigma_j) - the gate variable as an
                     #   EXPLICIT covariate (arm 5 sec.4): codes know their
                     #   absolute sigma and where the sample sits against it.
]
```

Why this composition wins each sub-decision:
- **Taps** give the structural guarantee the user asked for at zero
  parameters: band-j codes cannot contain content computed deeper than
  tap_j, and band-j gradients cannot reach layers above tap_j (fine-band
  losses shape the featurizer directly). The measured fine-read coarse
  leak drops ~0.36 R² (h-only).
- **kde_j** is the capacity fix AND the scale anchor: band-0 native read
  .97 vs .79–.81 through depth; logR at N=64 .95 vs .77; and by F3 its
  fine leakage sits at the intrinsic target-correlation floor. It also
  repairs arm 1's known init-shredder hole (the −1 tap's random
  projection destroys the fine octave: OCT2 −1.4±3.3; the σ₂/σ₁ counts
  arrive outside that projection). Ladder-unit rule, no kpc constants:
  cutoffs = σ_{j−1} (octave reach), scales = {σ_j, σ_{j−1}} — transfers
  verbatim to the laminate profile (arm 6 C5/C6).
- **scale_cond_j** discharges the scale-covariance law (arm 5 §3): arm
  width/clump/z-thickness migrate octaves ∝ r_d (unit slopes, 0.05–0.16
  dex scatter), so band ≠ component; downstream heads undo the migration
  from the covariate while codes stay anchored to absolute σ_j.
- **Sliced mode ships config-gated** (band_read_mode="sliced": bands
  0..nb−2 read [kde_j ⊕ 8-dim routing stub ⊕ scale_cond]; band nb−1
  full) but defaults to the composition above. v1's honest purity
  statement: fine-band coarse-blindness and floor-level kde leakage are
  structural NOW; coarse-band fine-blindness (availability) arrives only
  with sliced/chain — at v1 it is gradient-topological + gate-weighted.
  The 2k bar decides the flip (§6).

**Cost @35k-node micro**: taps 0; kde band 2 free (mask existing list);
band 1 cutoff 4.0 ≈ 89 deg → ~3.1M edges; band 0 cutoff 8.0 ≈ 221 deg →
~7.7M edges, hop-1 Gaussian sums only (~10–20 flops/edge), computed for
gate-live bands only; est. +5–10% step at N=512, ~0 at N≤128. Mitigations
if the 2k step-time bar fails: per-band neighbor cap k=64 with
inverse-probability reweighting; σ₂-grid coarsened sources (O(N²/8));
GPU-trivial either way. Memory: transient [E] buffers, chunked index_add.

## 3. GATE DECISION — extent × content hybrid (arm 5 adopted, modified)

**Rule adopted**: extent decides WHAT EXISTS, content decides WHAT
COUNTS — the same split the transport spec uses for the cap gate.

1. Activation/composition/base truncation: `band_suffix` BYTE-IDENTICAL
   (act_j = 2·R_rms ≥ γσ_j, finest always live, feeds `first_active`).
   Extent gates resolvability, which energy cannot measure (my recompute:
   extent-OFF & energy-live views are envelope compactness — X_env ~ 1).
2. Content statistic X_j = E_j/E0_j: UNIT-weighted LOO KDE at M≤128 own
   nodes, jitter null (one surrogate draw), RNG seeded by input hash —
   pure function of (pos), bit-identical train/eval, loader-cached
   (measured 39 s / 10k views).
3. Soft weights w_j = clip((X_j−1)/(κ−1), 0.1, 1), κ=2: multiply
   prong-1's per-band per-sample KL weight, retrieval/scoring weights of
   band-j codes, and any future VICReg code-pressure. NEVER touches
   composition, slot counts, Sinkhorn, shapes.
4. Hard boolean only where a mask is unavoidable: monotonized prefix
   D_j = max_{k≥j} X_k, hard-live = extent suffix ∩ content prefix
   {j_min..max(j_max,j_min)} — contiguous by construction (raw octave
   liveness would break contiguity in 48–74% of views; content prefix
   holds in 93.5–100% at N≥64 — both recomputed exactly).
5. **Judge modifications**: (a) v1 consumes WEIGHTS ONLY — no hard
   content boolean anywhere until something needs one; (b) log per-view
   E_j from the loader as the zero-innovation loss FLOOR for run bars
   (floors vary 0.3–0.9 across views — never compare raw per-band KL
   across views without it); (c) the gate variable log(2R/σ_j) doubles
   as the §2 scale covariate; (d) κ sensitivity (1.5/2/3) re-checked at
   2k on trained codes before the 20k run.

Verdict grounds (all recomputed): band 2 is extent-ON but innovation-dead
for 48% of N=512 views, 87% at N=64, driven by galaxy size (dead fraction
19/49/76% by r_d tercile) — the user's "too crude" is real but points at
SCORING, not activation: under transport, a dead band's identity
refinement is the init state and structurally free; hard-dropping it
would bias batches toward small galaxies. Weights fix what activation
must not.

## 4. LADDER VERDICT — 3 fixed absolute bands: KEEP

(i) Coverage: every size-covariant structure lies inside [0.40, 12.6]
kpc across the population (arm width 0.78–4.41, clump 1.9–7.4, z 0.27–
1.36, bar ~5.5, bulge 2.3–7.4); the one absolute scale below the ladder
(gc internals 0.146 kpc, slope 0.03±0.02 vs r_d) is sub-crossover and
delegated to the Poisson prong. (ii) No straddle: the quarter-decade
energy spectrum is smooth; within-galaxy fine scale localizes to ~1
octave (scatter 0.08–0.16 dex ≪ 0.5 dex). (iii) A 4–5 band ladder only
relabels the size migration at 1.3–1.7× slot/decoder cost and worsens
the fine capacity gate (31% pass at N=512). Scale-covariant bands are
REJECTED: they would break cross-galaxy comparability of band-j codes,
the Mannheim absolute readout, and fixed-σ target anchoring — the cheap
substitute that captures the benefit is the §2/§3 scale covariate.
Constants stay: target (4.0, 1.26, 0.40), region (7.6, 2.4, 0.76), γ=2.0,
kmax (6,24,48), cutoff 2.0 + kNN(k=3) union — as galaxy_constants.md.

## 5. v2 — the research bet (and its fallback)

**v2 = arm 2's Sinkhorn-chained U-Net read for bands 0–1**: band j runs
its EXISTING slot attention over band-(j+1)'s (codes ⊕ log-mass ⊕
measured σ̂ ⊕ center-radius, centers) as tokens; one token-MP per level;
kmax caps K; chain starts at j_min (U-Net depth = volume, exact
`band_suffix` composability); optional detach of upward codes mirrors
the innovation semantics; slots.py untouched (forward_ragged is already
token-agnostic); ~150-line diff per the arm-2 landing sketch
(model.py:145 loop → fine→coarse chain + 15-line ragged adapter).
Grounds: it is the encoder mirror of the transport decoder tree (one
part-whole hierarchy, traversed bottom-up/top-down), recovers the GT
part-whole hierarchy unlearned (ARI .888, PLAUSIBLE), and is the only
scheme with coarse-band availability purity (my rerun: oct2 → −.09 at
production budgets). Blockers that keep it out of v1 (all measured):
oct1 −.16 at K0=24 (mid-octave squeeze — kmax dial must be re-derived),
halo 85% retention, bottleneck-without-fallback risk at early training,
trained-behavior gap. Entry condition: after the v1 20k run, rerun the
arm-2 probes on TRAINED band-2 codes as tokens; adopt if coarse targets
hold ≥95% of flat and the oct1 squeeze is fixed by kmax=(6,24→32,48→64)
or the moments skip-connection. **Fallback purity dial (cheaper): flip
band_read_mode="sliced" for bands 0–1** — availability purity at floor
for ~10 config lines, measured cost comp4 −.02 only.

Not shipped, recorded: arm 3 diffusion (v2 option for geometry-adaptive
channels if Euclidean reads under-serve filaments; delta_j into node_vec
is 1o-legal), arm 1 option-6 raw-shell side-channel (fallback if the −1
tap A/B fails).

## 6. Exact diff plan (file/function anchors)

Config-gated; `band_tap=()`, `band_read_cutoffs=None`, `gate_content="off"`
defaults = byte-identical legacy (mirrors cumulative_spec ckpt pattern;
no file conflicts with it: it10 touches decoder/prongs, this touches
featurizer/read wiring — the only shared file regions are train_e7.py
prong-1 reduction (additive w_j multiplier) and config.py (disjoint
blocks)).

1. **e7/config.py** — new block `# it11: encoder decomposition`:
   `band_tap: Tuple[int,...] = ()` (galaxy: (4,1,-1); validate
   non-increasing, in [-1, encoder_depth)); `band_read_cutoffs:
   Optional[Tuple[float,...]] = None` (galaxy: (8.0, 4.0, 1.26) =
   σ_{j−1} rule — derive in `galaxy_profile()`, tag `# [profile]` per
   arm 6); `band_read_scales: int = 2`; `band_read_vocab: str = "kde"`;
   `band_read_mode: str = "augment"` ("sliced" = the v2 dial);
   `band_read_knn_cap: int = 0`; `band_phys_mask: bool = False`;
   `band_scale_cond: bool = True`; `gate_content: str = "off"`
   ("weights"); `gate_kappa: float = 2.0`; `gate_wfloor: float = 0.1`.
   `__post_init__` asserts lengths == n_bands.
2. **e7/equivariant_encoder.py** — `_run_mp` (line 278): optional
   `collect: frozenset` stores `taps[li]=h` after mp_layers[li] (−1 =
   pre-MP routing), returns `(h, v, taps)`; `forward` (line 381) and
   `forward_ragged` (line 509) thread it (shared helper = parity by
   construction) and emit `tap_inv`; new method `band_reads_ragged(x,
   batch, counts, anchor_pos, live_mask) -> list[[ΣN,d_j]]` after
   `forward_ragged` (line 516): per live band, edge list =
   `radius_edges(x, batch, counts, c_j)` (band nb−1: distance-mask the
   existing cutoff list; cap per band_read_knn_cap), features =
   `log1p(Σ_e exp(−d²/2s²))` for s ∈ {σ_j, σ_{j−1}}, innovation column
   with `sg()`, `log1p(deg_j)`; band 0 adds `log1p(|x − anchor_pos|)`.
   All 0e, no new parameters.
3. **e7/losses.py** — next to `band_suffix` (line 122):
   `content_weights(X, kappa, floor)` and the loader-side
   `octave_excess(pos, sigmas, m_sub=128, seed_hash)` (X_j; unit KDE +
   jitter null; hash of rounded sorted coords).
4. **e7/model.py** — `forward` (line 143): per-band
   `content_j = cat([tap_h(j) or shared h, phys(masked), pseudo,
   kde_j, scale_cond_j])`; constructor (lines 40–46): per-band
   `content_dim` passed to each SpatialSlotAttention.
5. **e7/train_e7.py** — ragged content builds (lines 232–238, 349–355):
   same per-band composition; prong-1 per-band reduction (~381–417):
   multiply the per-sample act_j weights by w_j when
   `gate_content=="weights"`; log per-view E_j floors and
   `kl_j_minus_floor` bars.
6. **e7/slots.py** — `SpatialSlotAttention.__init__` (line 140):
   content_dim is already a constructor arg — per-band widths need no
   slots.py change; add the `_load_from_state_dict` zero-pad hook on
   `project_in.weight` new columns (bit-exact legacy at load).
7. **e7/tests/test_band_reads.py** — the battery of §7.
8. **Docs** — MODEL.md §encoder-reads; ITERATIONS.md it11 entry
   (record §0 refutations, especially arm-2's size-channel claim and
   the arm-3 dominance result).

Build order: 1 → 2 (taps) → 2 (band reads) → 4/5 (wiring) → 6 (ckpt
hook) → 3/5 (gate weights) → 7 (tests) → 8. Then the 2k debug A/B
(iterative protocol, GPU ≤26GB): legacy | taps-only | taps+reads |
taps+reads+gate. Acceptance bars: (i) fine-band own-octave probe R² ≥
legacy at 2k; (ii) step-time ≤ 1.1× legacy; (iii) trained band-0 codes'
oct2 R² — if > 0.3, flip bands 0–1 to sliced for the 20k run; (iv)
`kl_j − E_j` floors comparable across gate arms; (v) −1-tap A/B: if the
fine band's L2 ratio degrades vs legacy, enable the raw-shell
side-channel (arm 1 option 6).

## 7. Info-flow test battery (the "band j blind below σ_base" class)

- **T-E1 tap gradient purity**: `grad(L_j, mp_layers[i].params) is
  None/0` for all i > tap_j; the −1 band's loss reaches only
  lin_in/lin_out + featurizer. (autograd, exact)
- **T-E2 tap content purity**: randomize mp_layers above tap_j →
  band-j content bit-identical (codes cannot contain deeper content).
- **T-E3 read equivariance**: rotate/reflect/translate input → taps and
  kde slices bit-equal (0e); pseudo sign-flips under reflection; ragged
  vs dense tap parity (shared `_run_mp`).
- **T-E4 sub-σ blindness (the class-namer)**: perturb node positions by
  δ ≪ σ_j preserving each σ_j-cell's mass centroid (e.g. re-draw gc
  internal layouts) → band-0/1 kde slices change < tol(δ/σ_j)², band-2
  slice responds; with sliced mode this upgrades to the full read.
- **T-E5 innovation detach**: grad of the kde innovation column w.r.t.
  the sg() coarse term ≡ 0 — same boundary as cumulative_spec sg-prefix.
- **T-E6 gate determinism**: X_j, w_j bit-identical across loader
  passes and train/eval; act/j_min byte-identical to legacy
  `band_suffix`; label-free (assert no comp/sub access).
- **T-E7 gate monotonicity (property test)**: for random X patterns,
  D_j non-increasing and hard-live contiguous; w_j ∈ [0.1, 1];
  extent-suffix ∩ content-prefix contiguity.
- **T-E8 scale covariate wiring**: ridge probe of log(2R/σ_j) from
  content_j → R² ≈ 1 (pins the plumbing, trivially).
- **T-E9 ckpt/legacy**: all flags off → state_dict keys identical, one
  `phase0_step_pyramid` step byte-identical (mirrors it10 T21); flags
  on + zero-pad hook → legacy forward bit-exact at load.
- **T-E10 trained leakage bars (2k/20k)**: rerun arm-1/-4 probes on
  TRAINED codes (swap the feature hook) — the (band × target) matrix is
  a standing eval, not a one-off; acceptance in §6.

## 8. Open risks

1. **−1 tap init shredder** (arm 1 finding 4): random routing projection
   destroys fine octave at init; kde_j covers the density channel and
   gradients now shape the featurizer directly, but the A/B bar (§6 v)
   is mandatory; fallback = raw rbf_mean side-channel.
2. **v1 coarse-band availability impurity**: band-0 reads deep h (tap 4)
   which carries fine content (.52–.62 oct2 availability); v1 counters
   are gradient topology + w_j scoring weights + floor-pure kde slice;
   the honest fix is sliced/chain (v2) — bar (§6 iii) forces the
   decision on trained codes, not init probes.
3. **Band-0 edge cost** (221 deg at N=512): bounded hop-1; three specced
   mitigations; watch the 1.1× step bar.
4. **Random-init → trained gap** (every arm): all availability numbers
   can reorder under training; T-E10 makes the leakage matrix a standing
   bar so the gap is measured, not assumed.
5. **Adjacent-octave overlap is structural** (ratio-3.16 Gaussian ladder,
   ~.5 R² neighbor overlap): purity claims are against non-adjacent and
   global leakage; do not chase the adjacent cell.
6. **Same-arm identity is absent from EVERY node read** (.47–.58 AUC,
   all arms, both N): arm-level decomposition must come from slot/center
   geometry or the structure trunk — out of scope for the encoder read;
   do not spend encoder capacity on it.
7. **Gate κ operating point**: live fractions move (77/52/12% at
   κ=1.5/2/3 for band 2, N=512); trend and prefix property are stable;
   re-check on trained codes at 2k.
8. **Two-model doctrine**: every new constant here is a ladder-unit RULE
   (cutoffs σ_{j−1}, scales {σ_j, σ_{j−1}}, κ, γ) — laminate profile
   inherits by re-derivation, never by copying kpc numbers (arm 6 C5/C6);
   band_tap is architecture-level and shared.
