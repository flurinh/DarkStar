# ARM 5 — content-aware activation: extent-gating vs what views actually contain

2026-07-08. Data-side analysis of the it9.5 volume-tied gate (`e7/losses.py
band_suffix`: act_j = 2·R_rms >= gamma·sigma_j, suffix {j_min..2}, finest always
live) against measured per-view octave content, on `data/bank_galaxy10k.pt`.
Ladder and gamma from `galaxy_constants.md`: **target_sigmas = (4.0, 1.26, 0.40),
gamma = 2.0** (band 0 = coarsest). Compatible with the shipped transport spec
(`cumulative_spec.md` read after it landed; hooks in §5/§6).

Note on the shared benchmark: this arm proposes no node-feature scheme — it
measures the DATA and the GATE (no networks anywhere, so the random-init caveat
does not arise). The (band-read x target-scale) probe matrix belongs to the
encoder-scheme arms; this memo supplies the octave-energy targets' ground truth
(per-view Gram matrices in `arm5_energy.npz`) and the gate those arms train under.

## TL;DR

1. The user's "too crude" concern is real but points the OPPOSITE way from the
   short-arms intuition: the extent gate never loses small galaxies' fine
   structure (full views keep all bands), but it switches FINE bands ON for
   views with no detectable content at that octave — band 2 is
   innovation-dead for **48% of extent-ON full views (N=512), 76% (N=128), 87%
   (N=64)**, and the dead fraction is driven by galaxy SIZE (large galaxies'
   fine structure migrates up-octave). Bandwise gate-vs-content disagreement:
   33%/82%/66%/17% at N=8/64/128/512.
2. Scale-covariance law (GT-validated): every disk substructure scale is
   PROPORTIONAL to galaxy size — arm width 0.46·r_d^1.02, clump 0.94·r_d^0.99,
   z-thickness 0.15·r_d^1.01, arm length 2.29·r_d^1.00 (scatter 0.05–0.16 dex);
   the ONE exception is gc internal scale = 0.146 kpc, size-INdependent
   (slope 0.03±0.02) and below the ladder (Poisson prong, as designed).
3. Verdict: keep the FIXED 3-band ladder and the extent gate for
   activation/base-truncation; add deterministic per-band CONTENT WEIGHTS on
   scoring/loss (Gate V2, §5). Errors of the pure extent gate are either benign
   under transport composition (zero innovation = identity refinement = the
   init state, §6) or fixed by weights; nothing forces denser or
   scale-covariant bands.
4. Octave energy is non-monotone across scales, but empirically content
   liveness is COARSE-ANCHORED (a contiguous prefix {0..j_max} in 93–100% of
   views at N>=64): the extent suffix ∩ content prefix is contiguous by
   construction, which is how suffix contiguity survives (§5.3).

## 1. Measurements and definitions

**Octave energy (stage A)** — 2500 views per N in (8, 64, 128, 512) (galaxies
0..2499, view 0; 10,000 views total). KDE matches the decoder-target convention
(`losses.smoothed_target_density(mode="mass")`): properly normalized 3D Gaussian
kernels, evaluated at the view's own nodes, leave-one-out, eval nodes
subsampled to Q<=256 at N=512. Per view we store the 7x7 Gram M[a,b] =
mean_q(rho_a·rho_b) on a quarter-decade sigma grid (12.65…0.40), so for any
octave (fine f, coarse c):

    E = (M[ff] − 2·M[fc] + M[cc]) / M[ff]
      = the exact `density_l2_rel` cost of predicting ZERO innovation for that octave.

Registered octaves: band0 = 12.65→4.0, band1 = 4.0→1.26, band2 = 1.26→0.40
(band0's coarse end = one ladder step above sigma_0; stated convention).

Two weightings: **mass** (the actual decoder target) and **unit** (count
density = geometry). Finding: the 3-dex Pareto+BH mass texture is scale-free
and swamps the mass-weighted octave spectrum (X_jit medians ~1.4 flat at
N=512 vs 3.2/3.1/2.0 unweighted) — content decisions must be made on the
UNIT-weighted field; the mass texture belongs to the Poisson/NLL prong.

Two per-band nulls (2 draws each), giving excess ratios X = E/E_null:
* **jitter null (innovation semantics)** — resample n nodes from the view's
  own KDE smoothed with s = sqrt(sigma_{j−1}²−sigma_j²) (its fine-sigma field
  equals the real field at exactly sigma_{j−1}), mass multiset permuted.
  X_jit > 1 ⇔ the octave carries innovation the coarser field does not explain
  — exactly what a cumulative band must ADD. Density-matched shot noise, so it
  is the honest fine-band test. Caveat: on views smaller than sigma_j it also
  flags envelope compactness (trivially representable by the base).
* **envelope null (beyond-envelope content)** — n points from the matched
  Gaussian N(mu, Cov), masses permuted. Kills the compactness artifact at
  coarse bands, but its shot noise is inflated at fine bands (points spread
  over the halo-wide envelope), so it is conservative there.

Liveness threshold: primary kappa = 2 (X >= 2), sensitivity at 1.5/3 reported.
E itself saturates (medians 0.60–0.94 everywhere — normalized 3D KDE amplitudes
grow ~sigma^-3) so E alone cannot gate; it is reported as the zero-innovation
loss floor (§6).

**Scale covariance (stage B)** — 4000 galaxies, N=512 view 0, GT labels +
stored generator params. Arm transverse width measured per arm sub-group
(>=15 nodes): disk plane by PCA over disk/arm/bar nodes (views rotate about the
origin = galaxy center, no translation), circular residual dphi about the GT
log-spiral ridge (GT pitch, r_in = 0.35·r_d, both chiralities tried),
w_arm = rms(r·dphi) pooled. Validation against the generator's own law
(w_gt = arm_width_rad · rms_r): corr(log w) = **0.978**, median ratio 0.984 —
the measurement is unbiased. Clump/gc fine scale = per-sub RMS about own
centroid (>=5 / >=3 nodes). n = 2431 spiral, 399 Irr, 3582 gc galaxies.

Artifacts: `arm5_energy_measure.py` / `arm5_energy.npz` /
`arm5_energy_summary.json`, `arm5_covariance_measure.py` /
`arm5_covariance.{json,npz}` (this directory).

## 2. Result 1 — the (extent-gate x octave-energy) confusion (deliverable 1a)

Extent-live fractions (raw gate, no fallback) per N [b0/b1/b2]:
0.05/0.20/0.64 (N=8), 0.14/0.56/0.93 (64), 0.25/0.75/0.97 (128), 1/1/1 (512).

Content (unit weighting, jitter null, kappa=2) live fractions:

| N   | b0 live | b1 live | b2 live | X_jit medians (b0/b1/b2) |
|-----|---------|---------|---------|--------------------------|
| 8   | 0.094   | 0.083   | 0.080   | 1.16 / 1.08 / 0.73       |
| 64  | 0.852   | 0.612   | 0.181   | 2.27 / 2.10 / 1.44       |
| 128 | 0.993   | 0.772   | 0.261   | 2.63 / 2.36 / 1.49       |
| 512 | 1.000   | 0.959   | 0.519   | 3.22 / 3.14 / 2.04       |

Confusion (fractions of views; P(dead|ON) = extent-ON but energy-dead,
P(live|OFF) = extent-OFF but energy-live):

| N   | band | ON_live | ON_dead | OFF_live | OFF_dead | P(dead\|ON) | P(live\|OFF) |
|-----|------|---------|---------|----------|----------|------------|--------------|
| 8   | 0    | .004    | .045    | .090     | .860     | .911       | .095         |
| 8   | 1    | .018    | .178    | .064     | .739     | .906       | .080         |
| 8   | 2    | .052    | .583    | .029     | .336     | **.919**   | .079         |
| 64  | 0    | .076    | .073    | .777     | .075     | .491       | **.912**     |
| 64  | 1    | .221    | .339    | .390     | .049     | .605       | .888         |
| 64  | 2    | .120    | .813    | .061     | .006     | **.872**   | .905         |
| 128 | 0    | .251    | .007    | .742     | .000     | .028       | **1.000**    |
| 128 | 1    | .519    | .227    | .253     | .001     | .304       | .995         |
| 128 | 2    | .238    | .739    | .023     | .000     | **.756**   | 1.000        |
| 512 | 0    | 1.000   | 0       | 0        | 0        | .000       | —            |
| 512 | 1    | .959    | .041    | 0        | 0        | .041       | —            |
| 512 | 2    | .519    | .481    | 0        | 0        | **.481**   | —            |

Bandwise disagreement (gate != content): **0.33 / 0.82 / 0.66 / 0.17** at
N=8/64/128/512. Base-band choice: j_min(extent) == j_min(energy) only
**10% (N=64) / 25% (N=128)** of the time (100% at N=512, 67% at N=8), with
energy wanting a COARSER base in 80%/74% of N=64/128 views. Sensitivity: at
kappa=1.5 band-2 P(dead|ON) at N=512 falls to 0.23; at kappa=3 it rises to
0.88 — the ranking and the size trend below are threshold-stable.

Reading the two error quadrants:

* **extent-OFF & energy-live (coarse bands, 89–100% of OFF views at N>=64)**
  is BENIGN BY CONSTRUCTION: for a view smaller than sigma_j, the flagged
  "innovation" is its own envelope compactness — one Gaussian's worth of
  content, exactly what the base band at j_min already renders (the cumulative
  base truncation absorbs it; finer targets contain the coarse information).
  Confirmation: under the envelope null these views are dead (X_env ~ 1.0 at
  N<=128 everywhere — nothing beyond a smooth blob is detectable in 8–128
  points), and the transport spec's per-sample base truncation makes the coarse
  description free.
* **extent-ON & energy-dead (fine bands) is the real crudeness**: band 2 is ON
  for 93–100% of N>=64 views but carries detectable sub-1.26-kpc innovation in
  only 18–52%; band 1 ON 56–100% with content 61–96%. Diagnosis (N=512,
  band 2): dead fraction by r_d tercile = **19% / 49% / 76%** (small→large;
  live 0.806/0.512/0.239) — precisely the scale-covariance law of §3: large
  galaxies' arm cross-sections (2–4.4 kpc) have migrated out of the fine
  octave, leaving only discreteness there. The N=512 band-1 dead views (4%,
  and 34% under the stricter envelope null) are big/diffuse E+Irr galaxies
  (med r_d 6.2 vs 4.1, med R 21 vs 14).

Where content sits for FULL galaxies (envelope null, N=512): band 1 is the
dominant structure octave (live 66% overall; 89/86/23% by r_d tercile),
band 0 grows with size (1/18/71%), band 2 beyond-envelope detections are rare
(1%) while jitter-null innovation is present in 52% — i.e. sub-kpc content is
real but only visible against density-matched noise.

## 3. Result 2 — the scale-covariance law (deliverable 1b)

Log-log OLS on N=512 views (slope ± se, residual scatter in dex):

| fine scale        | vs r_d              | vs view R_rms       | p5–p95 (kpc)  |
|-------------------|---------------------|---------------------|----------------|
| arm width w_arm   | **1.02±0.02**, 0.144 | 0.88±0.02, 0.157   | 0.78–4.41      |
| arm length        | **1.00±0.01**, 0.046 | 0.87±0.01, 0.078   | 4.8–17.6       |
| disk z-thickness  | **1.01±0.01**, 0.115 | 0.87±0.01, 0.132   | 0.27–1.36      |
| clump RMS         | **0.99±0.02**, 0.083 | 0.86±0.03, 0.105   | 1.86–7.39      |
| gc internal RMS   | **0.03±0.02**, 0.178 | 0.03±0.02, 0.178   | 0.075–0.276    |

The law, stated: **sigma_fine(R) ≈ (0.19–0.22)·R_rms^0.88 for arm width
(equivalently 0.46·r_d), 0.94·r_d for clumps, 0.15·r_d for disk thickness —
unit slope in r_d with 0.05–0.16 dex scatter; gc internals are ABSOLUTE
(0.146 kpc, R²=0.001)**. "Small galaxies have very short arms" is literal:
arm length = 2.29·r_d (p5 = 4.8 kpc) and arm width drops to 0.4–0.9 kpc.

Octave residence of the same semantic structure, by r_d tercile
(octave(band j) = [sigma_j, sigma_{j−1})):

| structure  | tercile      | band-0 octave [4,12.6) | band-1 [1.26,4) | band-2 [0.4,1.26) |
|------------|--------------|------------------------|-----------------|--------------------|
| arm width  | r_d < 3.2    | 0                      | 46%             | **54%**            |
| arm width  | 3.2–5.1      | 0.5%                   | **88%**         | 12%                |
| arm width  | r_d > 5.1    | **25%**                | 75%             | 0.4%               |
| clump RMS  | r_d < 3.2    | 0.7%                   | **99%**         | 0                  |
| clump RMS  | r_d > 5.1    | **93%**                | 7%              | 0                  |

Arm cross-sections traverse ALL THREE octaves across the population; clumps
traverse two. The energy spectrum shows the same migration (band-2 innovation
live 81→24% small→large at N=512). Under the absolute-scale doctrine this is
intended behavior — band j means "structure of absolute size ~sigma_j",
not "arms" — but it has two operational consequences: (i) probes/judging must
not assume a band↔component dictionary; (ii) any readout that wants
component-level invariance needs the size covariate (§4).

## 4. Verdict on the fixed ladder + extent gate (deliverable 2)

**The fixed 3-band ladder is acceptable and should be kept.** Evidence:
(i) COVERAGE — every size-covariant structure lies within the ladder's span
[0.40, 12.6] kpc across the full population (arm width 0.78–4.41, clump
1.9–7.4, z 0.27–1.36, bar ~5.5, bulge 2.3–7.4); the only sub-ladder scale is
the absolute gc internal (0.075–0.28), already delegated to the Poisson prong
by the sub-crossover argument (its size-independence found here reinforces
that: no ladder band could own it without a 4th octave below the noise floor).
(ii) NO STRADDLE — the quarter-decade relative-energy spectrum is smooth and
monotone (N=512 medians 0.56/0.50/0.42/0.36/0.32/0.30 coarse→fine): no sharp
feature sits on a half-decade boundary; and within a galaxy the fine scale is
localized to ~1 octave (per-relation scatter 0.08–0.16 dex << 0.5 dex octave).
(iii) A DENSER (4–5 band) ladder would not change which content exists — it
would only relabel the migration at 1.3–1.7x slot/decoder cost and make the
already-marginal fine-band capacity gate (31% pass at N=512) worse.

**Scale-covariant bands are NOT recommended.** They would align band index
with component identity, but the cost is exactly the physics readout the
project is built around: band codes would no longer reference a fixed absolute
sigma_j, so cross-galaxy comparability of band-j codes, the Mannheim absolute
readout, and the fixed-sigma anchoring of targets/capacity all break. If a
future arm still wants it, absolute scale must re-enter as data: emit
log-sigma_used per band as a mandatory code feature and keep targets in
absolute units. The cheap alternative that captures ~all the benefit: **append
the already-computed gate variable log(2·R_rms/sigma_j) (and/or log R_rms) as
a conditioning feature to each band's code/scoring path** — downstream heads
can then undo the migration (the residual scatter around the size law is only
0.08–0.16 dex) while every code stays anchored to absolute sigma_j.

**The extent gate stays as THE activation** (composition/base truncation,
`first_active` in the transport spec §3 keeps consuming it unchanged): it
gates RESOLVABILITY — whether the sample spans enough sigma_j widths for a
scale-j decomposition to be defined — which energy cannot measure (coarse-band
energy on small views is dominated by trivially-representable compactness;
§2). Its real failure mode — fine bands ON with nothing to add — is corrected
by weights, not by activation (§5), because under the shipped transport
composition an empty band is structurally free (§6).

## 5. GATE V2 — content-aware and monotone (deliverable 3)

Design rule: **extent decides WHAT EXISTS (activation, composition, base);
content decides WHAT COUNTS (loss weight, scoring, code pressure).** This is
the same split the transport spec already codified for the capacity gate
("the CAP gate gates SCORING only, never the composition — you cannot mask a
middle band out of the cumsum, but you can decline to score it").

1. **Activation (unchanged, monotone)**: act_j = 2·R_rms >= gamma·sigma_j,
   act[:, −1] = True, j_min = first live — byte-identical `band_suffix`,
   contiguous suffix by ladder construction, feeds `first_active`.
2. **Content statistic (new, deterministic)**: per sample and band,
   X_j = E_j / E0_j on the UNIT-weighted LOO KDE at M <= 128 subsampled own
   nodes: E_j from the (sigma_{j−1}, sigma_j) pair; E0_j from ONE
   zero-innovation surrogate draw (uniform node resample + jitter
   sqrt(sigma_{j−1}²−sigma_j²)). Determinism: the surrogate RNG is seeded by a
   hash of the sample's sorted rounded coordinates (or by (galaxy_id, view_id)
   when available) — a pure function of the input, bit-identical train/eval,
   label-free. Cost: 4 M x n kernel matrices per sample (~the cost of one KDE
   target build; measured 39 s for 10k views incl. 12 null draws each on 8 CPU
   threads) — computable in the data loader and cacheable per view.
3. **Soft weights (primary use)**: w_j = clip((X_j − 1)/(kappa − 1), w_floor, 1)
   with kappa = 2, w_floor = 0.1. Apply w_j(b) as a per-sample multiplier
   inside prong-1's per-band reduction (weighted mean over act_j samples), on
   retrieval/scoring weights of band-j codes, and on any code-pressure term
   that ramps in later (VICReg var/cov — do NOT let variance floors inflate
   dead-band codes). w_j never touches the composition, slot counts, Sinkhorn,
   or shapes: ragged batching and compile graphs are unchanged.
4. **Monotonized hard gate (only where a boolean is required)**: raw
   per-octave liveness is NOT suffix-consistent — gating act_j directly on
   X_j >= kappa would break contiguity in 48–74% of views at N>=64
   (1 − P(pattern ∈ {000,001,011,111}) = .74/.73/.48 at N=64/128/512). But
   measured content is COARSE-ANCHORED: live patterns form a contiguous
   PREFIX {0..j_max} in 93.5/99.9/100% of views (N=64/128/512). So define the
   fine-ward cumulative statistic D_j = max_{k>=j} X_k (equivalently the
   task-hinted sum of octave energies at scales <= sigma_j; max is more robust
   to accumulating sub-threshold noise octaves). D_j is non-increasing in j,
   so hard-live_j = [D_j >= kappa] is a contiguous PREFIX {0..j_max} BY
   CONSTRUCTION, with j_max = the largest j with X_j >= kappa (fallback
   j_max = j_min if none): interior gaps like the rare 101 pattern get closed
   — if fine content exists, every coarser refinement step is on its path.
   The hard-live set {j_min .. max(j_max, j_min)} = extent suffix ∩ content
   prefix is CONTIGUOUS BY CONSTRUCTION. Use it only for scoring masks/readout
   weighting; the density pyramid always trains the full extent suffix
   (finest target must exist — base + ~identity innovation is free, §6).
5. **Fallbacks and capacity**: finest band always act-live (unchanged;
   36%/6.6%/2.6%/0% of views are fallback-only) and w_j >= w_floor = 0.1 so no
   band is ever gradient-dead (a rare view class with real fine content must
   be able to wake band 2 up). Capacity gates unchanged: kmax = (6,24,48),
   eta-rule as registered; w_j does not modify kmax (an energy-dead live band
   simply leaves its children at ~identity — costless under transport).
6. **Train/eval determinism summary**: all inputs to act_j, X_j, w_j are pure
   functions of (pos, mass) with hash-seeded surrogates; no labels, no
   learned state, no EMA; identical at train and eval by construction.

## 6. Decoder-side interaction (deliverable 4)

Question: a band that is extent-live but energy-dead learns ~identity
innovation — failure or exactly right? **Exactly right, and under the shipped
transport composition it is the INIT STATE.** Argument from the loss:

* The zero-innovation cost is the octave energy itself: predicting
  C_j = C_{j−1} costs E_j in `density_l2_rel` (medians at N=512, unit field:
  0.86/0.75/0.66 for b0/1/2; KL behaves the same to 2nd order per its
  docstring). This floor looks large — but for an energy-dead view the excess
  over the zero-innovation NULL is by definition ~1x: the entire residual is
  the sampling texture of the coarser field (at sigma_2 = 0.40, n_eff ~ 4 at
  N=512). A K<=48-Gaussian smooth mixture cannot represent per-point spikes;
  the residual field is spatially white, so its gradient through the smooth
  children basis averages to ~0. SGD therefore converges to the smooth
  conditional mean = ~zero innovation. The floor is IRREDUCIBLE, not unlearned.
* Transport makes this structural rather than emergent: raw-zero heads give
  C_j ≡ C_{j−1} exactly (spec T14 identity containment), children of the
  detached prefix "grow from zero" only where a coherent gradient exists, and
  prong 3 (semigroup residual) actively PENALIZES coarse-visible transport —
  i.e. the composition PREFERS identity on dead octaves. Zero innovation is
  free in parameters, free in mass (fractions re-normalize), and cannot
  corrupt the base (prefix detached; loss-topological purity).
* What is NOT free, and why Gate V2 weights still matter: (i) the dead band's
  per-view loss floor E_j is a CONSTANT that varies 0.3–0.9 across views —
  cross-view/band comparisons (run bars, judging, curriculum) should subtract
  or log it (recommend logging per-view E_j from the loader as the floor);
  (ii) dead-band slot CODES still exist and enter retrieval/scoring — without
  w_j they carry envelope/noise content that pollutes scale-j similarity
  (the leakage axis of the shared benchmark); (iii) if VICReg floors ramp in,
  they would push variance INTO dead codes — gate them by w_j.
* Risk if one instead HARD-dropped dead bands from the loss: the 19–52% of
  N=512 views with real band-2 content live on the same shared heads; hard
  drops shrink their effective batch and (worse) bias it toward small
  galaxies. Soft w_floor = 0.1 keeps the identity attractor supervised at low
  cost while concentrating gradient where content exists.

## 7. Limitations

* kappa is a chosen operating point; live fractions move with it (band-2
  N=512: 77%/52%/12% at kappa=1.5/2/3) but the size trend, quadrant structure,
  and prefix property are stable across 1.5–3.
* The jitter null bleeds structure of the top ~half-octave above sigma_{j−1}
  into E0 (conservative: real X understated); the envelope null over-counts
  shot noise at fine bands (also conservative). Both nulls agree on the
  qualitative map; numbers quoted per-null.
* LOO node-KDE differs from the trainer's query-grid targets (queries can land
  in voids); E_j floors transfer as relative-L2 magnitudes, not exact loss
  values. Mass-weighted floors (the true target field) are higher still
  (0.88–0.94) — the geometry/texture split of §1 is the reason to gate on the
  unit field.
* Stage-B arm width uses GT pitch (measurement of the DATA's law, not blind
  inference); the 0.978 correlation with the generator's closed form validates
  the pipeline, not an estimator a model would have to learn.
* view 1 of each (galaxy, N) pair unused; galaxies 0..2499/0..3999 (bank order
  is random, no selection).

## Files

* `arm5_energy_measure.py`, `arm5_energy.npz`, `arm5_energy_analyze.py`,
  `arm5_energy_summary.json` — octave energies, nulls, confusion tables.
* `arm5_covariance_measure.py`, `arm5_covariance.json`, `arm5_covariance.npz`
  — scale-covariance regressions, octave-migration tables, quantiles.
