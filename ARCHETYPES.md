# ARCHETYPES.md — hidden laws, dark energies, and the memory→physics curriculum

> **STATUS (2026-07-03).** Sections 1–5 document the full 5-tier program.
> The ACTIVE line of work (see "ACTIVE PROGRAM" below) has pivoted to the
> galactic scale and up:
> dark energy as a discrete class-table pair force on a fixed galaxy
> catalog, volume-snapshot sampling, a classical inverse-fit baseline, and
> the kNN/FoF graph construction. **Next step: the GNN.**

This is the design doc for the DarkStar program:

  (a) compress cosmological point clouds with a graph autoencoder into
      latents that store meaningful geometry,
  (b) inject prescribed "hidden laws" — alternative forces / dark energies —
      into the synthetic data,
  (c) invert: read the hidden law back out of the latents. If the latent
      space cleanly separates and regresses the injected physics on
      synthetic universes, the same probe applied to real survey data is a
      dark-energy inference machine.

Code: `dark_energy.py` (tier-4 archetypes), `hidden_laws.py` (tiers 0–3),
`viz_dark_energy.py` + `viz_hidden_laws.py` (plotly, → `figs_de/*.html`).
Everything composes with the existing `astro_synth.py` / `hierarchy.py`
pipeline (same `Sample` schema; slot budgets, edges, and masks work
unchanged on archetype data).

## 1. Two axes: SCALE × LAW

Data lives on a grid. One axis is the existing 5-tier scale ladder (already
built, physics-validated in `scaling_report.txt` [A]). The new axis is the
law: every tier has one *visible* law (real gravity — the shared prior) and
a small set of *hidden* laws (the thing to reconstruct).

| tier | emergent order | visible law (always true) | hidden-law knob | where the imprint lives |
|---|---|---|---|---|
| 0 planetary | orbits around a host | Kepler, momentum conservation | force exponent `F ~ r^-(2+eps)` | v–r slope = −(1+eps)/2 |
| 1 cluster | virialised swarm | virial 2T=\|W\|, equipartition | `G_eff = geff·G` | dispersion ∝ √geff |
| 2 neighborhood | clumps/streams | (kinematic groups) | **NONE — negative control** | nothing (the physics head must stay silent here) |
| 3 galaxy | rotating body: arms, bulge, halo | rotation from enclosed mass | `DARK_HALO` vs `MOND(a0)` vs `BARYONS_ONLY` | rotation-curve *shape* vs visible mass |
| 4 web | galactic laminate: walls & threads | Zel'dovich linear growth | 8 dark-energy archetypes (below) | P(k) shape, env fractions, v/ψ ratio = H₀f |

Design rules that keep this honest and cheap:

* **Positions are never touched by hidden laws in tiers 0–3.** A force law
  in snapshot data *is* a speed–radius relation, so laws are injected as
  exact velocity transforms (zero extra generation cost, no N-body). A
  position-only encoder is blind to every hidden law *by construction* —
  the physics block of the latent must be earned from `vel`. (Same lesson
  the chirality channel already teaches.)
* **Laws are relations, not labels.** No point carries the law; only the
  ensemble kinematics do. Recovery is inference, not lookup.
* **Observational bias is part of the task.** E.g. the cluster virial ratio
  measured on a subsampled, jittered draw is inflated ~(N/k)·(1+σ_jit²/σ²);
  the injected geff survives exactly in ratios. The model must de-bias —
  like a real astronomer.
* **Tier 2 is a deliberate negative control**: a tier with no hidden law,
  where a well-calibrated physics head should output "nothing to see".

## 2. The dark-energy archetypes (tier 4, `dark_energy.py`)

Dark energy enters structure formation in exactly three places, all inside
the Zel'dovich pipeline: the growth history **D(a)** (displacement
amplitude), the growth rate **f = dlnD/dlna** (velocity/displacement ratio
— "fσ₈"), and the force law **μ(k,a) = G_eff/G** (scale- or
environment-dependent growth). Each archetype is a `Cosmology` that
modifies these; the growth ODE is integrated per-k (RK4, vectorised).

| archetype | physics | position signature | velocity signature |
|---|---|---|---|
| `LCDM` | w=−1, GR | baseline | f = Ωm(a)^0.55 ✓ (0.522 measured) |
| `WCDM_QUINT` | w=−0.80 | −6% amplitude | colder, lower f |
| `WCDM_PHANTOM` | w=−1.25 | +5% amplitude | hotter, higher f |
| `FR_GRAV` | μ = 1 + ⅓·k²/(k²+k_c²) | small-scale boost, P(k) tilt | f(k) rises to 0.58 at high k |
| `SCREENED` | same, chameleon-suppressed in overdensities | fifth force **only in voids/walls** | environment-dependent v |
| `COUPLED_DE` | β=0.15: μ = 1+2β², all scales | +18% amplitude, *shape-preserving* | +3% f |
| `CLUSTER_DE` | DE clusters: μ boost at **low** k | large-scale boost (mirror of f(R)) | f(k) falls with k |
| `EDE` | early-time growth suppression | −38% amplitude, standard shape | standard f — **the hard negative** |

**Matched initial conditions**: every archetype realizes the *same*
white-noise field per seed — the difference between two matched webs IS the
force law. This gives paired supervision for free.

**Degeneracy dials** (`norm=`): `"primordial"` keeps early amplitude fixed
(physics shows in morphology *and* kinematics); `"today"` rescales the
final rms displacement to LCDM (amplitude channel destroyed — wCDM/EDE
become invisible to positions; only P(k)-shape and velocities carry
signal). Train on both; the gap between a velocity-fed and position-only
encoder under `"today"` measures how much genuine physics the latents hold.

Environment classification uses a threshold anchored to the matched LCDM
field (a per-realization relative threshold would cancel exactly the
amplitude differences we injected). Result: EDE has 20% voids vs LCDM's
14%; coupled DE grows more nodes — env fractions are physics observables.

## 3. Memory → physics: the N-curriculum (your small-N/large-N point)

The training objective never changes — **noisy recall** (reconstruct the
entity behind the draw) + the existing masks (inpainting). What changes
with N is *which strategy is cheapest*, and that is where physics emerges:

* **N ≈ 8–100 (tiers 0–2)**: the sample *is* a specific neighborhood /
  system. Cheapest code = literal memory: `entity_uid`-keyed identity
  latents (the "object slots" of SCALING.md). Recall = retrieval.
* **N ≈ 10³–10⁵ (tiers 3–4 via `n_override`)**: memorizing points is
  impossible — the same entity returns with fresh tracers every draw. The
  only code that reconstructs *all* draws is the density + the law:
  (profile params, v_c(R), growth amplitude, f). The prior ladder measured
  in `scaling_report.txt` [B] is exactly this argument: physics assumed ⇒
  memory divided (8333 → 300 → 32 numbers at N=100k).
* **The bridge**: the *same entity* served at many N (log-uniform
  N ∈ [32, 20k] on galaxy/web) with the same `entity_uid`. Latents for
  small-N draws must agree with large-N draws of the same entity — recall
  at small N is thereby forced to route through the *compressed physical
  description* rather than point memory. That consistency loss is what
  makes "memory" and "understanding" one representation, and it is what
  lets the decoder **inpaint at any scale**: masks (`hierarchy.py`) ask for
  the hidden points; the tree-structured latent answers from the law +
  geometry, not from stored coordinates.

Representative sampling recipe per batch: mix tiers ~uniformly; within
galaxy/web, sample N log-uniformly; serve each entity at ≥2 different N per
epoch; apply `random_mask` to half the draws; `reflect` augmentation as
already designed.

## 4. Latent design for the graph autoencoder (a) → inversion (c)

On top of the SCALING.md architecture (scale-registered slot tree, field +
object slots), add a factored graph-level readout:

    z = [ z_id | z_geom | z_phys ]

* `z_id` — entity identity: trained by cross-draw retrieval (InfoNCE over
  `entity_uid`). This is the memory block.
* `z_geom` — the realization geometry: which walls/arms/clumps, orientation-
  invariant. Matched-IC pairs (same seed, different archetype) should be
  **close** here.
* `z_phys` — the law block: matched-IC pairs should be **far** here;
  supervised heads regress the injected parameters straight out of `meta`:
  eps, geff, (a0, halo-vs-MOND class), (w0, wa, μ_amp, k_c, β, f_ede) — and
  classify the archetype.

Losses: reconstruction (proper-rotation-aligned chamfer, mirror-sensitive —
already in `hierarchy.py`) + masked inpainting + retrieval on `z_id` +
physics regression/classification on `z_phys` + the cross-N consistency of
§3. The swap test is the key disentanglement probe: decode
(`z_geom` of A, `z_phys` of B) and check the B-law kinematics appear on the
A-geometry.

Evaluation ladder for (c):
1. archetype confusion matrix from `z_phys` (held-out seeds);
2. regression R² on (w0, μ_amp, geff, eps, a0) — *continuous* inversion,
   not just classification;
3. the two designed traps: EDE-vs-amplitude under `norm="today"` (needs
   velocities), SCREENED-vs-FR (needs environment-conditioned features);
4. tier-2 control: physics head variance on the no-law tier ≈ 0;
5. velocity-ablation gap: position-only encoder must drop to chance on
   tiers 0–3 laws and on wCDM under today-norm.

"Solving for dark energy" then means: encode a universe whose law you did
*not* label, and read `z_phys`. Within the archetype family this is
simulation-based inference with an amortized posterior; novel physics
outside the family shows up as out-of-distribution `z_phys` — detectable,
even when not identifiable.

## 5. Cost profile

Everything is numpy + FFTs, snapshot-only, no N-body, no scipy:
one 64³ archetype realization ≈ 2 s; the full 8-archetype matched suite +
all figures ≈ 1 min on CPU; hidden-law injection is O(N) post-processing.
Scaling knobs: `grid=96/128` for sharper webs, `n_override` up to 100k,
more seeds = more entities. GPU is only needed once the GAE trains.

## ACTIVE PROGRAM (2026-07-03) — galactic scale: discrete pair laws, inverse fit, the graph

The working hypothesis evolved across the session (stellar tiers dropped):
dark energy is an unknown PAIR INTERACTION between galaxies, coupled
through a hidden variable, and observable CLASSIFICATIONS are the handle.

**Data (`pair_forge.py`)**
- Fixed catalog of ~3200 galaxies (built once per seed from the LCDM
  Zel'dovich web); properties (mass, spin, BH mass, size, B/T, T-type)
  linked by realistic scaling relations, so every property is a decoy for
  every other (mass–spin corr +0.91).
- `DiscretePairLaw`: the force is a symmetric K×K TABLE over quantile
  classes of a hidden variable H — F = ±G[c_i,c_j]·h(r).  15 numbers at
  K=5.  Third law exact.  The user's example ½(H1−H2)² is
  `example_diff_sq_classes`.  Discretization measurably improves
  recoverability (pair-statistic corr 0.35→0.58 matched).
- Samples are VOLUME SNAPSHOTS (`sample_volume`): all galaxies inside a
  density-adaptive ball (N=60 → r = 7–14 Mpc).  Sparsity is added later
  as masks (latent-stabilization training), never at generation.

**Classification (`galaxy_classes.py`)**
- 9 Hubble classes with Dressler-like env distributions; class-coupled
  webs in proxy (class→force) and fossil (force→class) modes; the
  location-conditioned partial correlation separates them
  (+0.65→+0.81 proxy vs −0.33→−0.10 fossil).

**Classical inverse baseline (`fit_pair_law.py`)**
- Model v = flow-basis + Σ G[c_i,b]·F_i[b]; linear in G given classes →
  closed-form table fit; classes fitted by enumeration over candidate
  partitions.  Designer mode: R²=1.0000, corr(G_fit,G_true)=+1.000, the
  true partition (spin) wins over its best decoy (mass 0.67).  Observer
  mode saturates (~0.33 for all partitions over 0.29 flow-only): the
  measured gap the GNN must close.

**The graph (`knn_analysis.py`)**
- NN-distance distribution: peak 0.60 Mpc, mean 2.15, outlier tail.
- Prune at r_link = 1.5× mean = 3.23 Mpc (iterative, frozen threshold):
  keep 2487/3200.  FoF graph at r_link: mean degree 8.5, 317 components.
- Anchor bridges between components: nearest galaxy pair, dropped if a
  shorter two-hop detour exists (relative-neighborhood rule, contains the
  MST → connectivity guaranteed) or if the segment passes through a third
  component.  Result: 442 bridges, 708 anchors, ONE connected web;
  bridge median 5.1 Mpc.  Intra-component edges and anchor bridges are
  the two edge types for the GNN.

**The model** is the anchored slot autoencoder of the separate
`fractal_autoencoder` repo (`e7/` — equivariant encoder, canonical frame,
Sinkhorn spatial slots, additive density decoder; E7.md there is the
mechanism reference).  Its loader consumes a positions-only bank
`{N: [views, N, 3]}`; `export_e7_bank.py` emits that from the laminate
bank, with vel / props / classes / G tables / law ids shipped alongside
in keys the loader ignores (ready for later phases, no regeneration).

**TRAINING PLAN (hypothetical, geometry-first — 2026-07-03)**

- *Phase 1 — one law, many universes.*  ~1k laminates, ALL under the
  same law (`law_mode="fixed"`), sampled differently (graph-traversal
  views at many N).  Objective: reproduce whatever was sampled,
  accurately, in geometry.  Positions only (3D vectors); no velocities,
  no properties.  Success = reconstruction + same-laminate retrieval.
- *Phase 2 — multiple laws.*  Switch to the seeds×laws grid
  (`law_mode="grid"`): same law across many web seeds (separates law from
  cosmic variance), same seed under many laws (matched ICs).  Question:
  do the latents organize by law at all?  Measured caveat: with global
  geometry statistics the positional law signal is only marginally above
  cosmic variance (matched-IC law distance 9.1 vs 8.7) — the encoder
  must find sharper statistics; `kick_frac` is the loudness dial if a
  louder curriculum is needed.
  *Phase-2 fallback — add PROPERTIES (before any 6D step): the
  classifications are proxies for the dark-energy coupling by
  construction, so feeding per-galaxy properties (mass, spin, ...) makes
  the law readable through class-conditional geometry (which classes sit
  unusually close/far) instead of raw texture — a large tractability gain
  that still needs no velocities.  The bank already ships `props` per
  view; this is a model-input switch, not a data change.
- *Phase 3 — predict the law from latents.*  Freeze the encoder; train a
  probe from a LARGE COLLECTION of latents (many views per laminate) to
  the law (classify law_id / regress the K×K table G).  This is the
  dark-energy inference step; baselines to beat are in fit_pair_law.
- *Fallback — 6D.*  If geometry-only latents cannot separate laws, add
  velocities to the encoder (the law's primary carrier lives in the
  kinematics by construction).  Expected to be substantially harder to
  train — hence last, not first.  Adding per-galaxy properties (3b) is
  the intermediate unlock before full 6D.

Open integration flags for the E7 model on this bank: (i) it currently
consumes positions only — matches Phase 1/2 exactly; (ii) it normalizes
each sample by its own anchor.scale, which erases absolute extent —
DarkStar treats extent as a feature, so either freeze the scale to a
global constant or feed log(scale) back as an invariant feature.

Figures: figs_de/pf_web.html (discrete class recoloring),
pf_kernels.html (table injection/recovery), pf_fit.html (inverse fit),
pf_volumes.html (volume snapshots), knn_analysis.html (graph
construction), pf_props.html (confounding), gc_*.html (Hubble-class
line), de_*.html + hidden_laws.html (tier-4 archetypes & per-tier laws).

## 6. Files & usage

    conda env create -f environment.yml   # or: conda activate darkstar
    python dark_energy.py                 # archetype summary table
    python hidden_laws.py                 # per-tier law recovery checks
    python viz_dark_energy.py             # figs_de/de_{growth,web3d,diffmap,stats}.html
    python viz_hidden_laws.py             # figs_de/hidden_laws.html

    from hidden_laws import sample_with_law, LAW_REGISTRY
    from dark_energy import DarkWeb, ARCHETYPES
    s = sample_with_law(universe, "galaxy", 3, draw=0, law="MOND")
    w = DarkWeb(ARCHETYPES["SCREENED"], seed=7, norm="today").sample(n=8000)
    # s.meta / w.meta carry the law parameters = the regression targets
