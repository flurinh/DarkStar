# RESEARCH_LANDSCAPE.md — where DarkStar sits (2026-07-03)

Consolidated write-up of the research done so far, in five parts:
simulation, NNs in cosmology, real 3D atlases with kinematics, galaxy
properties/classifications, and the synthesis — how our data
representation under E7's losses becomes a force-study instrument.
Companion docs: RESEARCH_trajectories.md (deep-dive details, adversarially
verified), ARCHETYPES.md (the program), figs_de/ (everything visual).

## 1. Simulation

The cost ladder for generating galaxy/DM configurations, verified numbers:

- **Zel'dovich** (in repo): 1 FFT, linear displacement. ~2 s per 75 Mpc
  box. What all current DarkStar snapshots use.
- **PM leapfrog** (in repo, `trajectories.py`): CIC + FFT Poisson +
  kick-drift-kick; nonlinear web, real trajectories, validated against
  the growth ODE. 4.6 s (48³) / 32 s (64³ + injected pair law) per box.
- **COLA** (next rung, not yet needed): integrate the *residual* around
  the LPT trajectory; full N-body clustering to 2% on BAO/RSD scales,
  ~1000× cheaper than N-body, ≥10 steps or halos degrade
  ([L-PICOLA](https://arxiv.org/abs/1506.03737),
  [Tassev+13](https://arxiv.org/abs/1301.0322)). 64³/128 Mpc ≈ 61 CPU-s.
- **Differentiable PM**: [JaxPM](https://github.com/DifferentiableUniverseInitiative/JaxPM)
  (pip, MIT, vmap over universes, ~150-line force routine = easiest fork),
  [pmwd](https://github.com/eelregit/pmwd) (adjoint, low memory),
  [DISCO-DJ](https://github.com/cosmo-sims/DISCO-DJ) (2025 SOTA: nLPT +
  BullFrog, %-level P(k) with 6 steps, GPU-first).
- **The decisive verified negative**: no public code exposes *arbitrary
  pairwise force injection* (FML COLASolver covers only fixed
  modified-gravity families). Our class-table law requires owning the
  integrator — which is why `trajectories.py` exists and why its cost
  (1000 universes ≈ CPU-hours) settles the question.

## 2. NNs in cosmology — what's relevant to us

- **GNNs on galaxy catalogs for parameter inference**:
  [Villanueva-Domingo & Villaescusa-Navarro 2022](https://arxiv.org/abs/2204.13713)
  ([CosmoGraphNet](https://github.com/PabloVD/CosmoGraphNet), PyG) train
  GNNs on CAMELS galaxy catalogs to regress Ωm/σ8 likelihood-free — and
  crucially they ablate input features: (i) positions only,
  (ii) positions + stellar mass/radius/metallicity. **That is exactly our
  Phase-1-vs-Phase-2-fallback axis, already validated in the literature**:
  positions-only GNN inference works for cosmology-level parameters, and
  properties add power. Radius-graph connectivity (their linking length ≈
  our r_link) is the standard construction.
- **Symbolic force extraction from GNN messages**:
  [Cranmer et al. 2020](https://arxiv.org/abs/2006.11287) train GNNs on
  n-body systems with sparsity pressure on messages, then symbolically
  regress the *message function* — recovering Newton's law without prior
  knowledge, and discovering a new analytic formula on a real DM
  simulation. **This is the published blueprint for our Phase 3+**: the
  hidden pair law g(H1,H2)·h(r) IS an edge/message function; a
  message-passing probe trained on our data (or on E7 latents/decoded
  fields) plus symbolic regression is the route from "latents separate
  laws" to "here is the dark-energy *equation*".
- **Field-level simulation-based inference** on galaxy catalogs incl.
  systematics ([arXiv:2310.15234](https://arxiv.org/abs/2310.15234))
  frames our end game: amortized posteriors over law parameters from
  forward simulations — our masks/completeness already mimic their
  systematics tests.
- Adjacent but distinct: emulators (map ICs→outputs, no force semantics),
  COCA (NN-accelerated integration frames, "ML-safe" because real forces
  correct the emulation) — relevant to cheap generation, not inference.

## 3. Real databases — 3D atlases with (partial) trajectories

The blunt physical fact: **real galaxy trajectories are not observable.**
One snapshot in time; per galaxy at best (RA, Dec, distance, line-of-sight
velocity, properties). What exists:

- **[Cosmicflows-4](https://iopscience.iop.org/article/10.3847/1538-4357/ac94d8)**:
  distances + *radial peculiar velocities* for **55,877 galaxies**
  (grouped into 38,065 groups), uniform to ~80 Mpc/h — a real 3D atlas of
  positions AND one velocity component. 3D velocity/density fields are
  *reconstructed* (Wiener filter / forward modeling,
  [Courtois+23](https://www.aanda.org/articles/aa/full_html/2023/02/aa45331-22/aa45331-22.html)).
  Orbit histories (numerical-action reconstructions) are model-dependent
  inferences, not data.
- **Redshift surveys** (SDSS, DESI, 2MRS, 6dF): millions of 3D positions —
  with the caveat that redshift-space positions already *contain*
  velocity information along the line of sight (RSD). This is a feature
  for us: a "positions-only" encoder on redshift-space data secretly sees
  kinematics — worth simulating (add v_los/H to the z-coordinate) before
  any real-data attempt.
- **CAMELS / Quijote** (simulated but public, §1 of
  RESEARCH_trajectories.md): CAMELS = 4,233 small boxes with 34 snapshots
  each — the only place "trajectories" exist at scale, and they're
  synthetic, fixed-gravity.

Implication: velocities in the real universe come as ONE component with
large errors — our 6D fallback should eventually be tested as
"3D + noisy radial component", not clean 6D.

## 4. Properties / classifications of galaxies (real catalogs)

Everything our synthetic `props` vector mimics exists at scale:

- **[Galaxy Zoo](https://www.researchgate.net/publication/227545670)**:
  crowdsourced morphology; GZ1 ~900k galaxies, GZ2 16M classification
  votes over 304k galaxies, GZ DESI extends over the DESI Legacy imaging
  footprint. Morphological T-types at survey scale = our `ttype`/Hubble
  classes.
- **MaNGA (SDSS-IV)**: integral-field spectroscopy → *kinematic*
  morphology, spin proxies (λ_R), bulge/disk decompositions for ~10k
  galaxies; value-added catalogs cross-matched with Galaxy Zoo. = our
  `log_spin`, `btr`.
- **NASA-Sloan Atlas**: homogeneous masses, sizes, photometry for the
  local SDSS volume. = our `log_mass`, `log_size`.
- BH masses (M–σ compilations) sparse but exist. = `log_mbh`.

So the full real-data node feature vector (position ⊕ mass, size, spin,
morphology class) is assemblable today for O(10⁴–10⁵) local galaxies by
cross-matching CF4 × NSA × Galaxy Zoo (× MaNGA where available) — the
same shape as one DarkStar laminate, ~10–30× larger.

## 5. Synthesis — our data representation under E7's losses as a force microscope

What we can represent: **graph** (FoF r_link edges + anchor bridges, two
edge types), **nodes** (positions; later velocities), **properties**
(scaling-relation-correlated observables), **classification** (quantile
classes — which the hidden force actually uses), plus per-sample
ground truth (laminate id, law id, G table, matched-IC pairs). How each
E7 mechanism/loss (E7.md §§A–G) maps onto force study:

1. **Density-pyramid reconstruction (E7 §C/D) = Phase 1.** Coarse band
   captures the laminate envelope, fine band the local galaxy geometry —
   "memorizing local distributions" is literally E7's per-band L2. Our
   contribution: ground-truth partition labels E7 lacks — FoF components,
   web env classes, coupling classes — turning E7's slot-purity gate from
   FPS-proxy into physical evaluation (do slots align with laminate
   pieces?).
2. **JEPA masked prediction (E7 §E) = the mask/stabilization task.**
   E7 masks the fine band and predicts fine slots with an EMA teacher and
   a shared full-cloud anchor — precisely "stabilize latents when we mask
   galaxies". `hierarchy.py` masks (completeness, cones, extinction) are
   the physically-shaped corruptions to use instead of random masking.
3. **Where the force enters the latents: as a violation of
   exchangeability.** Under gravity alone, galaxies of equal mass at a
   location are statistically exchangeable; a class-coupled force makes
   CLASS predict residual geometry (which classes sit unusually
   close/far). In E7 terms: feed properties as node invariants (routing
   channels, §G) and the slot codes must carry class-conditional
   composition to reconstruct class-conditional density — that is where
   z_phys lives. Concretely: decode per-class density (K density channels
   instead of one) — a small decoder change that makes the pair law a
   *reconstruction-relevant* signal rather than an incidental one.
4. **Matched-IC contrast = the disentangling loss.** Same web seed,
   different law (the grid bank): z_geom (coarse slots) should match,
   residual/fine codes should differ; same law, different seed: the law
   readout should match. This factorization is a *data-supplied* loss E7
   doesn't have yet — the seeds×laws grid exists precisely to supply it.
5. **Phase 3 readout**: freeze encoder; pool slot codes over MANY views
   per laminate (the "large collection of latents"); train a small head →
   classify law_id / regress the K×K table G. Baselines to beat are
   already measured (fit_pair_law: observer R²≈0.33 and no partition
   identification; 2-point kernel recovery ceiling ~0.6).
6. **Phase 3+ (the equation, not just the label)**: distill à la Cranmer —
   train a message-passing probe on our graph (edges = FoF/bridges) to
   reproduce E7-decoded residuals or kinematic residuals, put sparsity on
   messages, symbolically regress the message function → recover
   g(H1,H2)·h(r) as an explicit formula. On synthetic data we can verify
   the recovered equation against the injected table exactly.
7. **Trajectories (PM data) upgrade every one of these**: multiple
   snapshots of the same laminate = more views per entity (memory), time
   consistency as a latent regularizer (slots should evolve smoothly),
   and Δx between snapshots as *supervised* velocity — a cheaper path to
   kinematics than raw 6D input.
8. **Real-data path** (the "later"): build the identical graph
   (FoF + bridges) on CF4×NSA×GalaxyZoo positions+properties; apply the
   synthetic-trained encoder; read z_phys. Honest gaps to simulate first:
   redshift-space positions (velocity leakage — actually helps),
   magnitude-limited completeness (our masks), one noisy velocity
   component instead of 6D, and the absence of matched-IC controls in
   reality — which is why the amortized-posterior/SBI framing
   (train on simulations, apply to the one real universe) is the correct
   final protocol.

The one-sentence version: **E7 supplies scale-aware compression with
partition structure; DarkStar supplies graphs with controllable hidden
forces and exact ground truth; the bridge is class-conditional
reconstruction + matched-IC contrast, and the endgame is symbolic
distillation of the recovered interaction.**
