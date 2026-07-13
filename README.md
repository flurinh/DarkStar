# astro_synth — multi-scale synthetic astronomy for E7

Five tiers of point-cloud data in one absolute coordinate system (parsecs),
built for an encoder that must produce **informative, permutation-invariant,
chirality-aware latents** rather than a soft spatial grid.

| tier | name | contents | extent | pts/sample |
|---|---|---|---|---|
| 0 | planetary | host star(s)/BH/NS + planets + debris belts | 0.1–120 AU | 10–45 |
| 1 | cluster | open/globular clusters, mass-segregated, remnants | 5–42 pc | 70–500 |
| 2 | neighborhood | field + clumps + stream + landmark BH/NS + tight binaries | 10–31 pc | 66–500 |
| 3 | galaxy | bulge/disk/arms/bar/halo/GC knots/SMBH | 8–54 kpc | 250–500 |
| 4 | web | Zel'dovich cosmic web: voids/**walls**/**filaments**/nodes | 25–48 Mpc | 150–500 |

"Laminate threads" = tier 4: walls are the laminae, filaments the threads.
Both are explicitly labelled per point via deformation-tensor eigenvalues.

## The memorization contract ("noisy recall")

Every tier separates a **fixed entity** (deterministic from the master seed —
the thing to memorize) from **noisy draws** (what the model sees):

| tier | fixed = memoranda | varies per draw |
|---|---|---|
| planetary | orbital elements (a,e,i,Ω,ω), belt annuli, host identity | orbital **phases**, belt members, jitter, rotation |
| cluster | full member catalog (pos, mass, label), profile, segregation | completeness 0.35–1.0 subsample, jitter, rotation |
| neighborhood | star catalog, clump/stream layout, landmark BH/NS offset | completeness 0.4–1.0 subsample, jitter, rotation |
| galaxy | component weights, Rd/zd, arm count/pitch/**winding χ**, bar, GC knot positions, SMBH mass | fresh tracer draw from the fixed **density**, N, rotation |
| web | the GRF realization (which filaments/walls exist), f_nl | observation window (33–57 Mpc), ρ²-weighted subsample, jitter, rotation |

So "only 500 examples" dissolves into *364 entities × unlimited noisy views*:
epochs over re-drawn views are free (`draw` is just a seed). Small tiers are
literal recall tasks (the same stars reappear); galaxy/web are density-recall
tasks (the same density reappears), which matches a density-field decoder.

## Point schema

Per point: `pos` (parsec, float64, centered on the entity anchor), `vel`
(km/s), `log_mass` (log10 M☉, with 0.04 dex observation noise), `label`
(PLANET 0, STAR 1, BLACK_HOLE 2, NEUTRON_STAR 3, SMBH 4, GALAXY 5, DEBRIS 6),
`env` (web only: VOID 0, WALL 1, FILAMENT 2, NODE 3; −1 elsewhere),
`point_parent` (web only: uid of the tier-3 galaxy entity behind each point,
assigned via the morphology–density relation; −1 elsewhere).

Per sample: `tier`, `entity_uid`, `draw`, `chirality` (±1 spirals, 0 else),
`spin`, `morph`, `meta` (JSON: completeness, window size, parent links, ...).

The hierarchy is closed: planetary hosts are actual neighborhood member
stars; neighborhoods are anchored in parent-galaxy disks; web points link to
galaxy entities. `entity_uid` is the retrieval key for measuring
memorization (same-entity draws should map to nearby codes).

## Why absolute units, and why samples are centered

Scale is carried by coordinate magnitude: a 500-point galaxy and a 30-point
planetary system differ by 10^8 in extent, so extent itself is a feature and
no per-sample normalization should be applied. Samples are still *centered*
on their own anchor because float32 cannot hold both: at 8 kpc from a global
origin, float32 spacing is ~5×10⁻⁴ pc — larger than a planetary orbit. Keep
positions float64 if you ever re-introduce global offsets; the shipped PyG
loader casts to float32 only because samples are centered.

## Chirality: read this before trusting your pseudoscalar channel

A mid-plane-symmetric, purely planar spiral is **achiral** as a 3D point
set: its mirror image equals a 180° rotation about an in-plane axis
(M_y = R_x(180°)∘M_z, and M_z is a symmetry of the disk). Winding sense
alone is view-dependent, not a pseudoscalar. If you train a position-only
encoder on flat spirals, a *correct* pseudoscalar channel will sit at zero —
indistinguishable from a broken one.

The true invariant of a "spiral + climb" object is P = winding · climb.
Here spirals are made honestly chiral twice over:

1. **Geometric**: arms climb helically in z with a *fixed* climb sign, while
   the winding sign is χ ⇒ P_geo = χ, and the mirror image of a χ=+1 galaxy
   is congruent to a χ=−1 galaxy (true enantiomers). Amplitude:
   `Config.helical_amp_kpc` (0.35 kpc default; set 0 to ablate and test that
   your channel goes silent — it should).
2. **Kinematic**: disk velocities with spin s; trailing arms (s = −χ) for
   90% of spirals, leading for 10%. sign(s·χ) is a genuine pseudoscalar even
   for flat disks — but only if your encoder consumes velocities
   equivariantly (rotate `vel` alongside `pos`!).

`sample(..., reflect=True)` (or `--reflect-augment`) mirrors a draw and
flips the reported chirality/spin — labelled parity augmentation for
training/validating the pseudoscalar. Ellipticals/irregulars are achiral
negative controls.

## Files & usage

    python generate_dataset.py --out data --seed 7 \
        --entities 128 64 64 96 12 --draws 8 6 8 10 12 [--reflect-augment]
    python visualize_samples.py --out figs --seed 7 [--small]

Outputs one NPZ per tier (concatenated arrays + `ptr`, PyG-batch style) and
`manifest.json`. Visualization regenerates the identical universe from the
seed — no NPZ needed — and renders ground truth vs draws, the chirality
mirror demo, and a mosaic of samples exactly as the model sees them.

PyTorch Geometric (locally, needs torch + torch_geometric):

```python
from pyg_dataset import npz_to_pyg_list
from torch_geometric.loader import DataLoader
data = npz_to_pyg_list("data/galaxy.npz")      # list[Data]
loader = DataLoader(data, batch_size=16, shuffle=True)
# batch.pos [ΣN,3], batch.label [ΣN], batch.chirality [B], batch.entity_uid [B]
```

Graph-level attrs are size-1 tensors, so PyG batching stacks them to [B].

## What each tier stresses (mapped to the E7 failure modes)

- **Code informativeness / anti-position-collapse**: labels, masses, env
  classes, landmark identities, and per-entity layouts cannot be carried by
  slot positions; same-entity retrieval across draws is the direct probe.
- **Non-uniform density**: Plummer core–halo (4+ decades in n(r)),
  bulge-vs-halo contrast — balanced assignment must break here; watch
  per-slot occupancy.
- **Chirality**: helical arms + trailing/leading kinematics + reflect
  augmentation; ellipticals as parity-even controls.
- **Distinct morphology per scale**: round bulge / flat disk / thin curved
  arms / diffuse halo / knots inside one sample; walls vs filaments at web
  scale.
- **Receptive field / fine bands**: 6×10⁻⁴–3×10⁻² pc binaries inside 20 pc
  samples; 0.05 kpc GC knots inside 50 kpc galaxies.

## Knobs (Config)

`n_max/n_min`, completeness ranges, jitters, `helical_amp_kpc`,
`leading_arm_fraction`, `web_grid/box/bias/subbox`, tracer BH/NS fractions.
Entity counts and draws are CLI arguments; everything reproduces from
`--seed`.

## v3 — hidden laws & dark-energy archetypes (see ARCHETYPES.md)

Per-tier prescribed laws to reconstruct from latents: force exponent
(planetary), G_eff (cluster), dark-halo/MOND/baryons-only (galaxy), and 8
dark-energy archetypes injected into the web tier via growth D(k,a), growth
rate f(k,a), and force law mu(k,a) with matched initial conditions
(`hidden_laws.py`, `dark_energy.py`; plotly figures via
`viz_dark_energy.py` / `viz_hidden_laws.py` → `figs_de/`). Conda env:
`environment.yml` (env name `darkstar`).

## v4 — CURRENT: galactic scale, discrete pair laws, the graph (ARCHETYPES.md §9)

The active line of work drops the stellar tiers and treats dark energy as
an invented PAIRWISE interaction between galaxies, coupled through hidden
variables and QUANTILE CLASSES of observable properties
(`pair_forge.py`: fixed ~3200-galaxy catalog, `DiscretePairLaw` = a
symmetric K×K coupling table, volume snapshots instead of scattered
subsamples).  `fit_pair_law.py` inverts it classically (fit the table +
fit the classes; designer mode R²=1, observer mode saturates — the
measured gap the GNN must close).  `knn_analysis.py` builds the galaxy
graph: FoF linking at r_link = 1.5× mean NN distance, outlier pruning,
and anchor bridges between components (relative-neighborhood +
no-third-component rules) → one connected web.  `laminates.py` builds a
BANK of such universes (disk-cached; `law_mode` fixed / random /
seeds×laws grid) with graph-traversal extraction of connected subgraphs
at any N; `export_e7_bank.py` exports it in the format consumed by the
E7 anchored-slot autoencoder (separate `fractal_autoencoder` repo).

**Training plan (geometry-first):** Phase 1 — one law, ~1k laminates,
reproduce sampled geometry accurately (positions only). Phase 2 —
multiple laws on the seeds×laws grid: do latents organize by law?
(fallback within phase 2: add per-galaxy properties — the classification
is a proxy for the coupling, making the law readable class-conditionally
with still no velocities). Phase 3 — predict the law from a large
collection of latents. Last resort — velocities (6D). Details in
ARCHETYPES.md "ACTIVE PROGRAM".

**E7 program status (2026-07):** Phase 1 is RUNNING against this bank —
the e7/ package trains locally (RTX 5090, conda env `darkstar`).
Iteration log incl. the verified-functional it2 checkpoint, the it3 100k
run and the planned it4 discrete-galaxy decoder: **e7/ITERATIONS.md**.
Architecture & logic explainer (encoder→slots→decoder, no-leakage
contract, objective, density→graph readout, verification stack):
**e7/MODEL.md**. Verification ladder: `bash e7/run_verification.sh <ckpt>`.

## v2 — scaling to 100k+ points (see SCALING.md)

Physics upgrades (BREAKING: velocities changed — regenerate NPZ): barycentric
reflex in planetary systems, exact virialisation of clusters, rotation curves
from enclosed stellar+dark mass (`galaxy_vc`; `M_star`, `f_dm`, `m_smbh` in
galaxy meta as hidden-mass targets), M–σ-like SMBH masses. New modules:
`hierarchy.py` (slot budgets, typed edges, masks, chirality-aware metrics),
`scaling_analysis.py` (→ `scaling_report.txt`), `visualize_scale2.py`
(fig_scaling / fig_100k / fig_masks / fig_edges). `n_override` up to 100k on
galaxy & web tiers.
