# SCALING.md — latents governed by cosmic structure, not point count

This note answers: *how do we scale E7 from 500 to 100k+ points without the
latent count exploding, while the scales stay in relation to each other?*
Everything below is backed by code in this folder (`hierarchy.py`,
`scaling_analysis.py`) and by measured numbers (`scaling_report.txt`).

## 0. The one-paragraph answer

Treat the latent state as a **scale-registered tree of slots** in absolute
units. A slot is allocated only where the data is *surprising relative to
the prediction of its parent scale under an assumed model family* — so the
slot count tracks the amount of **structure**, not the number of tracer
points. Points interact only with the O(k) slots of their local tree path
(encoder O(N·k)), slots interact only along the tree and with same-level
spatial neighbours (O(S·k), never O(S²)), and the decoder answers point
queries against each query's tree path (O(N·k·logN)). Physics enters twice:
as the *prior that makes fine scales conditionally cheap* (that is what
"memory under the assumption of physics" means, quantitatively), and as the
*constraint system that makes masked/dark objects recoverable* (momentum,
virial, enclosed-mass kinematics).

## 1. Measured: the slot-budget law S(N)

`hierarchy.octree_budget` is a physics-agnostic, model-family-explicit
estimator of "how many latents this sample needs": each parent cell carries
an **anisotropic Gaussian** (count, mean, covariance — exactly a slot's
minimal parameterisation) and predicts its 8 children by octant integrals; a
child earns a slot only if its count violates that prediction by >3σ AND
>30% relative. Results (one spiral galaxy entity, one web entity, seed 7):

| N       | galaxy slots | web slots | naive (N/12) |
|---------|-------------:|----------:|-------------:|
| 250     | 2            | —         | 20           |
| 1,000   | 2            | 3 (500)   | 83           |
| 4,000   | 11           | 5         | 333          |
| 16,000  | 72           | 31 (32k)  | 1,333        |
| 64,000  | 216          | —         | 5,333        |
| 100,000 | 300          | 35        | 8,333        |

So **200× more points cost ~30× more slots for the galaxy (28× under
naive at 100k), and the web saturates at ~35 slots** — its walls are free
under planar Gaussians; only the filament/node skeleton pays. Galaxy fine
levels (<1 kpc cells) hold just 42 slots at 100k: once arm width and knots
are resolved, marginal slot cost ≈ 0 ("structure-limited" regime). Your
intuition was exactly right: 20k vs 500 points is *not* 40× the latents —
measured, it is ~6× (11 → ~70), and the ratio keeps falling.

**The prior ladder (galaxy, N=100k)** — each rung of physics assumed
divides the memory:

| assumed model family                          | latents needed |
|-----------------------------------------------|---------------:|
| none (slots ∝ points, global slot attention)  | 8,333          |
| isotropic smooth parent (trilinear)           | 3,494          |
| anisotropic-Gaussian parent                   | **300**        |
| true physics primitives (the generator)       | 32 numbers     |

Two failure modes we hit and fixed are design lessons for the model:
(i) an isotropic parent pays an N^(2/3) **"sheet tax"**, re-coding the disk
plane / cosmic walls at every level — slots must carry orientation
(covariance) to make flat things free; (ii) a *statistical-significance-only*
criterion inflates slots as N grows (shrinking Poisson noise makes ever
smaller smooth deviations "significant") — the allocation rule needs a
**relative-tolerance floor**, i.e. deviations below ~30% are draw noise and
belong in per-point residual codes, not new slots. Known estimator floor:
a true Gaussian blob still costs ~42 slots at 100k (truncated-fit bias) and
a Plummer sphere ~125 (power-law-tail vs Gaussian) — a learned profile
primitive collapses both to O(1).

## 2. The architecture this implies

**Scale registry.** Absolute units are the registry: levels are physical
sizes (the octree halvings here; log-spaced bands in the model). Because
positions are in parsecs, "which scale am I at" is readable from coordinate
magnitude — the encoder can *snap* structures to the ladder rather than
discover scale from context.

**Two slot species.**
- *Field slots* = sufficient statistics of a locally exchangeable population:
  occupancy, mean, covariance, plus a code (profile family, IMF slope,
  dispersion, spin/winding for disks). They describe *how points are
  distributed*, never *which* points.
- *Object slots* = identity-bearing points: hosts, planets, landmark
  BH/NS, the SMBH, binary companions. Sparse by construction; physics tells
  you what is exceptional. (In galaxy draws the BH/NS *tracers* are
  exchangeable population members redrawn every draw — field, not object;
  `hierarchy.slot_budget` implements this tier-aware distinction.)

**Allocation = surprise vs parent.** A child slot exists iff the parent's
smooth prediction fails by the (z, rel_tol) rule above. This is
occupancy-driven and data-dependent: the number of latents *varies per
sample* and is governed by structure at each cosmic scale — your
requirement (a). During training this can be a hard gate (teacher budget
from `octree_budget`) annealed into a learned gating head.

**Conditional residual coding.** Each level encodes only what the parent +
physics prior does not already determine: code_ℓ = f(local points | parent
context). This is *why* sub-linearity is possible: H(fine | coarse, physics)
per point is tiny — a virialised Plummer sphere's 5,000th star adds ~no
information beyond (N, a, σ-profile). The measured ladder is this argument
run on real samples.

**Relations without S².** Slots relate through (1) tree parent–child edges,
(2) same-level kNN among slot anchors (k≈6–8), (3) scale-relative positional
encodings: a child's position expressed in its parent frame, divided by the
parent scale (so "0.3 parent-radii from centre" means the same thing for a
moon and for a satellite galaxy — this is how the scales "put each other
into relation" without global attention). Cross-scale influence flows
through the tree in O(S·k·L).

**Encoder.** Points → leaf slots by local cross-attention within cells
(O(N·k·T)); pool up the tree; sparse slot self-attention along tree+kNN.
Handles N = 8 the same way as N = 100k, cost strictly ∝ N — your
requirement that the encoder work at any N "just at different cost".

**Decoder (the expensive part, tamed).** Decode coarse-to-fine as a density
field: query points (or proposal points emitted per leaf) attend only to
their tree-path slots + same-level neighbours: O(N_q·(L+k)·d). Slot–slot
refinement before decoding is the sparse attention above — latents "refer
to each other" order-free, but through the tree/kNN topology, not densely.
**Balanced assignment / Sinkhorn runs only WITHIN leaf cells** (n ≤ a few
hundred per cell), never globally — this also removes the failure mode
where global balanced OT turns slots into a spatial grid.

Measured compute (d=64, T=3, k=16; `scaling_report.txt` §C): at N=100k,
naive global slot attention needs ~2.1e11 attention FLOPs, the tree needs
~4.6e8 — **~460×** — and the gap widens with N.

**Invariances.** Inputs are centred (translation); encode SO(3)-invariantly
with a pseudoscalar channel; decode up to a proper rotation. The eval
metric ships in `hierarchy.py`: `icp_align_proper` + `chamfer` aligns away
any rotation but *cannot* align away a mirror (Kabsch constrained to
det=+1). Measured on a 4k-point spiral: rotated copy → 0.11× NN spacing,
mirrored copy → 2.15× (19× separation; ∞ at N=500). "Rotation-invariant but
not mirror" is thus a measurable training target, exactly as you specified.
Feed `vel` through the same equivariance machinery — half the physics
signal (reflex, rotation curves, trailing-vs-leading arms) lives there.

## 3. Physics contract (your item 1) — implemented & validated

| invariant | where | validation (seed 7) |
|---|---|---|
| CoM & momentum conservation | planetary systems (host on barycentric orbit) | Σmv / Σm·\|v\| = 8.6e-17 |
| Kepler / vis-viva | planet positions+velocities | a recovered to 1.4% median |
| Virial equilibrium 2T=\|W\| | clusters (exact pairwise W rescale; Plummer σ(r) + equipartition tilt (m/m̄)^-0.25) | 2T/\|W\| = 0.992 ± 0.009 |
| Rotation curve from ENCLOSED mass | galaxies: Hernquist bulge + exp disk + power-law halo + SMBH; explicit M_star, f_dm | median \|v_φ−v_c\|/v_c = 0.11 (= imposed dispersion); v_c(8kpc) = 83–306 km/s |
| M–σ-like SMBH relation | m_smbh = 2e-3·M_bulge·10^N(0,0.25) | 0.21 dex scatter |
| Linear growth | web velocities ∝ Zel'dovich displacement | by construction |
| Morphology–density relation | web point → tier-3 galaxy uid | by construction |

These are precisely the constraints that make "find missing objects"
well-posed: a hidden companion is pinned by the host's reflex (mass ×
separation), hidden dark mass f_dm and the SMBH are pinned by v_c(R) and
σ — both are stored per-sample in `meta` as regression targets.
**Breaking change:** all velocities differ from the first draft; regenerate
any saved NPZ (`python generate_dataset.py --out data --seed 7`).

## 4. Data & scale jump (item 2)

`sample(tier, i, draw, n_override=100000)` works for galaxy and web tiers
(web draws >5k observe the full 75 Mpc box). Entities are unchanged in kind;
the 5-tier nesting (planet→star→neighborhood→galaxy→web) still closes via
uids. 100k-point draws are fresh tracers of the same fixed entity — the
memorisation contract survives the scale jump untouched.

## 5. Visualisation (item 3)

`visualize_scale2.py` → `fig_scaling.png` (S(N) law, per-level allocation,
FLOPs), `fig_100k.png` (100k galaxy & web with slot anchors overlaid),
`fig_masks.png`, `fig_edges.png`. The original per-tier figures regenerate
via `visualize_samples.py`.

## 6. Masks & tasks (item 4)

`hierarchy.py` masks return `MaskedSample(visible, hidden, kind)` — the
hidden record is the supervision:
- `mask_completeness` — magnitude-limit analogue (soft sigmoid in log-mass);
- `mask_cone`, `mask_wedge_extinction` — footprint holes & dust lanes
  (geometric gaps ≠ low density: the model must learn the difference);
- `mask_dark_objects` — BH/NS/planets hidden, dynamical imprint retained;
- `mask_binary_companion` — the astrometric dark-companion task;
- `random_mask` — training-time composer.

Two task heads fall out: **(a) find-missing-objects** — predict positions /
masses / labels of `hidden` from `visible` (physics makes it inference, not
hallucination); **(b) reconstruction** — decode the full input from latents,
scored by proper-rotation-aligned chamfer (mirror-sensitive, §2).
Identifiability check: retrieval@1 across draws = 4/4 over 6 spirals at 8k
points on raw chamfer alone; latent-space retrieval should widen the
1.09–1.27× margins substantially.

## 7. Edges (item 5)

`hierarchy.build_edges(sample)` returns typed edges:
- **parent** (ownership): planet/debris→host + binary pair (planetary);
  mutual-NN pairs <0.05 pc (cluster/neighborhood — the binaries); compact
  objects→SMBH (galaxy). Cross-tier ownership already lives in
  `point_parent`/`meta` uids.
- **local** (`local_edges`): kNN cut at the first gap >0.9 in log-distance —
  edges never jump scale (a planet links to its siblings + host, never to
  the next star; the NN-distance histogram is bimodal and the gap defines
  the scale, see `fig_edges.png`).
- **filament** (`filament_mst`): MST over FILAMENT/NODE-classified points,
  pruned at the 98th length percentile — your "threads" become explicit
  graph structure.

Use them as (i) auxiliary supervision (link prediction on masked edges =
"find missing links"), (ii) sanity probes of slot grouping — not as a
straitjacket on the encoder's own aggregation.

## 8. Trajectories (forward-compatibility)

Everything static today is parameterised for time: planetary systems store
orbital elements (evolution = phase advance 2π·t/P — exact), clusters are
virialised (stable under leapfrog), disks have consistent v_c (differential
rotation well-defined), web velocities are linear-growth (positions scale
with D(t)). A `t` argument to `sample()` is a small patch, and latents that
capture elements/dispersion/v_c are already the right *state* for dynamics.

## 9. Watch-list for training (from the earlier E7 review, restated here)

Band-pass residual targets per level (not cumulative), per-band loss
normalisation, unbalanced OT within leaves, cap the position pathway so
codes must carry content, level-dropout so coarse levels can't free-ride,
and monitor per-slot occupancy on Plummer/bulge samples — the non-uniform
density tiers are where balanced assignment used to collapse into a grid.
