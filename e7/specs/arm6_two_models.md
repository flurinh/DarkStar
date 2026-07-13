# Arm 6 — The two-model doctrine: galaxies now, laminates later, one logic

Formalizes "same logic, distinct models" so today's galaxy-model choices do not
foreclose the future galaxy<->laminate splice. Analysis memo; one measurement
script (`arm6_lam_scales.py`, this directory) supplies the laminate-side numbers.

Status of inputs: `galaxy_constants.md` (this dir) used for all galaxy numbers.
`cumulative_spec.md` did NOT exist at write time — compatibility requirements for
the decoder mass mechanism are stated abstractly in section 4 (C6).

---

## 1. Scale-window math: the gap forces a hierarchy, not band-sharing

### 1.1 Measured windows

**Galaxy model** (bank_galaxy10k, units kpc; from galaxy_constants.md, all-20k-view
stats):

| quantity | value (kpc) |
|---|---|
| Poisson crossover (n_eff=1) | 0.10 – 0.20 |
| NN spacing p50 | 0.38 – 0.76 |
| ladder (target sigmas) | **0.40, 1.26, 4.0** (half-decade, ratio 3.16) |
| full-view R_rms p50 / p98 (N=512) | 13.6 / 30.1 |
| halo component R_rms p50 | 33 |
| extreme halo point radius | ~186 (0.19 Mpc) |

Resolved *field* window: sigma in [0.40, 4.0] kpc; representable envelope up to
2R_rms ~ 30–60 kpc; below 0.40 kpc (gc internals at 0.155 kpc) is sub-crossover
and deliberately left to the Poisson-NLL point-process prong. Net support:
**~1.5e-4 to ~0.03 Mpc** (0.06 Mpc at p98 envelope, 0.19 Mpc extreme halo skirt).

**Laminate model** (data_laminates/fixed, units Mpc; measured on 64 cached
laminates + BFS extracts, script `arm6_lam_scales.py`):

| quantity | value (Mpc) |
|---|---|
| galaxies per laminate (n_kept p50) | 2497 |
| NN spacing p50 (p25–p75) | 1.32 (1.19–1.41) |
| FoF r_link p50 | 3.14 |
| full-web R_rms p50 | 36.1 |
| extract R_rms p50 at N=8/64/128/512 | 2.6 / 6.2 / 10.8 / 19.8 |
| n_eff=1 crossover (it7 measurement, ITERATIONS.md) | ~0.5 |

Applying the SAME ladder-derivation rules that produced the galaxy constants
(sigma_fine = 2x worst-case crossover ~ NN spacing; sigma_coarse such that
R_rms ~ 3.4·sigma0; half-decade spacing) gives the laminate domain profile:
**target_sigmas ~ (10, 3.16, 1.0) Mpc** (check: 36.1/10 = 3.6 vs galaxy
13.6/4.0 = 3.4; 1.0 = 2.0x crossover 0.5, = 0.76x NN 1.32 vs galaxy 0.40 =
2x crossover 0.20, ~ NN 0.38). Support: **~0.5 to ~36 Mpc**.

### 1.2 The gap

- **Band-center gap** (the number that decides band-sharing): coarsest galaxy
  band 4.0 kpc = 0.004 Mpc vs finest laminate band 1.0 Mpc ->
  log10(1.0/0.004) = **2.4 dex between adjacent band centers**, versus 0.5 dex
  intra-ladder spacing. A shared ladder would need ~5 additional half-decade
  bands (0.0126, 0.04, 0.126, 0.4 … Mpc) to bridge.
- **Support gap** (is there even content to share?): galaxy envelope ends at
  0.03–0.06 Mpc (0.19 Mpc extreme); laminate structure begins at its crossover
  0.5 Mpc / NN floor 1.3 Mpc -> **~1.0–1.2 dex of support with zero structure**.
  This emptiness is *by construction of the joint generative process*: a
  laminate node IS a point galaxy (pair_forge catalog), and galaxy_gen puts
  nothing beyond the halo cap. The 5 bridge bands would train on vacuum.
- (The campaign brief's "~3 dex" figure corresponds to coarsest-galaxy-sigma vs
  laminate-NN-floor, log10(1320/4.0) = 2.5, or ladder-top to ladder-top; the
  precise statement is the two rows above. Every version of the arithmetic
  yields the same verdict.)

**Ergo: combination is HIERARCHICAL, not band-sharing.** No octave is shared;
weight sharing across the gap is also ruled out *in principle* by the
absolute-scale doctrine (features are deliberately not scale-equivariant — the
physics readout lives at absolute scales, so a kpc feature detector has no
meaning at Mpc). Two models, two weight sets. What crosses the gap is a single
object: the galaxy model's whole-galaxy summary becomes the laminate model's
node feature.

### 1.3 The splice interface: `GalaxySummary`

**Which object in the current architecture is the summary?** Candidates:

- `EncoderOut.moments` (multipoles): GT-derived geometry — exporting it would
  bypass the learned bottleneck. **Rejected** (contract-v2 violation).
- encoder attention centroids / band-0 `SlotSet.centers`: same objection —
  contract v2 (it5) explicitly evicted encoder centers from the decode path.
- band-0 `SlotSet.codes` [B,6,64]: inside the bottleneck, but it is a *set*,
  not a node feature, and band 0 is content-gated OFF on most small views.
- **`GlobalHead`'s attention-pooled vector (geometry_head.py:66) — the summary
  in embryo.** It already pools slot codes per band with a learned query,
  handles dead bands, and is trained to predict global scalars (log N, log PCA
  half-extents). **Chosen: promote this pooled read to a named, exported
  object**, extended to pool across ALL live bands (band embeddings, like
  SlotGeometryHead) so small galaxies (band-2-only) still summarize.

Proposed frozen contract (add to e7/types.py when the splice work starts; the
*shape and transformation law* are what must be pinned now):

```python
@dataclass(frozen=True)
class GalaxySummary:
    z_inv: Tensor      # [B, Dg]  SO(3)-INVARIANT code: attention pool over all
                       #          live bands' slot codes (routing + physical cols)
    chirality: Tensor  # [B, Co]  pooled pseudoscalar channels — sign flips under
                       #          reflection (arm handedness must survive pooling)
    logM: Tensor       # [B]      log10 total mass, ABSOLUTE bank units
    frame: Tensor      # [B,3,3]  CanonicalFrame.R (proper rotation, det=+1,
                       #          world = R @ canonical) — equivariant payload
    conf: Tensor       # [B]      frame confidence — gates orientation-sensitive
                       #          laminate physics when PCA is degenerate
```

Contract terms:
1. **Provenance**: computed ONLY from `SlotPyramidOut` codes (+ the frame
   object). Never from raw positions, GT moments, or encoder centroids. This
   extends contract v2 across the splice: *no geometry outside codes* — the
   only geometry that crosses is pose (`frame`), never content.
2. **Transformation law**: `z_inv`, `logM`, `conf` invariant under world
   rotations of the galaxy; `frame` co-rotates; `chirality` is parity-odd.
   The laminate encoder (itself rotation-equivariant at Mpc scale) consumes
   `z_inv ⊕ chirality ⊕ logM` as scalar node features and may consume `frame`
   as a per-node local frame (l=1/l=2 payload) — v1 splice can drop `frame`
   and be invariant-only.
3. **Sufficiency targets** (what the summary must contain, testable by ridge
   probes): mass_scale (3-dex, the pair law reads masses), extent/r_d,
   morphology/type, log N, spin proxy. In DarkStar terms: the summary must be
   able to stand in for the laminate bank's `props` columns (pair_forge PROPS)
   that source the hidden classes `cls` — that is the future physics probe.
4. **Placement**: in the laminate sample dict (laminates.py docstring: pos,
   vel, props, cls, edges), `GalaxySummary` fields occupy the `props` slot.
   Laminate `pos` stays Mpc; galaxy internal coordinates never leave the
   galaxy model.
5. **Versioning**: `Dg` and the field list are schema-versioned; the laminate
   model trains against a frozen summary schema, not a live checkpoint.

---

## 2. What is SHARED (the logic) vs domain profile (the model)

Existence proof: e7 through it7 ran on the laminate bank (cutoff 6.5 Mpc,
frame_scale 10 Mpc) and from it8+ runs on the galaxy bank with only constant
changes — the architecture already survived one domain swap.

### 2.1 Shared — the LOGIC (identical code paths, identical rules)

- **types.py contract**: keep_mask semantics, fixed shapes + masks, AnchorContext
  computed once, CanonicalFrame proper-rotation convention (det=+1,
  world = R @ canonical), routing/physical channel partition, VICReg exemption
  of physical channels.
- **Band grammar**: fixed ABSOLUTE sigma ladder (coarse->fine, half-decade);
  contiguous-suffix activation `2·R_rms >= gamma·sigma_j` (losses.py
  band_suffix) + finest-band-always-live fallback; CUMULATIVE/INNOVATION
  composition with detached prefix; capacity gate
  `S_b·K >= eta·min(N, (2R/sigma_b)^1.5)`; K(N) ∝ N^(2/3) adaptivity.
- **Decoder FAMILY**: one tiny shared Gaussian-mixture decoder conditioned on
  base_sigma; geometry head (predicted centers); whichever mass mechanism the
  parallel workflow selects (signed-DoG vs transport) — required to be stated
  in sigma-units (see C6).
- **Objective battery**: pyr_kl / pyr_nll / pyr_cons / pyr_mass prongs, the
  theorem battery (T1 mass conservation under smoothing, semigroup glue), the
  gate rules, GlobalHead aux targets.
- **Eval harness**: info matrix, retrieval, alignment, NLL evaluators — already
  domain-agnostic given a bank.
- **Derivation RULES for constants** (shared formulas, not shared values):
  sigma_fine = 2x worst-case Poisson crossover; sigma0 s.t. R_rms ~ 3.4·sigma0;
  region_sigma = 1.9x target_sigma; cutoff ~ 2.6x median NN + kNN(k=3) union;
  frame_scale s.t. canonical full-object R_rms = O(1); decoder
  sigma_floor = sigma_fine/2/frame_scale, sigma_ceil = 2·sigma0/frame_scale.

### 2.2 Domain profile — what must NOT be shared

Two weight sets (no transfer across 2.4 dex under absolute-scale doctrine), and
the following **E7Config fields become the "domain profile"** (everything else
stays logic-level default):

| field | galaxy profile | laminate profile (derived, sec. 1.1) |
|---|---|---|
| bank_path | data/bank_galaxy10k.pt | data_laminates/fixed (via loader) |
| unit (doc only) | kpc | Mpc |
| n_range / ns | (8,64,128,512), N = volume dial | N = BFS galaxy count, full ~2500 |
| cutoff (+ kNN k=3 union) | 2.0 | ~3.2 (~= r_link 3.14, 2.4x NN) |
| band_target_sigma | (4.0, 1.26, 0.40) | (10, 3.16, 1.0) |
| band_region_sigma | (7.6, 2.4, 0.76) | (19, 6.0, 1.9) |
| band_kmax | (6, 24, 48) | recalibrate via capacity gate |
| band_gate_gamma | 2.0 | 2.0 (rule shared; value re-checked) |
| frame_scale | 15.0 | 10.0 (it7 value; re-derive ~ R_rms 36 -> O(1)) |
| sigma_floor / sigma_ceil | derived from ladder | derived from ladder (same formula) |
| nll_eps (void floor) | galaxy void density | cosmic void density |
| n_query, struct_pair_budget etc. | per-domain cost tuning | per-domain cost tuning |

Concrete cheap step now: annotate these fields `# [profile]` in config.py and
keep `galaxy_profile()` / `laminate_profile()` constructors side by side; do
NOT fork the class.

---

## 3. Constraints TODAY: galaxy decisions that would break the splice, and guardrails

**C1 — Unit-mass targets launder the 3-dex absolute mass.** The pyramid target
is unit-mass-per-galaxy (pyr_mass docstring: "every band is a view of the same
unit-mass-per-galaxy field"; target_norm normalizes), so nothing forces codes
to carry total mass — but the laminate pair law reads galaxy masses, and
mass_scale spans 3 dex by design (absolute-mass doctrine, galaxy_gen.py).
*Guardrail (cheap, now)*: add `log10 mass_scale` to the GlobalHead target
vector (4 -> 5 outputs) and add a standing eval probe `summary -> logM` (ridge
R^2). Keep mass in every bank view (already true).

**C2 — The summary must be a named, trained object, not an emergent one.** If
"the galaxy representation" keeps meaning ad-hoc reads (encoder centroids, GT
moments, band-0 codes when live), the splice inherits a GT leak or a gated-off
input. *Guardrail*: promote the GlobalHead pooled vector to `GalaxySummary`
(sec 1.3), pool across ALL live bands, route all global aux losses through it.
Bands being suffix-gated is then harmless: small galaxies summarize from band 2
alone.

**C3 — Orientation and chirality must survive export.** Laminate-scale physics
(spin/tidal alignment; props include log_spin) needs pose and handedness.
Dropping CanonicalFrame at export, or pooling pseudoscalars through an
abs/norm, silently forecloses it. *Guardrail*: `frame` + parity-odd
`chirality` fields in the schema (sec 1.3); pin the one frame convention
(types.py already states it) for BOTH models — nesting demands the conventions
be identical, since the laminate decoder will emit galaxy poses in ITS
canonical frame and hand them down.

**C4 — N-semantics differ; never branch on N.** Galaxy N is a VOLUME dial
(extent fraction of one object); laminate N is a BFS galaxy count and the full
object is ~2500 nodes, not 512. Any logic keyed on raw N (e.g. "N=512 means
full object", fixed pad shapes, O(N^2) trunk budgets) breaks. *Guardrail*: gate
and capacity decisions only via 2·R_rms/sigma and the capacity formula (already
the rule — keep it absolute); treat n_range, pad sizes, struct_pair_budget as
profile fields; forbid new code from reading N as a semantic signal.

**C5 — Register cutoff/ladder RULES, not numbers.** A fixed physical cutoff is
already known to break across banks (config.py T3 warning; it7's 6.5 Mpc vs
galaxy 2.0 kpc). *Guardrail*: the pre-registered rule is "cutoff ~ 2.6x median
NN, kNN(k=3) union fallback, mean-degree cost guard <= ~40"; galaxy_constants
already states it — carry the rule text into the laminate constants derivation
verbatim.

**C6 — Decoder mass mechanism must be dimensionless in sigma-units.** Whichever
wins (signed-DoG vs TRANSPORT split-refinement), its parameters (kernel width
ratios, transport radii, DoG sigma pairs) must be expressed as RATIOS to
base_sigma / ladder steps, never in kpc. The ladder step is 3.16 in both
domains, so a sigma-unit mechanism transfers verbatim; a kpc-unit one dies at
the splice. (`cumulative_spec.md` absent at write time — this is the
compatibility requirement it must satisfy.)

**C7 — Joint-bank readiness.** Today the galaxy bank and laminate bank are
INDEPENDENT generative processes; the splice ultimately needs laminate nodes
that carry galaxy realizations consistent with their props. *Guardrail
(metadata only)*: persist per-view generator params (type, mass_scale, r_d,
arm params) in bank metadata, and keep galaxy_gen's parametrization callable
with given params — then a joint bank is a sampling exercise (draw a galaxy per
laminate node conditioned on props), not a rewrite. Standing probe: summary ->
generator params.

**C8 — Schema stability.** slot_dim / Dg / summary field list get a version
tag; the laminate model consumes a frozen exported bank of summaries (like
export_galaxy_bank.py exports views), never a live galaxy checkpoint.

---

## 4. Physics sanity: the Mannheim decomposition maps to the SPLICE, not to shared bands

physics_gt.md (conformal gravity): the potential of a static source decomposes
as V(r) ~ -beta/r (Newtonian) + gamma·r/2 (linear; TWO of them — a LOCAL one
sourced by the galaxy itself, gamma* ∝ M, and a GLOBAL one sourced by the rest
of the universe = Mach's principle) — kappa·r^2 (negative quadratic from cosmic
inhomogeneities; enforces finite galaxy size).

Mapping onto the two models:

- **Galaxy model = the 1/r regime plus the ONSET of the local linear term.**
  Bands 2/1 (0.40, 1.26 kpc) hold Newtonian-regime structure (bulge, disk,
  arms, bar); band 0 (4.0 kpc) + the halo envelope covers exactly the tens-of-
  kpc outskirts where 1/r flattens into gamma*·r. Physics readout plan: probes
  from `GalaxySummary` and band-0 codes -> (logM, extent, envelope shape) — the
  per-galaxy quantities that fix beta and gamma* (gamma* ∝ M in Mannheim).
- **Laminate model = the global linear + quadratic regimes.** The global
  gamma0 and the -kappa·r^2 term are sourced by the cosmic distribution at
  laminate scales (1–36 Mpc). Physics readout plan: laminate codes -> the
  DiscretePairLaw table / hidden classes `cls` (the existing "predict G from
  latents" probe) as the synthetic stand-in for (gamma0, kappa); a pooled
  whole-laminate code is the natural (gamma0, kappa) carrier.
- **No band maps ACROSS models — only physics COEFFICIENTS cross the splice**,
  in both directions, which is Mach's principle operationalized: upward, each
  galaxy contributes (M, pose) to the web through its summary; downward, the
  laminate context supplies the background-field coefficients (gamma0, kappa
  analogues) that a galaxy-level dynamics head would need as boundary
  conditions. The hierarchical splice of section 1 is therefore not just a
  data-format necessity — it is the shape of the physics.
- **Caveat**: the current galaxy bank is morphological (galaxy_gen.py places
  stars; no rotation curves), so the galaxy-side Mannheim readout is today a
  *capacity* statement (mass/extent/envelope recoverable from latents), not a
  dynamics fit. If rotation-curve readout is ever wanted, that is a data-layer
  addition (velocities in the galaxy bank), not an architecture change — the
  laminate bank already carries vel.

---

## One-paragraph verdict

The two models share the GRAMMAR (absolute-sigma ladders, suffix gating,
innovation composition, one decoder family, the theorem/gate battery, the
constant-derivation rules) and nothing else: weights, ladders (0.40/1.26/4.0
kpc vs 1.0/3.16/10 Mpc), cutoffs, frame_scales are domain profile. The 2.4-dex
band-center gap (1+ dex of it structurally empty) makes the combination
hierarchical: one laminate node = one galaxy, whose feature is a schema-pinned
`GalaxySummary` (invariant pooled code + parity-odd chirality + absolute logM +
canonical frame as the only cross-splice geometry) grown out of today's
GlobalHead. The decisions to lock in now are cheap: add logM to GlobalHead
targets, name and train the pooled summary, never branch on N, keep the
decoder's mass mechanism in sigma-units, and register rules instead of numbers.
