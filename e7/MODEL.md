# E7 model — how the encoder→slots→decoder pipeline works and why

Companion to ARCHITECTURE.md (the bug/tension review) and ITERATIONS.md (the training
log). This file explains the mechanics and the *logic* of each stage as built and
trained on the DarkStar laminate bank. File references are the source of truth.

## 0. One-paragraph summary

E7 compresses a galaxy point cloud (a connected subgraph view of a laminate web, N ∈
{8…512} positions in Mpc) into a handful of **slot latents** — per band, S slots each
carrying a content code (64-d) and an explicit spatial center (3-d) — and reconstructs a
**continuous number-density field** from those latents alone. Reconstruction quality is
therefore a direct measurement of what the latents contain: there is no pathway by which
node-level information can bypass the bottleneck. Discrete galaxies are recovered from
the field by a deterministic readout (density_to_graph), not by the decoder.

    pos [B,N,3] (Mpc, centered)
      → compute_anchor            centroid + RMS scale, computed ONCE on the full cloud
      → EquivariantEncoder        per-node invariants (0e) ⊕ pseudoscalars (0o) ⊕ vectors
      → canonical_frame           PCA frame, det=+1, sign-fixed by third moments
      → SpatialSlotAttention ×L   per band: Sinkhorn-balanced spatial k-means → SlotSet
      → AdditiveDensityDecoder    slot codes → K Gaussian kernels per slot → ρ̂(q) = Σ
    loss: per-band L2 of the cumulative density prefix vs unit-mean KDE targets

## 1. Anchor & canonical frame (anchor.py, canonical_frame.py)

- **AnchorContext** = weighted centroid [B,3] + radial RMS scale [B], computed once on
  the full cloud and threaded everywhere (the e6 "drift" failure — recomputing the
  anchor on a masked subset — is designed out; a future JEPA caller passes `anchor=`).
- **CanonicalFrame** = eigenvectors of the anchored second moment, restricted to proper
  rotations (det=+1), with axis signs resolved by third moments and an eigengap
  confidence. Reflections are deliberately NOT canonicalized away — handedness is
  preserved (a mirrored input z-flips in canonical coords).
- Everything downstream of the encoder operates in **normalized canonical coordinates**
  `pos_can_n = R⁻¹(pos − anchor)/scale`. This is why the decoder needs no equivariant
  algebra: the rotation has been factored out before it runs. (Trade-off T4: dividing by
  the per-sample scale erases absolute extent — acceptable on the single-scale bank,
  revisit for multi-scale.)

## 2. Encoder (equivariant_encoder.py, irreps_backend.py)

Dense-adjacency feature extractor (O(N²), fine at N ≤ 512): `adj = dist < cutoff` on RAW
positions — the cutoff is in bank units (Mpc) and **must be calibrated per bank**
(preflight_degree.py; 6.5 Mpc here; the shipped 1.0 default kills every local feature on
this data). RBF shells with a cosine envelope soften the boundary for the smooth
features; hard-mask stats (deg, d_mean/min/max) remain discontinuous at the boundary —
the reason the SO(3) audit gates on p99.9 rather than max (a single fp-jitter edge flip
jumps d_mean by ≈ cutoff/deg with no physical meaning).

Outputs per node:
- `node_inv [B,N,32]` — even scalars (0e), split into a **routing** slice (VICReg-
  eligible) and a **physical** slice (magnitudes, exempt from whitening);
- `node_pseudo [B,N,4]` — pseudoscalars (0o) from RBF-shell triple products: sign flips
  under reflection (the chirality carrier on the encoder side);
- `node_vec`, `moments` — vector channels and O(N) multipoles about the anchor.

The **cuet backend** (cuequivariance) accelerates only the 0e→0e routing linears; all
geometry is plain Cartesian torch. It silently falls back to a pure-torch reference
backend (numerically near-equivalent, 1e-8-tested) if unavailable.

**it12 scale-anchored band reads** (flag-gated, defaults = legacy; spec:
e7/specs/encoder_decomposition_spec.md): instead of every band reading the same
final-layer features, band j's slot content becomes `[h at depth band_tap[j]
(−1 = pre-MP routing) ⊕ physical block (bands ≥1 optionally drop the broadcast
|dip|/|quad| columns) ⊕ pseudoscalars ⊕ kde_j ⊕ log(2R_rms/σ_j)]`. The taps make
scale purity STRUCTURAL (band-j gradients cannot reach layers above tap_j; its
codes cannot contain deeper content); `kde_j` (`band_reads_ragged`) is a
parameter-free, resolution-matched Euclidean read — log1p Gaussian counts at
{σ_j, σ_{j−1}} on a σ_{j−1}-cutoff edge list, with the coarse term sg()-detached
(the same innovation boundary as the transport decoder's detached prefix) plus
log1p(deg); band 0 adds the anchor radius, and NO statistic with sub-σ_j
resolution enters bands 0..nb−2. The scale covariate hands downstream heads the
size channel EXPLICITLY (arm 5: structures migrate octaves ∝ r_d) instead of
letting it smuggle through NN-spacing statistics. A config-gated "sliced" mode
(bands 0..nb−2 read kde ⊕ 8-dim routing stub ⊕ covariate only) is the v2
availability-purity dial. All reads are 0e (distances + |x−anchor| only);
info-flow battery: tests/test_band_reads.py (T-E1..T-E9).

## 3. Slots — the bottleneck and the "write" (slots.py)

Per band ℓ (coarse→fine; currently 3 bands, kmax 3/12/24):
- **FPS seeding**: initial centers = farthest-point samples of the canonical coords,
  first seed = farthest-from-centroid (order-independent → permutation-invariant).
- **Adaptive count**: K(N) = clamp(round(kmax·(N/256)^(2/3)), 2, kmax) per sample — the
  "constant fidelity" rule; dead slots are masked by `keep_mask`, never reshaped away.
- **Sinkhorn-balanced assignment** (the anti-collapse core): logits = −|x−μ|²/2σ_ℓ² +
  content affinity; a few Sinkhorn iterations enforce node marginals = 1 and ~equal
  slot masses over LIVE slots. Coverage and bounded overlap are **structural** (produced
  by the transport), not loss terms. Dead slots are re-masked inside every iteration
  (B1). σ_ℓ = the band's region_sigma implements the coarseness rule: few big regions
  coarse, many tight regions fine. Iterations must scale with content-logit magnitude
  (3 stopped converging once codes grew — hence sinkhorn-iters 6 since it2).
- **Codes**: slot content updated by attention-weighted GRU/MLP over node features
  (invariants ⊕ pseudoscalars). Slot content-init noise is train-only (eval is
  deterministic).
- The **SlotSet** (codes, centers, keep_mask, attn) is the entire latent. `attn [B,S,N]`
  is the **write matrix**: which nodes each latent aggregated from.

## 4. Decoder — the "read" (density_decoder.py)

Deliberately tiny so it cannot reconstruct without the latents: per slot, a 1-hidden-
layer trunk on the code emits K kernels — a mean **offset** from the slot center
(scaled 0.3·base_sigma), a lower-triangular Cholesky of the **precision** (anisotropic
ellipsoid, width bounded to [region_sigma/6, 5·region_sigma]), and a non-negative
weight. One decoder is **shared across bands** (self-similar generator; base_sigma sets
the scale). ρ̂_ℓ(q) = Σ_slots Σ_kernels w·exp(−½‖Lᵀ(q−μ)‖²).

**No-leakage contract** (the load-bearing design rule): the decoder's inputs are the
slot bottleneck and base_sigma — never node features, attention, N, or GT positions
(test_decoder_has_no_encoder_sidechannel pins the signature; the historical global-χ
side-channel was removed and its zeroing is asserted). Query points are only the
evaluation canvas: ρ̂ at a point is a function of latents alone. Consequence: the only
way reconstruction can be good is if the latents carry "who I am, where my region is,
what it looks like" — the user's informativeness requirement, enforced structurally.

**Contract v2 (it5, `cfg.predict_centers`)**: the v1 bottleneck included the encoder's
attention centroids — GT-derived geometry with zero learned compression, which (a)
exempted the constellation from the code bottleneck (measured on it4: ridge code→center
R² ≈ 0.1 — codes were position-blind, `slots.py` values carry no coords), (b) made
write/read agreement partially structural (both sides key off the same points), and
(c) at N≲30 the 3·S center floats approach the answer itself. v2 removes centers from
the decode inputs: anchors are ĉ = SlotGeometryHead(codes) — cross-band set attention,
permutation-equivariant, where the inter-latent relationships are LEARNED — and
`cfg.pos_in_values` opens the value-path so codes CAN encode frame-relational geometry
(pos_can is relative to the cloud's own PCA axes; codes stay pose-invariant).
Bootstrap: aux distill ‖ĉ − sg(c_enc)‖² (loss-side GT use, like the KDE targets) + an
α-ramp blending c_enc→ĉ that hits α=1 by end of P1. Acceptance = decode BIT-IDENTICAL
under encoder-center randomization at α=1 (tests/test_predicted_centers.py). Headline
metric: `geo/r2_b{l}` (does the geometry live in the codes) + `geo/pred_err_b{l}`.

The residual risk is **position collapse** (codes empty, anchors carrying everything);
it is measured, not assumed: the usage probes (code-shuffle as a forced derangement,
code-zero, center-jitter) quantify how much the rendered field depends on each part —
under v2 they run against FIXED predicted anchors (perturbing codes through the
perm-equivariant head is vacuous: the (code, ĉ) pairs shuffle together).
The **read matrix** — each slot's density contribution at the GT node positions,
row-normalized — is the decoder-side mirror of `attn`; write/read argmax agreement and
mass CVs are standing diagnostics (viz_alignment).

## 5. Objective (losses.py, train_e7.phase0_step)

Targets: per band, the GT point set convolved with a Gaussian of width target_σ
(0.5 / 0.16 / 0.08), evaluated at ~768 query points (half jittered GT positions —
importance sampling — half uniform bbox fill), **unit-mean normalized per sample** (so
bands are comparable and the cumulative pyramid is well-posed). Band ℓ is scored on the
CUMULATIVE prefix ρ̂_0..ℓ vs target_ℓ with the earlier bands DETACHED (boosting: each
band supplies the positive residual the coarser ones left). Since it2, `--cross-weight`
leaks a small weight of the finest target into band 0's loss so the envelope learns to
leave room in voids (the T2 fix: non-negative fine kernels cannot subtract coarse
overshoot). VICReg variance/covariance floors act on the code ROUTING columns only,
ramped over the first 10 % of the run — floors stabilize, never drive. Everything else
(RankMe, purity, overlap, SO(3)/reflection audits) is a monitor, never a loss.

Phases gate only what is SCORED (band count is fixed): P0 = coarse band only (spatial
competition warms), P1+ = all bands. `--level-mask-prob 0` (it3) scores all bands every
step — the 0.3 default randomly dropped fine-band gradients and made the raw loss line
tri-modal and unreadable.

The physical pyramid also has a capacity-supervision gate
`S_j·K >= η·min(N,(2R/σ_j)^1.5)`. `cap_gate_mode="hard"` is the legacy binary
eligibility rule. The pre-registered it14 A arm uses `"soft"`: under-covered,
content-live bands receive the clipped coverage fraction as their loss weight,
while the coarsest live band remains fully rescued. This changes scoring only;
it never changes slot existence, cumulative composition, or deployment decode.

`density_checkpoint=True` is an execution-only memory control for large
cumulative mixtures. During training it discards the ragged
query-by-kernel render intermediates and recomputes that exact deterministic
operation in backward. It changes neither the mixture, objective, nor gradient;
the it14 launcher enables it identically for every factorial arm. This is
required at the registered mixed-N batch because the `K=2 × S2=192` interaction
otherwise crosses the GPU memory cliff before the structure trunk.

## 6. From field to galaxies (density_to_graph.py — readout, not decoder)

Deterministic, sampling-free: fixed lattice over the bbox → ρ from the analytic mixture
→ greedy max-density seeding with suppression radius 0.75× GT mean NN → fixed-count
LLOYD iterations in float64 on CPU (each particle moves to the ρ-weighted center of mass
of its cell; sub-lattice resolution; CUDA atomics would break determinism) → FoF
(1.5× mean NN) + shortest-link bridging so the decoded graph, like the GT web, is
connected. GT edges are the TRUE induced edges from the pipeline (in-bank `edges` key or
`*_edges.pt` sidecar) — never re-derived by a radius rule (that strands nodes and
misrepresents the connected web). Metrics: symmetric Chamfer, degree/edge-length
histogram L1, pre-bridge component count. Particles are "nodes reading latents": their
read weight for latent s at x is w_s·N(x; μ_s, Σ_s), and each decoded node is colored by
its dominant read in graph_N*.html.

## 7. Verification stack (what "working" means here)

- `pytest e7/tests/` — equivariance (fp64, 1e-8), reflection parity, invariance
  hardening, smoke.
- Mechanical gate (every eval): per-band purity ≥ 0.30 vs FPS regions, so3_p999 < 1e-3,
  reflection flip exact, spread(coarse) > spread(fine).
- Fixed probes (probe.py): per (source ∈ {train, held-out}, N, band) density L2 and
  pooled **R²** on frozen batches/queries/targets → metrics.jsonl → curves.html. R² is
  the human-readable quality number (1 = perfect, 0 = mean-only).
- `eval_checkpoint.py` — cold strict reload, gate re-pass, per-band L2 ≤ 0.5× a random-
  init model on identical batches.
- `eval_retrieval.py` — same-laminate top-1 among 5 000 unseen views (chance 0.08 %),
  bar re-anchored to the model-free ORACLE (eval_retrieval_oracle.py): N=64 carries only
  ~0.5 % of identity (model reaches ~100 % of it), N=512 ~6 % (model at ~60 %).
- `viz_alignment.py` — RMSD tables (canonical + Mpc), 3D GT-vs-kernels overlay,
  write/read N×S heatmaps, usage probes.
- `run_verification.sh <ckpt>` — the whole ladder, including density→graph.

## 8. Open tensions (tracked, deliberate)

- **T1 chirality**: encoder pseudoscalars exist and flip correctly, but no structural
  parity pathway survives into the decode (χ-gate removed as a leak). Descoped for the
  geometry-first program.
- **T4 scale**: per-sample scale normalization erases absolute extent (fine single-
  scale; freeze or feed log-scale when multi-scale matters).
- **Cutoff-boundary discreteness**: hard-mask stats flip under fp jitter → gate on
  p99.9; a soft envelope-weighted degree would remove it at the source (candidate).
- **N=64 retrieval information ceiling** is a property of the data (views share no
  galaxies), not the model — bigger views move it, model changes don't.
