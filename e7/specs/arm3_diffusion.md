# ARM 3 — Diffusion / spectral scale filtering for band-read decomposition

**Verdict: CONTENDER — ship as v1 per-band read preprocess** (graph-DoG
"innovation" filtering + diffused-coordinate norms + adjoint-diffused mass
density), concatenated to the shared encoder features each band's slot read
consumes. It is the first scheme in this campaign with a *structural* purity
mechanism: octave off-diagonal leakage drops 45% at matched diagonal capacity,
non-adjacent leakage drops 76%, and global scale becomes readable *only* from
the band-0 read — for ~1 MACE-layer of no-grad sparse matvecs and a ~200-line
diff that touches neither the slot mechanics nor the decoder.

All numbers below are INFORMATION-AVAILABILITY probes: random-init /
constructed features, linear read-outs. They measure what content a band read
can see by construction and receptive field, not learned quality.

Scripts/raw results in this directory: `arm3_probe.py`, `arm3_markov.py`,
`arm3_results.json`, `arm3_markov.json`, log `arm3_full.log`.

---

## 1. Theory

### 1.1 Graph diffusion vs Gaussian smoothing in R^3

Euclidean smoothing `G_sigma * f` is geometry-blind: it averages across the
inter-arm void and across the disk/halo interface as readily as along an arm.
A lazy random walk `P = 1/2 I + 1/2 D^-1 W` on the kNN graph of the *sampled
points* converges (Coifman–Lafon) to diffusion along the data support with a
`2∇log p·∇` drift toward high density: mass and features propagate *along*
filaments and stay *inside* clusters. On this domain that difference is
signal, measured directly in the benchmark:

- gc/clump clusters are near-invariant sets of the walk (internal spacing
  ~0.1–0.5 vs inter-cluster separation ~10): diffused features stay
  cluster-local, and same-cluster pair AUC **improves over the deep encoder**
  (0.997 vs 0.984 at N=512; 0.813 vs 0.649 at N=64).
- the kNN walk is density-adaptive (edges are short where sampling is dense)
  — simultaneously the mechanism's main calibration risk (§5.1).

**Calibration derivation** (the "K ~ (sigma/d_NN)^2 — derive properly" item).
One lazy step displaces a node by an incident edge with prob 1/2, so the
per-step displacement variance is `v_step = alpha * E_j~P(i,·)[d_ij^2]`,
`alpha = 0.5`. Steps compose ~additively (Markov CLT), and a 3-D Gaussian of
bandwidth sigma has `E||dx||^2 = 3 sigma^2`, giving

    K_j = 3 sigma_j^2 / v_step_j .

Two robustness ingredients were *required* in practice (naive `K =
(sigma/d_NN)^2` fails on this data):

1. **Band-kernelized operator.** Raw mean `E[d^2]` on a full galaxy is 25.2
   (halo/gc skirt edges are 10–30 u long) — it collapses K to ~2 and the body
   gets no smoothing. Per band j use `W_ij = exp(-d_ij^2 / 2 sigma_j^2)` on
   the same sparsity: edges longer than the band scale cannot act in that
   band (a 25-u skirt edge must not participate in a 0.4-u octave), while
   relative weights still walk to the nearest neighbors when all edges exceed
   sigma_j. Rows with no in-kernel neighbor become self-loops (stochasticity
   preserved; "nothing within sigma" is honest).
2. **Median (not mean) per-node step variance**, measured per view per band
   from the operator itself. Measured at N=512: `v_step = (1.15, 0.77, 0.26)`
   → `K_p50 = (42, 6, 2)`; at N=64: `v_step = (0.24, 0.21, 0.14)` →
   `K_p50 = (202, 23, 3)` (band 0 hits the 512-step cap at p90 — see §5.2 for
   the closed-form stationary shortcut). This per-graph calibration IS the
   degree/NN-spacing normalization the arm brief asked for: the same formula
   spans N=8..512 and the 1.7-dex R_rms range with no per-N constants.

### 1.2 Equivariance status: exact, by construction

- `P_j` is built from pairwise distances and the kNN rule — both
  E(3)-invariant and permutation-covariant. Diffusion of invariant channels
  is invariant. **No learned component is involved; there is nothing to
  break.**
- Pseudoscalars: `P_j` is parity-even, so diffused 0o channels remain
  correctly sign-flipping (linear averaging, no norm — the norm-exempt
  contract survives).
- **Diffused coordinates** give band-limited relative geometry without
  touching the frame contract: `xbar_j = P_j^{K_j} x` is rotation-equivariant
  (P acts on the node index, R on the coordinate index — they commute), and
  `delta_j = x − xbar_j` is translation-invariant because P is
  row-stochastic (`P1 = 1`). So `delta_j` is a legitimate 1o vector channel
  (co-rotates, like rtn), and `||delta_j||`, `delta_j·delta_j'` are legal 0e
  invariants. Rule: **never feed raw xbar into 0e channels; feed norms/dots
  into h and delta_j itself only into the node_vec (1o) stack.** The
  benchmark's `+geo` channels use only the norms.

### 1.3 Markov stability on real galaxy graphs (16 full views, N=512)

Measured the stability `r(K) = tr(H^T diag(pi) P^K H) − sum_c pi_c^2`
(normalized) of ground-truth partitions under the unweighted lazy walk
(`arm3_markov.json`; v_step p50 = 1.22):

| partition                     | K_half (p25/p50/p75) | sigma_eff (u) | r vs shuffle at K=8/32/128 |
|-------------------------------|----------------------|---------------|-----------------------------|
| fine (comp,sub for arm/gc/clump) | 2 / 2 / 3         | ~0.9–1.7      | 5.6x / 10.7x / 17.2x        |
| comp (8-way)                  | 2 / 2 / 3            | ~0.9–1.3      | 5.9x / 11.7x / 18.3x        |
| coarse (halo+gc vs body)      | 2 / 2 / 3            | ~0.9–1.3      | 4.1x / 5.5x / 7.4x          |
| shuffled comp (control)       | 1 / 1 / 1.25         | ~0.5–1.0      | 1x                          |

Two findings: (a) GT structure is strongly visible to diffusion — partitions
hold identity 5–18x longer than the size-matched shuffle, and the advantage
GROWS with K; but (b) **there are no Markov-stability plateaus and K_half is
~2–3 for every granularity**: components are porous, not graph communities
(an arm is an overdensity *inside* the disk; halo interpenetrates
everything). Community scales do NOT land on the component hierarchy.
Consequence for the campaign: the walk-community/Markov-stability *clustering*
thread is a dead end as a band mechanism on this domain; diffusion must be
used as a **filter** (scale-localized energy transport into features), with
soft slot reads on top — which is exactly what this arm benchmarks.

---

## 2. Shared benchmark

**Setup.** 64 views at N=512 (32,768 nodes) and 64 views at N=64 (4,082
nodes); view 0 of 64 seed-0-sampled galaxies from `data/bank_galaxy10k.pt`.
Graph for ALL rows: kNN k=8 union via `galaxy_gen.distance_edges` (the bank
edge rule). Ladder `sigma = (4.0, 1.26, 0.40)`, cutoff 2.0 (from
`galaxy_constants.md`). Probes: 5-fold **GroupKFold by view**, ridge (R^2 on
standardized targets) / logistic (AUC; balanced acc for comp4); scale-floored
z-scoring; classifier trains subsampled to 15k. Pair probes use
`|f_i − f_j|` on up to 40 same + 40 different pairs per view. mean±std over
folds; `--` = <3 valid folds.

**Rows.** `base` = CURRENT scheme: random-init e7 encoder (mace, depth 5,
cuet 2, bounded), final `node_inv(32)⊕pseudo(4)` — the SAME vector feeds
every band's slot read, so its one row is every band's row: baseline
impurity is total by construction. `hop1` = undiffused 25 hop-1 featurizer
channels. `LP_j` = hop1 diffused K_j steps (low-pass at sigma_j). `BP_j` =
octave/innovation: `BP_0 = LP_0`, `BP_j = LP_j − LP_{j−1}` (graph DoG —
encoder-side mirror of the cumulative doctrine). `dens_j` = diffused-density
only (2–3 ch: `log rho_Kj` from the adjoint walk on mass, log-octave ratio,
log deg). `BPgeo_j` = `BP_j ⊕ ||delta_j|| ⊕ ||xbar_j − xbar_{j−1}||`.

**Columns.** B0: halo AUC, log10 R_rms R^2. B1: comp4 balanced acc
(bulge/disk/arm/bar), same-arm pair AUC. B2: gc∪clump AUC, same-cluster pair
AUC. Octave energy: per-node LOO mass-KDE innovations, `oct0 = log rho_4.0`,
`oct_j = log rho_sigma_j − log rho_sigma_{j−1}`, R^2.

### N=512 (primary; comp counts: bulge 10566, disk 9662, arm 5678, bar 1651, halo 2753, gc 944, clump 1450; 3200 arm pairs, 4980 cluster pairs)

| row      | B0_halo | B0_logR | B1_comp4 | B1_armpr | B2_gc | B2_cluspr | oct0 | oct1 | oct2 |
|----------|---------|---------|----------|----------|-------|-----------|------|------|------|
| base(all bands) | .876 | .137 | .412 | .501 | .824 | .984 | .548 | .532 | .679 |
| hop1(all bands) | .870 | .240 | .405 | .504 | .779 | .985 | .555 | .538 | .490 |
| LP_b0    | .731 | .461 | .424 | .531 | .725 | .994 | .329 | .264 | .230 |
| LP_b1    | .813 | .316 | .413 | .524 | .776 | .995 | .545 | .458 | .359 |
| LP_b2    | .856 | .264 | .407 | .520 | .780 | .993 | .563 | .542 | .430 |
| BP_b0    | .731 | .461 | .424 | .531 | .725 | .994 | .329 | .264 | .230 |
| BP_b1    | .795 | −.169 | .327 | .528 | .623 | .954 | .358 | .380 | .207 |
| BP_b2    | .716 | −.159 | .290 | .518 | .566 | .817 | .092 | .348 | .181 |
| dens_b0  | .711 | −.199 | .261 | .508 | .595 | .953 | **.673** | .009 | −.011 |
| dens_b1  | .703 | −.196 | .261 | .513 | .609 | .963 | .677 | .059 | .022 |
| dens_b2  | .711 | −.195 | .274 | .511 | .618 | .873 | .393 | .211 | −.008 |
| BPgeo_b0 | .868 | **.565** | **.450** | .530 | .726 | **.997** | .564 | .352 | .234 |
| BPgeo_b1 | .838 | −.168 | .335 | .527 | .655 | .956 | .448 | **.583** | .215 |
| BPgeo_b2 | .692 | −.133 | .313 | .516 | .686 | .841 | .132 | .539 | **.606** |

(std: AUC/acc ±.01–.03; logR ±.11–.15; octave R^2 ±.02–.11 — full values in
`arm3_results.json`.)

### N=64 (secondary; halo 187, gc 139, clump 253 nodes only; 1040 arm pairs, 400 cluster pairs — B2/halo cells are noisy; oct0 is ~per-view constant since sigma_0 > view extent)

| row      | B0_halo | B0_logR | B1_comp4 | B1_armpr | B2_gc | B2_cluspr | oct0 | oct1 | oct2 |
|----------|---------|---------|----------|----------|-------|-----------|------|------|------|
| base(all) | .793 | .728 | .491 | .544 | .687 | .649 | −.53±.8 | .53±.5 | .38±.6 |
| hop1(all) | .788 | .775 | .452 | .545 | .646 | .646 | −.07 | .57 | .36 |
| LP_b2    | .790 | .723 | .448 | .521 | .704 | .617 | −.39 | .65 | .34 |
| BP_b1    | .540 | −.120 | .275 | .531 | .610 | .767 | −.08 | −.11 | −.18 |
| BP_b2    | .632 | −.068 | .279 | .470 | .552 | .580 | −.05 | .19 | −.21 |
| dens_b0  | .506 | −.146 | .235 | .517 | .619 | .705 | **.847** | −.09 | −.08 |
| BPgeo_b0 | .752 | **.792** | .424 | .505 | .631 | .621 | −4.7±8 | .38 | −.34 |
| BPgeo_b1 | .776 | .228 | .317 | .534 | **.750** | **.813** | −.13 | .50 | −.40 |
| BPgeo_b2 | .736 | .123 | .312 | .473 | .790 | .636 | −.04 | .47 | **.424±.18** |

(abridged; all 14 rows in the JSON. LP_b0/BP_b0 at N=64 have fold std up to
±6 — band 0 is near-stationary there, consistent with band 0 being live on
only 14% of N=64 views.)

### 2.1 Reading the matrix

**Purity (the point of the arm).** Octave-target submatrix, N=512:

- base: diag mean .586, off-diag mean .586 — impurity ratio 1.00 by
  construction (same features per band).
- **BPgeo: diag mean .584, off-diag mean .320 — ratio 0.55.** Same diagonal
  capacity, −45% leakage.
- Non-adjacent leakage (fine read → coarse octave): base .548 → BPgeo .132
  (−76%). Global scale: base smears logR≈.14 into every band; BPgeo confines
  it to band 0 (.565 / −.17 / −.13) *and* quadruples the capacity there.
- Pure BP (ratio 0.84) and dens (0.90) are individually purer but weaker on
  the diagonal; the geometry norms are what restore the diagonal (BP_b2 oct2
  .181 → BPgeo_b2 .606). **The winning bundle is BP ⊕ geo ⊕ dens.**

**Capacity surprises.** The cheapest variant (dens, 2–3 channels) is the best
oct0 reader everywhere (.673 at N=512, .847 at N=64 — vs base .548 / −.53):
the adjoint walk on mass is a better coarse density estimator than anything
the random-init deep encoder produces. BPgeo_b0 is the best comp4 row (.450)
and best cluster-pair row (.997). At N=64 BPgeo_b1/b2 beat the deep encoder
on all B2 targets.

**Honest negatives.** (i) comp4 capacity: base .412 > BP rows (~.29–.34) —
25 constructed channels lose to 36 deep learned-mixture channels; in
production the filter is applied to the *learned* features, so this is a
floor, and the shared features remain in every band's read anyway. (ii)
`B1_arm_pair` ≈ .50 for EVERY scheme including the baseline: same-arm
identity is simply not in local node features at any scale — arm membership
is a global azimuthal-phase property. It needs slot-level / positional
reasoning (the structure trunk), not a better node filter. Any arm's claim to
"arm separability" in this campaign should be checked against this null.
(iii) Residual leakage is adjacent-octave (BPgeo_b2 → oct1 = .539): Gaussian
octaves at ratio 3.16 overlap spectrally — structural for any DoG ladder,
shrinkable only by a tighter ladder, not by a better filter. Halo membership
also stays readable from every band (.69–.87): halo nodes are *locally*
distinctive (spacing stats), a per-node property that no scale filter can or
should erase.

---

## 3. Design: how it lands in the codebase

The scheme is a **per-band preprocess between encoder output and slot read**
— sparse matvecs on the existing edge list, ragged-native, zero change to
slot mechanics or the decoder.

1. **`e7/equivariant_encoder.py`** (~line 436, `forward_ragged`): already
   computes `ei/src/dst/dist` via `radius_edges`; return them in the output
   dict (1 line) so the preprocess reuses the same edges.
2. **NEW `e7/band_diffusion.py`** (~150 lines):
   - `band_weights(dist, sigma_j)` → `w = exp(−d²/2σ_j²)`; per-graph row
     normalization + self-loop completion via segment ops.
   - `band_diffuse(f, src, dst, w, K)`: K lazy steps of
     `index_add_`-scatter matvec (edges are intra-graph → block-diagonal by
     construction; works unchanged on mixed-N ragged micros).
   - per-graph `K_j = clamp(round(3σ_j²/v_step_j), 1, diff_kcap)` with
     `v_step_j` = segment-median of `alpha·Σ_j S_ij d_ij²`; graphs bucketed
     by K (reuse `size_buckets` pattern) or run to bucket-max with per-graph
     snapshot masks. **K→∞ shortcut:** when `K_j > diff_kcap` (small-N
     micros, band 0), substitute the exact stationary limit — the per-graph
     kernel-degree-weighted mean — closed form, free, and more accurate than
     a truncated walk.
   - emits per band: `BP_j` (innovation on invariant channels, coarser term
     **detached**: `BP_j = LP_j − sg(LP_{j−1})`, mirroring the it10 transport
     spec's sg[] prefix boundary), `log rho_j` + log-octave (adjoint walk on
     mass — plumb `rb.mass` through; unit mass fallback), `||delta_j||`,
     `||xbar_j − xbar_{j−1}||`; optionally `delta_j` appended to `node_vec`
     (1o-legal, §1.2).
   - v1 runs the whole preprocess under `torch.no_grad()` on the RAW hop-1
     channels + detached routing features → zero activation memory, no
     backprop through K steps; each band's `project_in` (already per-band in
     `SpatialSlotAttention`) is where learning re-enters.
3. **`e7/model.py`** (band loop that currently feeds every
   `SpatialSlotAttention.forward_ragged` the same `node_inv⊕pseudo`): band j
   gets `cat([shared_feats, band_feats[j]])` (~15 lines).
4. **`e7/slots.py`**: unchanged (content dim grows via config).
5. **`e7/config.py`**: `band_diffusion: "off"|"dens"|"bp"|"bpgeo"` (default
   off — checkpoint-compatible), `diff_alpha=0.5`, `diff_kcap=128`,
   `diff_grad=False`. `sigma_j` = the band's `target_sigma` (physical units;
   under `physical_frame` convert once via `frame_scale`).
6. **Tests**: rotation/translation invariance of band feats; adjoint mass
   conservation (`Σrho_K = Σm` exactly); stationary-shortcut vs 512-step walk
   agreement; per-graph-K bucketing vs loop equivalence; parity flip of
   diffused pseudoscalars.

**Interaction with mixed-N micros and base truncation.** Per-graph v_step
calibration makes band semantics absolute-σ across the N dial with no per-N
constants (§1.1) — the encoder-side analog of the volume gate's absolute
ladder. For samples where band j is not live (`band_suffix`), `BP_j` of a
sub-extent band degenerates toward zero/stationary — consistent, and the
band's loss is gated off anyway; optionally skip computing dead bands' K
steps for cost. Compatibility with `cumulative_spec.md` (read, it10
transport): fully orthogonal in code (decoder vs encoder side) and aligned in
semantics — band j's read carries the [σ_{j−1}, σ_j] innovation content that
`refine()`'s children-of-prefix heads need, and both use the same detached-
prefix rule, so no gradient path lets a fine band relitigate coarse content
from either side. **v2 idea for the "volume gate may be too crude" worry:**
the preprocess yields a free per-sample, per-band *innovation energy*
`E_j = ||BP_j||²` (how far LP_j is from stationary); an energy-based
activation (or energy×volume AND-gate) would deactivate band 1 for small
galaxies whose arms are too short to put energy in that octave — measurable
before committing.

---

## 4. Cost

- Probe scale (CPU, 32 threads): graph + 3-band diffusion + targets for 64
  full views = 3.8 s total (~60 ms/view); the baseline encoder forward alone
  took 26.3 s. The preprocess is ~7x cheaper than one random-init encoder
  pass even unoptimized.
- Training micro (~35k nodes, E≈420k directed, C≈32 channels, K_p50 =
  42/6/2 at N=512): ~50 sparse matvecs ≈ 1.3 GFLOP ≈ milliseconds on GPU;
  small-N micros hit the K cap → stationary shortcut (free). Well inside the
  it10 budget (whose decoder change alone is 3.8x prong-1 cost).
- Memory: two [ΣN, C] fp32 buffers per band ≈ 9 MB at 35k nodes (no-grad v1;
  with `diff_grad=True` retain K sparse steps → use checkpointing every ~8
  steps — v2 only).
- Diff size: 1 new file (~150 lines) + ~30 lines across
  encoder/model/config + ~100 lines tests. Slots and decoder untouched;
  default-off flag keeps old checkpoints strict-loading.

## 5. Risks

1. **Density-adaptive walk speed (main risk).** The kNN graph is an adaptive-
   bandwidth kernel: physical diffusion speed varies within a view. Per-band
   kernel truncation + per-graph median calibration fix the skirt blowup
   (without them K collapsed 25x — measured), but within-view heterogeneity
   remains: dense cores diffuse slower than the view median, so band-0 reads
   under-smooth cores — visible as the residual BPgeo_b0→oct2 leak (.234).
   Mitigation if it matters at training: per-node K via 2–3 dyadic snapshots
   and per-node interpolation weights; or accept (leakage already ≪ baseline).
2. **Graph-rule dependence.** Production edges are radius cutoff 2.0, which
   leaves 18.7% of N=512 nodes isolated (galaxy_constants §5) — isolated
   nodes get self-loop diffusion = dead band features. The kNN k=3 union
   fallback recommended there becomes **mandatory** for this arm. The
   benchmark ran on kNN-8 union (the bank rule) for cross-arm comparability;
   re-check v_step stats once the production edge rule is frozen (radius
   graphs have 5x degree spread — the median calibration absorbs it, but
   verify).
3. **Oversmoothing / stationarity at small N.** Band 0 at N≤64 is
   near-stationary (K_p50 202, capped; probe fold-std explodes there). Not a
   correctness problem — band 0 is live on only 14% of N=64 views and the
   stationary limit ("view mean") is the honest content — but never *train*
   band-0 reads on features from a capped, half-converged walk: use the
   stationary shortcut, which is exact.
4. **Adjacent-octave spectral overlap is structural** (.5 R² between
   neighboring octaves at ladder ratio 3.16). Do not promise per-band
   orthogonality; the purity claim is against non-adjacent and global leakage.
5. **Oscillation/bipartite artifacts** — killed by laziness alpha=0.5 (keep).
6. **Random-init caveat.** The baseline column would improve with training;
   but the baseline has NO structural scale mechanism — its purity cannot
   exceed what loss pressure buys, which is the thing the user flagged as
   unguaranteed. This arm's purity is architectural and survives training by
   construction (no-grad preprocess).

## 6. Recommendation

v1: `band_diffusion="bpgeo"` + the `dens` channels (they are 3 floats/band
and the single best coarse-energy reader measured). Keep shared deep features
in every band's read (capacity), let the per-band `project_in` learn the mix.
v2: `delta_j` vectors into `node_vec` for the MACE layers; innovation-energy
activation gate; per-node K interpolation if core leakage shows up in trained
probes.
