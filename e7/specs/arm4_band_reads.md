# ARM 4 — Band-specific geometric reads (minimal-diff contender)

Verdict: **CONTENDER — ship as v1** (augment mode = pure capacity, tiny diff,
ckpt-strict-compatible) **with the sliced read as the v2 purity dial**. The
probe matrix shows the current single-cutoff scheme leaves +0.16 R² of band-0
octave energy and +0.15 of band-1 on the table, and that read slicing removes
coarse-in-fine / fine-in-coarse leakage down to the intrinsic target-correlation
floor. One design surprise (F2, F3 below) changes the arm as specced: the right
per-band cutoff is **σ_{j−1} (the innovation octave reach), not 1.9·σ_j**, and
the per-band channels must be **resolution-matched (bin width ≥ σ_j)** or the
coarse read structurally leaks fine content.

Scripts/results in this dir: `arm4_probe.py`, `arm4_results.json`,
`arm4_full.log`, `arm4_floor.py`, `arm4_pure0.py`.

## 0. Method (shared benchmark compliance)

- **Sample sizes**: 64 views at N=512 (32,756 nodes) + 64 views at N=64 (4,096
  nodes); view 0 of 64 evenly-spaced galaxies from `data/bank_galaxy10k.pt`
  (types: S/SB/E/S0/Irr all present). Pairs: N=512 — 2,490 arm pairs, 3,840
  cluster pairs; N=64 — 1,290 / 510. 5-fold GroupKFold by view, mean±std.
- **Random-init networks throughout: we probe INFORMATION AVAILABILITY by
  receptive field / construction, not learned quality.** Encoder rows use the
  real `e7.equivariant_encoder.EquivariantEncoder` (ref backend, seeded).
- **Constants**: σ ladder (4.0, 1.26, 0.40) kpc, region σ (7.6, 2.4, 0.76),
  base cutoff 2.0 — all from `galaxy_constants.md` (preferred over the fallback
  ladder).
- **Graph**: shared kNN k=8 union measured on every view; the baseline encoder
  was run BOTH on its native radius-2.0 graph (`BASE-r2.0`, the current scheme
  verbatim) and with edges patched to the shared kNN8-union (`BASE-knn8`) —
  radius vs bank-rule sensitivity is itself reported. Band-read channels are
  hop-1 stats on radius neighborhoods at the band's cutoff (that IS the scheme
  under test; no deep stack runs on them).
- **Targets**: octaves are mass-mode KDE with view mass normalized to 1
  (trainer parity; position-only features can never carry the 3-dex absolute
  mass scale): oct0 = log ρ_{σ0}, oct1 = log ρ_{σ1} − log ρ_{σ0},
  oct2 = log ρ_{σ2} − log ρ_{σ1}. halo/gcclump AUC, comp4 balanced-acc,
  pair tasks AUC on |f_i − f_j|, logR/octaves ridge R².

Feature arms (rows): `BASE-*` = current scheme, final-layer features (node_inv
⊕ pseudo ⊕ |vec|, 40d) for EVERY band — the baseline column; `HOP1-r2.0` =
featurizer only (depth 0); `MC-sliced/j` = hop-1 channels at cutoff
region_σ_j = (7.6, 2.4, 0.76), K=6 bins, 18-19d; `MC-oct/j` = same at cutoff
σ_{j−1} = (8.0, 4.0, 1.26); `MC-pure/j` = K=2 (bin width ≈ σ_j);
`MC-concat` = all three slices, unsliced (55d). Band 0 slices also carry
log1p(raw radius) (coarse geometric channel, absolute-scale doctrine).

## 1. The full (band-read × target) matrix

N=512 (diagonal blocks = capacity, off-diagonal = leakage):

| arm         | halo | logR | oct0 | comp4 | armpair | oct1 | gcclump | clpair | oct2 |
|-------------|------|------|------|-------|---------|------|---------|--------|------|
| BASE-r2.0 (all 3 bands read this) | .880±.021 | .019±.217 | .808±.010 | .413±.034 | .471±.027 | .549±.039 | .903±.061 | .988±.006 | .731±.020 |
| BASE-knn8   | .894 | .077 | .792 | .409 | .478 | .491 | .894 | .989 | .635 |
| HOP1-r2.0   | .868 | −2.82 | .758±.082 | .404 | .503 | .333±.271 | .825 | .988 | .409±.323 |
| MC-sliced/0 | .903 | .128 | **.972±.005** | .479 | .501 | .865 (leak!) | .785 | .992 | .748 (leak) |
| MC-oct/0    | .904 | .137 | **.973** | .481 | .501 | .870 (leak!) | .781 | .991 | .738 |
| MC-pure/0   | .901 | .101 | **.971** | .462 | .499 | .846 (leak) | .778 | .992 | .622 |
| MC-kde/0 (3 feats, §F3) | .813 | −.03 | **.971±.007** | — | — | .548 (=floor) | — | — | .496 (=floor) |
| MC-sliced/1 | .866 | −.03 | .771 | .377 | .510 | .509 | .766 | .928 | .833 (leak) |
| MC-oct/1    | .894 | .016 | .894 | .395 | **.550** | **.703±.024** | .790 | .944 | .841 (leak) |
| MC-sliced/2 | .719 | −.08 | .327 | .331 | .478 | .300 | .731 | .887 | .282 |
| MC-oct/2    | .803 | −.05 | .533 | .349 | .493 | .363 | .744 | .903 | **.592±.020** |
| MC-concat   | .904 | .127 | .973 | **.487** | .490 | .867 | .859 | .988 | **.852±.020** |

N=64 (same layout; the size dial's small end):

| arm         | halo | logR | oct0 | comp4 | armpair | oct1 | gcclump | clpair | oct2 |
|-------------|------|------|------|-------|---------|------|---------|--------|------|
| BASE-r2.0   | .820 | .771 | .361±.724 | .439 | .500 | .704 | .901 | .509 | .709 |
| BASE-knn8   | .835 | .764 | .836±.141 | .436 | .580 | .612 | .829 | .518 | .629 |
| HOP1-r2.0   | .842 | .807 | .348±.733 | .449 | .482 | .709 | .843 | .502 | .644 |
| MC-sliced/0 | .859 | **.949±.010** | **.974±.007** | .352 | .554 | .931 | .437 | .342 | .755 |
| MC-oct/0    | .862 | **.949** | **.974** | .352 | .558 | .932 | .420 | .309 | .749 |
| MC-oct/1    | .838 | .898 | .910 | .327 | .472 | **.863±.041** | .586 | .323 | .808 |
| MC-oct/2    | .804 | .656 | −.19 | .311 | .539 | .661 | .598 | .383 | **.602±.066** |
| MC-concat   | .837 | .946 | .970 | .348 | .493 | .933 | .603 | .320 | .807 |

(Full ±std for every cell in `arm4_results.json`. N=64 gc/clump columns are
noisy — few positives per view; clpair at N=64 is near-chance for everything,
including baseline: gc clusters subsample to ~1 node each at N=64.)

**Intrinsic cross-scale correlation floor** (`arm4_floor.py`, targets predicting
targets, N=512): oct0←oct2 .47, oct0←[oct1,oct2] .50, **oct1←oct0 .02**,
oct2←oct0 .48, oct2←[oct0,oct1] .50, halo←oct2 AUC .84. Any off-diagonal at or
below these numbers is target correlation, not feature impurity.

## 2. Findings

**F1 — Diagnosis confirmed: band 0 has no native geometric channel at its
scale, and pays for it.** The single-cutoff (2.0 kpc) hop-1 shells resolve
~0.25–2 kpc only; coarse content arrives solely via depth-5 propagation.
Consequences in the matrix: oct0 = .808 for the full stack vs .758±.082 for
hop-1 alone (depth adds little and is fold-unstable) vs **.972±.005** for one
native 7.6-kpc read; logR at N=64 .771 vs **.949**; oct0 at N=64 .361±.724
(essentially broken on small views) vs **.974±.007**. Also note the current
featurizer's `rbf_mean` is degree-normalized (shape-only): its only density
carriers are deg/8 and dist stats — the band slices' log-sum channels are
strictly richer density readouts at every scale.

**F2 — The right band cutoff is σ_{j−1}, not 1.9·σ_j (octave-reach rule).**
Innovation targets straddle two scales by construction: oct_j needs ρ(σ_j) AND
ρ(σ_{j−1}). MC-oct (cutoff = σ_{j−1}) beats MC-sliced (cutoff = 1.9σ_j) on the
octave diagonal everywhere: oct1 .703 vs .509, oct2 .592 vs .282 (N=512);
oct2 .602 vs .335 (N=64). This dovetails exactly with `cumulative_spec.md`:
band-j slot codes condition the transport `refine` of the σ_{j−1} prefix —
children need parent-octave contrast, which is precisely what a σ_{j−1}-reach
read carries.

**F3 — Purity does NOT come free with slicing; it comes from
resolution-matching the vocabulary.** Naive K=6 bins at cutoff 7.6 give band 0
a 1.27-kpc-resolution channel → band-0 read predicts oct1 at .865 where the
intrinsic floor is .02 — massive structural fine-leak. K=2 (MC-pure) still
leaks via d_mean/d_std/shape stats (oct1 .846). Restricting band 0 to
**σ_0-smoothed quantities only** (3 features: Gaussian-smoothed log-counts at
σ_0 and 2σ_0 + log radius, `arm4_pure0.py`) keeps full own-scale capacity
(oct0 .971±.007) while dropping fine leakage to the coarse-informed floor:
oct1 .548, oct2 .496 (floors ~.55 / ~.48 once radius is granted). Rule:
**band-j channels = Gaussian-smoothed counts at scales in [σ_j, σ_{j−1}], no
statistic with sub-σ_j resolution** (no fine bins, no d_min/d_mean in coarse
bands).

**F4 — Slicing removes coarse-in-fine leakage far below the shared read.**
Band-2 sliced read: oct0 .327 (baseline read: .808; floor .47 — the sliced
read is PURER than the targets' own correlation), halo .719 vs .880 (floor
.84). Under the it10 composition the harmful leak direction is FINE-IN-COARSE
(base laundered as fine capacity — the spec's §0.1 encoder caveat); coarse-in-
fine is partially benign (children need parent context, F2), so the v2
recommendation is asymmetric: strict fine-exclusion for coarse bands, octave
reach for fine bands.

**F5 — Fine band's native read already exists; sliced-only band 2 loses
cross-scale content.** gcclump: baseline .903 (deep stack helps: hop-1 alone
.825) vs sliced band-2 .731-.744. A gc is a tight triple PLUS coarse emptiness
— membership is a cross-scale predicate. oct2 via sliced band-2 .592 vs
MC-concat .852. So band 2 should keep reading the full shared stack (cutoff
2.0 ≈ 1.6σ_1 IS band 2's octave-reach read); slicing applies to bands 0-1.

**F6 — Same-arm pair separability is near-chance for EVERY invariant node
read** (.47-.58 across all arms and baselines, both N). Arm identity is an
angular/positional notion; two nodes on different arms are locally isometric.
No per-band featurizer fixes this — it needs slot-level geometry (centers,
relative frames) or the structure trunk. Flagged out of scope for this arm.

**F7 — Graph-rule sensitivity is modest at N=512, real at N=64.** BASE-knn8 vs
BASE-r2.0: within ±.03 on most columns at N=512 (radius slightly better on fine
octaves: more edges, deg 29 vs 11); at N=64 the kNN union stabilizes coarse
propagation (oct0 .836±.14 vs .361±.72) — supporting galaxy_constants'
cutoff-2.0 + kNN-union fallback.

## 3. Edge cost (measured on the 64-view samples, directed edges/node)

| cutoff (kpc) | N=512 | N=64 | role |
|--------------|-------|------|------|
| 0.76         | 4.6   | 10.4 | region σ_2 |
| 1.26         | ~12 (interp) | ~20 | **band-2 read (σ_1)** — subset of existing 2.0 list |
| 1.5          | 17.5  | 23.1 | |
| 2.0          | 29.4  | 30.2 | current graph (deep stack stays here) |
| 2.4          | 40.1  | 35.0 | region σ_1 |
| 4.0          | 89.1  | 47.8 | **band-1 read (σ_0)** |
| 6.0          | 152.2 | 54.2 | (the "6 kpc gets DENSE" ask: 5.2× the 2.0-graph) |
| 7.6–8.0      | 199–221 | 56.5 | **band-0 read (2σ_0)**; 221 from galaxy_constants @8.0 |
| kNN8-union   | 10.9  | 10.2 | shared benchmark graph |

Band-0 read at N=512: ~110k directed edges/graph = **6.8× the 2.0-kpc edge
list — but hop-1-only** (2-3 Gaussian weights + counts per edge, no MACE
einsums ≈ 10-20 flops/edge vs O(10³) for a MACE layer edge). Estimated <5-10%
of step time; memory [E,3] fp32 ≈ 1.3 MB/graph. Sparse alternatives if the 2k
debug run disagrees: (a) per-band neighbor cap k=64 with inverse-probability
reweighting of the sums (unbiased density, bounds E at 32k/graph); (b)
σ_2-grid coarsened SOURCE set for band-0/1 sums (evaluate all N targets
against ~N/8 mass-weighted sources: O(N²/8) inside the existing size-bucketed
cdist); (c) reuse arm-3 diffusion features for the coarse scales if that arm
lands. Band-2's read is FREE (distance-mask the existing 2.0 list).

## 4. Design — diff plan

Ships as a config-gated feature; `band_read_cutoffs=None` (default) is
byte-identical to today (mirrors cumulative_spec's ckpt-compat pattern; no
file conflicts with it — the spec touches decoder/train prongs, this touches
featurizer/slots/model-content wiring).

**config.py** (new block, `__post_init__` asserts len == n_bands):
```python
band_read_cutoffs: Optional[Tuple[float,...]] = None  # galaxy: (8.0, 4.0, 1.26) = sigma_{j-1}; None = off
band_read_scales:  int = 2       # smoothed-count kernels per band: sigma_j, 2sigma_j, ... <= cutoff
band_read_vocab:   str = "kde"   # "kde" = sigma_j-smoothed log-counts only (F3 purity); "full" adds shape stats
band_read_mode:    str = "augment"  # v1: append slice to shared content | "sliced": bands 0..nb-2 read
                                    # slice (+8d routing stub); band nb-1 keeps the full shared stack (F5)
band_read_knn_cap: int = 0       # 0 = exact radius; >0 = capped neighbors w/ inverse-prob reweighting
band_scaled_pos:   bool = False  # pos_in_values coords / region_sigma_j (per-band value path)
```

**equivariant_encoder.py** — new method `band_reads_ragged(self, x, batch,
counts, anchor_pos, scale) -> list[[ΣN, d_j]]` after `forward_ragged` (~line
505). Per band j: edge list = `radius_edges(x, batch, counts, c_j)` (band nb−1:
distance-mask the already-built cutoff list — zero extra edges; optional cap
per `band_read_knn_cap`); features = `log1p(Σ_e exp(−d²/2s²))` for s ∈
{σ_j, 2σ_j, ...} (mass-weighting optional later), `log1p(deg_j)`; band 0 adds
`log1p(|x − anchor_pos|)` (raw kpc — absolute-scale doctrine). All 0e
invariants, **no new parameters** → old checkpoints strict-load. Deep stack,
pseudoscalars, physical block untouched. Compute only for gate-live bands
(`band_suffix`) to save the coarse pass on small views.

**slots.py** — `SpatialSlotAttention.__init__(..., extra_dim=0)`:
`project_in = nn.Linear(content_dim + extra_dim + (4 if pos_features else 0),
slot_dim)`; `forward`/`forward_ragged` accept optional `band_extra` appended
before `project_in`. Ckpt compat: load-hook zero-pads old `project_in.weight`
on the new columns (bit-exact legacy behavior at load). `band_scaled_pos`:
append `coords/level.region_sigma` (+ scaled norm) instead of raw coords —
O(1)-bounded inputs at each band's scale for the LayerNorm'd attention
(invisible to linear probes, matters for the nonlinear read; per-band
`content_weight` already exists as a constructor arg — expose per-band tuple).

**model.py** (~line 123-126 and the ragged twin): `extras =
self.encoder.band_reads_ragged(...)`; per band j pass `cat([content,
extras[j]], -1)` (augment) or, for sliced bands, `cat([content[...,
:8], extras[j]], -1)`. ~6 lines.

**Cost table**: params +Σ_j d_j·slot_dim ≈ 3·5·64 ≈ 1k (negligible); edges
per §3; step-time est. +5-10% at N=512 (hop-1 only), −0 at N≤128 band-0-dead
views. Diff size ≈ 120 lines + tests (band-read invariance test: rotate/
reflect input → slices bit-equal; ckpt round-trip test).

## 5. Risks

1. **Edge explosion at coarse cutoffs** (199-221 deg at N=512): bounded by
   hop-1-only cost, and three mitigations measured/specced (§3). Watch the 2k
   debug step-time bar (≤1.1× views).
2. **v1 augment mode adds NO structural purity** — availability equals
   baseline (MC-concat row ≈ BASE row on leakage columns); purity then relies
   on loss pressure + the it10 detach topology. The judge should treat v1 as
   the capacity fix (+.16/+.15 octave diagonal, logR .77→.95 at N=64) and the
   sliced mode as the purity fix (leakage → floor, §F3/F4). If the campaign's
   purity bar is hard, ship `band_read_mode="sliced"` for bands 0-1 from the
   start — its only measured capacity cost is gcclump via band-2 (avoided by
   F5's rule) and comp4 −.02.
3. **Truncation bias**: σ_0-smoothed counts truncated at 2σ_0 lose ~13% of the
   kernel in dense centers — systematic but smooth; acceptable for slot logits,
   revisit if the coarse KDE prong disagrees.
4. **Small-galaxy caution (user's directive)**: volume gating stays as-is; the
   band reads don't change activation. But note comp4/armpair at N=64 get
   WORSE for coarse slices (.35 vs .45 baseline) — small galaxies' arm content
   lives at band-2 scales, consistent with the user's "small galaxies have
   very short arms" worry: the fine band, always live, carries it.
5. **Pair-task blind spot (F6)** is a property of ALL invariant node reads, not
   this arm; needs slot-center geometry (structure trunk / arm-3).

## 6. Equivariance

Unchanged from the current contract: every band-read channel is an E(3)
invariant (distances, smoothed counts, anchor-relative radius magnitude) and
parity-even (0e); pseudoscalar (0o) path untouched; the equivariant MACE core
untouched; `band_scaled_pos` divides frame-relational canonical coords by a
per-band CONSTANT. Rotation/reflection audits should pass bit-exact
(invariance test included in the diff plan).
