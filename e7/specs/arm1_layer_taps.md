# ARM 1 — Layer-tapped bands (it8.1 idea, evaluated on the galaxy bank)

**Scheme**: band j reads node features from the MP depth whose receptive field
matches sigma_j (fine band <- hop-1/early layers, coarse band <- deep layers),
instead of all bands reading the final layer.

**Verdict (one line)**: CONTENDER as v1 — a ~40-line, zero-parameter,
ckpt-compatible read-rewiring with a measured fine-band capacity gain (+0.12 R^2
fine octave) and a structural gradient-purity guarantee; but it does NOT purify
scale by itself: the physical bypass and the hop-1 global multipoles carry
global-scale content into every band by construction, and the invariant Agg
depth (layers 3-5) contributes nothing measurable at init.

Constants (galaxy_constants.md, this dir): target_sigmas = (4.0, 1.26, 0.40)
kpc, region_sigmas = (7.6, 2.4, 0.76), gamma = 2.0, cutoff = 2.0, graph =
radius(2.0) UNION kNN(k=8) symmetrized. Encoder = current it9.5 stack: hop-1
featurizer -> 2x MACE (equivariant, l<=2 incl 2e tidal) -> 3x _AggLayer
(invariant), encoder_depth = 5, mace_bounded = True, ref backend, CPU only.
No cumulative_spec.md existed in the memo dir at write time; nothing here
depends on the signed-DoG vs transport decision — taps act strictly upstream
of the decoder mass mechanism.

## 1. Receptive-field math for the current stack

A hop = one edge of the radius(2.0)+kNN(8) graph. Measured edge lengths (this
probe, 48 views): p50 = 1.54 / p90 = 3.42 kpc, mean deg 29.2 at N=512; p50 =
1.00 / p90 = 1.86, mean deg 35.9 at N=64. Layer l sees l+1 hops (the hop-1
featurizer is one hop). Ballistic bound = hops x cutoff; typical = hops x p50.

| tap | after            | hops | ballistic | typ N=512 | typ N=64 |
|-----|------------------|------|-----------|-----------|----------|
| R/0 | hop-1 featurizer | 1    | 2.0 kpc   | 1.5       | 1.0      |
| 1   | MACE 1           | 2    | 4.0       | 3.1       | 2.0      |
| 2   | MACE 2           | 3    | 6.0       | 4.6       | 3.0      |
| 3   | Agg 1            | 4    | 8.0       | 6.1       | 4.0      |
| 4   | Agg 2            | 5    | 10.0      | 7.7       | 5.0      |
| 5   | Agg 3 (= final)  | 6    | 12.0      | 9.2       | 6.0      |

Band innovation octaves vs required RF (~gamma.sigma_j up to ~2.sigma_{j-1}):
**band 2** (octave [0.40, 1.26]) needs ~0.8-2.5 kpc -> tap 0 (hop-1 already
over-resolves: 16 RBF shells at 0.125 kpc). **band 1** (octave [1.26, 4.0])
needs ~2.5-8 -> taps 1-2. **band 0** (octave [4.0, R_rms 13.6]) needs >= 8 ->
taps 4-5; node RF never covers a p90 galaxy (R_rms 24) — the gap is closed by
the O(N) global multipoles broadcast into every node's raw features and by
band-0 slot attention pooling globally at region_sigma 7.6.

**Does the hybrid split (cuet_layers=2) align or fight the taps?** It ALIGNS:
the two architecture phase boundaries coincide with the two band boundaries of
the half-decade ladder — featurizer|MACE = band2|band1 (1.26 kpc), MACE|Agg =
band1|band0 (4.0 kpc). Fine band reads pure local geometry; mid band reads the
freshest full-equivariant features (v/t tidal states update exactly at taps
1-2 and freeze after); only the coarse band consumes invariant long-range Agg
summaries. At N=64 all RFs halve, but small views gate OFF coarse bands
(band_suffix), so deep taps go unread exactly where their RF claim fails —
taps and volume-tied activation compose.

## 2. Benchmark protocol (shared)

48 full views (N=512; 24,561 nodes) + 48 N=64 views (3,061 nodes), one view per
galaxy, seed-0 draw from data/bank_galaxy10k.pt (spec asked ~64; 48 fit the CPU
wall-clock after the first full run hit the 10-min task cap — CV std reported).
RANDOM-INIT encoder, 2 seeds: this probes INFORMATION AVAILABILITY by receptive
field/construction, not learned quality. All reads share the identical graph
and identical per-seed encoder weights; only READ DEPTH varies. 5-fold GROUP CV
by view. Ridge (R^2, train-standardized, clipped safe scaling) / logistic (AUC;
macro-F1 for comp4; class-4-way on {bulge,disk,arm,bar}). Feature sets:
FULL tapL = [h_l (24) | physical bypass (8) | pseudo bypass (4)] — what a band
would actually read; tapL_h = h_l alone (isolates depth-carried content);
tapR = the RAW 25-dim hop-1 featurizer input (pre-projection). **BASELINE
(current scheme) = tap5 FULL** — every band reads the final layer. KDE octave
targets on the (4.0, 1.26, 0.40) ladder, mass-normalized per view, self-
excluded, signed-log transformed (heavy clump tails). Pair probes: |f_i-f_j|,
group key (comp, sub) — gc and clump share raw sub indices (bug found and
fixed: naive sub matching false-positives across components).

## 3. RESULTS — (band-read x target-scale) matrix

Values = mean over 5 folds x 2 seeds (+- fold std). Columns: B0 = coarse
targets, B1 = mid, B2 = fine, OCT_j = KDE innovation octave R^2 at sigma_j.

**N=512** (armpairs 3,840; clusterpairs 5,640):

| read   | halo AUC | logR R2 | comp4 F1 | OCT0 4.0 | OCT1 1.26 | OCT2 0.40 | gc/cl AUC | armpair | clustpair |
|--------|----------|---------|----------|----------|-----------|-----------|-----------|---------|-----------|
| tapR   | 0.888    | 0.427   | 0.381    | **0.825**| **0.806** | **0.635** | 0.829     | 0.486   | 0.985     |
| tap0   | 0.881    | 0.347   | 0.351    | 0.631    | 0.603     | -1.42+-3.3| 0.811     | 0.493   | 0.983     |
| tap1   | 0.877    | 0.376   | 0.356    | 0.773    | 0.767     | 0.372     | 0.859     | 0.483   | 0.983     |
| tap2   | 0.888    | 0.381   | 0.375    | 0.783    | 0.792     | 0.520     | 0.854     | 0.497   | 0.980     |
| tap3   | 0.888    | 0.380   | 0.375    | 0.784    | 0.792     | 0.520     | 0.854     | 0.495   | 0.980     |
| tap4   | 0.888    | 0.383   | 0.375    | 0.787    | 0.792     | 0.520     | 0.854     | 0.497   | 0.980     |
| tap5=BL| 0.888    | 0.382   | 0.375    | 0.786    | 0.793     | 0.519     | 0.854     | 0.499   | 0.980     |
| tapR_h | 0.888    | 0.427   | 0.380    | 0.826    | 0.806     | 0.635     | 0.829     | 0.485   | 0.985     |
| tap0_h | 0.881    | -0.38   | 0.330    | 0.39+-.5 | 0.51+-.4  | -0.9+-2.3 | 0.800     | 0.494   | 0.945     |
| tap2_h | 0.885    | 0.108   | 0.312    | 0.753    | 0.749     | 0.532     | 0.853     | 0.496   | 0.883     |
| tap5_h | 0.886    | 0.104   | 0.311    | 0.754    | 0.749     | 0.532     | 0.853     | 0.497   | 0.886     |

**N=64** (armpairs 1,800; clusterpairs 360 — thin, indicative only):

| read   | halo | logR | comp4 | OCT0 | OCT1 | OCT2 | gc/cl | armpair | clustpair |
|--------|------|------|-------|------|------|------|-------|---------|-----------|
| tapR   | 0.876| 0.874| 0.311 | 0.808| **0.970**| **0.932**| 0.809 | 0.563 | 0.649 |
| tap0   | 0.878| 0.836| 0.307 | 0.752| 0.880| -1.19+-4 | 0.782 | 0.487 | 0.583 |
| tap1   | 0.867| 0.810| 0.302 | 0.848| 0.898| 0.730    | 0.817 | 0.531 | 0.703 |
| tap2   | 0.872| 0.864| 0.303 | 0.779| 0.936| 0.895    | 0.806 | 0.567 | 0.614 |
| tap5=BL| 0.871| 0.867| 0.304 | 0.785| 0.940| 0.891    | 0.805 | 0.553 | 0.615 |
| tap5_h | 0.867| 0.811| 0.306 | 0.674| 0.787| 0.823    | 0.809 | 0.552 | 0.549 |

Diagnostics (h-only, N=512): eff-rank tapR 1.7 / tap0 1.4 / tap2 3.7 / tap5 3.6
(of 24-25 dims — random-init probes are severely rank-limited; absolute numbers
are depressed, RELATIVE comparisons are the evidence). Neighbor-cosine: 0.97 at
hop-1 -> 0.62 at taps 2-5 (MACE layers DECORRELATE neighbors — no over-smoothing
at init; the cubic contractions inject high-frequency content).

### What the matrix says

1. **Taps 2-5 are indistinguishable on every target, both regimes.** The
   residual stream passes everything through, and random-init Agg layers are
   near-identity in information terms. The availability plateau is at tap2 (the
   last equivariant layer). Depth 3-5 must EARN its keep in training (it8.2's
   trained info matrices suggest it does for laminates) — at init it is
   read-point-irrelevant.
2. **The baseline (all bands read tap5) is maximally impure by construction**:
   the final layer carries the fine octave (0.52), both coarse octaves (0.79),
   global logR (0.38), halo (0.89) simultaneously — every band's slot content
   sees every scale, confirming the "no structural guarantee" diagnosis.
3. **Fine-octave capacity is HIGHEST at raw hop-1 and is degraded by depth**:
   OCT2 = 0.635 (tapR) vs 0.519 (tap5) at N=512 (+0.12 R^2, +22%), 0.932 vs
   0.891 at N=64. A fine band tapped at hop-1 reads MORE of its own octave
   than the current scheme gives it.
4. **The routing projection at init is a fine-signal shredder**: tap0 (the
   24-dim random lin_in/lin_out bottleneck over the same raw features) scores
   OCT2 = -1.4 +- 3.3 (unstable across seeds/folds) vs tapR 0.635. Trained,
   the projection can recover — but with all-bands-read-final the fine band's
   gradient must fight 5 residual layers to shape it; with a tap it shapes the
   featurizer directly.
5. **Global-scale leakage rides the BYPASS, not depth**: logR at tap5 FULL
   0.382 vs tap5_h 0.104 — the 8 physical channels (raw-kpc d-stats + broadcast
   |dip|/|quad|) carry the global dial into EVERY band regardless of tap. Same
   for coarse octave at hop-1: tapR_h contains the broadcast global moments in
   its 25 raw dims, hence OCT0 0.83 WITHOUT any MP. Layer taps cannot purify
   this channel. NOTE: this leak is partly SANCTIONED — the absolute-scale
   doctrine requires physical scale to travel through the codes; but it is a
   per-band policy decision (see design knob below), not something depth
   tapping addresses.
6. **Depth-carried coarse leak into the fine read is real and removable**:
   h-only OCT0 at tap0_h = 0.39+-0.5 vs tap5_h = 0.75 — tapping the fine band
   at hop-1 removes ~0.36 R^2 of depth-carried coarse content, and drops the
   routing-path logR leak from 0.10 to ~0.
7. **Same-arm pair identity is unavailable at EVERY depth** (AUC 0.48-0.57
   ~ chance): arm membership is not linearly present in local node features at
   any RF — arm-level decomposition must come from slots/decoder structure, not
   the node read. Relevant to the user's short-arm caution: no tap choice
   fixes or breaks this. Cluster pairs (N=512: 0.98 everywhere) are trivially
   separable by locality — not scale-discriminative.

## 4. Design: exact diff plan

**Zero new parameters; slots.py untouched.** Taps are a read-rewiring.

1. `e7/config.py` (+6 lines): `band_tap: Tuple[int, ...] = ()` — per-band tap:
   -1 = hop-1 routing (pre-MP), i >= 0 = after `mp_layers[i]`; `()` = legacy
   all-read-final. Validate: `len(band_tap) in (0, len(band_kmax))`, each in
   `[-1, encoder_depth)`, non-increasing coarse->fine (`band_tap[0] >=
   band_tap[1] >= ...`). Galaxy setting: **band_tap = (4, 1, -1)**
   (coarse<-final Agg, mid<-last MACE, fine<-hop-1 routing).
2. `e7/equivariant_encoder.py` (~15 lines): `_run_mp(..., collect=frozenset())`
   stores `taps[li] = h` after layer li, returns `(h, v, taps)`. Both
   `forward` and `forward_ragged` (shared `_run_mp` = parity by construction)
   build `collect` from `cfg.band_tap` (the last index needs no tap — it IS
   the existing output; -1 stores pre-MP routing), and return
   `"tap_inv": {t: h_t}` (ragged dict key; dense: new optional
   `EncoderOut.tap_inv = None` field — dataclass default keeps every existing
   constructor call valid).
3. Read sites (~12 lines each): `train_e7.py` ragged steps (~lines 223-233,
   ~340-350) and `model.py.forward` (~line 123) replace the single `content`
   with per-band `content_j = cat([tap_h(j), physical, pseudo], -1)`. Width
   unchanged (= c0e + c0o) -> `SpatialSlotAttention`, `slot_content_dim`, and
   the per-band `project_in` weights are untouched.
4. Ckpt compat: no parameter change — strict load in both directions. But
   `band_tap` is baked semantics (like cutoff): record in runlog/ckpt config
   and refuse resume when it differs.
5. Optional knob motivated by finding 5 (separate decision, NOT in this diff):
   `band_phys_mask` — drop the broadcast |dip|/|quad|/global columns from the
   FINE band's physical block if the sanctioned global-scale channel should be
   coarse-band-only under the cumulative/innovation composition.
6. Mitigation option for finding 4 (measure first in the 2k debug run): let
   the fine band read tapR semantics by appending the 16 raw `rbf_mean` shells
   to its content (fine band's `project_in` width changes — 3-line per-band
   `content_dim` in `model.__init__`; breaks content-width uniformity, so only
   if the -1 tap underperforms).

**Interaction with base truncation / 'keep encoder full-depth' decision**: the
encoder still runs full depth every step (user decision) — taps are pure reads;
a truncated base band leaves its deep tap unread for that sample. Gradient flow
becomes depth-specialized for free: fine-band losses reach only the featurizer,
mid-band losses reach MACE 1-2, only coarse-band losses train the Agg layers —
band-j codes CANNOT contain content computed deeper than tap_j (the structural
guarantee the current scheme lacks). This also makes the deferred 'per-sample
depth' optimization trivially safe later: a micro-batch whose active suffix
excludes band 0 (banked batching is already by N) could skip layers above the
max active tap with zero semantic change — noted, NOT part of this diff.

**Cost**: compute identical (taps reference tensors autograd already retains);
memory +2 tensor references; backward slightly cheaper (fine-band grads
traverse fewer layers). Diff ~40 lines across 4 files, no new modules.

**Equivariance**: unchanged. Taps read h (0e invariants) only; pseudoscalar
(0o, sign-preserving, bias-free path) and physical blocks keep their existing
bypass; v/t equivariant states untouched; rotation/reflection audits unaffected
by construction.

## 5. Risks

1. **Over-smoothing at depth**: NOT observed at init (neighbor-cos plateaus at
   0.62-0.63 through taps 2-5; eff-rank stable ~3.6-3.7; MACE layers actually
   decorrelate neighbors). Residual+LayerNorm protects the stream. If trained
   deep h drifts toward graph-averages it only degrades band 0, which wants
   global content anyway. LOW.
2. **Invariance-only coarse taps starve the geometry head**: VOID — the band
   read NEVER included node_vec (content = node_inv + pseudo today; verified:
   geometry_head consumes slot codes only). v stops updating after MACE layer
   2 in the CURRENT final-read scheme too; coarse taps lose nothing vs
   baseline. Shared limitation, not a tap regression.
3. **Fine-band routing bottleneck at init (the real risk)**: tap0's random
   24-dim projection destroys the fine octave (-1.4 R^2 vs raw 0.635). With
   taps, the fine band's gradient trains lin_in/lin_out directly (shared by
   all taps), so recovery is plausible — but verify in the 2k debug run that
   the fine-band L2 ratio IMPROVES vs baseline before the 20k run; fall back
   to design option 6 (raw rbf side-channel) if not.
4. **Probe validity**: random-init availability, eff-rank 1.4-3.7 of 24 dims —
   capacity numbers are depressed and training can reorder taps 2-5 (which are
   degenerate at init). The tap indices rest on RF math + phase-boundary
   alignment more than on the (flat) deep-tap probe rows. Treat band_tap=(4,1,-1)
   as the prior; an A/B at 2k against (5,5,5)-equivalent (legacy) is mandatory.
5. **What taps do NOT fix**: (a) the physical-bypass global leak into every
   band (sanctioned, but now the dominant impurity channel — needs the
   band_phys_mask decision); (b) same-arm identity (absent at every depth —
   slots/decoder problem); (c) the volume-activation crudeness the user
   flagged (small galaxies' short arms live in band 2's octave for small
   R_rms since arm width is azimuthal-proportional — taps neither worsen nor
   fix which bands are LIVE; that is the gate's job).

## Artifacts

- Probe script: this dir `arm1_probe.py` (rerunnable; argv: n_views n_seeds suffix)
- Raw numbers: `arm1_results.json` (48 views x 2 seeds, canonical),
  `arm1_results_full.json` (48 x 1), `arm1_results_smoke*.json`
- Encoder/read-site anchors: e7/equivariant_encoder.py `_run_mp` (~line 277),
  forward_ragged (~423); e7/train_e7.py content build (~225, ~342);
  e7/model.py content build (~123); e7/slots.py needs NO change.
