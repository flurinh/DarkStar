# E7 training iterations on the DarkStar bank — log & plan

Protocol (fixed): **design → 2k-step debug run → 20k+ full run → analyze → next design.**
GPU envelope ~26–31 GB on the RTX 5090; every run under
`PYTORCH_ALLOC_CONF=expandable_segments:True` (mixed-N micro-batches fragment the
allocator otherwise). Verification: `bash e7/run_verification.sh <ckpt>` = cold reload +
gate + L2-vs-random + same-laminate retrieval + alignment/usage diagnostics +
deterministic density→graph decode + learning curves.

## Setup (2026-07-06, pre-iteration)

- Env `darkstar`: py3.11, torch 2.10.0+cu128 (sm_120 verified), cuequivariance 0.10 →
  the `cuet` backend engages; pytest 17 pass / 1 skip.
- Banks (N = {8,16,64,128,512}, 5 000 views/N = 1000 laminates × 5 views, fixed law):
  seed-0 train → `data/bank_e7big.pt`, seed-1 unseen views → `data/bank_eval_views.pt`.
  Laminate cache `data_laminates/fixed/` (1000). Fix: `laminates.extract` retries stalled
  BFS starts (laminate 847 has a 3-node orphan component the bridging missed).
  GT view-graphs are connected by construction (BFS); verified 0/100k disconnected.
  TRUE induced edges: `d["edges"]` in new exports, `data/bank_*_edges.pt` sidecars for
  the live banks (replayed export RNG, bit-identity asserted).
- Cutoff calibration (`e7/preflight_degree.py`): default 1.0 Mpc leaves 45–77 % of nodes
  isolated (T3); **6.5 Mpc** chosen by pre-registered rule (<2 % isolated at every N).
  Cutoff is baked into checkpoints (rbf_centers buffer) — never resume across cutoffs.
- Trainer extensions: `--cutoff`, `--agg` (micro-batches of different N per optimizer
  step), `--points-per-batch` (batch(N) ≈ ppb/N, capped). Profiling verdict: KDE targets
  are ~1.4 % of step time → CPU-side loss pipelining not worth it; throughput comes from
  points-budget batching (~3× at 4× batch).

## Iteration 1 — first full training (runs/it1_debug2k, runs/it1_full20k)

Config: 2 bands (kmax 3/12, target σ 0.5/0.16), K=1 kernel/slot, sinkhorn 3, cutoff 6.5,
agg 2, ppb 294 912 (B: 2048…576), lr 3e-4, 20k = 5k/7k/8k.

Results: gate PASS — after replacing the SO(3) criterion with **so3_p999** (the max
statistic is an extreme-value artifact: one fp-jitter edge flip at the hard cutoff
boundary jumps a neighbor-stat channel by 6.5/deg ≈ 0.125 while p99.9 stays ~2e-4).
Cold reload PASS; coarse L2 0.16× random. **FAIL**: fine-band L2 ratio 0.576 (bar 0.5)
and N=64 retrieval 0.42 % (bar 2 %). N=512 retrieval 3.7–4.1 % (~50× chance, p≈0).
Diagnosis (alignment tool): the fine band drifted content-dominated between 2k and 20k —
write/read argmax agreement 0.81→0.44, write-mass CV →0.8, 11 % zero-read nodes at N=8;
the documented T2 tension (non-negative fine kernels cannot subtract coarse void
overshoot → peak-only fine band).

## Iteration 2 — fine-band fixes → VERIFIED FUNCTIONAL (runs/it2_full20k)

Design (all flag-gated, defaults unchanged): `--cross-weight 0.2` (leak the finest
target into the band-0 loss so the envelope leaves room in voids), `--kernels 2`,
`--sinkhorn-iters 6` (3 no longer converged against grown content logits).

2k debug: fine agree 0.90–0.97, write CV ~0.2, zero-read gone → GO.
20k: **all reconstruction rungs pass** (l2_0 0.169×, l2_1 0.311× random / 0.605 absolute,
gate, cold reload, zero NaN). Retrieval: N=512 3.4–4.1 % PASS; N=64 0.40–0.50 %.
**Oracle test** (`e7/eval_retrieval_oracle.py`, pair-distance+radial histograms):
N=8 → chance (views carry no identity), N=64 → 0.50 % ceiling (model ≈ 100 % of oracle
→ the 2 % bar exceeded the views' information content; re-anchored criterion = model ≥
50 % of oracle with p<1e-6), N=512 → 6.2 % (model at 55–65 %).
**Deliverable: `e7/runs/it2_full20k/checkpoints/step_20000_final.pt` — the first fully
verified functional e7.** Residuals: N=64 retrieval is data-information-limited; late
write/read agreement decay is partly benign K=2 kernel-sharing.

## Iteration 3 — legibility + capacity (runs/it3_debug2k, runs/it3_full100k)

Motivation (user): reconstruction quality was unjudgeable (no GT panel in the figure, no
interpretable number) and the train loss looked ~constant (each step mixes random N with
a randomly level-masked objective; no on-disk metrics with --no-wandb).

Instrumentation: `metrics.jsonl` (runlog), `e7/probe.py` (fixed probe batches, train +
held-out, pooled **R²** per band/N — 1=perfect, 0=mean-only), latent-usage curves
(code-shuffle as a forced derangement / code-zero / center-jitter), `e7/viz_curves.py`,
reconstruction figure = [input | TARGET | PRED | residual] with shared color scales and
R² titles, `--level-mask-prob 0`, `--warmup`, 3-band CLI (`--bands/--region-sigmas/
--target-sigmas`). **`e7/density_to_graph.py`**: deterministic density→graph readout —
fixed lattice → greedy NMS (radius 0.75× GT mean NN) → CPU/float64 Lloyd (particles move
to the ρ-weighted center of mass of their cell; CUDA index_add_ is nondeterministic) →
FoF+shortest-link bridging; GT side uses the TRUE induced edges only. Adversarial review
workflows over all of it: 14 + 18 confirmed findings fixed.

2k debug: R² coarse 0.90, fine 0.61 (N64) / 0.75 (N512) still climbing; held-out ≈ train
(no overfitting); usage probes healthy (codes load-bearing, no position collapse).
100k config (capacity read off the curves — fine scale is the binding constraint):
**bands 3/12/24, target σ 0.5/0.16/0.08, K=4 (156 kernels), n-query 768, B cap 1024,
ppb 262 144, warmup 1000, phases 5k/15k/80k** (~0.29 s/step, ~8 h; 31 GB peak — B cap
2048 + Q1024 OOMs at step 0). Baselines to beat at the ladder: fine R² 0.75, decoded
edge recovery ~12 % (92–130 of ~2 479 true induced edges at N=512), Chamfer 0.20 u.

**Outcome (TERMINATED at 36k by user decision — signal extracted, training slow):**
R² at 33k: b0 0.88/0.82 (flat since 1k — σ0=0.5 solved instantly), b1 0.71/0.81,
b2 0.51/0.74 creeping; held-out ≥ train everywhere; no collapse (rankme 9.6→25).
Flags: purity0 fell to 0.26 (<0.30 bar) — at σ0=0.5 the coarse partition is
under-constrained and drifts content-ward (same syndrome as it1's fine band; second
confirmation of the one-slot diagnosis); l2_cross is a constant ~4 by design.
Readout on step_35000.pt (16 views): N=512 Chamfer 0.181 u (beats it2's 0.20),
match_frac 0.31, edges 6 041 vs 3 079 GT; N=64 match_frac 0.41 @ RMSD 0.20 u.
GT-free (pure-latent) readout after the RMS-bbox fix: within ~15 % of GT-calibrated.

## Iteration 4 — IN PROGRESS: discrete galaxy positions, full laminate-structure recon

**Postprocessing DONE (2026-07-06, tested)**: `fit_structure(mixes, n)` in
density_to_graph.py — exactly-N galaxy positions from the decoded mixture alone;
GT-free calibration (mass-weighted RMS kernel extents; min/max was outlier-inflated by
coarse kernels); mass-aware NMS seed spacing (top-50 %-mass volume, not bbox volume);
CPU/float64 Lloyd + a final peak-weighted (ρ³) re-centering pass that removes the
smooth-background placement bias without touching the allocation; mutual-NN 1:1
matching (`match_points`) → match_frac + matched RMSD in all metrics. Test suite
`tests/test_structure_fit.py` (8 tests, CPU, no training): exact cardinality, perfect
recovery of known structure, graph equivalence, bit-determinism, GT-free path,
mass-proportional allocation, unit-mean multi-band robustness, bridged connectivity.

**it4a σ-ladder debug launched** (see below). Remaining candidates:

Goal: keep the density objective and the no-leakage contract, add a **discrete-position
pathway** so the decoded laminate is a 1:1 galaxy graph, not an envelope.

Ranked candidates (choose per protocol after the it3 ladder):
1. **Particle-field decoder stage** (headline): N decoder-owned particles (init = the
   deterministic quantization of the slot envelope, as in density_to_graph); each
   particle reads the slot latents via mixture responsibilities / cross-attention and
   emits its own small anisotropic Gaussian ("points that are local fields"); density =
   slot bands + Σ particle fields, scored against the sharpest target and/or
   correspondence-free point losses (canonical-frame Chamfer, MMD-fingerprint — see the
   e6 reference mining, session notes). Leakage rule unchanged: particles read latents
   only; adopt the e6b acceptance test (decode bit-identical when any GT-derived field
   is zeroed).
2. **Kernels ≈ N scaling**: raise per-band kmax/K so kernel count tracks N (capacity-only
   alternative; the K(N) ∝ N^(2/3) "constant fidelity" rule is the thing 1:1 must break).
3. **Learned particle refiner**: replace Lloyd's center-of-mass update with a small
   equivariant learned update conditioned on the per-slot reads (e6-relaxation style,
   slots-conditioned; density loss untouched).
4. **GT-free readout calibration**: lattice bbox from kernel extents, seed spacing from
   the bank r_link statistic (drops the two GT scalars the readout still consumes).

Success criteria: decoded-vs-TRUE-induced-edge recovery and degree/edge-length histogram
L1 at N ∈ {64, 512}; symmetric Chamfer ≪ GT NN spacing at N ≤ 64 ("1:1 regime");
retrieval and R² non-regression; determinism of the readout preserved.

### it4a (queued, user-proposed): σ-ladder re-parameterization

Premise (VERIFIED 2026-07-06 by top-1-slot ablation on it2/it3 checkpoints): at target
σ0=0.5 the coarse band has ~one effective degree of freedom at small N — band 0 fits its
own target as well or better with only the dominant slot enabled at N=64; the remaining
coarse slots serve the cumulative objective, i.e. are wasted as coarse structure. (At
N=512 all three coarse slots genuinely contribute — the waste is N- and σ-dependent.)

Trial: **4 bands, target σ = 0.3 / 0.15 / 0.075 / 0.025** (σ3 ≈ NN/4 — sub-galaxy
resolution), kmax 3/12/24/48, region σ 0.5/0.28/0.14/0.05 (~1.9× target), K=4
(348 kernels), `--query-jitter 0.06 --n-query 1024` (σ=0.025 is invisible to the default
jitter 0.15), `--cross-weight 0.1` (the leak uses the finest target, now near-delta).
2k debug first (it4a_sigma_debug2k) vs the it3 100k baselines; decide it4's σ schedule
from the R²/graph metrics A/B.

**RESULT (2026-07-07, it4a_sigma_debug2k_v2 — cap 768/ppb 196608; cap 1024 OOMs with
the 4th band): σ-ladder ADOPTED.** At 2k steps it beats it3@35k on every placement
metric: Chamfer N=512 0.164 u (it3 0.181, it2 0.200), matched RMSD 0.090 u — below the
GT NN spacing (~0.1) — and N=64 RMSD 0.147 (it3 0.201). purity0 recovered 0.26 → 0.48
(the σ=0.3 coarse target makes the coarse partition earned again — the one-slot
diagnosis cured), purity1-3 = 0.83/0.87/0.95. All four bands' R² positive and climbing
(b0 0.80/0.83 no longer saturated; b3 0.12/0.31 at 2k). **it4_full20k launched** with
this config (p0 3k / p1 7k / p2 10k, warmup 500) + chained ladder.

**it4_full20k OUTCOME (2026-07-07, 20k steps, 2.5 h @ 0.46 s/step, chained ladder;
review claims adversarially verified by 4-agent workflow):**

Ladder: cold reload + gate PASS — all four band L2 ratios 0.13–0.45 vs the ≤0.5 bar
(b3 was 0.507 at 2k → 0.448 at 20k, the one 2k FAIL is cured). Retrieval N=512 PASS:
top-1 3.54 % (44× chance, p≈0) = 57 % of its 6.18 % oracle. N=64 top-1 0.68 % formally
FAILS the fixed 2 % bar but is **136 % of the 0.50 % oracle** (34/5000 hits, exact
binomial p = 1.9e-20) — first model to BEAT the hand-crafted oracle at N=64 (it2 was
≈100 %); the miss is the miscalibrated bar, not the model (re-anchored criterion ≥50 %
of oracle: PASS at both N).

Density: R² converged by ~15k (all last-5k deltas < +0.01 except noisy N16-b3);
final N512 b0–b3 = 0.86/0.80/0.73/0.47, N64 = 0.83/0.67/0.47/0.23; held-out ≥ train
at N ≥ 64. Mild overfit flag confined to N=8 b0/b1 (train−holdout ≈ +0.08). Usage
probes healthy and stable — codes load-bearing (code_zero 2.4–10 on b1/b2), no
position collapse (N512-b1 code_shuffle rose 0.11→0.54 from 10k→20k).

**Placement plateau CONFIRMED within-run** (step_5000 readout, identical protocol):
every placement metric flat 5k→20k with 5k nominally better — N512 Chamfer 0.166 vs
0.170, matched RMSD 0.095 vs 0.102, match_frac 0.304 vs 0.295; N64 RMSD 0.146 vs
0.154. The only real drift is NEGATIVE: decoded edge count at N=512 grew 5365 → 6450
(GT 3079; over-linking +20 %). Meanwhile fine R² climbed (N512 b2 0.64→0.73, b3
0.34→0.47). 15k extra steps bought density fidelity and retrieval margin
(N512 2.6→3.5 %), zero discrete placement. **Training time cannot buy 1:1 structure
from a K≪N mixture decoder — the discrete gap is architectural.**

Ownership decay (2k vs 20k alignment tables): systematic, worst at band 2 for
N=64/512 (argmax agree 0.96→0.44, own/nn RMSD ratio 1.01→1.54, write_cv 0.51→1.64).
Decomposition: at N=512 mostly benign K=4 kernel-sharing (nn placement flat,
attribution collapses); at N=64 b1/b2 genuine erosion (best any-kernel distance
itself +45 %); N8-b2 read-path death (read_zero 0.04→0.51) is consolidation. Purity
fell mostly 10k→15k then ~flattened (final 0.47/0.52/0.48/0.68, all above the 0.30
bar). Does not hurt density (improved most where decay is worst) but degrades
slot-level semantics; the N=512 over-linking suggests it is not entirely free.

VERDICT: σ-ladder config is the new baseline (best placement + retrieval to date;
all bars met under the re-anchored retrieval criterion). The binding constraint is
now the discrete-position pathway → **it5 = particle-field decoder stage**
(headline candidate 1 above): N decoder-owned particles initialized from the
deterministic quantization, reading slot latents only (no-leakage contract kept,
e6b acceptance test), each emitting a small Gaussian; targets = sharpest band +
correspondence-free point losses. Success bars: match_frac N512 ≫ 0.30, decoded
edges ≈ GT (over-linking gone), Chamfer ≪ GT NN spacing at N ≤ 64; R²/retrieval
non-regression; readout determinism preserved.

## Iteration 5 — contract v2: decoder-predicted anchors (user-driven redesign)

User re-read of the leakage contract, ACCEPTED after measurement: passing the encoder's
attention centroids to the decoder leaks the latent↔place association / inter-latent
geometry around the code bottleneck. Measured on it4_full20k: **ridge code→center R² =
0.05–0.18** across all bands/N — the codes are near position-blind (structurally so:
`slots.py` aggregates only invariant node features into codes; coords enter only the
attention logits). The centers channel also (a) made write/read heatmap agreement
partially structural — both sides key off the same points; a high value was never
evidence of learned association — and (b) at N=8 gives 33 unencoded coords vs a
24-coord answer. Under the user's decoder philosophy ("the decoder serves to help the
encoder learn fields and memorize structure") the deeper problem is REMOVED PRESSURE:
a decoder handed the constellation never forces the encoder to compress geometry.

Design (implemented 2026-07-07, flags default-off, baseline untouched):
- `--pos-in-values`: pos_can (+radius) appended to the slot VALUE path — canonical
  coords are frame-RELATIONAL (PCA of the constellation itself), codes stay
  pose-invariant; without this the codes cannot represent "where" at all.
- `--predict-centers`: `SlotGeometryHead` (e7/geometry_head.py, ~67k params) —
  cross-band set attention over codes → ĉ per slot; kernels anchor on ĉ; zero-init
  output head. This is where inter-latent relationships get LEARNED.
- Bootstrap: `--center-distill 0.5` aux ‖ĉ − sg(c_enc)‖² (loss-side GT use is legal,
  same as KDE targets; gradient flows head→codes→encoder = the geometry pressure) +
  α-ramp (c_enc→ĉ blend, α=1 at `--center-alpha-end`, default end of P1). Probes and
  figures always evaluate at α=1 (end-state contract).
- Acceptance: tests/test_predicted_centers.py — decode BIT-IDENTICAL under encoder-
  center randomization at α=1 (+ power check, α=0 exactness, head perm-equivariance,
  flags-off = exact baseline, distill wiring). 6/6 pass; suite 29 pass.
- New curves: `geo/r2_b{l}` (headline: geometry lives in codes; it4 baseline ≈0.1),
  `geo/pred_err_b{l}` (RMS ‖ĉ−c_enc‖), `center_err_*`/`center_alpha` train logs.
  Usage probes now run against FIXED ĉ anchors (shuffling codes THROUGH the
  perm-equivariant head is vacuous — caught in the 90-step smoke: sum-density is
  invariant when (code,ĉ) pairs shuffle together).
- Known pre-existing failure (NOT it5): test_structure_fit deg_hist_l1 0.5 vs 0.35 +
  gt-free tolerance — density_to_graph.py edited 23:48 (it4a-v2 window) after tests
  (23:45); readout thresholds drifted; filed separately.

Expectations for the 2k debug (it5_debug2k, it4a-v2 config + v2 flags, α=1 @ 1200):
R² dips vs it4a are acceptable; geo/r2 must climb well above the 0.1 baseline;
center_err falling; purity/gate unchanged (encoder untouched); code_shuffle rises from
0 as ĉ separates from the zero-init origin. 20k bars: R² ≈ it4 recovery, geo/r2 high
(→0.9), retrieval non-regression (N=64 vs oracle is the sensitive test), N=8 cell
finally honest. it6 (particle trunk) then conditions on codes + ĉ.

**it5 arm A result (it5_debug2k, absolute distill, 2026-07-07):** contract v2 WORKS at
debug scale. geo/r2 b1-b3 = 0.79/0.92/0.91 (it4 baseline 0.05-0.18) — the geometry
moved into the codes; pred_err 0.19-0.27 u and falling; NO cliff at the α=1 handoff
(step 1200); code_shuffle probes now live (0.19-0.91; the 90-step smoke had caught that
shuffling THROUGH the perm-equivariant head is vacuous — probes now run vs fixed ĉ).
Expected R² tax vs it4a-v2 2k: probe R² lower across bands (N512 b1 0.57, b0 0.73;
half the run trained at α<1) — 20k decides recovery. WATCH: purity1 fell 0.83→0.42
(purity0 0.48→0.74 improved, purity2/3 held 0.87/0.95) — pos-in-values places coords
in the content affinity; band-1 partition drifted content-ward. so3 9e-6, refl 0.

**User proposal probed (pairwise-distance distill + anchor-based canonical frame):**
Measured anchor-PCA vs cloud-PCA gap on it4 (256 views/N): median per-axis 4-23°,
p90 to 68°, **axis-order swaps 4-23 % of samples** (b0@N512 23 %) → self-canonicalizing
a predicted constellation into the EXISTING cloud frame mis-registers a large fraction
outright; the scheme genuinely requires re-basing the frame on an anchor sketch (user's
parenthetical), which brings: pre-slot deterministic sketch (circularity), a chirality
bit (distances are parity-blind), and WORSE eigen-degeneracy with few points (the swap
stats are the direct evidence). Shelved unless rel_err ≪ pred_err appears (registration-
limited regime). Adopted regardless: `--center-distill-rel` (pose-invariant pair-distance
loss) + `geo/rel_err_b{l}` shape-vs-registration decomposition. **Arm B launched**
(it5b_rel2k, rel-ONLY distill): center_err unweighted = live registration detector.

**it5 A/B VERDICT (2026-07-07): absolute distill WINS decisively; rel-only REFUTED.**
Arm B (it5b_rel2k, pair-distance-only distill) learned the SHAPE (rel_err b1/b3
0.25/0.22 ≈ arm A quality) but never registered it: pred_err b1/b3 = 4.69/3.12 u
(arm A: 0.27/0.19) — the constellation drifts with matching internal distances —
and the density loss did NOT rescue registration in 800 post-handoff steps
(center_err flat ~4.6-5.3 through 1200→1800; probe R² uniformly below arm A:
N512 b0/b1/b3 0.59/0.42/0.09 vs 0.73/0.57/0.16). Theory + frame-gap measurement
confirmed empirically. Distance-only supervision stays refuted unless the frame is
re-based on anchors (shelved).
Free attribution from the A/B: purity1 degraded in BOTH arms (A 0.42, B 0.34, baseline
0.83) → caused by the SHARED v2 machinery (pos-in-values places coords in the content
affinity via project_in → k as well as v), not by the absolute distill. Follow-up
candidate (it6 or it5.1 if purity1 decays at 20k): inject pos features into the VALUE
path only, keep keys position-free.
Arm A graph readout @2k: N64 chamfer 0.234 / match 0.427 (baseline 0.233/0.416 —
even), N512 chamfer 0.177 / rmsd 0.112 (0.164/0.090 — a 5-25 % placement tax for
earned anchors at 2k). Debug gate PASS.
**it5_full20k LAUNCHED**: arm A config, p0 3k/p1 7k/p2 10k, warmup 500,
--center-alpha-end 3000 (17k steps of pure-latent decode), distill 0.5 throughout.

### it5c (user-directed): capacity re-balance to ~5M encoder / ≤1M decoder

it5_full20k KILLED at ~400 steps (user decision — re-balance first). New scale:
`--slot-dim 320 --c0e 64 --num-rbf 32` → encoder side 5.45M (featurizer 5.8k + 4 bands
× 1.36M; codes are now 320-wide), new `--geo-dim 192` knob → decoder 0.72M (geometry
0.66M + density kernels 58k), it6 structure trunk +0.18M → decoder total 0.90M ≤ 1M.
Model total 6.16M (was 0.30M). Old checkpoints unaffected (geo_dim=0 → Identity proj).

Batching physics (measured, mem_calib.py): gradient accumulation frees activations per
micro-backward → PEAK VRAM = largest micro-batch only; N=512 costs 69 MB/sample fwd+bwd
(rbf32 doubles the [B,N,N,R] encoder tensor — an 11 GiB single alloc at B=352, which
OOMed on top of mixed-N allocator history; single-N calibration underestimates by
~4-6 GB). User asked agg=128 AND ~26 GB: incompatible with viable wall clock
(26GB-micros × 128 = ~50 s/step = 12-day 20k) — agg is NOT a memory lever. Resolved to
the 26 GB constraint (user's latest): **ppb 147456 (B(512)=288), cap 768, agg 4** →
effective ~2.4k samples/step (~2× it4), ~1.5-2 s/step expected. lr kept 3e-4 (one
change-set per iteration; revisit if the bigger effective batch under-trains).
2k debug: it5c_scale_debug2k. Deviation from the literal agg=128 flagged to user.

## Iteration 6 — PLAN: physical-scale semantics (ultrathought 2026-07-07, user-directed)

North-star refinement: latents must carry physics at ABSOLUTE scales (pair-law/dark-
energy rules are scale-dependent; per-sample RMS normalization erases them). The it6
package (each piece flag-gated, defaults off → old tests/ckpts stay valid):

**P1. Physical frame (`--physical-frame`, T4 lands).** pos_can = R·(pos − anchor) in
Mpc; global constant S0=10 divides for numerics ONLY (sample-independent ⇒ zero info).
anchor.scale demoted to encoder FEATURE (extent belongs in the physical_slice codes).
Band σ in Mpc. Everything downstream de-normalized: kernel bounds, jitter, targets,
spread metrics, viz (rmsd tables stop multiplying by GT scale — physical end-to-end).

**P2. Content-gated band activation.** Two orthogonal rules: capacity K(N)∝N^(2/3)
(unchanged, information budget) × existence gate: band b OFF for a sample iff
2·R_rms < γ·σ_target_b (γ=3 pre-registered, calibrated on bank stats). N=8 constellation
⇒ coarse bands OFF, fine bands trained from step 0 (small N = fine-scale signal, the
user's point that killed the global σ schedule). OFF band ⇒ keep_mask all-False (S=2
dead cols; downstream is keep-driven; empty-band guards in slots/geometry head; loss
skips OFF bands, prefix arithmetic unchanged since dead bands render exact 0).

**P3. Anchor-derived query bbox ("with some extra").** bbox-fill queries from LIVE
predicted anchors ĉ: [min−m, max+m], m = σ_region of coarsest ACTIVE band. GT bbox out
of the canvas; GT-jittered half stays (target-side importance sampling — penalizes
missing mass; the ĉ-box half penalizes hallucinated mass where the model renders).
Requires phase0_step reorder: encode → ĉ → queries → decode (model.forward keeps the
convenience path). At init ĉ≈0 ⇒ box collapses to margin — fine (model mass is there).

**P4. Multi-σ single-mixture objective (`--multi-sigma`).** Decoder emits ONE mixture
(band width-bounds keep scale ownership); loss scores it at each ACTIVE band's current
eval σ via ANALYTIC smoothing (Gaussian ⊛ G_σ = Σ_k+σ²I; batched 3×3 on the Cholesky).
Coarse σ terms provide long-range gradient (moves misplaced mass — the it4-plateau
mechanism fix), fine σ sharpens. Per-band eval-σ window [σ_b, σ_b/κ], extended
DOWNWARD when that band's probe R² clears a bar (competence gating, no schedule; the
coarse end never dropped — forgetting impossible by construction: smoothing is a
contraction). COST-NEUTRAL: query budget split across active σ (Q/M each).
σ→0 endpoint still count-limited (348 kernels < 512): kernels∝N is it7 (N is now a
SANCTIONED decoder input per user; later N̂ = head(latents) + posttraining for pure
generation). If the σ→0 path reconstructs on its own, the siamese structure trunk
(built+tested, unwired) stays shelved permanently — user acknowledges it may be
'useless'; keep as fallback if the count wall or capture radius bites again.

**P5. Scaffold-free option.** `--center-alpha-end -1` ⇒ α=1 from step 0 (encoder
centroids NEVER in the decode path, distill-only bootstrap) — closes the last
transient structural input; arm A's fast geo learning says low-risk.

Verification: analytic-smoothing identity test (per-GT-point tiny kernels inflated by
σ must equal the KDE target exactly); band-gate unit tests; empty-band guards; no-GT-
bbox test; suite green with flags off. Debug attribution: 2k physical-only, then 2k
physical+multiσ (bisectable flags), then 20k. Baseline: it5c speed-config 2k→20k chain
(normalized frame) running in parallel — its contract-v2 questions (R² recovery,
purity1 trend, geo/r2 at 320-wide codes) are frame-independent.
Speed invariant: active-K slicing + agg 1 ≈ 0.18 s/step carries over; multi-σ neutral.

### it8 candidate (user, 2026-07-07): GRAPH WALKS instead of anchors — [design node]

Replace anchor-centroid slot regions with graph-walk-based grouping. Why: anchors
(ball-like regions around Sinkhorn centroids) do not capture local structures fully
and tend to SHARE DISTANT GALAXIES across slots (cf. the it4 ownership-erosion
finding). Advantages claimed: (1) walks follow local geometry + connectivity
directly; (2) group overlap is better evaluable (merging shapes); (3) non-Gaussian
shapes — long filaments are poorly represented by Gaussians pieced together, a walk
traces them natively; (4) decoder-compatible: walk-grouped galaxies can still yield
a fitting anchor per group to initialize the decoder fields; (5) likely still
renders as mixtures (~). Sequenced after it6 (physical-scale semantics) and the
contingent it7 structure trunk. Also seeded as a knowledge-graph node in
graphify-out/graph.json (id: it8-graph-walks-instead-of-anchors).

**it6 debug v1 (it6_phys_debug2k, physical frame WITHOUT capacity gate):** frame
mechanics SOUND — geo/r2_scale 0.98 (codes carry absolute extent: the physics
prerequisite normalization destroyed), spread ordering genuinely physical
(0.66>0.32>0.22>0.14), so3 8e-5, refl 0, geo/r2 b1-b3 0.62/0.69/0.82, rankme
self-recovered after P0 starvation (2.8@300 → 40@1200; fix: P0 now scores each
sample's coarsest ACTIVE band). Negative small-N R² (N8_b0 −110) = PROBE ARTIFACT
(probe scored gated-off bands: 0-render vs unit-mean target); probe now applies the
same σ-activation matrix. N512 R² 0.10-0.36 at 2k — physical objective is harder
(±5.6-canonical canvas); judge after v2.
**σ-ACTIVATION MATRIX implemented (user rule)**: existence = content gate
(2R≥3σ_t); scoring = CAPACITY gate S_b·K ≥ η·min(N,(2R/σ_b)^1.5), η=0.5 — fine-σ
scoring OFF at large N (192 kernels vs 512 structures), ON at small N (76 vs 64):
large N trains coarse, small N trains fine, boundary derived from kernel budget
(adapts if kernels∝N lands in it7+); sharpness = P4 competence window (analytic
smoothing core PROVEN: eval_density_smoothed, Σ+σ²I with mass-conserving det
factor, matches KDE targets <2%, 4 tests). Cross-term + probe + P0 all gate-
consistent; act_frac_* logged. v2 debug launched (it6_phys_debug2k_v2, cap-gate on).

**it6 debug v2/v3 A/B (2026-07-07): α-ramp ADOPTED; 20k launched.** Gate-masked probes
honest now (act fractions prove the division of labor: N512 b0 97%/b3 9%; N64 b0
22%/b3 100%). v1's monster negatives explained exactly: zero-render on gated bands ×
near-uniform coarse targets at small N (R² denominator→0). A/B scaffold-free (v2) vs
α-ramp-1200 (v3): ramp cuts anchor pred_err 25-30% (b1 0.62→0.43, b3 0.63→0.51;
geo/r2_b3 0.62→0.80), R² +0.01..0.06/band (N512 b0 0.45, b1 0.33, b2 0.22, ho-b3
0.31 @2k) — user's freely-updated-anchors hypothesis confirmed for anchors, partial
for R²; residual gap vs it5 = frame semantics (R² incomparable across frames: 27×
canvas volume; band-0 task now REAL superstructure arrangement, 12 kernels vs ~11
structures) + 2k underscaling. Review-workflow: 4 majors CONFIRMED+FIXED (physical-
unit bugs in viz_html/density_to_graph/viz_alignment Mpc readouts; cap∩content dead
zone at k_min floor → coarsest-active fallback; 0-active l2 logged as perfect) + 6
minors fixed (act_frac forwarding, batch-max gate K, probe half_extent, derangement
union). N64-coarse negatives (−0.9 on the active 20%) = sparse wide views, judge at
20k. **it6_full20k launched** (v3ramp config, α-end 3000). P4 (multi-σ + competence
window) builds during the run; core (eval_density_smoothed) proven.

### it6.1 design deltas (user reasoning round, 2026-07-07 late)

1. **Existence gate RELAXED (dwarf-in-void argument)**: a tiny cloud's coarse
   description is real coarse physics; the it5 waste-motivation is dead under
   physical width bounds. Arm A = `--band-gate-gamma 0` (zero new code); capacity
   gate stays (gradient quality, not meaning). "Which latents are filled" becomes
   OBSERVED (act/usage curves) rather than mandated.
2. **Unit-mean target normalization RETIRED under physical frame**: mean over
   ~27×-varying canvases reweights the loss by included void. Replacement:
   unit-GALAXY-MASS KDE targets + per-sample RELATIVE L2 (`--target-norm mass`) —
   canvas-independent, mass physical/learnable (→ future N-head), composes with the
   mass-conserving P4 smoothing.
3. **Mannheim probe target (physics_gt.md)**: conformal gravity's signature is
   scale-dependent (4th-order ⇒ linear-r term at galactic scales). Physical bands =
   per-absolute-scale latents = the correct probe substrate; STANDING CONSTRAINT:
   never pool bands before the physics probe. (Also the retroactive justification
   for dropping scale normalization.)
4. Bands = resolutions of ONE field ⇒ band masking is valid signal (level_mask may
   return as regularizer). Volume-vs-N: gates already extent-driven; volume-K low
   priority.
Sequence: it6_full20k (gates-v1 baseline) → arms A (γ=0), B (A+mass-norm),
C (B+multi-σ) at 2k → winner = it6.1 20k.

### it6.2 candidates (user design round, cont.)
- **Multipole kernels (user)**: s/p/d (l0/l1/l2) amplitude-modulated Gaussians — GTO
  basis for gravity. l1=skew (covariance can't express), l2=beyond-ellipsoid mass
  placement. Attacks the fine-count wall via information-per-kernel; answers the
  it8 filament concern inside the mixture paradigm; multipoles = native basis of
  gravitational sources (quadrupole=tidal — Mannheim probe alignment). CLOSED under
  analytic smoothing (GTO convolution identities) ⇒ P4/MMD/σ-slider survive; needs
  positivity bound (c0·tanh·β, Σβ<1) + one closure unit test. Per-band primitives:
  multipole coarse/mid, plain/source fine. Judge: info-matrix transfer functions at
  FIXED kernel count (arm E, after objective arms A/B/C).
- Exchangeable-latent status confirmed: render=sum (symmetric), geometry head=set
  attention (perm-equivariant, tested); band tag = the only public structure
  (encoder 'limits'). Tag-free latent pool deferred behind arm C info matrix.
  Triangular (3rd-order) latent interactions deferred behind the rel≈pred tripwire
  (geo/rel_err vs pred_err); physics hook: triangles ↔ bispectrum-level statistics.
- Source band (σ→0 = sources): exactly-N unit-mass kernels, width floor released,
  count via sanctioned N; trained by the SAME multi-σ field loss (no matching) —
  the structure trunk reborn inside the field objective. σ-sweep collapse point +
  match_frac = its metrics.

### it6.1 BATCH (user-directed, 2026-07-07 night): 20k killed @17k, four findings land at once

it6_full20k STOPPED at ~17k by user (trajectory banked: N512 R² 0.74/0.58/0.44 @8k,
P2 transient @10k, recovering; ckpts through 15000). b0's "highly inaccurate R²" =
the unit-mean canvas pathology (user re-diagnosed; mass mode is the cure).
NEW in it61_debug2k (each flag independently toggleable for bisection):
1. `--band-gate-gamma 0` — existence gate OFF (dwarf-in-void); capacity gate stays.
2. `--target-norm mass` — physical KDE (unit galaxy mass ∀σ) + per-sample relative
   L2; unit-mean canvas distortion gone at the root.
3. `--multi-sigma 4` — VARIATIONAL-σ objective: per step, 4 log-uniform σ draws in
   [σ_finest, σ_coarsest]; TOTAL mixture smoothed analytically to each σ (all bands
   at every σ — ownership structural via width bounds); per-draw σ-gates on the
   whole mixture; prefix/cross/level-mask retired in this mode. σ-window descent
   controller (competence) = next increment.
4. `--global-head 0.1` — per-band GlobalHead: each band's latents alone predict
   log N + log PCA-box half-extents (masked attention-pool; gated rows excluded;
   generative-time N/scale heads in embryo).
Also: e7/eval_info_matrix.py in the ladder (shape-R² per band-subset × σ × N;
untrained floor measured: 0.83@σ=8Mpc→0.10@0.5 — info = excess over that floor).
Debug bars: multi-σ l2_sig* falling at all draws, ghead_* falling, coarse-band mass
share not collapsing (info matrix ΔR² b0), geo/r2_scale ≥0.95, so3 clean. Then 20k.

**Mass semantics CORRECTED (user, before it61 debug v2): ABSOLUTE mass, nothing
per-sample.** Unit-mass-per-galaxy stays (total = N — that was never normalized);
the sin was the RELATIVE L2 (per-sample ||t||² division re-normalized gradient
weight — dense regions must pull harder; amplitude IS the structure at σ→0).
Replaced by absolute L2 in per-galaxy-peak units: both sides × (2πσ²)^{3/2} — a
σ-ONLY constant (sample-independent ⇒ N and Volume fully expressed in loss and
gradient). Applied to both the multi-σ draws and the band-tied mass path.
it61_debug2k relaunched with the correction (gate: pytest green in-task).

**Sample-weighting semantics FINALIZED (user, it61 v3):** two orthogonal truths —
(1) AMPLITUDES absolute (per-galaxy mass 1, per-galaxy-peak σ-constant scaling;
σ→0 = true source weights; N/Volume live in the FIELD); (2) GRADIENT BUDGET equal
per SAMPLE (loss ÷ N — a positive per-sample scalar leaves the optimum unchanged,
only reallocates gradient): dwarf constellations count as much as laminates, fine
and coarse learn simultaneously from the start. N-upweighting rejected — the user's
predicted failure (fine latents conscripted into coarse storage) IS the documented
it1/it3 drift syndrome. Applied to multi-σ draws AND band-tied mass path.
it61_debug2k relaunched (v3): γ=0, mass+peak-units+÷N, multi-σ 4, global heads 0.1.

**Balanced batches (user, it61 v4):** ppb sizing RETIRED for it6.1 — it created the
sample imbalance (768 samples/micro at N=8 vs 288 at N=512). New: constant
`--batch 288 --points-per-batch 0` — every micro carries 288 samples at any N;
N uniform over {8..512}; with ÷N weighting the gradient stream is balanced per
sample AND per N-regime. Memory bounded by the N=512 case (unchanged); small-N
micros just run fast. Mixed-N padded micros REJECTED: an N=8 sample padded to 512
pays the dense-N² encoder at 4096× its need. it61_debug2k v4 launched (full stack:
physical, γ=0, mass+peak-units+÷N, multi-σ 4, global heads, α-ramp 1200, B=288).

### it7 (user-directed): ragged/PyG backbone — no padding, throughout, cuet kernels
PyG 2.8.0 verified installable (torch 2.10+cu128, radius_graph OK). Full-ragged
rewrite: concat nodes + batch vector, radius-graph edge lists (cutoff 6.5), edge-
list equivariant encoder via cuet SEGMENTED ops (kills the dense [B,N,N,32] tensor:
43% of the N=512 micro + the 11GiB alloc), segment-Sinkhorn slots, per-graph
frame/anchor, ragged queries/losses → TRUE mixed-N balanced micros, zero padding.
MANDATORY parity harness before switching: dense vs ragged on identical uniform-N
batches, codes/density/loss allclose. Dense path remains the science vehicle until
parity green; it6.1 debug/20k proceed on dense with balanced uniform-N B=288 as the
interim balance approximation. Payoffs: perfect balance, N=512 speed/mem, N>>512.

### it7 STARTED (user: "implement fully, CPU-test, no perf loss; kill launches")
it61_debug2k v4 killed (its config is the reference for the ragged trainer path).
Spec + status ledger: **e7/RAGGED_PLAN.md** (module order, parity gates, perf gate).
Module 1 LANDED: e7/ragged.py (RaggedBatch, seg ops, ragged anchor/frame/
canonicalization) + tests/test_ragged.py — 4/4 parity vs dense at 1e-8 incl.
mixed-N consistency. Next: encoder_ragged (edge-list cuet, kills the [B,N,N,32]
tensor) → slots_ragged (segment Sinkhorn, slots stay dense [B,S,D]) → decoder glue
(heads unchanged) → sparse KDE → --ragged trainer + mixed-N sampler → perf gate
vs dense @N=512 before any science run switches.

### it7 COMPLETE (2026-07-08): ragged backbone, all 7 modules, perf gate PASS
Parity-gated throughout (anchor/frame 1e-8; encoder fp64 6e-14; slots keep-exact/
2e-4; decode+KDE 1e-5; end-to-end ragged grad test). PERF: dense N512x288
294ms/19.9GiB vs ragged same 298ms/12.9GiB (1.01x, -35% mem) vs MIXED 290-graph
micro 234ms/6.8GiB — balanced mixed-N micros are FASTER than dense uniform at a
third of the memory. Two ragged idioms learned (recorded for it8+): (1) never
gather-then-einsum (autograd saves [ΣN,S,D] — 4.5GiB/band-iter); (2) never loop
per graph (288x48 micro-kernels) — SIZE-BUCKETED bmm/cdist everywhere (≤5 distinct
N per micro → dense-grade batching at exact cost). Dense path untouched (evals/
ladder); --ragged trains. it7_ragged_debug2k launched (full it6.1 objective).

**it7_ragged_debug2k VERDICT (PASS) + first trained info matrix.** Mechanics: rankme
rock-stable ~34 (NO P0 dip — multi-σ + balanced ragged micros cured the collapse
class); distill 2.07→0.59 (composition inverting on schedule); ghead 0.26→0.028
(every band knows logN+extents by ~600 steps — user's heads work); geo/r2_b3 0.98,
geo/r2_scale 0.985; pred_err_b3 0.91→0.19. Probe R² at 2k BEATS the dense band-tied
arms where comparable (N512_b1 0.50-0.62 vs 0.33; N64_b2 0.70 vs −0.14; N8_b3
crossed positive). The probe's negative N512_b0 is a SEMANTICS ARTIFACT: cumulative-
prefix scoring assumes the retired band-tied objective; under multi-σ the coarse
field is carried by the TOTAL mixture — info matrix: total explains 0.85@8Mpc at
N=512 while b0 alone 0.34 and b1 alone 0.81. TODO: probe multi-σ mode (smooth(total,
σ) keys). REAL watch item from the matrix: transfer functions not yet diagonal-
dominant — b1/b3 dominate all scales, b0 marginal ≈ +0.03, b2 weak alone (the arm-C
coarse-atrophy risk, visible at 2k); effective resolution (R²≈0.5) ≈ 1.3-1.6 Mpc at
all N. Overlap up (0.41-0.56) — related, judge at 20k. **it7_ragged_full20k
LAUNCHED** (same config, p0 3k/p1 7k/p2 10k, α-end 3000).

### it8 candidates (user design round, post-it7)
1. **DEEP EQUIVARIANT ENCODER (headline)**: current encoder is DEPTH-1 (single-hop
   stats; cuet only on trivial 0e linears). Proposal: ~5 NequIP-style layers on the
   ragged edge lists (cuet segmented TPs): l0=descriptor diffusion; l1 iterated =
   persistent directional context (cancellation kills noise, keeps structure);
   l2 propagated = multi-scale TIDAL tensor per node (Mannheim observable; partners
   the multipole-kernel decoder: same irreps both ways). l1⊗l1/l1⊗l2 → 0e folds
   direction into storable code channels. Receptive field @5 hops ≈ 15-30 Mpc ≈
   laminate. Cost fits: ragged edges ~25×ΣN, 19GiB headroom, +0.5-1.5M params
   (featurizer today: 5.8k). Prerequisite (ragged backbone) DONE.
2. **Band re-tiling / pruning (pre-registered rule)**: b2 (σ1.3 ≈ NN spacing 1.1)
   may be a PHYSICALLY dead band (structure-spectrum gap at NN scale). If it7-20k
   info matrix shows b2 marginal ΔR² < 0.03 at all (σ,N): either re-tile (avoid the
   NN degeneracy) or DROP b2 and reallocate 96 kernels to b3 (kmax 48→72; 348→444
   total vs 512 — attacks the σ→0 count wall at zero net cost; preferred under the
   σ→0 program). Under multi-σ, band removal changes capacity allocation only —
   the σ-range stays fully scored by the total mixture.

### it8 IN FLIGHT + it8.1 candidates (user round)
Deep encoder LANDED: `--encoder-depth L` PaiNN-lite MP stack (invariant messages,
gated vector messages, v·r̂ folds direction into 0e; physical block + pseudoscalars
bypass; shared dense/ragged implementation → parity by construction, 2e-4; rotation
p999 < 1e-3 with the max as edge-flip extreme-value statistic, per gate convention).
it8_deep_debug2k RUNNING (depth 5, ragged, full it6.1 objective; so3 5e-5 live).
it8.1 (user): latents currently read ONLY the final encoder layer. Candidates:
(1) LAYER-TAPPED BANDS — band b reads MP layer ℓ(b): hop depth IS a scale ladder;
fine↔shallow, coarse↔deep; zero params; scale-matched relational input per band;
candidate cure for non-diagonal transfer functions. (2) Deep supervision: global
heads on pooled per-layer features (direct gradient to early layers). (3) Jumping-
knowledge concat as fallback. One diff per arm; judged by info-matrix diagonality.

### it8.2 (user): MACE-style encoder to replace PaiNN-lite
Rationale: web geometry is MANY-BODY (filament=collinearity 3-body, sheet=
coplanarity 4-body) — 2-body messages need depth to compose angles; MACE symmetric
contractions give ν-body per layer. Our pseudoscalar (shell triple products) was
already a homemade 3-body term. l=2 native → per-node tidal tensor (Mannheim
observable; irrep-matched to the multipole-kernel decoder). Depth economics fix the
28.2GiB activation retention: 2-3 MACE layers replace 5 PaiNN (trade: shorter
receptive field — global context then via moments + pos_in_values or a 3rd layer).
VERIFIED: cuet 0.10 ships SymmetricContraction/ChannelWiseTensorProduct (the real
MACE primitives, GPU-accelerated; CPU-capable for tests). Design: R(r)×Y_lm(r̂)
l≤2 → node A-basis → SymmetricContraction(corr=3) → B-features → message; node
states h(0e)/v(1o)/t(2e, NEW); physical+pseudo bypass, ragged edges, same parity/
equivariance harness. Pre-registered comparison at matched params: depth-0 vs
PaiNN-5 vs MACE-2 on probe R², geo probes, info-matrix diagonality, mem, s/step.
Build starts on the PaiNN-5 debug verdict (running: step 400, rankme 34).

### it9 (user): TYPED LATENTS — l-labelled slot codes (0e ⊕ 1o ⊕ 2e), per band
Nothing blocks it: equivariant pooling is FREE (invariant attn weights × node
v/t states — which currently DIE at the slot boundary); l-labels are public
structure like band tags (no leakage). Decoder irrep-matched: z1=mean offsets,
z2=ellipsoid orientation/quadrupole amplitudes (multipole kernels), via cuet
equivariant linears. Physics: tidal/Mannheim probe reads 2e content as a
sub-tensor. Four adjustments: magnitude-only floors for z1/z2; typed attention
(invariant keys) for geometry/global heads + retrieval; gated-equivariant GRU;
invariant reductions in probes. END STATE: one l≤2 spherical-tensor pipeline —
MACE encoder → typed scale-labelled latents → multipole kernels → σ-slider →
l2-native physics probe. Scale (band) × type (l) = the two public latent axes.
Sequenced after the it8.2 MACE verdict (chain running: it8_mace_debug2k → gate →
it8_mace_full20k).

**it8_mace_full50k LAUNCHED (user: straight to 50k, no debug gate).** MACE-4 encoder
(many-body A/S-basis + corr-3 contractions + 2e tidal states, per-n 58 balanced
ragged micros), full it6.1 objective, p0 5k / p1 15k / p2 30k, warmup 1000, α-end
5000, eval 500, fig 5000. Verdict instruments on landing: info matrix (band
differentiation + b2 fate), Mpc graph readout, retrieval-vs-oracle, geo/scale
probes, σ-sweep effective resolution.

**50k HANG + RESUME (2026-07-08):** it8_mace_full50k wedged at step 9000 — process
alive, 29.8GiB held, GPU 0-4%: dense gate/probe eval spike (random N=512 draws,
deep encoder) collided with the 27.7GiB ragged training steady-state → allocator
livelock (84 min stale). FIXES: `--resume <ckpt>` implemented (model+opt+step;
RNG streams restart; metrics append + curves dedupe keep-last), eval guards
(empty_cache around evals, gate max_batch 64). RESUMED from step_5000.pt with
peak lr 2e-4 (user; schedule = linear warmup 1000 → cosine to 0 @50k, per-step
recomputed so resume-safe). Science note @9k pre-hang: geo/r2_b3 0.998,
geo/pred_err_b3 0.07-0.09, distill 0.026, gheads converged; per-band-prefix probe
R² oscillation (N512_b1 0.48→−1.4→−0.14) is the KNOWN prefix-vs-multi-σ semantics
debt — judge via info matrix at landing, not prefix probes. ETA ~10h @0.81s/step.

**50k STALL #2 + hardening (2026-07-08):** wedged again at step 16100 for 10.7h —
during PLAIN training steps this time, so the root cause is allocator-FRAGMENTATION
livelock at ~27.7GiB steady state (multi-σ draws allocate varying shapes each step),
not the eval path alone. The v1 watchdog never fired: its restart-pkill pattern
appeared in its own parent cmdline (heredoc text) → SELF-MATCH killed the watchdog
mid-restart. INSTITUTIONAL LESSON (2nd occurrence): kill patterns must be built by
runtime string concatenation, never appear literally in any launcher cmdline.
Hardening: (a) per-n 58→48 (headroom ~4GiB), (b) alloc conf +
garbage_collection_threshold:0.8, (c) periodic in-loop empty_cache (every 500),
(d) watchdog v2 (runtime-assembled pattern, detached setsid, relaunch script).
RESUMED from step_15000 (lost ~1.1k steps). ETA ~8h.

**it8.2 @30k INFO MATRIX — BAND COLLAPSE CONFIRMED (user spotted it):** b3 alone ≈
the total at EVERY σ (N=64: 0.99@8Mpc vs total 1.00; N=512: 0.95 vs 0.98); b0-b2
marginal ≈ 0.01-0.03. Mechanism: mass-conserving smoothing LAUNDERS sharp mass into
perfect coarse mass — width bounds cannot prevent fine-kernel tiling under the
total-mixture multi-σ loss (the pre-registered arm-C risk, fully realized). Field
quality itself is EXCELLENT: total 0.98@8→0.50@0.5Mpc (effective resolution
0.5-0.8 Mpc at 30k vs it7-2k's 1.3-1.6). σ mechanics for the record: bands have NO
σ-assignment in the loss since multi-σ; only width bounds/partition scale/counts.
FIX (next arm): σ-RESPONSIBILITY PREFIXES — per draw, render only bands with
σ_target ≥ ~σ/2 (σ=8→b0; σ=3→b0-1; σ=1→b0-2; fine→all): coarse fields must be
explained by coarse bands alone; fine collaboration preserved. One change in the
draw loop; A/B vs the 50k baseline on info-matrix diagonality + total resolution.
Complementary: it8.1 layer-tapped bands (encoder side).

### it8.3b BRAINSTORM (user reframe, recorded verbatim in spirit): GAUSSIAN-PYRAMID
BANDS — "views that agree", not "parts that help". Mistake identified: bands as
additive parts of one field (Σ_b render(z_b)) lets one part become the whole
(the measured b3 collapse). Reframe: each band = COMPLETE description of the SAME
field at its resolution; the SHARED decoder runs each band SEPARATELY (one
latent→field grammar, base_sigma-conditioned, tested at 4 scales — the original
"self-similar generator" intent, betrayed by loss summation). Consequences:
collapse UNREPRESENTABLE (no summation channel); GT-FREE cross-scale consistency
law smooth(render(z_fine),σ_c) ≈ render(z_coarse) (heat-semigroup / JEPA-across-
scales) = safe cross-talk (agreement, not burden-sharing); per-band mass-N
invariant free under mass mode; count wall honest per band (b3 = proto-source-
layer); off-band rendering = grammar-interpolation test (matrix off-diagonals get
meaning); RG/Mannheim reading REQUIRES per-band self-sufficiency (scale profile =
code trajectory across bands at fixed region). Geometry-head cross-band attention
KEPT (latent-side relations ≠ field-sum collaboration). Arms: it8.3a σ-
responsibility prefixes (built) vs it8.3b pure pyramid + consistency; judge on
total-field resolution @ matched compute + consistency residuals + scale-profile
readability. Cost ≈ old prefix objective (~4 evals/draw-budget). NOT implemented
yet per user instruction.

### it8.4 BRAINSTORM (user): per-band heads + POISSON LIKELIHOOD at GT positions
1. Pyramid operationalized: ONE query draw/step, per-band losses through the one
   decoder; efficiency: the [Q,N] distance matrix is σ-INDEPENDENT — one cdist,
   four σ_b weightings (4 band signals ≈ cost of 1).
2. Discrete routes unchanged; pyramid makes σ→0 = completing the finest band
   (count→N, unit masses, floor release); siamese = fallback.
3. **ρ̂ at GT positions = inhomogeneous POISSON POINT-PROCESS log-likelihood**
   Σlog ρ̂(x_i) − ∫ρ̂ (∫ρ̂ CLOSED-FORM = total mass for our mixtures): σ-free,
   query-free, correspondence-free; log gradients have INFINITE range (missed
   galaxy in a hole → huge pull — solves the L2 capture-radius problem at the
   source scale); pathologies pre-handled (background ε = LEARNED VOID DENSITY,
   physically meaningful; spike degeneracy capped by existing width floors).
   Association upgraded from spatial to explanatory: ρ̂(x_i) = per-galaxy
   explanation score; kernel responsibilities at x_i = soft matching AS READOUT
   (never a loss); ρ̂_b(x_i) = per-galaxy SCALE PROFILE (source-level Mannheim).
   Composition: coarse/mid bands keep smoothed-field losses; fine end gets NLL as
   native loss; semigroup consistency ties regimes. NOT implemented (brainstorm).

### σ-STUDY COMPLETE (sigma/ — README + 3 analyses + figs; user ultrathink request)
Headline: the loss "logic jump" DISSOLVES — one Poisson likelihood; L2_σ = its
quadratic expansion, valid on {n_eff(σ)≫1} ∪ {small residuals}; the σ-anneal is a
path inside the validity region end-to-end. MEASURED: n_eff=1 at σ≈0.5 Mpc (the
ladder's bottom rung = the Gaussian↔Poisson boundary, retro-derived). Race (K=N):
anneal 91%/0.046Mpc beats NLL-from-scratch 25% (ε cuts the log-pull at ~4σ_k;
EM local optima) and NLL-polish HURTS placement (coverage ≠ placement). Design
consequences: keep pyramid+σ-window descent as the optimizer; upgrade coarse L2
to 1/λ̂-weighted (correct expansion + per-region equal weighting); NLL becomes
the EVALUATOR (held-out model selection, per-galaxy scores, learned void ε) and
the source-band terminal objective only. JEPA-across-scales: distinct (latent vs
render space; would learn the RG operator — future PROBE, not a training term).

### it9 IMPLEMENTED + THEOREM BATTERY (goal session, 2026-07-08)
`--objective pyramid` (phase0_step_pyramid): prong 1 = per-band generalized KL
(density_kl — the EXACT σ-study object; xlogy-safe; per-unit-target-mass
normalized; per-band σ ~ logU[σ_b/κ, σ_b·κ]; per-band content+capacity gates);
prong 2 = Poisson NLL at GT sources on the total mixture (mixture_mass = analytic
∫ρ̂, mass-conservation-tested; ε = void floor; ÷N per-source budget; mass_ratio
logged — NLL controls total mass toward N); prong 3 = semigroup consistency
(adjacent bands under COMMON blur, relative residual, GT-free); prong 4 = distill
+ gheads + floor unchanged. New helpers: mixture_mass, density_kl.
**test_it9_math.py — 9 theorems, all pass**: T1 analytic mass == MC + conserved
under smoothing; T2 heat semigroup composition; T3 KL nonneg/zero-iff/2nd-order
== weighted L2; T4 NLL minimized on the galaxy; T5 COLLAPSE REGRESSION (fine
tiling fools the old total objective, pyramid coarse prong penalizes >100×);
T6 consistency zero-iff-agree; T7 ragged Sinkhorn MARGINALS verified directly
(first time); T8 aniso quad == explicit precision form; T9 end-to-end pyramid
step grads to all six modules. Suite: 70 passed. IN FLIGHT: 4-auditor line-by-line
math audit (numeric-reproduction empowered, adversarial verify) + synthetic-
universe behavior study (B1-B5: per-band learning, mass→N, no-collapse, consistency
convergence, void-dwarf coverage).

### it9 DEEP-VERIFICATION RESULTS: NaN root cause + 11-agent audit (2026-07-08)
**Training-NaN root cause (anomaly-mode attribution, step 0):** `XlogyBackward0`.
Where the KDE target underflows to EXACT t=0 at far queries and the render is
below the clamp, the ratio r = t/p_cl = 0 and xlogy's backward w.r.t. r is
t/r = 0/0 = NaN — forward perfectly finite (xlogy(0,·)=0), only the backward is
poisoned. One step corrupted every decoder weight; next forward died at the
prec_chol guard (this killed every pyramid run + masked itself in nan_hunt v1,
which imported the study module and executed its training loop AT IMPORT).
Fix: floor t INSIDE the ratio (xlogy(t, t.clamp_min(1e-30)/λ)) — forward exact,
bad branch gradient exactly 0. Regression theorem T11. 300 anomaly-mode steps
clean at lr 2e-3 post-fix.

**11-agent adversarial audit (wf_c4db690d, ~700k tokens, all findings
numerically reproduced, 0 rejected). Confirmed + fixed:**
1. **[critical] prong-1 ε placement** — `p.clamp_min(ε)` in the log term +
   raw `+p` linear term ⇒ d(kl)/dp = +1 EXACTLY for all p<ε: a wrong-SIGN
   repulsion from uncovered clusters (measured: descent step pushes coverage
   2.9e-6→5.7e-7; the additive form pulls it to 1.4e-5). Inverted the σ-study's
   'missed galaxy screams' capture mechanism. FIX: λ = p + ε additive
   background in prong 1 AND losses.density_kl (which had a dead zone).
2. **[major] prong-2 sum-vs-views mass conflict** — NLL on the SUM of bands
   (mass nb·N) fights prong 1 (each band = full-mass-N view); measured joint
   optimum c* = 0.846 (nb=3) ⇒ systematic per-band mass deficit + mass_ratio
   structurally stuck at ~2.5 (behavior study measured the same stall
   independently: 7.0→4.24). FIX: intensity = MEAN of band views (mass N when
   every view calibrated) in prong 2 + eval_nll.
3. **[major] pyramid cap gate dropped the dense path's `cap_ok |
   (first_active==j)` fallback** — 88.3% of N=512 samples lost prong-1 gradient
   in EVERY band under default gates. FIX: fallback restored.
4. **[major] width-head hard clamp freeze** — clamp(0.2,6.0) has exact-zero
   gradient at saturation; Adam momentum overshoots into the dead zone and the
   kernel width freezes (verified bit-exact over 3000 steps; NLL spike
   incentive drives INTO the bound). FIX: sigmoid-bounded widths behind
   cfg.width_sigmoid (init-matched; default False = it8-ckpt byte compat).
5. **[major] ragged_frame confidence wrong for the prolate class** — top-gap
   only (filament: 0.99 vs canonical 0.07). FIX: full canonical parity (min of
   two local gaps, skew fallback via segment-argmax node sign, 0.5 degeneracy
   penalty, defensive eigh detach, cross-product det=+1 — no in-place-after-det).
Minors fixed: prong-3 den additive floor (1% of n·peak_σc render scale — the
1e-12 clamp left a measured 1e6× gradient-amplification window), l2_0 no longer
logs fake 0.0 when gated, loss init graph-connected (float-0.0 backward crash),
kde_target_ragged uniform-qcounts assert. Deferred (documented, it10 queue):
iso-path base_sigma ignored; fp32 render underflow blinds source-NLL beyond
~19σ_k (mitigated: mean-of-views keeps the coarse band's reach everywhere);
dipole moment ≡ 0 (anchor = centroid) and trace moment ≡ N — two dead/degenerate
encoder channels. MACE hardening (LN on cubic contraction invariants +
tanh-bounded gates) kept behind cfg.mace_bounded (default False for it8 compat).
Behavior study v1 (pre-fix): B1 ✓ (all bands' KL fall), B3 ✓ 0.69 coarse-alone
shape-R² (NO collapse — the pyramid does what it was built for), B4 ✓; B2/B5
failures = findings 2 (mass stall) and 1 (dwarf abandonment: ε-clamp cut the
capture pull; min ρ̂ reading was floored by +ε in the tracker — now raw + p5).

### it9 ROUND-2: adversarial verification OF THE FIXES (wf_0b3b0b74, 20 agents,
### ~1.17M tokens, 19 confirmed / 0 refuted — every fix re-verified numerically)
The fix set itself was audited by a 3-lens review (math / gradients / parity)
with per-finding adversarial verification, plus a structure-fit debugger.
**Fixed in round 2:**
1. **Prong-2 mass DoF removed (major)** — the 2b quadratic anchor at finite
   weight provably CANNOT pin m_b=N against the NLL log term (stationary point
   m_b/N = (1+√(1+8nb))/4 = 1.5 at nb=3, reproduced to 4 digits; my 'pins
   exactly' comment was mathematically false). Fix: detached per-view mass
   renormalization inside prong 2 — the NLL becomes a PURE placement force
   (σ-study role), 2b becomes the only mass force and then does pin.
2. **live-view divisor (major)** — mean-of-views must divide by the per-sample
   count of content-LIVE views, not static nb: with γ=3 gating, 99.6% of N=8
   have a dead coarse band and the lone live band's mass was driven toward
   nb·N (the sum-vs-views conflict resurfacing per-sample; gate stats measured
   on the real bank to the decimal).
3. **eval_nll parity trio (major)** — now applies the content gate (train/eval
   scored different view sets), uses live-count views-mean ONLY for pyramid
   ckpts (multi_sigma ckpts keep their sum semantics — a forced mean biases
   cross-iteration selection by ~log nb), defaults ε to the ckpt's nll_eps.
4. **ratio-underflow NaN branch (minor)** — t/λ can underflow fp32 to 0 for
   huge λ, reopening the T11 0/0 (t=0) or a -inf forward (t>0); ratio floored
   (T11 extended).
5. **mass-cal gating (minor)** — gated bands (m≡0, zero grad) contributed a
   frozen (0−1)²=1 that buried live signal ~nb× under heavy gating; now
   masked by act_any.
6. **prong-3 floor N² growth (minor)** — floor ~N² vs signal ~N (local
   occupancy ≈1 at fine blur regardless of N; p90 floor share already 39% at
   N=512, prong soft-off at N≈1500): now occupancy-corrected
   n_eff = clamp(N(σc/R)³, 1, N).
7. **MACE joint-LN cross-coupling (minor)** — one exploding invariant family
   monopolized the shared LayerNorm; → GroupNorm(8) per family.
8. **ragged skew-fallback (2 minors)** — index_reduce_ is beta + CUDA-
   nondeterministic (crashes under use_deterministic_algorithms) and summed
   tied signs (dense picks first argmax): → per-bucket dense argmax/gather,
   the same primitive as canonical_frame.
9. **density_to_graph rho³-lattice pass (2 majors, pre-existing 'task #19')** —
   the final lattice recentering DESTROYED sub-cell accuracy for kernels
   narrower than ~1 cell (measured rmsd == the h/2 quantization floor; FoF
   amplified it into spurious edges), compounded by the ~2× RMS bbox; fixed
   with the verifier's ANALYTIC 9³ local refinement (rmsd 0.108→0.0007,
   deg_hist_l1 0.500→0.188) — **test_structure_fit now 8/8, first time green
   since it4a; thresholds were correct and stay untouched.**
**Documented, deliberately not changed:** additive-ε KL gradient concentration
(one uncovered cluster = 58-86% of the prong-1 grad norm — this IS the designed
'scream', bounded by global clip; the σ-anneal is the systemic answer);
ε capture horizon ~17.5 Mpc for the fine band (coarse view covers via the
views-mean); width-sigmoid slope parity −20%/+8% at init (cosmetic) and
sigmoid saturation recovery ~21-36k steps at the extreme bound (vs ∞ for the
clamp). Full suite after round 2: **74 passed, 0 failed.**

### GALAXY DATASET (2026-07-08, user spec): data/bank_galaxy10k.pt
`galaxy_gen.py` + `export_galaxy_bank.py` + 11 tests. 10k galaxies (E 20% /
S0 10% / S 36% / SB 25% / Irr 10%), each a parameter set resampleable at ANY n
(sample_view(p, n, seed)); per-star masses (Pareto tracers, EXACT water-fill
Σm = M_scale to machine eps, M_scale log-U over 3 dex) + central BH = heaviest
node (3.2-10% of total; feasibility theorem n > 1+1.05(1−bh)/bh). Per-star
DECOMPOSITION GT: comp ∈ {bh, bulge, disk, arm, bar, halo, gc, clump} + sub id
(arm/cluster/clump index) — the mock-ladder targets for per-level N_j/PCA
heads. Edges: DISTANCE-kNN union k=8 (user decision: forces are the LEARNING
TARGET — a force graph both leaks the physics and made the BH a universal hub,
degree 318/512 measured; large-scale interactions live in the multi-hop
network). 1 galaxy = 1 connected graph (giant component; kNN union keeps
~100%, drop rule nearly never fires; `connect="bridge"` single-linkage option
exists). BFS region sampler (exact size, connected, raises on undersize).
13-agent adversarial review, 10 confirmed 0 refuted, all fixed or dissolved:
mass non-conservation (22% loss at n=64 — the water-fill rewrite), arm
radial-spoke artifact (~5% of arm stars — truncated radial draw), unrealizable
n_gc (realized-cluster adaptation), force-graph composition bias 32%/34%
halo/gc (dissolved by distance edges), stats pooling, silent BFS undersize.
Preview: data/bank_galaxy_preview.html.

### it8_mace 50k BASELINE RECORD (landed 2026-07-08, step_50000_final.pt)
The collapsed-baseline era formally closed. Ladder: strict reload OK; L2 vs
random 0.001-0.009 (all 4 σ, bar 0.5) — reconstruction excellent; gate FAIL on
slot purity (B2 pur 0.24 / ovl 0.44; equivariance fine so3_p999=8e-5, refl=0).
Retrieval: N=512 PASS 2.3-2.9% top-1 (~30× chance, p≈0); N=64 0.44% ≈ 88% of
the 0.50% oracle ceiling (fixed 2% bar known-miscalibrated; oracle-relative =
healthy). eval_nll (held-out, sum semantics): NLL/src −4.37/−3.54/−2.06 @
N=8/64/512, mass_ratio 1.00-1.12, rho_p5@512 = 0.075. Graph decode: match_frac
0.48/0.25 @64/512 (it4 plateau — architectural, K≪N).
**THE COLLAPSE, FINAL FORM (info matrix):** b3 ALONE shape-R² 0.98-0.99 at
EVERY σ incl. 8 Mpc; b2 at N=512 dead (0.08→0.00, read_zero 0.79); b0 alone
0.78 @8Mpc. Usage: b3 activeK 48/48, agree 0.88. This is the number the it9
pyramid must beat: coarse-band-ALONE R² at coarse σ ≫ 0.78 with b3-alone ≪
total (CPU behavior study already shows the mechanism works: 0.67-0.85).

### GALAXY BANK v2 (volume views — user spec, 2026-07-08 evening)
Galaxies now FIXED realizations of 1k-10k stars (params + star_seed); a view
at N = volume sample: random star center, M(N) = max(N, S·(N/512)²) nearest
stars, thinned to N; N ≥ 512 → the whole galaxy. N is a SCALE DIAL (measured
extent frac: 0.07 / 0.19 / 0.24 / 1.00 at N=8/64/128/512) — matches the U-Net
adaptive-depth doctrine (small N = shallow ladder) and makes cross-view
identity literal (same stars, different windows/thinnings). BH force-included
whenever inside the volume (always, for full views; its mass share of a
thinned full view is bh/(bh+(n/S)(1−bh)) ≈ 0.1-0.6 — thinning keeps absolute
masses). Bank: ns=(8,64,128,512) × 2 views, 12 tests green, 83 s build.

### it9.5 SESSION (2026-07-08 late): struct blockers fixed + volume-tied scaffolding
**User decisions recorded:** cumulative/innovation composition with BASE TRUNCATION
(active bands = contiguous suffix {j_min..2}; band j scored at its own σ over its
active samples on the DETACHED prefix; base scored alone at its σ; ONE mass anchor at
the base; masking a middle band is ill-defined — only the base truncates). Two gates
before the cumulative KL can be coded: (1) mass mechanism — signed-DoG vs TRANSPORT
composition (user's three constraints tip B: ρ≥0 is hard-required by prong 2; signed
structure belongs in the potential/force loss, not the density; transport is the
operator/JEPA substrate — σ→0 leaf = N unit-mass points = structure-trunk target);
(2) galaxy scale skeleton (σ-ladder from component scales + unsupervised plateaus,
frame_scale doctrine check, γ calibrated to the extent dial). Decision 2 defines
decision 1's stages. Training domain = galaxy bank (laminate 50k = legacy baseline).

**Struct-trunk blockers FIXED (all 7 from the two adversarial reviews):**
1. CRITICAL n_sel: unique+argmax over TIED counts always picked min N → trunk only
   ever trained on N=8. Now uniform random over distinct sizes per step.
2. MAJOR memory: pair budget cfg.struct_pair_budget (K·N² ≤ 2^20 default → K=4@512)
   + torch.utils.checkpoint per relaxation step (cfg.struct_checkpoint, numerically
   identical, grads verified equal in test).
3. MAJOR curriculum: _visible now unlocks from each sample's own coarsest LIVE band
   (first_live, mirror of first_active) — content-gated samples were invisible-yet-
   supervised for early steps.
4. _visible now receives the EFFECTIVE n_steps (forward override honored).
5. make_init blob cached per (N,device,dtype) — was an ~N-iteration python FPS loop
   EVERY step.
6. RBF underflow: distances normalized by 4× per-graph median NN spacing (detached)
   before the shells — features were exact-zero at blob radius ≫ cutoff.
7. encoder_cuet_layers validated (≥0 assert); painn+non-default warns (knob is
   MACE-only).
Tests: test_structure_decoder.py 6→11 (curriculum, n_steps override, blob cache, RBF-
alive-at-scale, checkpoint-parity+grad-flow). Suite 100 passed / 1 skipped.

**Decision-independent scaffolding landed:** `_bank_tensors` (train_e7) — one loader
for laminate d['bank'] AND galaxy volume-view d['views'] banks → {N:[num,N,3]}; both
samplers + ProbeSet now speak bank_galaxy10k.pt (per-star masses/comp deliberately NOT
in the training path yet — unit-mass KDE is the theorem contract; mass-weighted target
is a separate unmade decision). `losses.band_suffix` — the volume→depth map (act
suffix by construction on a strictly-decreasing ladder, finest band always live,
j_min = base); test_volume_tied.py (9 tests).

**In flight (wf_596c24bc):** Action 2 GPU step profile (it9.5 envelope, struct fixed,
CPU/GPU split + 12-core DataLoader-offload feasibility); Action 3 galaxy constants
(component scales, ladder×γ gate/co-activation matrices, cutoff, frame_scale); Action
4 transport-vs-DoG derivation race ×2 lenses + adversarial judge → cumulative_spec.

### it10 TRANSPORT COMPOSITION LANDED (2026-07-08 night; e7/CUMULATIVE_SPEC.md)
Decision workflow (wf_596c24bc, 5 agents, 643k tok): BOTH independent derivation
arms + adversarial judge converged on TRANSPORT (children-of-detached-prefix,
softmax mass fractions, tanh Mahalanobis-bounded offsets α=2, parent-relative
widths with EXACT identity init). Signed-DoG rejected on the REAL code: judge fed
λ=−10/−100/−1000 into e7.losses.density_kl → loss −80/−170/−1070, gradient +1
INTO the dig (silently unbounded below through the existing xlogy floors); plus
clip-laundering (+8.8% phantom clipped mass invisible to the analytic anchor) and
the penalty–discovery conflict (W_NEG×10 killed dwarf discovery 0.013→0.97 while
negativity WORSENED). Lemma 1 (re-derived by judge): transport IS the entire
R2-safe region of the signed family — the dichotomy was false. Races: transport
wins at parameter parity (KL1 12×, dwarf 29×, zero negativity, mass fp32-exact).
JUDGE CAVEAT #1 (run bar): the toy's bit-identical base purity will NOT hold at
e7 scale — encoder/decoder-trunk/geometry-head are SHARED across bands (multi-
task interference, not laundering) → base-alone KL@σ_base is a MANDATORY bar.
Judge refutations recorded in the spec §0 (incl. m2's 3.8× honest prong-1 cost
at c=4, race-unverified identity init → T14 now proves it, m1's 16% finite-
weight base-mass slack → mass_ratio_base bar + base_mass_renorm flag).
IMPLEMENTED (all default-compat: compose="views" byte-identical, T21):
config it10 block (compose/children_per_kernel/child_offset_alpha/child_frac_
floor/child_centroid/child_width_mode/base_mass_renorm/disc_* ; pyr_cons 0.1→
0.01 auto under transport); density_decoder refine() + mass_gate/flat_kernels/
cat_kernels/compose_cumulative/assert_nonneg_mixture; phase0_step_pyramid
transport branch (prong 1 scores cums[j] at own σ; prong 2 = placement-only NLL
on C_last, scl-renorm + live-division DELETED — mass DoF is gone structurally;
prong 2b = ONE base anchor + mass_ratio_j structural monitors ≡1.000; prong 3 on
adjacent cums, near-structural at 0.01); finest band ALWAYS live under transport
(band_suffix fallback, train/eval parity incl. eval_nll); model.decode_bands
routes cumulative (density_at_query[j] = C_j — info-matrix off-diagonals become
refinement curves); eval_nll scores C_last for transport ckpts; galaxy-bank
loader in eval_nll. THEOREM BATTERY e7/tests/test_compose.py T13–T22 (12 tests):
mass exactness (incl per-parent, smoothing-conserved — tolerance conditioning-
bound, documented), identity containment (validates parent-relative widths), loss-
topology purity (base loss never sees refine heads; massless-prefix children
gradient-INERT; finest-band params leave coarser cums bit-identical in eval),
multipole leak ladder (free slope ~2, centroid ≥3.3), positivity+NLL health @1e5
pts under anomaly mode, fraction-floor revival ≥100×, signed-field mine negative
control + shipped guard, truncation==sequential-reference on mixed j_min, views
ckpt-compat + seeded determinism, symmetry break. SUITE: 112 passed / 1 skipped.
GALAXY CONSTANTS (e7/GALAXY_CONSTANTS.md): ladder (4.0, 1.26, 0.40) u, region
(7.6, 2.4, 0.76), kmax (6,24,48), γ=2 (dominates coverage), frame_scale=15,
cutoff=2.0 + kNN(k=3)-union fallback REQUIRED (isolation is physics: 18.7%@N=512
— pre-registered <2% rule UNSATISFIABLE at any affordable cutoff), σ_floor/ceil
retune → ~0.013/0.55 frame units, dead-frac 36%@N=8 → finest-always-live (wired).
Gates NESTED ⇒ co-activation = live_j (pyramid glue intact at every N).
PROFILE (e7/PROFILE_IT95.md): 622ms/step (1.61/s), backward 65%, GT-prep 1.1% ⇒
CPU/DataLoader offload REJECTED on evidence (Amdahl ×1.01); levers = call-count,
28k launches/step from float() log extraction, AMP. struct_pair_budget default
2^20→2^19 (OOM cliff measured at n_sel=512; 2^19 → 24.2GB, ~2% cost).

### it11 LAUNCH (2026-07-08 session close — user hail-mary)
USER σ override: (0.3, 0.15, 0.05) bank units ("the derived ladder is too
lenient"); galaxy transport 20k @ per_n 38 = 26.6GB probed peak (32/38/44 →
23.2/26.6/30.0 GiB). Run: e7/runs/it11_full20k; script scratchpad/
run_it11_full20k.sh. New: --edge-knn 3 kNN-union isolation fallback (tested,
legacy no-op at 0); _bank_tensors filters ~0.6% undersized ragged galaxy views;
ragged phase-boundary gate capped at max_batch 64 + empty_cache (it8 pattern).
Flagged physics at this ladder (measured): every σ ≤ the n_eff=1 crossover at
large N → prong-1 KL runs outside Gaussian validity at N=512 (lean on ε-capture
+ NLL); cap gate ⇒ N=512 scores base only; content gate ~always-on ⇒ volume-
tied depth dormant; query-jitter floor (0.02 can = 0.3 bank = 6×σ2) is the
first suspect if kl_2 stalls. Run bars: mass_ratio_j ≡ 1.000 fp32 ∀j>j_min
(transport invariant), base-alone KL vs early trajectory (shared-trunk
interference caveat), so3/refl gate, N=512 abandonment p5. it10 laminate A/B
killed at views step ~800 by user order (transport arm never ran — acceptance
A/B still owed if wanted). Encoder fleet: 6/6 arm memos in scratchpad
campaign/; judge in flight at close (resume wf_cc55c6d8 — arms cached).

### it12 ENCODER DECOMPOSITION v1 — scale-anchored band reads (2026-07-09)
Adjudicated spec (e7/specs/encoder_decomposition_spec.md) build_order 1–7
landed, ALL flag-gated with byte-identical legacy defaults (it11_full20k runs
from this tree — verified: seeded phase0_step_pyramid fingerprint unchanged
with flags off; slot codes/centers/keep, RNG stream, act_frac, nll, mass_ratio
all bit-equal pre/post). New config (defaults = legacy): band_tap=() (galaxy
(4,1,-1); -1 = pre-MP routing tap; non-increasing, validated vs encoder_depth),
band_read_cutoffs=None (galaxy (8.0,4.0,1.26) = σ_{j−1} octave-reach rule, BANK
units, cutoff doubles as the coarse count scale), band_read_scales=2,
band_read_vocab="kde", band_read_mode="augment"|"sliced" (v2 purity dial),
band_read_knn_cap=0 (deterministic k-nearest cap, NOT the spec's stochastic
reweighting), band_phys_mask=False (bands ≥1 zero broadcast |dip|/|quad|),
band_scale_cond=True (log(2R_rms/σ_j) covariate; inert until the read path
activates), gate_content="off"|"weights", gate_kappa=2.0, gate_wfloor=0.1,
slot_adaptive_exp=2/3 (ADDENDUM divisor rule: per-band/scalar exponent in
K(N)=clamp(round(kmax·(N/256)^exp),2,kmax); galaxy fine band → 1.0 with kmax
sized for S_fine ≈ N/4). Mechanics: _run_mp(collect=) taps the h stream (0e-
legal, judge audit §0.7) shared dense/ragged; band_reads_ragged emits per-band
[logc_{σ_j}, logc_{σ_j}−sg(logc_{σ_{j−1}}), log1p(deg)] (+log1p anchor radius
band 0) — the sg matches CUMULATIVE_SPEC's detached prefix; compose_band_
contents is the ONE composer for model.forward + both ragged steps + eval_nll;
losses.content_weights/octave_excess (unit-weighted LOO KDE, M≤128, jitter
null, RNG hash-seeded from lex-sorted rounded coords → deterministic,
permutation-invariant, label-free; dead-octave guard: fine field < 1e-6 of
coarse energy ⇒ X=0) + content_prefix/hard_live_bands (monotone D_j, hard set
contiguous by construction — v1 consumes WEIGHTS only); prong-1 KL gets
am·w_j weighted-mean under gate_content="weights", logs gate_X/gate_w/efloor_j
(zero-innovation floor, judge mod b) and kl_j_minus_floor; slots._load_from_
state_dict zero-pads new project_in columns (legacy ckpts strict-load, outputs
bit-exact — pos_features pad inserted before the trailing coord columns).
TESTS e7/tests/test_band_reads.py T-E1..T-E9 (+knn-cap, sliced shapes,
adaptive-exp addendum; T-E10 = run-time bar, explicit skip): tap gradient/
content purity exact, 0e invariance + dense/ragged bitwise read parity,
sub-σ blindness (band2/band1 response ratio >5 on centroid-preserving
redraws), sg-detach, gate determinism/monotonicity, covariate probe R²>0.999,
legacy byte-compat + zero-pad hook. Suite 132 passed / 2 skipped. Spec
refutations recorded: arm2's "logR readable from any read" false (arm4
resolution-matched read logR R²=−0.03); arm1 headline +0.12 is a +0.05..+0.12
range; arm3 dominated by Euclidean band-KDE. NOT armed in it11 (flags off);
2k A/B protocol per spec §6 (legacy | taps | taps+reads | +gate; bars i–v,
sliced flip decided on TRAINED band-0 oct2 R² > 0.3).

### it12 LAUNCHED (2026-07-09, run e7/runs/it12_full20k, per_n 48 = 25.4GB probed)
THE FULL STACK: judge ladder (4.0/1.26/0.40 u, region 7.6/2.4/0.76, γ=2) — the
head-to-head vs it11's fine ladder (killed at step 14.9k by user order, ckpts
kept); USER DIVISOR COUNTS: kmax (6,24,96), K=1 kernel/slot, c=2 children
(C_2 = 168 atoms ≈ N/3 @512, leaf mass ≈3 = the trunk handoff quantum; render
5.7× lighter than it11 → per_n 38→48 at LOWER memory), slot_adaptive_exp
(2/3,2/3,1.0) — fine band S ≈ N/4 at every N; ENCODER BAND READS v1 (agent
build, 132-green): band_tap (4,1,-1), band_read_cutoffs (8.0,4.0,1.26),
phys_mask ON, scale covariate, gate_content=weights (extent=existence,
content=scoring; efloor_j/kl_j_minus_floor logged); TRANSPORT + base_mass_renorm
from step 0; σ-ANNEAL TRUNK (race-validated: matched 1.000 vs 0.68 chamfer trap):
struct_objective=anneal (closed-form σ_t-MMD ladder 2·R_rms → 0.3·NN, chamfer/
pairdist = metrics), struct_init=cascade ('sample the anchors': largest-remainder
mass replication of C_last, detached); mass_far monitor (the canvas-blind-mass
finding: it11 @10k parked kernel mass at |μ|≫canvas via broken b0 anchors at
N=512, geo/r2_b0 = −2.46 — every prong structurally blind to it; it12 bar:
mass_far ≈ 0). Codex round fixed pre-launch: smooth_mixture mass identity
(w_fac from FINAL L2; selective cholesky_ex jitter ladder — blanket jitter broke
T10 semigroup), 3× graph-connected zero-loss inits, run_verification unreachable
block. Suite at launch: 134 passed / 2 skipped (T23-T26 σ-anneal battery + 14
band-read tests T-E1..E9). it11 partial readout owed from step_14000 ckpt.

### it12 HOTFIX + RELAUNCH (2026-07-09): σ⁻³ MMD scale bug (user-caught)
User flagged unhealthy losses @1.9k. Diagnosis: the raw closed-form σ-MMD carries
(4πσ²)^{-3/2} — value ~1e5 on struct_n=8 draws (fine canonical σ ~0.007); total
loss 8.8k→176k was the struct prong ALONE; under grad_clip 1.0 it monopolized
the clipped budget on fine draws (starving all prongs; rankme 153→11 confounded)
and blew the trunk up (chamfer → 5.6e5). Race never saw it (MMD was the sole
objective there — scale-free by construction). FIX: mmd_sigma_rel — normalize by
the DETACHED gt-self-energy at the same σ (cancels the prefactor exactly; every
anneal step = O(1) relative field error at its own scale; density_l2_rel
analogue). T23b regression (O(1) across 3 σ decades). HEALTHY under the noise:
kl_0 0.088 vs floor 0.90 (base fitting), act_frac_0 0.35 (volume dial LIVE),
gate_w2 ~0.51 (content weights silencing dead fine octaves), mass_far ≤0.07,
so3/refl exact 0. Suite 135/2. Relaunched fresh (10% sunk).

### it11 PARTIAL READOUT @ step 14000 (killed run, fine ladder 0.3/0.15/0.05)
CPU ladder, 48 views/N: NLL/src −7.91/−7.64/−4.39 @ N=8/64/512; rho_p5 47.2/52.3/
0.25 — the fine ladder EXPLAINS SOURCES superbly at small N (p5 ≈ 50 = every dwarf
view's stars sit on ρ̂ ridges) but weakens 200× at N=512 (p5 0.25). Per-band
cumulative KL at N=512: 2.98/4.08/6.01 — poor field fit at full views, exactly the
σ-study prediction (all three σ below the Poisson crossover at N=512 → KL outside
its validity region there; base-only scoring). TRANSPORT INVARIANT IN THE WILD:
mass C_0 = C_1 = C_2 = 1.055·N exactly at every level (T13 structural conservation
holding on a real checkpoint; the 5.5% is the un-renormed base residual — eval
composes without base_scale). VERDICT SHAPE: it11 = a source-regime/placement
specialist; the field-fit half of the program needs the judge ladder — it12 v3
(running, step ~6.6k) is the head-to-head arm.

### it12 POST-RUN AUDIT (2026-07-12, dual-review: Claude + GPT-5.6-sol ref sessions 019f56cb/019f56d8)
Plan + full defect list: e7/specs/it13_contract_repair_plan.md. Eval-repair code
landed: probe.py (transport C_j scored directly — the old prefix-sum re-cumulated
cumulatives; cap first_active rescue; r2med/r2n modes), eval_info_matrix.py
(C_j rows + Δ, galaxy banks), NEW eval_base_alone.py / eval_struct_ablation.py /
eval_retrieval_galaxy.py / eval_probe_audit.py. All numbers below on the frozen
step_20000_final.pt, bank_galaxy10k.

MEASURED (deployment semantics unless noted):
- MASS: eval_nll mass_ratio 1.148/1.181/1.146/1.146 @N=8/64/128/512 — the raw-base
  drift IS deployed (train/decode divergence D1 empirically confirmed). Drift
  concentrates in fine-base samples (first_active=2: 1.17-1.24; b0-base: 0.97-1.15).
  KL shape reads are ~insensitive to the 15% scale (raw vs massnorm ≈ equal) —
  it's an NLL/mass-calibration defect, not a shape defect.
- NLL: −7.23/−7.26/−7.64/−4.58; rho_p5 20/16/118/0.25 — N=512 remains the weak
  regime (it11: −4.39/0.25; judge ladder bought little at 512).
- PROBE (corrected): the −1359 R² was artifact (probe re-summed cumulatives) but
  corrected b0/b1 own-σ shape R² is still deeply negative (b0@512 ≈ −5..−8 =
  6-kernel capacity vs (2R/σ0)^1.5 ≫ 6; b0@N8 is a 3-sample cell). C_2: 0.77@512,
  0.46@128, 0.14@64, −0.35@8. Run-to-run: density metrics reproducible to ~1e-7
  (cuet bit-noise); geo RIDGE R² catastrophically unstable at 64 views (r2_scale
  0.18↔0.82 across bit-identical runs; training's 0.985 = one draw of a high-
  variance statistic). At 256 views (stable): r2_scale 0.97, r2_b1 0.999,
  r2_b2 0.96, r2_b0 = −2.2 ROBUSTLY (pred_err_b0 0.175 vs 0.076/0.049) — the
  it11 broken-coarse-anchor signature persists.
- INFO-MATRIX (C_j rows): N=512 Δ10/Δ21 ≈ 0.00-0.04 at EVERY σ — refinement adds
  ~nothing at 512; the deployed fine field is the 6-kernel base render. Small-N Δ
  rows are population artifacts (C_j empty for deeper-base samples) — condition on
  first_active before reading.
- BASE-ALONE KL (by N × first_active): base healthy at own σ everywhere (0.01-0.09)
  EXCEPT N=64/base-b0 = 0.83 (sparse giants, 11 samples). kl_fine_cum for base-b0
  samples: 1.5-4.0 ≫ base — F8 REINTERPRETED: not "innovation compensating the
  base"; the fine field at large N is simply unsupervised (cap gate excludes N=512
  from kl_2 forever: S2·K=96 can never pass; only NLL@0.1 + cons@0.01 touch it)
  and the children add no shape. cons_1's rise = drift in an unsupervised regime.
- STRUCT ABLATION ({cascade,blob}×{gt,none,pred} + shufcode + initonly + steps=20):
  (a) pred bound ≈ gt bound on everything → the D2 leak fix is a DROP-IN;
  (b) no-bound survives but leaves a real escapee tail (3-5% escape, max_r 4-6×)
  at N≥64 (not N=8);
  (c) CODE SHUFFLE ≈ INTACT at every N (match 0.3137 vs 0.3137 @512) — the trunk
  ignores code content (anchors+init only);
  (d) INIT-ONLY BEATS THE TRUNK on chamfer/rmsd at every N (0.175 vs 0.218 @512);
  the 5 trained steps buy match_frac (+0.01..+0.11) at the cost of field fit and
  ALL the escapees; (e) 20 eval steps DIVERGE (match 0.14@512, escape 26%@128) —
  the trunk is baked to its 5-step schedule. Verdict: it12's structure decoder ≈
  deterministic density quantization; the learned trunk is not yet earning its
  weight — a trained-longer-anneal trunk is an it14-candidate arm, not it13.
- RETRIEVAL (same-galaxy cross-view, NEW eval, 512 galaxies): top-1 11.5% @N=512
  (59× chance, p≈0), 6× @128, chance @8/64 — identity lives in the codes at full
  views; small-N is view-information-limited (oracle baseline still owed).
- probeho/ during it12 training pointed at the LAMINATE eval bank (cross-domain) —
  ignore those curves for it12.
STILL OWED (Phase 1): T-E10 trained-leakage + T-E11 slot-conditional probes
(gate it14), galaxy/pyramid-aware run_verification, child-saturation/fraction-
entropy reads, retrieval oracle for the galaxy bank.

### it12 AUDIT ADDENDUM: T-E10/T-E11 on trained codes (2026-07-12, eval_leakage.py)
Probe plumbing note: probe.py's raw ridge (λ=1e-3, unstandardized 320-dim codes)
returns pure noise on these inputs (shuffled controls −5..−14k R²) — eval_leakage
uses a standardized λ-CV ridge; the same fragility explains the unstable
geo/r2_* training curves (standing fix owed in probe.py's _ridge_r2).
- T-E10 (band × octave R², octaves coarse→fine):
  N=64:  b0 [0.78 0.35 0.11] | b1 [0.86 0.80 0.66] | b2 [0.84 0.57 0.71]
  N=512: b0 [0.66 0.42 −0.12] | b1 [0.63 0.48 0.33] | b2 [0.78 0.43 −0.06]
  REGISTERED BAR: band0→oct2 > 0.3 would force the sliced flip — measured 0.11/−0.12
  ⇒ v1 augment read KEEPS; no coarse-band fine-leakage in trained codes (b0→oct1
  ≈ structural adjacency). Bands are upward-leaky (b1 reads oct0 at 0.86) — fine
  bands carry coarse context, consistent with cumulative composition.
- T-E11 (slot code → own written-node [log count share, log RMS radius, log mean
  NN dist]; global-permutation control):
  N=512: real 0.71/0.70/0.67 (b0), 0.84/0.73/0.71 (b1), 0.77/0.77/0.91 (b2) vs
  shuffled ≈ 0.00. N=64: weaker but real (b2 0.25/0.62/0.75).
  ⇒ REFUTES strong-F7: slot codes DO carry slot-local content; the near-zero
  code_shuffle usage probe means the DECODER underuses it, not that it's absent.
  it14 framing shifts: objective/decoder-side usage, not encoder capacity.
  Caveat: control is code-permutation; a center-only predictor (content beyond
  position) is the sharper null, still owed.
- run_verification.sh now has a GALAXY MODE (pass the bank as arg 2): deployment
  NLL+mass, corrected probe, base-alone KL, C_j info matrix, same-galaxy
  retrieval (verdict bar ≥10× chance, p<1e-6, N=512 meanstd), struct ablation,
  T-E10/E11. Laminate ladder unchanged for legacy ckpts.

### it13 2k FACTORIAL + codex round-3 NO-GO (2026-07-12 late, session 019f578f)
4 cells (A=it12 semantics, B=fraction mass, C=pred bound, D=both), 2k each.
Trainer: B/D >> A on KL (0.035/0.042/0.106 vs 0.093/0.318/0.881), cons (10-27×),
NLL (−7.85 vs −6.77), rankme (36.8/49.4 vs 6.0 — decoder code-USE confirmed by
fixed-anchor shuffle damage 0.58/0.89/0.24 vs A's 0.035/0.14/0.04 @512); C alone
worse than A; D deployment mass 1.08@512/1.11@64 CONVERGING vs A drifting 1.31.
CODEX REFUTED the launch: (1) BLOCKER — fraction-mode trainer NLL kept it12's
bare −Σlogρ/N (valid only under GT renorm's constant mass); with learned N̂ the
log term inflates N̂ against 2b (scalar equilibrium N̂/N ≈ 1.145 ≈ observed
plateau) ⇒ the 2-3% mass bar was UNREACHABLE. FIXED: fraction mode now uses the
full Poisson (∫ρ̂ − Σlogρ̂)/N (train ≡ eval_nll); TM6 parity test + TM3
strengthened to real decode_bands parity (codex: old TM3 compared the helper to
itself). 20k was launched pre-verdict and KILLED at ~30min per no-go.
(2) UNEXPLAINED: fraction cells collapse the FIXED mass-normalized probe on
base/mid bands (r2n_512_b0 −45 vs A's +0.90) while trainer KL improves — must be
explained/eliminated on the repaired D smoke before relaunch. (3) my "10×
chamfer" was a cross-N snapshot comparison (A@512 vs B@8) — the spec's own
caveat; matched-N deployment: B better at 64, WORSE at 512 (0.252 vs 0.199).
(4) mass_far in B rises 0.001→0.010-0.012 (real channel: means unbounded, far
mass only competes via fixed N̂ — not forbidden); needs a tail-mass evaluator.
NEXT: repaired D 2k smoke → all-N (8/64/128/512) deployment + base-alone by
first_active + r2n explanation + T-E11 on A/B/D + center-null control → then
20k under codex's watch-list table (in its round-3 result; thresholds per step).

### it13 D2 repaired smoke VERIFIED + probe-semantics fix + 20k LAUNCH (2026-07-12 night)
it13_2k_D2_nllfix (fraction NLL = full Poisson (∫ρ̂−Σlogρ̂)/N, TM6 parity): trainer
metrics ≈ D pre-fix (kl 0.045/0.043/0.109, cons 0.012/0.034, chamfer 0.028, so3 0;
logged NLL −6.75 vs D's −7.87 is the +∫ρ̂ term, ≈ −7.8 in old units), rankme 39.4.
Mass NO LONGER at the 1.145 equilibrium codex derived for the bare-log NLL:
deployment mass_ratio 1.016/1.104/1.066/1.049 at N=8/64/128/512 (2k; bar ≤10% @4k).
N=8 NLL −8.06 (best stratum). Base-alone by first_active: 0.01–0.07 everywhere
except known N64/b0 cell 0.53 (it12: 0.83); kl_fine_cum 1.0–4.3 for early-first_active
= the F8 cap-gate unsupervised-fine-field story, unchanged by the repairs.
R2N REGRESSION ELIMINATED (was codex's "largest unexplained result"): the fixed
probe scored the RAW mixture against a σ_j-smoothed KDE target while the loss always
scores smooth_mixture(C_j,σ_j) (train_e7.py prong 1); fraction mode pins mass, so the
NLL sharpens sources (rho_p50 ≈ 5-15k) and peak-dominated raw L2 collapses exactly
where the fitted field is GOOD. Proof, two independent ways: (1) eval_info_matrix
(smoothed) on D2: C0 shape-R² 0.97 @σ0=4.0 (0.79/0.45 @1.26/0.40) while raw r2n said
−25; (2) probe.py FIXED to loss parity (transport mode renders eval_density_smoothed
(C_l, σ_l); views mode untouched) → D2 r2n_512 b0/b1/b2 = +0.96/+0.89/+0.59 vs
control A 0.55/0.68/0.31 — the ordering FLIPS, D2 beats A on the exact bar that
condemned it (codex bar "≤0.10 below control" passed with +0.41 margin). Fixed-probe
geo ridge: D2 r2_b0 0.97 vs A −18.9 (64-view ridge is noisy — confirm at 256 —
but the coarse-anchor failure story looks gauge-caused too). Only weak D2 cells:
N=8 b0/b1 (r2n −0.18/0.29 on 3–9-view populations). Suite 143 passed/2 skipped.
LAUNCHED it13_full20k (D config, per_n 48, script e7/scripts/run_it13_full20k.sh)
under codex's round-3 watch-list (mass ≤10%/5%/4%/3% @4k/10k/15k/20k; base-alone
non-inferior; r2n now meaningful in-run via fixed probe; cons_1 ≤0.08 after 10k;
escape ≤2%; rankme ≥25@4k/≥20 after; T-E11 @4k/10k/20k; far-mass ≤1%; so3/reload).
Stale killed attempt preserved at e7/runs/it13_full20k_killed0712. T-E11 on A/B/D
+ center-null control still owed (codex Q2 — in-run 4k T-E11 covers D; A/B frozen
ckpts remain available). Round-4 concurrence package sent to codex in parallel.

### it13 FULL 20k VERDICT (2026-07-13, run e7/runs/it13_full20k, codex rounds 4/5/6)
RUN-HEALTH PASS (rc=0, strict reload, so3_p999=3e-05, fixed-panel battery on idle
GPU). SCIENCE = QUALIFIED PASS, progression to it14 endorsed; FORMAL ALL-GATES
FAIL on one row: deployment mass ≤3%@20k missed at N=64 (4.3%±0.6, 12×16-chunk
sd 0.022) and N=128 (3.5%±0.3) — N=8/512 pass at 1.9%/1.6%. The miss STANDS (no
retroactive relabeling; the falling slope 8.3→4.3 from 10k is a safety pass, not
convergence proof — the N=64 trajectory is non-monotone). Residual localized:
N=64/first_active=0 mass 1.158 on 11 samples (needs an expanded panel before any
cell-specific fix); N=64/b0 base-KL 0.397 raw / 0.450 massnorm is a SEPARATE
problem (massnorm makes it worse ⇒ not mass-caused). Headlines: fixed-probe r2n
(semantics v2) 0.84–0.99 on every eligible cell (N8/b0 0.256 = N/A low-support);
geo ridge r2_b0 0.998 @256 views — it12's robust −2.2 coarse-anchor failure
ELIMINATED (gauge-caused: supported, not causally proven without a matched
gauge-only ablation); rankme 43.4; mass_far 0.0021; cons_1 pass; NLL
−8.57/−7.70/−7.98/−4.93 @8/64/128/512, kl endpoint 2–5× better than it12.
STRUCT: trained trunk now BEATS init-only on match_frac (0.361 vs 0.304 @512,
chamfer tied ~0.20 — the it12 finding reversed, match_frac-only claim); pred
bound = drop-in (escape 0.9%, max_r 1.10 @512); code shuffle still ≈ intact ⇒
placement is anchor/init-conditioned, NOT code-content-conditioned (structural
code-use remains an it14 target). T-E11: band2 strong at both N (0.81/0.82/0.91
@512 real vs ≈0 shuffled) and ≥ it12; band0 third target negative, band1
unstable @255 rows — a band2 pass, not an all-band pass. TAILS (now productized
in e7/eval_tail_alloc.py — σ_j-relative T_t {2,3,5}, GT-KDE baseline+excess,
near-TV|T3=0, mean-only companion, per-N/band/fa strata, CRN per-view seeds,
galaxy-bootstrap CIs; TA1–TA9 + TM7 CPU tests): N64/b2 T3 0.246 [0.10,0.40]
(it12 0.29, improving), N512 base-carried@σ2 0.595 [0.56,0.63] (0.76→);
excess-over-GT ≈ raw (GT floor ≈0.03 @3σ single-star, measured 0.005–0.013);
non-gating, motivates it14. RETRIEVAL REGRESSION (real, cause undetermined):
same-galaxy top-1 @512 = 6.6–6.8% (34–35× chance) vs it12's 11.5% (59×) while
decoder code-USE rose — read-side redistribution vs identity-loss NOT
distinguishable from this evidence; codex Q2 probe spec'd (slot-matched aligned
codes → rank-64 learned metric, identity-disjoint CV, 20% non-inferiority margin
vs it12, shallow-nonlinear fallback) = it14 GUARDRAIL, not a factor. CODEX:
round-4 CONCUR (B1–B4 resolved, source fingerprint in run dir); round-5
adjudications — mass-pressure ramp RETIRED (no positive cell, N8/b2 counter),
tail-evaluator spec adopted (⇒ eval_tail_alloc), TV finite-sample null floor
≈0.090 @N512 (the D2/A N512 comparison was null-scale, withdrawn), resample
GALAXIES not rows for every CI; round-6 verdict as above, zero ARTIFACT
relabels. NEXT — it13.1 (endorsed w/ modification): frozen-ckpt cross-fitted
count-head calibrator (per-N intercept/temp or smooth log-N), validated on an
independent panel — NOT retraining; expand the N64/fa=0 panel first; N64/b0 KL
handled separately. it14 = pre-registered 2×2×2 factorial soft cap-gate × K>1 ×
S2 growth, all 8 arms, frozen calibrator applied identically, blocked seeds
(3/arm or screening+confirm), co-primary P1 = N512 base-carried@σ2 (≥−0.06),
P2 = N64/b2 T3 (≥−0.025), paired galaxy-level bootstrap, guardrails + decision
table FROZEN in e7/specs/it14_preregistration.md. Wrap-up landed this branch:
eval_tail_alloc.py + tests, TM7 parity test, probe/semantics_version=2 tag,
commit aggregation of the full it13 state. Suite 153 passed / 2 skipped.

### it14 PRE-LAUNCH MECHANICS (2026-07-23; no arm launched)

The frozen 2×2×2 design is now executable rather than prose-only. Before any
outcome existed, the previously missing levels were fixed in
`specs/it14_preregistration.md`: A = hard vs proportional soft cap supervision
at the unchanged capacity threshold (first-active rescue remains full); B =
K 1→2; C = fine S2 max 96→192 with the N-adaptive exponent held at 1. Arm bits
are ABC; `000` is the it13 training architecture and blocked seeds are 0/1/2.

Implementation: `capacity_gate.py` provides the pure hard/soft scoring contract;
`train_e7.py` logs cap weight/full-coverage exposure per band; the accepted
it13.1 calibrator is tracked and hash-pinned for identical evaluation of every
arm; `eval_tail_alloc.py` applies it without changing normalized allocation;
the launcher is dry-run by default, enforces `/data/fast` bulk temp, and runs
mandatory fixed-panel tail/NLL endpoints after every completed arm. The paired
factorial analyzer fails closed on missing arms/seeds, protocol drift, or panel
rows; inferential CIs resample both training-seed blocks and galaxy clusters. It
reports A/B/C main effects, all interactions, each arm against `000`, and the
registered mean/worst-cell near-mass and mean-only allocation-TV summaries.
Full promotion guardrails remain an explicit evaluation mode.

Validation: new/affected focused tests 23 pass; complete e7 suite 185 pass /
2 expected skips; Python compile, shell syntax, dry-run 8-arm matrix, and
`git diff --check` pass. No GPU training result exists yet, so this is a
mechanics/readiness milestone, not evidence for any factor or model promotion.
Next gate: profile `000` and worst-case `111` at production shapes, then launch
the eight-arm screening or three-seed inferential matrix without changing the
registered levels.

### it14 PRODUCTION-SHAPE GATE (2026-07-23; no science arm launched)

`profile_it14.py` now runs the real phase-2 forward/backward/clip/update path at
the registered mixed-N envelope (`per_n=48`, 192 graphs and 34,176 points per
micro) and fails closed on OOM, non-finite loss/gradients, or failure to complete
an N=512 structure draw. It refuses an implicit CPU fallback and loads the
tracked it13 control input from `specs/it14_control_config.json`, protected by
SHA-256. The first profile, while another project held 3.81 GB of the 31.32 GiB
GPU, isolated a real interaction cliff: `000` passed eight measured steps
including N=512 structure draws (21.07 GB peak), `001` and `010` each completed
a matched one-step render diagnostic (22.77 / 21.53 GB), but `011`/`111` OOMed
before the structure trunk at 25.58 GB. Thus neither K=2 nor S2=192 alone was
the blocker; their enlarged finest cumulative render was.

Resolution: `--density-checkpoint` activation-checkpoints only the deterministic
ragged query-by-kernel renders, and the factorial launcher applies it identically
to every arm. CPU tests establish exact output and gradient equality against the
direct path. The repeated matched production profile then passed both arms under
the same external GPU load: `000` median 1.093 s / 18.82 GB peak and `111`
median 1.490 s / 22.41 GB peak across eight measured steps, with finite
loss/gradient norms and all N regimes (including N=512) exercised across
warmup+measurement. Timing is contention-affected; memory and correctness are
the gate evidence. No tail endpoint or promotion claim was read. Next: launch
the registered one-seed eight-arm screening only when the shared GPU is free.
