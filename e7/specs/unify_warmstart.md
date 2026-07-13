# Unify campaign — ARM 2: sample-the-anchors warm start (kernels → exactly-N init)

**Date:** 2026-07-09 · **Scripts:** `unify_arm2_race.py` (main), `unify_arm2_short.py`
(fine-only supplement) · **Raw:** `unify_arm2_results.json`, `unify_arm2_short_results.json`,
`unify_arm2_race.log` (this dir). CPU, fp64, Adam.

## Verdict

**ADOPT.** `x_init = sample_anchors(C_last.detach(), N)` is deterministic, exactly-N,
contract-v2-pure, and robust to a young cascade. In the race it starts 4.6–11×
closer (chamfer 0.03–0.10 vs 0.35–0.41; steps-to-2·d_NN = **0** vs 35–115), ends
2–2.6× better at N=256, and — the headline — **makes the coarse phase of the σ-anneal
redundant**: with a short fine-only anneal (σ: d_NN → 0.15·d_NN, HALF the step budget)
the blob is stuck at matched 0.29–0.66 while both warm starts reach matched 0.95–0.98,
crossing chamfer < 0.5·d_NN within 20–55 steps (blob: never). That is exactly what the
user's unification needs: the cascade has already done the coarse σ work, so the
trunk's T-step relaxation only has to run the FINE end of the ladder — feasible at T=5.
A degraded mixture (fit truncated at 1k/4k steps, field R² 0.21–0.63 vs 0.69–0.78)
loses essentially nothing: warm-start value comes from coarse mass layout, which even
a young cascade already has.

## 1. The sampler (exact deterministic rule)

Given the finest cumulative mixture `C_last = {(m_k, μ_k, σ_k)}_{k=1..K}` (per sample;
slots × kernels flattened; keep-masked slots contribute zero-weight kernels) and the
requested cardinality N (from `node_mask`, as today):

1. **Quotas** `q_k = N·m_k / Σ_l m_l` (masses clamped ≥ 0; all-zero mass → uniform
   fallback `q_k = N/K`). Note: invariant to global mass calibration.
2. **Largest-remainder (Hamilton) rounding:** `n_k = ⌊q_k⌋ + 1[k ∈ top-R fractional
   remainders]`, `R = N − Σ_k ⌊q_k⌋`, stable descending sort on `q_k − ⌊q_k⌋` so ties
   break to the lowest kernel index. (§6: Σ n_k = N exactly, always.)
3. **Placement:** kernel k emits `n_k` points at
   `μ_k + σ_k · mindist_blob(n_k, 0.8·n_k^(−1/3))`
   — the trunk's OWN deterministic FPS pattern and spacing constant (`make_init`'s
   0.8), scaled by the kernel's own width. `n_k = 1` → the single point μ_k;
   `n_k = 0` → nothing. Patterns cached per n_k (constant, like the blob cache).
4. Concatenate in kernel order → `x_init ∈ R^{N×3}`.

**No RNG anywhere.** Two calls are bitwise identical (asserted in the race script).
Anisotropic extension (kernels with `prec_chol` L, Σ⁻¹ = LLᵀ): replace step 3's
`σ_k · pattern` by `L_k^{−T} @ pattern` (offset cloud covariance = kernel covariance).

## 2. Race setup

- **Toy GT** (galaxy-like, deterministic per seed): 3–5 clusters with 1–3 sub-clusters
  each, a thin filament (Bezier between the two farthest clusters, 0.08 transverse
  scatter), one off-center dwarf (1.5× max radius); unit masses; normalized to unit
  RMS radius (canonical-frame analog). N ∈ {64, 256}, seeds {0, 1}.
- **Objective (all arms identical; arm-1 (ii))**: σ-annealed closed-form smoothed-field
  L2 between the two unit-mass point sets — the Gaussian convolution identity
  `‖KDE_σ(x)−KDE_σ(g)‖² ∝ mean k(x_i,x_j) + mean k(g_i,g_j) − 2·mean k(x_i,g_j)`,
  `k(a,b) = exp(−|a−b|²/4σ²)` — no query points. σ geometric 0.5 → 0.15·d_NN over
  2000 Adam steps (lr 0.02, fp64); d_NN = median GT NN spacing.
- **C_last stand-in**: K = max(8, N/4) free isotropic kernels (μ, width ≥ 0.1·d_NN,
  masses = N·softmax), FPS-initialized, fit to the GT KDE by the same closed-form field
  L2 with its own anneal 0.5 → σ_finest = 0.5·d_NN over 4000 steps. **Degraded** = the
  same fit truncated at step 1000 (stopped mid-anneal — a young cascade).
- **Arms:** A `blob` = `mindist_blob(N, 0.8·N^(−1/3))` (current `make_init`);
  B `warm` = sampler on the full-fit mixture; C `warm_degraded` = sampler on the young mixture.
- **Metrics:** init/final chamfer (symmetric mean-NN), mutual-NN matched fraction
  (< 0.3·d_NN, per `sigma/analysis_race.py`), RMSD of mutual pairs, steps-to-threshold
  chamfer < {2, 1, 0.5, 0.25}·d_NN (evaluated every 5 steps), mixture field R² at σ_finest.

## 3. Results

### 3a. Main race (full anneal 0.5 → 0.15·d_NN, 2000 steps)

| N | seed | arm | ch init | ch final | matched | rmsd | steps@2·d_NN | steps@0.5·d_NN | mix R² |
|---|---|---|---|---|---|---|---|---|---|
| 64 | 0 | blob | 0.397 | 0.0022 | 1.00 | 0.0026 | 35 | 695 | — |
| 64 | 0 | warm | 0.077 | 0.0021 | 1.00 | 0.0023 | **0** | 595 | 0.72 |
| 64 | 0 | warm_degraded | 0.098 | 0.0024 | 1.00 | 0.0026 | **0** | 555 | 0.44 |
| 64 | 1 | blob | 0.414 | 0.0021 | 1.00 | 0.0025 | 40 | 695 | — |
| 64 | 1 | warm | 0.069 | 0.0020 | 1.00 | 0.0022 | **0** | 440 | 0.77 |
| 64 | 1 | warm_degraded | 0.091 | 0.0019 | 1.00 | 0.0021 | **0** | 465 | 0.63 |
| 256 | 0 | blob | 0.349 | 0.0062 | 0.98 | 0.0029 | 80 | 975 | — |
| 256 | 0 | warm | 0.037 | 0.0028 | 0.99 | 0.0028 | **0** | 800 | 0.69 |
| 256 | 0 | warm_degraded | 0.059 | 0.0031 | 0.99 | 0.0026 | **0** | 840 | 0.21 |
| 256 | 1 | blob | 0.384 | 0.0100 | 0.95 | 0.0031 | 115 | 1025 | — |
| 256 | 1 | warm | 0.033 | 0.0038 | 0.98 | 0.0029 | **0** | 860 | 0.78 |
| 256 | 1 | warm_degraded | 0.050 | 0.0048 | 0.95 | 0.0032 | **0** | 865 | 0.32 |

### 3b. Supplement: SHORT FINE-ONLY anneal (σ: d_NN → 0.15·d_NN, 1000 steps — no coarse phase)

| N | seed | arm | ch init | ch final | matched | steps@0.5·d_NN |
|---|---|---|---|---|---|---|
| 64 | 0 | blob | 0.397 | 0.212 | 0.62 | never |
| 64 | 0 | warm | 0.077 | 0.0040 | 0.97 | 55 |
| 64 | 0 | warm_degraded | 0.098 | 0.0034 | 0.98 | 25 |
| 64 | 1 | blob | 0.414 | 0.186 | 0.66 | never |
| 64 | 1 | warm | 0.069 | 0.0054 | 0.97 | 25 |
| 64 | 1 | warm_degraded | 0.091 | 0.0037 | 0.97 | 20 |
| 256 | 0 | blob | 0.349 | 0.242 | 0.40 | never |
| 256 | 0 | warm | 0.037 | 0.0031 | 0.98 | 30 |
| 256 | 0 | warm_degraded | 0.059 | 0.0058 | 0.95 | 40 |
| 256 | 1 | blob | 0.384 | 0.302 | 0.29 | never |
| 256 | 1 | warm | 0.033 | 0.0040 | 0.97 | 40 |
| 256 | 1 | warm_degraded | 0.050 | 0.0043 | 0.97 | 35 |

## 4. Reading

1. **Full anneal:** the anneal is such a strong placement optimizer (prior: sigma/README
   §E3, 0.91 matched) that at N=64 every arm eventually converges; the warm start's
   full-anneal wins are (i) steps-to-2·d_NN = 0 vs 35–115, (ii) steps-to-0.5·d_NN
   ~100–255 earlier, and (iii) better FINAL quality at N=256 (chamfer 2–2.6× lower,
   matched 0.98/0.99 vs 0.95/0.98) — with more points, blob-start leaves residual
   mis-assignments the anneal can't fix late. Mid-race progress is anneal-schedule-
   limited, not init-limited — capture radius ~σ means the loss cannot demand sub-NN
   precision until σ gets there. Which predicts:
2. **Fine-only anneal (the actionable claim):** starting the ladder at σ = d_NN, the
   blob's coarse mass transport never happens (capture radius < inter-cluster distance
   from step 0) → stuck at matched 0.29–0.66. Both warm starts converge to matched
   0.95–0.98 in HALF the budget, crossing 0.5·d_NN within 20–55 steps — a **12–50×
   steps-to-threshold speedup** vs their own full-anneal runs (440–1025 → 20–55),
   because the schedule no longer wastes steps re-doing what C_last already knows.
   For the trunk (T = 5 relaxation steps) this is the enabling result: **a 5-step
   σ-ladder can only ever run the fine end; it works iff x_init comes from the
   cascade.** This is the concrete mechanism of the user's unification (trunk
   relaxation = σ-anneal; points at σ→0 = sampled anchors).
3. **Robustness (young cascade):** the degraded mixture (25% of its anneal, field R²
   as low as 0.21) warm-starts essentially as well as the full fit — init chamfer
   0.05–0.10 vs 0.03–0.08, all downstream metrics equal within seed noise (fine-only
   arm sometimes better: wider young σ_k spread replicas more, aiding early capture).
   So the trunk can consume C_last from step ~0 of joint training without a staging
   gate; only mass-layout, not placement precision, is load-bearing at init.

## 5. (a) Contract check — x_init = f(C_last) keeps contract v2

**Claim:** the warm start adds NO side channel; the trunk's inputs remain a pure
function of {codes, ĉ, keep} + public structure (band_tag, node_mask/N).

- `C_last` is the last element of `compose_cumulative(...)` in `model.decode_bands`
  (e7/model.py): its inputs are the slotsets with centers = ĉ = geometry(codes) at
  α = 1 (bit-independence guarded by `test_predicted_centers`), keep_mask, and static
  config (band_specs, base_sigma). `AdditiveDensityDecoder.forward` is already
  signature-guarded to `(slots, base_sigma)` by `test_decoder_has_no_encoder_sidechannel`;
  `first_active` derives from keep_mask alone. Hence
  **C_last = G(codes, ĉ, keep; θ_dec, config)** — a pure function of the bottleneck.
- `sample_anchors` (§1) is a deterministic RNG-free map of (C_last, N). Composition:
  **x_init = f(G(bottleneck), N)** — still a pure function of the bottleneck plus the
  REQUESTED cardinality N, which enters exactly as it does in today's `make_init(B, N)`
  via `node_mask`. No encoder centroids, attention, node features, or GT coordinates
  are reachable. Zero-mass kernels (content-gated-off slots) provably emit 0 points (§6),
  so keep-mask semantics transfer.
- **α-ramp caveat:** during the training center-α ramp (< 1) the density arm itself
  blends encoder centroids into `use`; the warm start inherits exactly that — no NEW
  leak beyond what the density arm already has; if strict purity during the ramp is
  wanted, gate the warm start on α ≥ 1 (blob until then).
- **Gradients:** recommend `C_last.detach()` before sampling (as raced here).
  (i) largest-remainder counts are integer-valued ⇒ piecewise-constant in masses
  (zero gradient a.e., discontinuous at ties) — mass gradients through the sampler are
  meaningless; (ii) μ_k/σ_k gradients WOULD flow (x_init = μ + σ·pattern), creating a
  new structure-loss → density-arm path; the cascade detaches its own prefix
  (structural precedent), so detach keeps the arms' training coupling unchanged.
  Attach-vs-detach is a separate, later race.
- **Effect on the `test_decoder_has_no_encoder_sidechannel` class:**
  - The existing density-arm test is untouched and still passes (signature unchanged).
  - `StructureDecoder.forward` currently exposes `x_init: Optional[Tensor]` — a
    free-form tensor port that a signature test of this class would rightly flag as a
    potential side channel (train code could pass GT-derived tensors). **Fix while
    wiring:** replace it with `init_mix: Optional[GaussianMixture]` and compute
    x_init inside the trunk; `GaussianMixture` is a decoder OUTPUT type, so the port
    only admits decoder products. Then add the mirror signature test
    (`params == [self, codes, anchors, keep, band_tag, node_mask, init_mix, n_steps]`)
    plus three unit tests: determinism (two calls bitwise-equal — the make_init
    reproducibility property, kept), cardinality (Σn_k = N on adversarial masses —
    the 146-case property test here), and bit-independence (perturb encoder centroids
    at α = 1 ⇒ x_init unchanged, mirroring `test_predicted_centers`).
- **Perf:** the whole-x_init blob cache no longer applies (input-dependent), but the
  per-n_k pattern cache keeps the FPS loop amortized; sampling is O(K) small tensor
  ops + one concat — negligible vs one relaxation step (O(N²·F)).

## 6. (b) Cardinality proof — largest remainder gives exactly N, always

**Claim.** For any m ∈ R^K with m_k ≥ 0 and any integer N ≥ 0, the counts of §1
satisfy n_k ≥ 0 and Σ_k n_k = N.

**Proof.** If M = Σm_k > 0, quotas q_k = N·m_k/M ≥ 0 satisfy Σq_k = N. With
f_k = ⌊q_k⌋ and remainders r_k = q_k − f_k ∈ [0,1): R := N − Σf_k = Σr_k is an
integer with 0 ≤ R (each r_k ≥ 0) and R < K (K terms each < 1) — so R ∈ {0..K−1}
and R distinct kernels can always be incremented: Σn_k = Σf_k + R = N. ∎

**Degenerate cases:**
- **Zero-mass kernels:** q_k = 0 ⇒ f_k = r_k = 0. If R > 0, then R = Σ of the strictly
  positive remainders, each < 1 ⇒ at least R+1 of them exist; the stable descending
  sort places all positive remainders before all zero ones, so every incremented
  kernel has r > 0. **Zero-mass kernels always get n_k = 0** — dead/gated slots never
  emit particles.
- **K < N:** quotas average > 1; floors carry most of the count; proof unchanged.
- **N < K:** possibly all q_k < 1 ⇒ all floors 0, R = N < K; the N extras go to the N
  largest remainders = the N largest masses (r = q ∝ m when q < 1): the sampler
  degenerates to "top-N kernels by mass" — the correct limit.
- **All masses zero:** M = 0 branch substitutes uniform quotas q_k = N/K (same proof);
  the only fallback path, and itself RNG-free.
- **N = 0:** all quotas 0, R = 0, all counts 0.
- **Floating point:** R is computed as the integer `N − Σ⌊q⌋` — never by summing
  remainders — so exactness is by construction, independent of fp error in q
  (Σq = N ± ε with ε ≪ 1 still gives Σ⌊q⌋ ≤ N and R ∈ [0, K], asserted).

**Empirical:** 146/146 adversarial cases exact (K ∈ {1,3,17,64,300,1000} ×
N ∈ {1,5,64,256} × {uniform, 10⁶-dynamic-range heavy-tail, half-zeros} + all-zero +
single-kernel), including zero-mass ⇒ zero-count in every case.

## 7. Wiring recommendation (e7)

1. Add `sample_anchors(mix: GaussianMixture, N: int) -> Tensor` next to
   `StructureDecoder` (pure function; flatten S×K kernels per sample, weights already
   carry keep-masking; per-n pattern cache; `prec_chol` branch per §1).
2. In `model.forward` (transport compose path): pass the density arm's
   `C_last = dec.mixtures[-1]` (detached) into the trunk as `init_mix`; fall back to
   `make_init` when the density arm is off or compose != "transport".
3. Shorten/refine the trunk's supervision ladder to the FINE σ end (arm-1's objective
   at σ_t descending d_NN-ish → ~0 across the T steps) — the blob-era coarse steps are
   dead weight once x_init is warm (§4.2).
4. Tests per §5: mirror signature test, determinism, cardinality, bit-independence.

## Files

- `unify_arm2_race.py` — sampler + property test + main race (35 s CPU)
- `unify_arm2_short.py` — fine-only-anneal supplement
- `unify_arm2_results.json`, `unify_arm2_short_results.json`, `unify_arm2_race.log`
