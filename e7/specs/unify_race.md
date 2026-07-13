# ARM 1 — objective race: sigma-scheduled supervision vs time-weighted chamfer

2026-07-09 · CPU, fp64, conda env darkstar · code: `campaign/{toy_common,verify_identity,verify2,race,steer}.py`,
raw numbers in `verify_results.json`, `verify2_results.json`, `race_results.json`, `steer_results.json`.

**Question.** Should the structure trunk's T-step relaxation be supervised by the user's
unification — step t scored against the sigma_t-smoothed field, sigma descending to ~0 —
instead of the current chamfer-to-final-GT with (t+1)/T weights?

**Answer: yes.** The sigma-annealed closed-form MMD places 1:1 (matched 1.000, RMSD ~1e-6·NN)
on every run of the toy where the current chamfer objective stalls at matched ≈ 0.68; the
anneal alone (no terminal chamfer) already places 1:1 provided the ladder ends ≤ 0.5·NN.
The advantage survives (attenuated) when the same objectives train a small learnable steer.

---

## (a) Machinery check — closed-form sigma-MMD IS the smoothed L2

Unit masses, 3D, `mmd_sigma(x,g,σ) = Σᵢᵢ' G_s(xᵢ−xᵢ') + Σⱼⱼ' G_s(gⱼ−gⱼ') − 2Σᵢⱼ G_s(xᵢ−gⱼ)`,
s = σ√2, G_s the normalized Gaussian — vs dense-grid integral of (KDE_σ(x)−KDE_σ(g))² with
h = σ/3, pad 8σ (random clouds N=12 vs M=15):

| σ | closed form | dense query | rel err |
|---|---|---|---|
| 0.08 | 1.327663073115e+03 | same | 5.1e-16 |
| 0.15 | 2.540245925867e+02 | same | 2.2e-16 |
| 0.30 | 4.761404234805e+01 | same | 3.0e-16 |
| 0.60 | 6.440518293041e+00 | same | 4.1e-16 |

Machine precision (bar was 1e-6); grid-refinement (h=σ/2 vs σ/4) confirms convergence, i.e.
the agreement is the identity, not a discretization accident. The Gaussian-convolution
identity holds exactly — **no queries needed**, O(N²) pairwise, differentiable.
(`losses.density_mmd_loss` is the query-subsampled cousin of exactly this quantity.)

## (b) sigma→0 characterization — four radii, all ∝ σ

Stray-point probe: matched 64-point toy cloud except one point displaced radially by d;
|∂MMD_σ/∂stray| vs d at σ ∈ {0.4, 0.2, 0.1, 0.05} — the curves collapse in d/σ:

| radius | value | meaning |
|---|---|---|
| peak pull | d = **1.46 σ** (≈ σ√2) | max gradient |
| capture (1e-3 of peak) | d = **5.79 σ** (all four σ, identical) | pull effectively gone |
| Adam-motion stall | d ≈ **10–12 σ** | ε=1e-8 swamps √v; 800 steps lr 0.01: stray at 10σ recovered to 0.0σ, at 12σ moved 12→11.6σ, ≥15σ frozen |
| exact zero | d = **55 σ** fp64, **20.5 σ** fp32 | exp(−d²/4σ²) underflow (libm −745 / −103); σ-independent in d/σ (checked σ=0.2, 0.05) |

Gradient magnitude at σ=0.05: 2.3e+2 (4σ) → 2.9e-3 (8σ) → 4.4e-7 (10σ) → 8.9e-12 (12σ) →
2.4e-169 (40σ). So the practically usable pull ends at ~6σ and Adam cannot rescue beyond
~12σ — **MMD_σ is exactly the "capture radius ~ σ" objective the σ-study predicted**, and a
fixed fine σ can never see a blob-initialized point (race arm iii confirms: matched 0.04–0.08).

Two measurement traps worth recording:
- `grad.norm()` of a ~1e-160 gradient returns **exactly 0** (the square underflows at half
  the exponent range → fake stall at 39σ fp64 / 15.5σ fp32). Same trap applies to any
  second-moment monitor (and to Adam's v itself). Use `abs().max()` when probing.
- In fp32 (the training dtype on GPU) the hard-zero is 20.5σ and the Adam stall proportionally
  earlier — the anneal schedule, not gradient reach, must do the transport.

Terminal matching: MMD_σ's minimum only pins points 1:1 once σ ≲ 0.5·NN (sweep below);
at σ = NN the blur still permits ~27% mismatch. Near-0 σ works (0.05·NN still matched 1.000)
but gains nothing over 0.3·NN and costs placement precision (RMSD 8.8e-5 vs 7.6e-9) because
the capture radius shrinks below the lr scale. **Chamfer at the end is optional; a ladder
ending at ~0.3·NN is the clean stopping point.**

## Race — direct position optimization (isolates the objective)

Galaxy-like toy (3–5 clusters + sub-clusters, thin filament, off-center dwarf, unit masses),
blob init radius 2·r_rms, Adam 2000 steps, cosine lr 0.02→5e-4, fp64. Matched = mutual-NN
pairs < 0.3·NN spacing. Ladder: log σ from r_rms → 0.3·NN.

| N | seed | arm | chamfer | matched | RMSD(matched) | dwarf m/cover | wall s |
|---|---|---|---|---|---|---|---|
| 64 | 0 | i chamfer (t+1)/T | 8.3e-3 | 0.719 | 1.5e-4 | 0.50/0.50 | 0.4 |
| 64 | 0 | ii anneal+chamfer | 3.1e-6 | **1.000** | 3.9e-6 | 1.00/1.00 | 0.6 |
| 64 | 0 | iii fixed fine σ | 3.6e-1 | 0.078 | 3.1e-3 | 0.00/0.00 | 0.7 |
| 64 | 0 | iv anneal only | 5.7e-9 | **1.000** | 7.6e-9 | 1.00/1.00 | 0.6 |
| 64 | 1 | i | 8.3e-3 | 0.625 | 1.3e-4 | 0.25/0.50 | 0.4 |
| 64 | 1 | ii | 3.1e-6 | **1.000** | 4.1e-6 | 1.00/1.00 | 0.6 |
| 64 | 1 | iii | 3.3e-1 | 0.062 | 2.1e-3 | 0.00/0.00 | 0.7 |
| 64 | 1 | iv | 4.9e-9 | **1.000** | 8.3e-9 | 1.00/1.00 | 0.6 |
| 256 | 0 | i | 6.1e-3 | 0.680 | 6.7e-4 | 0.83/0.89 | 0.7 |
| 256 | 0 | ii | 2.7e-7 | **1.000** | 3.5e-7 | 1.00/1.00 | 2.4 |
| 256 | 0 | iii | 3.2e-1 | 0.039 | 4.8e-3 | 0.00/0.00 | 2.7 |
| 256 | 0 | iv | 6.4e-7 | **1.000** | 7.8e-6 | 1.00/1.00 | 2.5 |
| 256 | 1 | i | 5.3e-3 | 0.684 | 7.5e-4 | 0.78/0.78 | 0.8 |
| 256 | 1 | ii | 2.4e-7 | **1.000** | 3.1e-7 | 1.00/1.00 | 2.4 |
| 256 | 1 | iii | 2.3e-1 | 0.070 | 2.8e-3 | 0.00/0.00 | 2.6 |
| 256 | 1 | iv | 2.7e-9 | **1.000** | 4.4e-9 | 1.00/1.00 | 2.5 |

- **Arm i saturates by step 500 and never improves** (checkpoints flat at 0.62–0.72): chamfer's
  min-operator has many-to-one local minima the moment two predicted points share a nearest GT.
  Small chamfer value (8e-3 ≈ 0.16·NN) *looks* converged while ~1/3 of points are unmatched —
  chamfer is a bad proxy for 1:1 placement even as a metric.
- **Arms ii/iv: matched 1.000 on all 8 runs, both N, both seeds; dwarf 1.00.** The checkpoint
  trace shows the transport character: matched 0.02 → 0.15 → 0.98 → 1.00 as σ crosses the
  cluster→NN scales (mass arrives coarse-first, then individuates — Laplace→Poisson slider).
- **Anneal alone (iv) places 1:1 and refines further than the chamfer finish** (RMSD 1e-9-ish
  vs ii's 1e-6-ish in 3/4 runs): near the matched configuration MMD_σ is smooth while chamfer's
  gradient is piecewise/assignment-switching. Terminal chamfer is not needed.
- Arm iii is the negative control: fixed fine σ = capture radius 5.8σ ≈ 0.5·NN ≪ blob offset →
  nothing moves to targets; only the 4–8% of blob points that landed by chance get pinned.
- Wall time: MMD arms ~3× chamfer at N=256 (3 cdists vs 1) — negligible in absolute terms; the
  x–x and g–g self-terms are the extra cost (g–g is constant and could be dropped from grads).

**σ_lo endpoint sweep** (anneal-only, N=64 seed 0): matched 0.734 @ 1.0·NN, **1.000 @ ≤0.5·NN**
(RMSD 3.5e-7 @ 0.5, 7.6e-9 @ 0.3, 3.1e-5 @ 0.15, 8.8e-5 @ 0.05). The ladder must end at
≤ 0.5·NN; 0.3·NN is the sweet spot; deeper wastes precision. This is the n_eff≈1 crossover
of the σ-study reappearing as a placement requirement.

## Rerun through a small learnable steer (trunk analogue)

Per-point MLP (kNN mean offset + step one-hot + **learnable per-point identity embedding**,
the latent-claims analogue), T=8 unrolled steps from the same blob, 2000 Adam steps on the
*network*, N=64, 2 seeds. Without identity embeddings both objectives fail (matched ≤ 0.11)
— a shared field cannot break symmetry from an information-free blob; identity/claims are
load-bearing, independent of objective. With them:

| mode | seed | chamfer | matched | RMSD | dwarf m/cover |
|---|---|---|---|---|---|
| A: deep chamfer + 0.5·spd (current prong 5) | 0 | 0.0140 | 0.688 | 6.5e-3 | 0.00/0.25 |
| B: per-step σ-ladder MMD + terminal chamfer | 0 | 0.0099 | **0.891** | 5.1e-3 | 0.50/0.50 |
| A | 1 | 0.0147 | 0.656 | 8.2e-3 | 0.00/0.50 |
| B | 1 | 0.0318 | **0.891** | 4.8e-3 | 0.00/0.00 |

Same ordering as the direct race (+0.21 matched both seeds), attenuated by network capacity.
The per-step chamfer trace is diagnostic: A slams to its plateau by step 2 of 8 and then
*oscillates* (0.048→0.014→0.014…, every step pulled toward the same final target); B descends
monotonically along the ladder (0.131→0.079→…→0.010) — each relaxation step genuinely fits a
clearer density, which is the user's unification, observed.

## Verdict

1. **Adopt the σ-schedule as the trunk's deep supervision**: step t of the T-step relaxation
   scored with closed-form MMD at σ_t on a log ladder from the sample scale down to ~0.3·NN
   (per-sample NN spacing, or the band ladder's finest σ). Keep a terminal chamfer/pairdist
   only as a metric or a small-weight tie-breaker — it is not needed for 1:1 placement and
   anneal-only refined *better* here.
2. The (t+1)/T-weighted chamfer is strictly dominated on this task family: it is a
   local-minimum trap (matched ~0.68, flat after ¼ of the budget) and its scalar value
   under-reports the failure.
3. Fixed fine σ is not viable (capture radius 5.8σ) — the anneal is what transports mass;
   this closes the loop with the sigma/README race (annealed 0.91 vs cold 0.25).
4. The closed form makes this wireable exactly where `losses.density_mmd_loss` sits (B4),
   with no query machinery: for the trunk, per-step cost is 3 cdists on [K,N,N].

## Risks / caveats

- **Toy ≠ trunk.** Direct optimization has N free parameters; the trunk's steps share weights
  and are conditioned on codes/anchors. The steer rerun (network in the loop) preserves the
  ordering but shrinks the gap (0.89 vs 0.67, not 1.00 vs 0.68) and neither steer covered the
  dwarf reliably — coverage of rare far structure through a *network* may need the x_init-from-
  cascade-kernels idea (sampled anchors) rather than more objective.
- **fp32 on GPU**: hard-zero at 20.5σ and Adam stall proportionally earlier; also any
  squared-magnitude monitor of these gradients underflows at ~15σ (measurement trap). The
  ladder's top σ must cover the blob-to-target distance (here 2·r_rms); with σ_hi = sample
  scale that holds by construction.
- **σ ladder endpoint needs the per-sample NN spacing** (end ≤ 0.5·NN, best ~0.3·NN); on ragged
  real banks this is per-graph — compute it from GT once per sample (O(N²), already paid).
- **Unit-mass semantics assumed**; with per-point masses the closed form generalizes
  (mᵢmⱼ weights) but the crossover scale shifts where mass is uneven.
- 2 seeds × 2 sizes; the margin (1.000 vs 0.68 with zero overlap across 8 runs) is far outside
  seed noise, but the toy generator is one family (cluster/filament/dwarf mix fixed).
- MMD's g–g self-term is gradient-dead weight; drop it in training for a ~1/3 cost saving.
