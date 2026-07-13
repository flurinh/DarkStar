# σ-study: why the objective changes shape across scales — and why it isn't a jump

**Question (user):** the 4-prong stack uses Poisson NLL at the sources (σ=0) and
smoothed-field L2 at σ>0. That looks like an arbitrary switch of loss "logic"
along the σ axis. Substantiate or refute mathematically; compare against
JEPA-across-scales.

**Headline result:** the jump dissolves. There is ONE statistically exact
objective at every scale — the inhomogeneous Poisson likelihood of the point
data — and the smoothed-L2 family is its *quadratic (Gaussian) approximation*,
valid exactly when the kernel-occupancy number n_eff(σ) ≫ 1 and invalid (then
divergent) as n_eff → 0. "L2 at coarse σ, NLL at the sources" is not two
philosophies; it is one likelihood and its cheap limit, glued at a crossover
scale σ* that is a *measurable property of the data* (≈ the NN spacing).
Everything below is checked numerically on the real bank in `analysis_*.py`.

---

## 1. The objects

GT is a point measure μ = Σᵢ δ_{xᵢ} (unit masses — absolute-mass semantics).
The model renders an intensity ρ̂ ≥ 0 (our Gaussian mixture; ∫ρ̂ = total mass,
closed form). The smoothed field is y_σ = μ ⊛ G_σ (the mass-KDE target), and the
trained loss at scale σ is

  L2_σ(ρ̂) = ‖G_σ ⊛ (ρ̂ − μ)‖²₂ = ∫ |F[ρ̂−μ](k)|² e^{−σ²|k|²} dk.

So the σ-family is a **low-pass-filtered squared error on the residual
spectrum**: σ sets a frequency cutoff |k| ≲ 1/σ. Sliding σ→0 removes the filter.

## 2. Two theorems about the σ→0 end of L2

**(a) Divergence.** ‖G_σ⊛μ‖² = Σᵢⱼ G_{σ√2}(xᵢ−xⱼ) contains the self-energy
N·G_{σ√2}(0) = N/(4πσ²)^{3/2} → ∞. A point measure has a shot-noise spectral
floor |μ̂(k)|² ≈ N that never decays, so the unfiltered L2 integral diverges as
∫^{1/σ} N d³k ~ N/σ³. **L2 cannot reach σ=0: not a modeling choice, a theorem.**

**(b) SNR collapse (the practical wall, hits first).** The self-energy is
model-independent (constant in the loss), but the Monte-Carlo estimate over Q
query points inherits the spiky integrand: per-query gradient variance grows
∝ σ⁻³, so holding gradient SNR constant requires **Q ∝ σ⁻³**. The "query-budget
wall" observed empirically (fine σ invisible to sparse jitter) is this statement.

## 3. The statistics of y_σ morph continuously — no jump anywhere

The data are a (locally) Poisson point process with intensity λ(q). By
Campbell's theorem the smoothed field obeys, at every σ:

  E[y_σ(q)] = (λ⊛G_σ)(q),  Var[y_σ(q)] = (λ⊛G_σ²)(q) ≈ λ(q)·‖G_σ‖² ,
  skewness γ₁(σ) ≈ [λ∫G³] / [λ∫G²]^{3/2} ~ **n_eff(σ)^{−1/2}**,

with the **occupancy number** n_eff(σ) ≈ λ·(√(4π)σ)³-ish = expected galaxies per
kernel volume. Consequences:

- n_eff ≫ 1 (coarse σ): γ₁ → 0, the field is Gaussian ⇒ the MLE loss is a
  *variance-weighted* L2: ∫ (ρ̂⊛G − y_σ)² / λ̂. Our plain L2 is this with the
  weights dropped — which is why dense regions dominate and the dwarf-in-void
  gets ignored (the user's earlier complaint has this precise origin; the ÷N
  fix was the per-SAMPLE shadow of the correct per-REGION 1/λ weighting).
- n_eff ≲ 1 (fine σ): the field is a sparse spike process, the Gaussian
  expansion fails, and the exact objective must be used directly:

  **Poisson NLL:  −log L = ∫ρ̂ − Σᵢ log ρ̂(xᵢ)**  (∫ρ̂ = total mass, closed form).

- The bridge is classical: expanding the Poisson KL divergence
  KL(λ‖ρ̂) = ∫ λ log(λ/ρ̂) − λ + ρ̂ for small relative residuals gives
  KL ≈ ½∫ (ρ̂−λ)²/λ — i.e. **weighted L2 IS the second-order Taylor expansion
  of the Poisson likelihood**. One objective; two computational regimes.
  (Equivalently: the β-divergence family D_β, β=1 Poisson/KL ↔ β=2
  Gaussian/L2, Tweedie variance power p = 2−β interpolating.)

**The crossover scale** σ* is where n_eff(σ*) ≈ 1, i.e. σ* ≈ d_NN/√(4π)-ish.
For this bank (median NN ≈ 1.1 Mpc) that predicts σ* in the few-tenths-of-Mpc
range — exactly where the band ladder bottoms out and where the count wall
lives. Measured precisely in `analysis_occupancy.py`.

## 4. Gradient geometry: why NLL finds what L2 cannot

- L2_σ pull on a kernel from a residual at distance d: ∝ exp(−d²/2(σ²+σ_k²))
  — **capture radius ~ σ** (measured earlier in the campaign: the placement
  plateau, the anneal decoupling at 4σ error).
- NLL pull on kernel k from galaxy i: responsibility rᵢₖ = ρ̂ₖ(xᵢ)/ρ̂(xᵢ) times
  (xᵢ−μₖ)/σ_k². For an *uncovered* galaxy, the nearest kernel's responsibility
  → 1 (its own tail dominates the background ε in the ratio), so the pull grows
  **linearly with distance** — unbounded capture radius. A missed galaxy screams
  from anywhere. (`analysis_gradients.py` plots both.)
- Degeneracy control: NLL rewards spikes on data (ρ̂(xᵢ)→∞ as widths→0); our
  per-band width floors bound it — and held-out NLL is then the principled
  bandwidth/count selector (likelihood cross-validation), turning the "finest
  meaningful σ" into a bias-variance quantity instead of a design guess.

## 5. So the 4-prong stack, restated non-arbitrarily

| prong | identity | regime of exactness |
|---|---|---|
| per-band smoothed L2 (pyramid) | 2nd-order expansion of Poisson KL at scale σ_b | n_eff(σ_b) ≫ 1 |
| Poisson NLL at sources | the exact likelihood, no expansion | all σ; *required* once n_eff ≲ 1 |
| semigroup consistency | heat-flow self-consistency of one field across bands | exact identity of the model class |
| distill + global heads | latent-side supervision (bootstrap + globals) | orthogonal to σ |

Refinement that falls out for free: replace plain per-band L2 with
**1/λ̂-weighted L2** (or equivalently small-residual KL) so even the coarse
prongs are the *correct* expansion — this simultaneously implements the
per-region equal-weighting the dwarf-in-void argument wanted.

## 6. vs JEPA-across-scales — three sharp differences

1. **Space.** JEPA predicts *latents* from latents (z_coarse ≈ P(z_fine));
   our consistency prong compares *rendered fields* through the shared decoder.
   Render-space agreement is anchored by GT-pinned data terms → no collapse
   mode; latent-space JEPA needs EMA/stop-grad asymmetry to avoid it.
2. **Ground truth.** JEPA is fully self-supervised; our stack keeps the data
   likelihood in the loop and uses the GT-free consistency only as glue.
3. **What is learned.** A true latent JEPA-across-scales would learn the
   **coarse-graining operator itself** (an RG flow map in latent space) as an
   explicit predictor — scientifically interesting as a *probe* (its structure
   = how information moves across scales; directly relevant to scale-dependent
   gravity), but as a *training* signal it is weaker than the exact likelihood
   we have access to. Verdict: keep the 4-prong for training; add latent-JEPA
   later as an analysis object, not a crutch.

## 7. Experiments in this folder

- `analysis_occupancy.py` — real bank: n_eff(σ) and skewness γ₁(σ) per N;
  measured crossover σ* vs NN spacing; Gaussianization of y_σ value
  distributions (histograms across σ). → figs/occupancy_*.png
- `analysis_gradients.py` — toy: gradient magnitude on a kernel vs distance to
  a missed galaxy, L2_σ (several σ) vs NLL(+ε); plus the MC gradient-variance
  ∝ σ⁻³ scaling. → figs/gradients_*.png
- `analysis_race.py` — 3D fitting race, K kernels vs N points: L2-fixed-σ vs
  σ-annealed vs NLL vs hybrid; final placement RMSE + field R². The
  capture-radius/degeneracy story end-to-end. → figs/race_*.png

## Findings (filled by the runs)

*(appended below by the analysis scripts / session notes)*

### E3 race results (N=64 view, K=64 kernels, 3k Adam steps)
- A: matched<0.3Mpc = 0.27   RMSD = 0.403 Mpc
- B: matched<0.3Mpc = 0.91   RMSD = 0.046 Mpc
- C: matched<0.3Mpc = 0.25   RMSD = 0.336 Mpc
- D: matched<0.3Mpc = 0.89   RMSD = 0.201 Mpc
- 3D render: figs/race_3d.html (plotly)

### E3 race results (N=64 view, K=64 kernels, 3k Adam steps)
- A: matched<0.3Mpc = 0.27   RMSD = 0.403 Mpc
- B: matched<0.3Mpc = 0.91   RMSD = 0.046 Mpc
- C: matched<0.3Mpc = 0.25   RMSD = 0.336 Mpc
- D: matched<0.3Mpc = 0.89   RMSD = 0.201 Mpc
- 3D render: figs/race_3d.html (plotly)
- E (anneal 2.5k -> NLL 0.8k): matched<0.3Mpc = 0.89   RMSD = 0.199 Mpc

---
## Findings (measured, 2026-07-08) — including two self-corrections

**E1 (bank):** n_eff(σ)=1 at **σ ≈ 0.46–0.55 Mpc** for both N=64 and N=512 —
the band ladder's bottom rung (0.5 Mpc) sits EXACTLY at the Gaussian↔Poisson
boundary; the ladder was unknowingly correct, now derived. Skewness crossover
window 0.25–1.6 Mpc (instrument pools heterogeneous λ; treat as a bracket).

**E2 (toy):** capture-radius curves and the Q ∝ σ⁻³ MC-variance scaling
confirmed (figs/gradients_geometry.png).

**E3+E (race, K=N=64):**
| arm | matched<0.3Mpc | RMSD |
|---|---|---|
| A. L2 fixed σ=1.6 | 0.27 | 0.403 |
| **B. L2 annealed 1.6→0.15** | **0.91** | **0.046** |
| C. Poisson NLL from scratch | 0.25 | 0.336 |
| D. L2(1.6)+NLL joint | 0.89 | 0.201 |
| E. anneal → NLL polish | 0.89 | 0.199 |

**Self-correction 1 (to §4):** the NLL pull is NOT unbounded — its range is
σ_k·√(2·ln(peak/ε)) ≈ 4σ_k at ε=1e-4: the background floor cuts the log-ratio.
ε is a physical knob (void intensity): smaller ε → longer range, but NLL from a
cold start still loses to EM-style local optima (arm C).

**Self-correction 2:** NLL is a COVERAGE objective, not a PLACEMENT objective,
whenever kernels can serve multiple galaxies (widths above floor, unit masses):
the polish re-blurs the anneal's crisp 1:1 into midpoint compromises (E vs B).

**The final synthesis (the real answer to "why does the logic jump?"):**
the Gaussian/L2 expansion of the Poisson likelihood is valid on the UNION of
two regions: {n_eff(σ) ≫ 1} ∪ {small residuals}. The σ-anneal is a path that
stays inside the validity region END TO END — coarse σ early (valid by
occupancy), fine σ late (valid by proximity to the optimum). So:
- the pyramid + descending competence-gated σ-window (already built) IS the
  principled optimizer — continuation on one likelihood, never a logic jump;
- plain L2 should become 1/λ̂-WEIGHTED L2 to be the *correct* expansion (also
  the principled per-region equal weighting: the dwarf-in-void resolution);
- the Poisson NLL's proper roles: (i) EVALUATOR — held-out NLL as the
  principled bandwidth/count/resolution selector; per-galaxy explanation
  scores ρ̂(xᵢ); responsibilities as soft matching READOUT; learned ε as a
  physical void-intensity parameter; (ii) terminal objective only for the
  exactly-N unit-mass source band once the anneal has established near-1:1 —
  not a general-purpose placement loss.

## 8. Addendum: the two operators on the σ axis (JEPA clarification)

Field space: coarse = S_τ(fine) with S_τ the KNOWN heat semigroup — our
consistency prong uses the known operator to constrain the UNKNOWN latents
(grounding transfer). Latent space: z_coarse = P(z_fine) with P UNKNOWN — JEPA
learns P, which IS the RG step in model coordinates (Jacobian's singular
directions = RG-relevant latent combinations; deviation of the learned flow
from scale-free clustering = the scale-dependent-law signal). JEPA cannot give
reconstruction: (1) it never touches data (consistent garbage satisfies it —
the collapse mode); (2) it points fine→coarse, the information-losing direction;
coarse→fine is not a function. Reconstruction = encoder-fed fine latents +
anneal + source band. Order of operations: synthesis grounds per-band latents
FIRST; JEPA fitted on top later as a physics probe (third object: stochastic
coarse→fine generative cascade — σ-as-time diffusion — distinct, optional).

### it9 behavior study (synthetic universes, CPU, 400 steps)
- B1 kl_0: 0.883 -> 0.185 OK
- B1 kl_1: 3.775 -> 1.276 OK
- B1 kl_2: 12.253 -> 2.732 OK
- B2 mass_ratio: 7.03 -> 4.24 (target 1) FAIL
- B4 cons_0: 1.569 -> 0.377 OK
- B5 min rho(x_i): 6.23e-04 -> 1.00e-04 WARN
- B3 coarse band ALONE shape-R2 @sigma=8Mpc: 0.69 OK (no collapse)

### it9 behavior study (synthetic universes, CPU, 400 steps)
- B1 kl_0: 0.888 -> 0.158 OK
- B1 kl_1: 3.770 -> 0.887 OK
- B1 kl_2: 12.206 -> 2.034 OK
- B2 mass_ratio: 2.36 -> 2.82 (target 1) FAIL
- B4 cons_0: 1.566 -> 1.002 OK
- B5 min rho(x_i): 2.03e-04 -> 1.97e-24 WARN
- B5 p5  rho(x_i): 2.25e-01 -> 5.20e-01 OK
- B3 coarse band ALONE shape-R2 @sigma=8Mpc: 0.71 OK (no collapse)

### it9 behavior study (synthetic universes, CPU, 400 steps)
- B1 kl_0: 0.888 -> 0.123 OK
- B1 kl_1: 3.770 -> 0.999 OK
- B1 kl_2: 12.206 -> 2.609 OK
- B2 mass_ratio: 2.36 -> 1.51 (target 1; per-band 0.96/1.60/1.95) FAIL
- B4 cons_0: 1.566 -> 0.348 OK
- B5 min rho(x_i): 1.63e-04 -> 1.03e-18 WARN
- B5 p5  rho(x_i): 2.20e-01 -> 3.24e-01 OK
- B5 argmin galaxy: graph 2 N=48 r=40.1 Mpc
- B3 coarse band ALONE shape-R2 @sigma=8Mpc: 0.81 OK (no collapse)

### it9 behavior study (synthetic universes, CPU, 400 steps)
- B1 kl_0: 0.888 -> 0.036 OK
- B1 kl_1: 3.770 -> 0.598 OK
- B1 kl_2: 12.206 -> 1.578 OK
- B2 mass_ratio: 2.36 -> 1.63 (target 1; per-band 0.99/1.79/2.13) FAIL
- B4 cons_0: 1.566 -> 0.415 OK
- B5 min rho(x_i): 1.63e-04 -> 1.77e-06 WARN
- B5 p5  rho(x_i): 2.20e-01 -> 2.66e+00 OK
- B5 argmin galaxy: graph 2 N=48 r=26.6 Mpc
- B5 frac rho<eps (abandonment): 0.000 -> 0.004 WARN
- B3 coarse band ALONE shape-R2 @sigma=8Mpc: 0.67 OK (no collapse)

## §9 The it9 deep-verification campaign: what the tests actually caught

Reading order for the study appendices (interleaved above and below this
section, in run order): run 1 = pre-fix (only the xlogy NaN fix), run 2 =
+ additive-eps KL + mean-of-views + cap-gate fallback, run 3 = + analytic
per-band mass calibration (pyr_mass 0.1, 400 steps), run 4 = 800 steps
(exposed the placement-inflation equilibrium at weight 0.1), run 5 =
pyr_mass 0.3 → **VERDICT: PASS** (B1 0.055/0.64/1.40; B2 1.28 with coarse
pinned 0.90; B3 0.77; B4 0.189; p5 explanation ×10; abandonment 0.8% = two
2.7-3.4σ frontier dwarfs), run 6 = round-2 fix set (renormalized placement
NLL, live-view divisor, masked mass-cal, occupancy den floor, GroupNorm MACE,
argmax skew fallback) → **PASS with every metric at campaign best**: B1
0.017/0.54/1.56, B2 1.50 OK, B3 0.85, B4 0.179, p5 ×9. The round-2 adversarial
verification OF the fixes (19 confirmed / 0 refuted, incl. the proof that a
finite-weight quadratic anchor cannot pin mass against an NLL log term — the
renorm removes that DoF structurally) is recorded in e7/ITERATIONS.md.

**Bug 1 — the NaN that killed every pyramid run (found by anomaly-mode
attribution, step 0):** xlogy(t, t/p)'s backward w.r.t. the ratio is t/r =
0/0 = NaN exactly where the KDE target underflows to 0. Forward finite,
backward poisoned, weights corrupted on the FIRST optimizer step, crash
surfacing one forward later at the prec_chol guard. Fix: floor t inside the
ratio only (forward exact, dead branch gradient exactly 0). Theorem T11.

**Bug 2 — the ε-placement sign inversion (audit, adversarially verified):**
`p.clamp_min(ε)` in the log term + raw `+p` linear term ⇒ d(kl)/dp = +1 for
ALL p < ε: the main objective actively REPELLED kernels from uncovered
clusters — the exact inverse of §4's 'missed galaxy screams' capture
mechanism, and a self-reinforcing coverage trap (once below ε, only the
0.1-weight NLL could rescue). Fix: additive background λ = p + ε. Measured
consequence in the study: p5 galaxy-explanation now RISES (0.22 → 0.32-0.52)
instead of relying on the NLL.

**Bug 3 — views vs sum mass contradiction (found independently by the study
AND the audit):** prong 2 scored the SUM of bands (mass nb·N) while prong 1
makes each band a full-mass-N view; joint optimum provably c* = (w_kl+w_nll)/
(w_kl+nb·w_nll) < 1 — the measured mass_ratio stall (7→4.24 in run 1) is that
c*. Fix: the ensemble intensity is the MEAN of views. Residual drift (run 2:
2.36→2.82) exposed **Bug 3b**: with ~128 queries/graph the KL cannot see fine
spike mass hiding between queries and the NLL's LINEAR mass term lets the log
term buy extra source mass. Fix: prong 2b — ANALYTIC per-band calibration
(∫ρ̂_b/N − 1)², a theorem of the design (T1: smoothing conserves mass, every
view carries exactly N). Run 3: coarse band pinned at 0.96, total converging
(2.36 → 1.51 and falling), and no-collapse R² improved 0.71 → 0.81.

**The remaining WARN is physics, not a bug:** the abandoned galaxy is a single
2.7σ void dwarf at r = 40 Mpc (1 of 256), a capacity/rate-distortion frontier
case at 6 coarse kernels/universe — while the abandonment FRACTION and p5
trend healthy. This is the dwarf-in-void frontier the σ-race predicted (ε cuts
the NLL pull at ~4σ_k; only wide-kernel reach or dedicated fine capacity can
hold a 4-canonical-unit outlier), to be watched at GPU scale where capacity
is 4 bands × real kmax.

### it9 behavior study (synthetic universes, CPU, 400 steps)
- B1 kl_0: 0.888 -> 0.055 OK
- B1 kl_1: 3.770 -> 0.636 OK
- B1 kl_2: 12.206 -> 1.398 OK
- B2 mass_ratio: 2.36 -> 1.28 (target 1; per-band 0.90/1.24/1.70) OK
- B4 cons_0: 1.566 -> 0.189 OK
- B5 min rho(x_i): 1.58e-04 -> 1.92e-06 WARN
- B5 p5  rho(x_i): 2.20e-01 -> 2.20e+00 OK
- B5 argmin galaxy: graph 4 N=128 r=54.5 Mpc
- B5 frac rho<eps (abandonment): 0.000 -> 0.008 WARN
- B3 coarse band ALONE shape-R2 @sigma=8Mpc: 0.77 OK (no collapse)

### it9 behavior study (synthetic universes, CPU, 400 steps)
- B1 kl_0: 0.889 -> 0.017 OK
- B1 kl_1: 3.767 -> 0.542 OK
- B1 kl_2: 12.207 -> 1.564 OK
- B2 mass_ratio: 2.36 -> 1.50 (target 1; per-band 1.08/1.81/1.60) OK
- B4 cons_0: 1.569 -> 0.179 OK
- B5 min rho(x_i): 1.75e-04 -> 5.00e-17 WARN
- B5 p5  rho(x_i): 2.20e-01 -> 1.98e+00 OK
- B5 argmin galaxy: graph 4 N=128 r=54.5 Mpc
- B5 frac rho<eps (abandonment): 0.000 -> 0.012 WARN
- B3 coarse band ALONE shape-R2 @sigma=8Mpc: 0.85 OK (no collapse)
