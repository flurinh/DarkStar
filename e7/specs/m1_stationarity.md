# m1 — Transport vs signed-DoG for the innovation decoder (optimization/stationarity lens)

Action 4, derivation arm 1 of 2. Companion artifacts in this directory:
`race_m1.py` (the numeric race, CPU/fp64, reproducible: `conda run -n darkstar
python race_m1.py`), `race_m1_out.txt` (full run log).

**Verdict up front: TRANSPORT.** Signed-DoG fails three hard requirements
simultaneously (R1, R2, R4) and every positivity repair reproduces an audited
bug class (wrong-sign or dead-zone gradient). The race is not close: transport
reaches KL@σ₁ = 0.054 vs 0.188 (best signed) / 0.306 (concentric DoG), with
mass exact to 5.7e-14, zero negativity, half the kernels, and the fastest wall
time. The deeper reason (Lemma 1, §3.4): **the only Gaussian-closed signed
innovation family that is structurally non-negative IS transport** — the
"signed vs transport" question is a false dichotomy; transport is the maximal
safe member of the signed family.

Inputs respected: it8 band-collapse record (ITERATIONS.md 645–657), it9 views
objective + round-1/2 audits (ITERATIONS.md 730–831, esp. the ε-placement
wrong-sign bug and the width-clamp freeze), σ-study (sigma/README.md: KL/L2 as
Poisson expansion, ε cuts NLL pull at ~4σ_k, Q ∝ σ⁻³ query wall).

---

## 1. Setup and exact per-band losses

Decided composition (user, 2026-07-08): active bands = contiguous suffix
{j_min..2}; band j renders the **cumulative** field ρ_j that depends on the
**detached** prefix [base..j−1] (sg[·] below); band j carries only the
[σ_{j−1}, σ_j] innovation. Per-band loss = generalized KL at the band's σ
(exactly `losses.density_kl` / `train_e7.phase0_step_pyramid` prong 1):

    L_j = Σ_q [ t_j log(t_j/λ_j) − t_j + λ_j ] / Σ_q t_j ,
    λ_j = smooth(ρ_j, σ_j)(q) + ε ,   t_j = KDE_{σ_j}(GT)(q) ,   ε = 1e-4,

with the base band j_min scored ALONE at σ_{j_min}, ONE mass anchor
w_m (∫ρ_base/N − 1)² at the base (w_m = 0.3, the pyr_mass verdict weight), and
the Poisson NLL −Σ_i log(ρ_fine(x_i)+ε)/N + ∫ρ at sources on the finest
cumulative. Everywhere below, dL/dλ(q) = (1 − t/λ)/Σt — the "missed structure
screams" capture term is −t/ε where the render is empty (σ-study §4, audit
bug 2).

**Candidate A — signed-DoG.** Innovation δ_j(q) = Σ_k a_k[G(q;μ_k,s_f²) −
G(q;μ_k,s_c²)] (concentric pairs, zero mass per pair, closed under smoothing:
pairs map to pairs), or the maximally expressive variant: free positive kernels
Σ a_i G_i minus free negative kernels renormalized to equal total mass
(analytic innovation mass ≡ 0, differentiable). ρ_j = sg[ρ_{j−1}] + δ_j.

**Candidate B — transport.** Each (detached) prefix kernel p with mass m_p is
split into c children: ρ_j = Σ_p sg[m_p] Σ_{i=1..c} f_{p,i} N(q; sg[μ_p] +
δ_{p,i}, Σ_{p,i}), with f = softmax (Σ_i f_{p,i} = 1 exactly), offsets
tanh-bounded by d_max ≈ parent support, child widths sigmoid-bounded in
[σ_j-floor, sg[s_p]] (width_sigmoid precedent, R7). Cumulative mass = Σ_p m_p
**structurally at every level**; one anchor at the base pins everything (R1).
Children are Gaussians ⇒ `smooth_mixture` / `mixture_mass` unchanged (R4).
Each level is literally a mass-rearrangement operator — the Zel'dovich
refinement reading.

---

## 2. Candidate A analysis: where signed-DoG dies

### 2.1 (ii) What the existing KL does at ρ < 0 — worse than NaN: unbounded below

Feed a signed field into the CURRENT code path
(`train_e7.py:395` / `losses.density_kl:79`):
`xlogy(t, (t.clamp_min(1e-30)/λ).clamp_min(1e-30)) − t + λ`.
For λ ≤ 0 the ratio is negative → the `.clamp_min(1e-30)` **silently rescues
the forward** to xlogy(t, 1e-30) = −69.08·t, a constant with zero gradient —
and the raw linear term +λ remains. Per query with t = 1: λ = −10 → loss
contribution −80.08; λ = −100 → −170.08. **The objective is unbounded below,
linearly in dig depth, with a clean gradient (+1 on λ) pointing INTO the
dig.** This is the audited ε-placement bug (round-1 finding 1: clamp kills the
log term, the raw linear term's +1 survives with the wrong sign) in its
malignant form: not a repulsion from uncovered clusters but an infinite mine.
No NaN is ever thrown; a training run would look healthy while the innovation
digs. Conclusion: signed fields must NEVER reach the current log-scored prongs
(theorem T19 below pins this as a guard).

### 2.2 The positivity-repair trilemma

Let r(·) be any repair mapping the signed ρ to the λ the log sees.

1. **Hard clamp** λ = max(ρ, ε′): exact-zero gradient for ρ < ε′ (the
   width-clamp freeze precedent, round-1 finding 4 — Adam momentum overshoots
   into the dead zone and stays), PLUS the +λ linear term must then also be
   clamped or it reproduces §2.1. Dead zone where the σ-study demands the
   scream. Rejected.
2. **Smooth rectifier** r(ρ) = ½(ρ + √(ρ²+η²)) (best of this class — C^∞, no
   exact dead zone, r′ ∈ (0,1)): r′(ρ) = ½(1 + ρ/√(ρ²+η²)) ≈ η²/(4ρ²) for
   ρ ≪ −η. The capture gradient at a source inside a dig is
   (1 − t/λ)·r′ ≈ −(t/ε)·(η²/4ρ²) → 0 quadratically in dig depth: a
   **structural soft dead zone** — any smooth r ≥ 0 with r → 0 as ρ → −∞
   must have r′ → 0 there. The σ-study's 'missed galaxy screams' mechanism is
   muffled exactly where it is needed. Measured (race, §5): an explicit
   negativity penalty at weights 1 and 100 changed nothing (KL@σ₁ 0.3055 vs
   0.3065; raw worst dig −161× vs −162× mean t₁) because **the digs live
   between queries at σ→0, and policing them is the σ-study's Q ∝ σ⁻³ wall**
   (§2b) — "exactly calibratable at zero query cost" (R1) is unachievable.
3. **softplus / exp / ρ² reparameterizations**: destroy Gaussian closure —
   ∫softplus(ρ) and smooth(softplus(ρ), σ) have no closed form, and
   rectification does not commute with the heat semigroup:
   smooth(r(ρ),σ) ≠ r(smooth(ρ,σ)), so T2/T6 stop being identities of the
   model class. R1 + R4 broken. Rejected.

### 2.3 R1 fails quantitatively even when the forward is safe

The SIGNED mixture's analytic mass is exact (base + 0). But the field the
losses see is the rectified one, whose true mass is ∫r(ρ) = ∫ρ + ∫(r(ρ)−ρ) ≥ N
with gap ≈ ∫|ρ⁻| — **no closed form**. Measured (2M-sample MC,
truncation-corrected): +21.5% (concentric DoG), +7.6..9.6% (free-signed). The
mass the NLL normalizer and the anchor believe is wrong by a data-dependent,
uncalibratable amount. R1 fail.

### 2.4 Stationary-point pathologies

- **Sign-cancellation gauge**: directions w_iG_i − w_jG_j with G_i ≈ G_j leave
  the field invariant → flat Hessian manifolds, hidden folded mass (analytic
  mass N while |ρ| mass ≫ N), slow ill-conditioned optimization. Transport has
  no cancellation gauge (all components ≥ 0; only benign child permutations).
- **Concentric handicap**: a pair at one center can only reshape radially; to
  move mass laterally (blob → 4 sub-blobs) it must dig a shell where the data
  is. Measured: 26.5% of eval points negative at σ₁, KL@σ₁ stuck at 0.306 —
  about equal to transport running on a deliberately CORRUPTED base (0.316).
- **Free-signed**: fits better (0.188) but digs raw holes of −161× the mean σ₁
  target, and **0.39% of GT sources (1/256 galaxies) sits at ρ < 0 at σ=0**:
  the Poisson NLL sees log(negative+ε) → NaN, or the rectifier's muffled zone.
  The scale-purity story is also only soft for DoG: a zero-mass pair's smoothed
  amplitude decays as O((s_c²−s_f²)/σ²) — good — but purity here is enforced by
  the loss topology anyway (§3.2), so DoG's one elegant property buys nothing
  that transport doesn't already have.

---

## 3. Candidate B analysis: transport

### 3.1 Gradients and stationary points

λ_j(q) = ε + Σ_{p,i} sg[m_p] f_{p,i} N_{p,i}(q), N_{p,i} smoothed at σ_j.

- **Offsets**: ∂λ/∂δ_{p,i} = m_p f_{p,i} N_{p,i}(q)(q−μ_{p,i})/s̃² — the
  standard mixture pull with capture range s̃·√(2 ln(peak/ε)) ≈ 4σ̃ (σ-study
  self-correction 1). Crucially, **coverage is inherited, not re-earned**:
  children initialize on their parents, which cover the data by base
  optimality, so the ε capture horizon (the it9 fine band's 17.5 Mpc problem)
  never binds. Bounded ‖δ‖ ≤ d_max keeps children inside the parent's support.
- **Fractions** (softmax logits): ∂λ/∂l_{p,i} = m_p f_{p,i}(N_{p,i} − Σ_k
  f_{p,k}N_{p,k}) — an EM-responsibility rule: a child gains mass iff its
  kernel covaries with the unexplained demand (t/λ − 1) better than the
  parent's current average. Interior stationary points satisfy the
  **equal-marginal-demand (water-filling) condition**
  ⟨(1−t/λ)N_{p,i}⟩_q equal across i within each parent — the natural
  fixed point of a split operator. Degeneracies: child permutation gauge
  (benign, standard mixtures) and f→0 soft pruning: revival gradient ∝ f_{p,i}
  (vanishing, not exactly zero — no clamp-freeze, but slow; mitigation = floor
  mix f = (1−c·f_min)softmax + f_min, theorem T18). R7 satisfied: offsets tanh
  (asymptotic, never exact-zero), widths sigmoid-bounded in [floor, sg[s_p]]
  (the width_sigmoid pattern), fractions softmax.
- **Identity containment** (refinement property): δ=0, s_child=s_p, any f
  renders pointwise EQUAL to the prefix ⇒ L_j(init) = L_j(prefix) and training
  can only descend from the prefix's own σ_j score (T14). The innovation is a
  refinement operator by construction, never a competitor.

### 3.2 (i) Scale purity and base atrophy — the loss-topology theorem

∂L_base/∂θ_inn ≡ 0 (L_base never touches innovation params) and
∂L_j/∂θ_prefix ≡ 0 (sg[·]). Hence
**∂L_total/∂θ_base = ∂(L_base + w_m·anchor)/∂θ_base exactly, independent of
the innovation's existence, architecture, or state.** it8-style collapse
(fine band services the coarse loss, coarse bands atrophy to marginal
0.01–0.03) is unrepresentable: the coarse loss has no input the fine band can
touch. Race receipt: the base parameter fingerprint after 2000 co-trained
steps is **283.716026298127 — bit-identical across all seven arms** (three DoG
variants, two w_neg ablations, two transport variants). The base cannot
atrophy because *no force acts on it except its own loss*; at w_base = 0 it is
frozen, not degraded.

What the topology does NOT forbid — stated honestly and measured: the
innovation CAN fit coarse structure at its own σ (the cumulative at σ₁
contains all scales up to σ₁). Corrupted-base probe (bx): base means jittered
by N(0,1.5²) and frozen (its σ₀ KL = 0.272); the innovation alone drives the
cumulative's σ₀ KL to 0.034 — an 8× masking of base error in the CUMULATIVE —
while the cumulative σ₁ KL stalls at 0.316 vs 0.054 with a healthy base
(bounded offsets d_max = 2.5 < corruption scale ~2.6 cap the repair). So:
"base redundancy" is representable in the field, but it can never lower the
base's own scored loss, which is exactly the quantity the objective trains and
the logs monitor. The invariant to watch at GPU scale is base-alone KL@σ_base
— it cannot silently rot (T15/T17); a rising semigroup-consistency residual is
the early alarm that the innovation is compensating (see §4).

### 3.3 (iii) Does transport UNDO base optimality? Two-scale toy, analytic

1D toy: clusters at ±a, subclusters at ±a±b, σ₀ ≫ b ≫ σ₁. Base optimum at σ₀:
kernels at ±a with width² w² = b² + s_intra² (second-moment matching; KL
optimum to O((b/σ₀)⁴)). Transport optimum at σ₁: f = ½ children at offsets ±b,
child width = s_intra. Mixture moment identity: the children's mixture has
mean a and variance b² + s_intra² = w² — **the parent's exact moments** — so
the smoothed cumulative at σ₀ equals the base render to O((b/σ₀)³) (third
cumulant, zero here by symmetry). Both optima are simultaneously attainable:
the stationary point is a product of independent optima, a Stackelberg
(leader–follower) equilibrium, not a Nash tug-of-war — the detach removes even
the residual coupling when the base is imperfect (children absorb the base
residual −η by shifting offsets; the base keeps its own full gradient toward
η = 0; the only dynamic cost is follower lag on a moving detached target,
which is transient and conflict-free — fingerprint proof above). Contrast
it8: co-trained bands on a SHARED total loss gave the fine band a gradient
path into coarse territory — mass laundering. That path is now cut twice
(loss topology + sg).

Race receipt: far from undoing base optimality, free transport **improved**
the coarse render: KL@σ₀(cumulative) = 0.0051 vs base-alone 0.0157 (its
dipole freedom corrects the base's own σ₀ residual toward GT), while the base
itself is untouched.

### 3.4 Lemma 1 (the false dichotomy): transport = the maximal safe signed family

Claim: a Gaussian innovation δ = Σ_i a_iG_i − Σ_k b_kH_k is structurally
non-negative on top of the prefix (ρ_prefix + δ ≥ 0 for ALL feasible
parameters, no pointwise checks) and Gaussian-closed iff each negative
component is a scaled copy of a prefix component, H_k = G_{p(k)}, with
Σ_{k: p(k)=p} b_k ≤ m_p. Sketch: m_pG_p ≤ ρ_prefix pointwise (all other terms
≥ 0), so subtracting up to m_p of exactly G_p's shape is safe; conversely a
free H_k can always be parameterized to overshoot ρ_prefix somewhere (any
finite density is exceeded by a sufficiently concentrated or sufficiently
massive negative Gaussian elsewhere), so safety fails structurally.
Reparameterize b_p = (1−f_{p,0})m_p, a_{p,i} = f_{p,i}m_p with Σ_i f = 1:
**exactly transport with a "keep" child**. Hence hybrids "between" signed and
transport are either transport in disguise or unsafe. This is the memo's key
argument: choosing transport is not choosing the weaker of two expressivities;
it is choosing the entire R2-feasible region of the signed family.

---

## 4. Hybrid tested: centroid-preserving (moment-constrained) transport

Constraint δ_{p,i} ← δ_{p,i} − Σ_k f_{p,k}δ_{p,k} kills the per-parent dipole,
making the innovation invisible at coarse blur to first order (leak amplitude
O((δ/σ)²) instead of O(δ/σ); with full second-moment matching, O((δ/σ)³) —
the multipole/cumulant ladder). Measured: fit cost is real but small
(KL@σ₁ 0.0606 vs 0.0544, +11%), but the measured σ₀ leak did NOT drop
(3.99e-2 vs 2.68e-2 rel-L2) — because at this toy's optimum the children
shrink widths ~4×, so the quadrupole term dominates the dipole it removed, and
because the free arm's "leak" was mostly CORRECTIVE (its cumulative is closer
to GT at σ₀: KL 0.0051 vs 0.0106). Verdict: purity is already guaranteed
where it matters by the loss topology (§3.2); the centroid constraint buys
interpretability (per-parent mass bookkeeping, cleaner RG reading), not
training safety. **Recommendation: ship it as a config flag, default OFF.**

Design tension to record: the semigroup-consistency prong (prong 3) between
prefix and cumulative penalizes exactly the corrective deviation that produced
the 0.0051. Under the cumulative composition, consistency is near-structural
(moment ladder above), so keep prong 3 at low weight (≤ current 0.1) or demote
it to a *diagnostic*: a rising residual = "the innovation is compensating the
base" alarm — the early-warning complement to base-alone KL.

---

## 5. Numeric race (CPU, fp64, torch; `race_m1.py`)

GT: 4 coarse clusters × 4 subclusters × 16 pts = N = 256, unit masses,
cluster scale 6, subcluster scale 2, point scale 0.5. σ₀ = 2.0, σ₁ = 0.5.
Base K = 6 isotropic, trained 2000 Adam steps (lr 2e-2) at σ₀ + mass anchor
(w = 0.3). Phase B: 2000 steps per arm, base co-trained on ITS OWN loss only,
innovation sees the base through .detach(). ε = 1e-4 (= cfg.nll_eps), η =
1e-3, generalized-KL floors byte-identical to train_e7. Eval: fixed 4096-pt
cloud; mass by 2M-sample MC (truncation baseline 0.9932 measured on the base
and divided out). Transport: c = 4 children/parent (24 kernels), d_max = 2.5,
child width ∈ [0.15, sg[s_p]]. DoG: 24 concentric pairs (48 Gaussians).
Free-signed: 24⁺+24⁻ kernels, negative masses renormalized to exact zero
innovation mass.

Phase A (base alone): KL@σ₀ = 0.0364, KL@σ₁ = 0.8398, mass/N = 1.160.

| arm | KL@σ₀ base | KL@σ₁ cum | KL@σ₀ cum | leak relL2@σ₀ | mass drift (MC, corr.) | neg% @σ₁ | worst dig raw (/mean t₁) | neg% at sources | kernels | wall s |
|---|---|---|---|---|---|---|---|---|---|---|
| a1 DoG w_neg=1 | 0.0157 | 0.3055 | 0.0297 | 7.7e-2 | **+21.5%** | 26.5% | 0.19 | 0.00% | 48 | 4.3 |
| a1h DoG w_neg=100 | 0.0157 | 0.3065 | 0.0309 | 8.0e-2 | +20.9% | 25.6% | 0.21 | 0.00% | 48 | 4.1 |
| a0 DoG w_neg=0 | 0.0157 | 0.3056 | 0.0297 | 7.7e-2 | +21.5% | 26.6% | 0.20 | 0.00% | 48 | 4.0 |
| a2 free-signed w_neg=1 | 0.0157 | 0.1879 | 0.0140 | 2.1e-2 | +9.6% | 2.6% | **160.9** | **0.39%** | 48 | 4.1 |
| a2h free-signed w_neg=100 | 0.0157 | 0.1889 | 0.0134 | 1.9e-2 | +7.6% | 2.0% | 161.7 | 0.39% | 48 | 4.2 |
| **b transport** | 0.0157 | **0.0544** | **0.0051** | 2.7e-2 | **−0.08%** (analytic diff **0.0e0**) | 0 | 0 | 0 | **24** | **3.1** |
| c transport+centroid | 0.0157 | 0.0606 | 0.0106 | 4.0e-2 | −0.94% (analytic 0.0e0) | 0 | 0 | 0 | 24 | 3.0 |
| bx transport, corrupted frozen base | 0.2722 | 0.3156 | 0.0340 | 4.9e-1 | −0.38% (analytic 5.7e-14) | 0 | 0 | 0 | 24 | 2.4 |

Readings: (1) transport beats the best signed arm 3.5× and concentric DoG
5.6× at σ₁ while using half the kernels; (2) transport's mass is exact
analytically (|Σchild − Σparent| = 0.0 / 5.7e-14) and the MC agrees to the MC
noise floor, while the signed arms' *rectified* mass is +7.6–21.5% with no
closed form; (3) the negativity penalty is inert at both weight 1 and 100 —
the digs live between queries (σ-study Q ∝ σ⁻³ wall); (4) the base
trajectory fingerprint 283.716026298127 is identical across all co-trained
arms — the purity topology is exact, not approximate; (5) w_neg=100 free-signed
still leaves 1/256 galaxies at ρ<0 at its own position: the source-NLL log is
poisoned at exactly the σ-study's protected mechanism.

---

## 6. Failure modes, ranked

**Transport (all manageable, none touch R1–R4):**
1. **Kernel-count growth c^(j−j_min)** (compute): K, cK, c²K — e7 at c=4 and 2
   innovation levels multiplies the finest band's kernels 16×. Mitigations:
   c = 2 with the σ-ladder ratio; **fraction pruning is mass-exact** (drop
   f < τ, renormalize the survivors: mass stays Σm_p exactly, render changes
   ≤ τ·m_p·supN); kmax cap per band. Race wall time already favors transport.
2. **Soft child-pruning** (R7-adjacent): revival gradient ∝ f. Fix: floor mix
   f = (1−c·f_min)·softmax + f_min (T18). No clamp-freeze possible.
3. **Bounded-offset repair ceiling** (by design): innovation cannot fix base
   errors beyond d_max (bx: σ₁ KL 0.316 vs 0.054). This is purity working;
   the remedy is base capacity, and the alarm is base-alone KL + prong-3
   residual.
4. **Prong-3 tension**: consistency penalizes corrective deviations (the
   0.0051 effect). Keep weight ≤ 0.1 / diagnostic.
5. **Follower lag** during co-training (moving detached target): transient;
   no stationary conflict exists (fingerprint proof).

**Signed-DoG (fatal):**
1. Existing KL floors make the objective **unbounded below** on signed fields
   (silent, gradient-clean −∞ mine; §2.1). 2. Positivity-repair trilemma:
   clamp = dead zone + wrong sign (audited bug classes 1 & 4); smooth rect =
   structurally muffled capture gradient (r′ ≈ η²/4ρ²), inert penalties
   (measured), Q ∝ σ⁻³ policing cost; softplus/exp = R1+R4 broken. 3. Rectified
   mass uncalibratable (+7.6–21.5% measured) — R1 fail. 4. Sources inside digs
   (0.39% measured) poison the Poisson NLL. 5. Sign-cancellation gauge → flat
   Hessian, hidden folded mass. 6. Concentric variant additionally cannot
   translate mass (26% negativity, 5.6× worse fit).

---

## 7. Recommendation and e7 implementation sketch

**Adopt transport.** Concretely:

- `density_decoder.py`: add a `TransportHead` sharing the existing tiny trunk
  (R6): input = [band-j slot code ⊕ detached parent-kernel geometry
  (μ_p/base_σ, log s_p, log m_p) ⊕ base_sigma embedding]; heads emit per
  parent: c fraction logits (softmax, optional f_min floor mix), c offsets
  (tanh × d_max·base_σ), c width fractions (sigmoid in [band floor,
  sg[s_p]]), optional centroid-subtraction flag (default off). Output is an
  ordinary `GaussianMixture` → `smooth_mixture`, `mixture_mass`,
  `eval_density_ragged` unchanged (R4).
- `train_e7.phase0_step_pyramid`: base band (per-sample j_min under the
  content gate, R5) renders via the existing additive path and is scored alone
  at its σ; bands j > j_min render children-of-(detached)-prefix and score the
  cumulative at σ_j. Prong 2b anchors the BASE only; prong-2 NLL's detached
  mass renorm becomes a structural no-op (mass ≡ N), i.e. the NLL is purely
  placement — cleaner than today. Prong 3 weight ≤ 0.1 or diagnostic.
- Guard: assert non-negative weights on any mixture reaching `density_kl` /
  the NLL (T19).
- Ragged/mixed-N: children are per-parent, parents are per-sample — the
  RaggedBatch machinery is unchanged; the truncated base just changes which
  band is root per sample.

## 8. T13+ theorem battery for `e7/tests/test_it9_math.py`

- **T13 (transport mass exactness, R1):** for random parents/children across
  ragged shapes: Σ_i f_{p,i} = 1 per parent and |mixture_mass(children) −
  mixture_mass(parents)| ≤ 1e-6 rel (fp32) / 1e-12 (fp64), at every level of a
  3-level cascade, and invariant under `smooth_mixture` (reuses T1). Also:
  fraction-pruning + renormalization preserves mass to the same tolerance.
- **T14 (identity containment / refinement):** identity-initialized children
  (δ=0, s=s_p) render pointwise equal to the prefix (rel ≤ 1e-6), hence
  L_j(init) = L_j(prefix) to ≤ 1e-10; one small GD step on the innovation does
  not increase L_j.
- **T15 (loss-topology purity — the collapse guard):** autograd:
  grad(L_base, θ_inn) is None/zero and grad(L_j, θ_prefix) is None/zero;
  L_base evaluated with and without the innovation in the graph is bit-equal.
  Extends T5 to the cumulative composition.
- **T16 (multipole leak ladder):** centroid-preserving transport: rel-L2 leak
  at σ_c vs offset scale δ has log-log slope ≥ 3.5 (amplitude O(δ²), squared
  metric); free transport slope ≈ 2.0 ± 0.3; ordering asserted.
- **T17 (positivity + NLL health, R2):** transport cumulative ≥ 0 at 1e5
  random points including far tails; log(ρ+ε) and its backward finite under
  anomaly mode.
- **T18 (fraction-floor revival, R7):** with f_min floor mix, min child mass ≥
  f_min·m_p and ∂L_j/∂δ of a suppressed child ≥ 100× its plain-softmax value
  in a rigged suppressed-child scenario.
- **T19 (signed-field guard — negative control):** feeding λ with a region
  λ < 0 into the prong-1 expression yields a loss that DECREASES as the dig
  deepens (finite-difference check reproducing §2.1); the shipped guard
  (assert min weight ≥ 0 on log-scored mixtures) fires. Pins why signed
  innovations are banned, the way T5 pins the it8 collapse.
