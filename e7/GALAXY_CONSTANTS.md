# Galaxy-domain constants for e7 (from data/bank_galaxy10k.pt)

CPU-only re-derivation, 2026-07-08. All lengths in the bank's raw units (u ~ kpc).
Bank: 10k galaxies x 2 views x N in (8,64,128,512) = 20k views per N. Views are
ragged (giant-component drop): 100/99.5/99.4/99.4% are exactly N points.

**Subsample sizes** (stated per measurement):
- R_rms + all gate tables: ALL 20k views per N, exact segment ops (ragged-safe).
- Component / sub-group scales: ALL 20k views at N=512 (flat bincount, ragged-safe).
- NN spacing + degree-vs-cutoff: full-size views only, 20000/20000/6000/2000 per N
  (stage 1) and 20000/8000/4000/1500 with comp labels (stage 2).
- n_eff(sigma): 256 full-size views per N, 28 sigmas geomspace(0.05, 8), kernel
  radius sqrt(4*pi)*sigma/2 (ported from sigma/analysis_occupancy.py).

Scripts + raw JSON: this directory (stage1_measure.py / stage2_gates.py /
stage1_results.json / stage2_results.json / stage1.log / stage2.log).

## 1. Component length scales (N=512, GT labels)

RMS radius about the per-view centroid (anchor parity: unweighted mean center):

| comp  | p25   | p50   | p75   | p90   | med pts/view | note |
|-------|-------|-------|-------|-------|-----|------|
| bh    | 0.46  | 0.77  | 1.31  | 2.20  | 1   | offset of the BH from the centroid |
| bulge | 2.33  | 3.41  | 5.15  | 7.36  | 124 | E: 5.85, S0: 4.00, S/SB: 2.8-2.9 |
| disk  | 7.01  | 10.01 | 14.18 | 17.23 | 195 | |
| arm   | 7.02  | 9.95  | 14.05 | 17.30 | 129 | about galaxy center |
| bar   | 3.84  | 5.49  | 7.70  | 9.91  | 77  | SB only |
| halo  | 23.1  | 32.96 | 46.7  | 60.8  | 38  | Hernquist tail, r_cap = 8a |
| gc    | 19.5  | 29.7  | 44.7  | 62.7  | 15  | gc CENTERS live at halo radii |
| clump | 5.66  | 8.18  | 11.48 | 15.30 | 358 | Irr only, about center |

Per-'sub' group RMS about the group's own centroid — the FINE scale (groups with
>= 3 points; arm PCA on groups >= 10):

| group | n_groups | med size | p25  | p50   | p75  | p90  |
|-------|----------|----------|------|-------|------|------|
| gc    | 42,983   | 3        | 0.11 | 0.155 | 0.21 | 0.26 |
| clump | 7,018    | 92       | 2.62 | 3.72  | 5.39 | 7.15 |
| arm   | 28,292   | 53       | 6.50 | 9.23  | 13.0 | 16.3 |

Arm caveat: an arm's per-sub RMS (9.2) is its ALONG-arm extent, not a fine scale.
Per-group PCA (28,263 groups): sqrt-eigenvalues along/mid/min = 7.48 / 5.18 / 0.59
(p50). The true fine transverse scale of arms is the min axis (z-thickness) ~0.6
and the in-plane cross-arm width ~1-3 (arm_width 0.1-0.3 rad at r ~ 5-10).

Per-type spread (p50): R_rms(512) E 16.0 / S0 12.7 / S 13.5 / SB 13.2 / Irr 10.8;
bulge E 5.85 vs S 2.82 (2.1x); halo/gc scales are type-stable (~33 / ~30).

Physical hierarchy: gc groups 0.155 << bh offset 0.77 < arm z-width ~0.6-3 <
bulge 3.4 ~ clump 3.7 < bar 5.5 < disk/arm 10 < R_rms 13.6 < halo 33.

## 2. Scale dial and Poisson crossover

R_rms per view (ALL 20k/N) — the content-gate variable (2R = 2*R_rms):

| N   | p02  | p10  | p25  | p50   | p75   | p90   | p98   |
|-----|------|------|------|-------|-------|-------|-------|
| 8   | 0.08 | 0.17 | 0.30 | 0.547 | 1.03  | 2.14  | 10.5  |
| 64  | 0.23 | 0.49 | 0.82 | 1.453 | 2.66  | 5.20  | 16.7  |
| 128 | 0.36 | 0.75 | 1.25 | 2.240 | 3.97  | 6.99  | 16.1  |
| 512 | 5.81 | 7.41 | 9.58 | 13.62 | 18.88 | 23.97 | 30.1  |

NN spacing p50: 0.377 / 0.375 / 0.418 / 0.763. n_eff(sigma)=1 crossover:
sigma* = 0.137 / 0.101 / 0.096 / 0.202 at N=8/64/128/512. So any KDE band with
sigma >= 0.40 is in the field regime at EVERY N (n_eff at 0.40: 3.4 / 13.2 /
14.9 / 4.3); gc internal structure (0.155) is sub-crossover at N=512 and is
deliberately left to the Poisson-NLL prong.

## 3. The 3-band ladder (band 0 = coarsest)

Candidates (log-spaced), x gamma in {2, 2.5, 3}; content gate live_j = (2*R_rms
>= gamma*sigma_j) on ALL 20k views per N. Full tables in stage2.log /
stage2_results.json. Summary of the decisive metrics:

Dead fraction (no band live) [N=8/64/128/512]:

| ladder                | g=2.0                | g=2.5                | g=3.0                |
|-----------------------|----------------------|----------------------|----------------------|
| A (5.0, 1.5, 0.45)    | .413/.084/.035/0     | .513/.129/.058/0     | .593/.178/.083/0     |
| B (4.0, 1.26, 0.40)   | **.362/.066/.026/0** | .460/.102/.046/0     | .541/.144/.066/0     |
| C (6.5, 1.6, 0.40)    | .362/.066/.026/0     | .460/.102/.046/0     | .541/.144/.066/0     |
| D (3.5, 1.4, 0.55)    | .503/.123/.056/0     | .601/.184/.086/0     | .672/.251/.123/0     |

Winner B at gamma=2, live fraction per band and co-activation (ALL 20k views/N):

| N   | live b0 | live b1 | live b2 | coact(0,1) | coact(1,2) | dead |
|-----|---------|---------|---------|------------|------------|------|
| 8   | 0.05    | 0.20    | 0.64    | 0.05       | 0.20       | .362 |
| 64  | 0.14    | 0.56    | 0.93    | 0.14       | 0.56       | .066 |
| 128 | 0.25    | 0.75    | 0.97    | 0.25       | 0.75       | .026 |
| 512 | 1.00    | 1.00    | 1.00    | 1.00       | 1.00       | .000 |

(live_j is nested here — live_0 implies live_1 implies live_2 — so coact(j,j+1)
= live_j: every view that trains band j also trains j+1 as its refinement. The
pyramid glue never breaks: coact(0,1) = 1.00 on all 20k N=512 views, plus
14-25% of mid-N views; coact(1,2) >= 0.56 at every N >= 64.)

Dead fraction is NOT ~0 at N=8 for ANY candidate (min possible: even sigma2=0.40
at gamma=2 leaves 36% of N=8 views with 2R < 0.80; the N=8 R_rms distribution
reaches p25 = 0.30). **Fallback rule required: the finest band is always live.**
With it, dead = 0 everywhere and the fallback-only views (36%/6.6%/2.6%/0% of
N=8/64/128/512) train band 2 as a plain KDE at sigma=0.40 — exactly the
single-band limit, no inconsistency.

Capacity gate (pass among content-live, kmax_j*K >= eta*min(N, (2R/sigma_j)^1.5),
K=4 kernels, eta=0.5), ladder B, gamma=2:

| kmax        | N=8         | N=64          | N=128         | N=512          |
|-------------|-------------|---------------|---------------|----------------|
| (6, 24, 48) | 1.0/1.0/1.0 | 0.94/1.0/1.0  | 0.97/1.0/1.0  | 0.94/0.82/0.31 |
| (6, 16, 32) | 1.0/1.0/1.0 | 0.94/1.0/1.0  | 0.97/1.0/1.0  | 0.94/0.62/0.14 |
| (4, 12, 24) | 1.0/1.0/1.0 | 0.89/1.0/1.0  | 0.95/0.96/1.0 | 0.79/0.48/0.05 |

(6,24,48) dominates. The fine band passing only 31% at N=512 is structural: at
sigma=0.40 a median full galaxy needs (2R/sigma)^1.5 = 561 -> capped 512 ->
kmax >= 64 to pass; any smaller budget cannot honestly cover a full galaxy at
that resolution. Accepted design: band 2 trains at N <= 128 (pass = 1.0) plus
the smaller ~31% of N=512 views; band 0/1 own the full-galaxy views.

**RECOMMENDED: target_sigmas = (4.0, 1.26, 0.40)** — an exact half-decade ladder
(10^0.6, 10^0.1, 10^-0.4), ratio 3.16/step. Anchors: sigma0 = 4.0 covers the
body envelope (R_rms 13.6 ~ 3.4*sigma0, disk RMS 10 ~ 2.5*sigma0; live on 100%
of N=512 since 2R p02 = 11.6 > gamma*sigma0 = 8). sigma1 = 1.26 resolves bulge
(3.4), clump groups (3.7), bar (5.5) and the arm cross-section (~0.6-3).
sigma2 = 0.40 = 2.0x the worst-case Poisson crossover (0.202 at N=512), ~ NN
spacing (0.38-0.76), resolves the bh offset (0.77); gc internals (0.155) are
sub-crossover -> Poisson prong. **gamma = 2.0**: it strictly dominates 2.5/3.0
on every coverage metric (dead at N=8: 36% vs 46%/54%; band-1 live at N=64:
0.56 vs 0.46/0.38) while a live band still satisfies 2R >= 2*sigma, i.e. the
kernel FWHM (2.35 sigma) fits inside the extent — the "content" semantics of the
gate survive. **kmax = (6, 24, 48).**

## 4. region_sigmas

Keep the ~1.9x region/target precedent: **region_sigmas = (7.6, 2.4, 0.76)**.
Independent geometric check at the coarse band: expected slot spacing for 6 slots
covering a median full galaxy = R_rms / kmax^(1/3) = 13.6 / 6^(1/3) = 7.5 — the
1.9x rule lands exactly on it (7.6). For finer bands the live-view radius spans
1-2 dex, so no per-band derivation beats the precedent; keep the uniform ratio.

## 5. cutoff (radius graph, raw units)

**The pre-registered rule (<2% isolated nodes at EVERY N) is unsatisfiable on
this domain** and must be re-registered. Node-isolation vs cutoff (full-size
views; 20000/8000/4000/1500 per N):

| cutoff | N=8 deg/iso   | N=64 deg/iso  | N=128 deg/iso | N=512 mean-deg / p95 / iso |
|--------|---------------|---------------|---------------|-----------------------------|
| 1.5    | 5.3 / 10.5%   | 27.7 / 8.1%   | 37.5 / 8.5%   | 19.9 / 109 / 26.2%          |
| 2.0    | 5.8 / 7.4%    | 35.2 / 5.1%   | 50.7 / 5.0%   | **33.2 / 160 / 18.7%**      |
| 2.5    | 6.1 / 5.8%    | 40.8 / 3.7%   | 61.9 / 3.3%   | 48.3 / 203 / 14.3%          |
| 3.0    | 6.3 / 4.8%    | 44.9 / 2.9%   | 71.3 / 2.4%   | 64.3 / 242 / 11.6%          |
| 5.0    | 6.6 / 2.8%    | 53.7 / 1.6%   | 95.8 / 1.0%   | 131.0 / 353 / 6.7%          |
| 8.0    | 6.7 / 1.7%    | 58.2 / 0.9%   | 111.6 / 0.5%  | 220.8 / 435 / 4.3%          |

Even cutoff 8.0 leaves 4.3% isolated at N=512 (and mean degree 221 — 5.5x the
<=40 cost guard). Isolation is physics, not tuning: at cutoff 2.0 the isolated
mass is halo/gc periphery (36-55% share) + outer-disk skirt; halo RMS is 33 and
3rd-NN distance at N=512 has p98 = 26.5. A single physical cutoff cannot span
the 1.7-dex R_rms range of the volume-sample dial.

**RECOMMENDED: cutoff = 2.0** — the largest value obeying the cost guard (mean
deg 33.2 <= ~40 at N=512, median deg 8 in [2, N/2]; NN p50 0.76 -> 2.6x NN), it
is 5x sigma2 so the fine band's support is fully connected — **plus a kNN(k=3)
union fallback in radius_edges/`_edges`** (every node keeps its 3 nearest
neighbors regardless of radius). Cost is bounded: +<=3 directed edges/node
(+<=6 degree symmetrized) only where the radius graph is sparse; 3rd-NN p50 at
N=512 is 1.31 (< cutoff, i.e. no-op for 50%+ of nodes). If radius-only is
non-negotiable, accept 18.7% context-free nodes at N=512 (they still contribute
via the KDE/Poisson targets) — do NOT chase isolation with a big cutoff; the
degree cost is quadratic in the skirt.

## 6. frame_scale

**frame_scale = 15.0** (global, zero per-sample info). Justification: R_rms at
N=512 (the only N containing the full object) is p25/p50/p75 = 9.6/13.6/18.9 ->
canonical body R_rms = 0.64/0.91/1.26, i.e. O(1) exactly where all bands are
live. Extreme halo points reach raw radius ~186 -> canonical ~12.4 (harmless in
fp32). Small-N views sit at canonical R ~ 0.04-0.15 — that is the honest scale
signal the size-dial carries, not a numerics problem. Frame-unit ladder (config
values when physical_frame=True): target = (0.2667, 0.0840, 0.0267), region =
(0.5067, 0.1600, 0.0507). WARNING: decoder sigma_floor/sigma_ceil (0.25/1.5
canonical) must be re-tuned to bracket these, e.g. floor ~0.013 (= sigma2/2 in
frame units), ceil ~0.55 (= 2*sigma0).

## Final constants (one line)

target_sigmas = (4.0, 1.26, 0.40) u | region_sigmas = (7.6, 2.4, 0.76) u |
gamma = 2.0 (+ finest-band-always-live fallback) | kmax = (6, 24, 48), K = 4,
eta = 0.5 | cutoff = 2.0 (+ kNN k=3 union fallback) | frame_scale = 15.0.
