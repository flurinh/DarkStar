# RESEARCH — cheap galaxy-trajectory simulation (2026-07-03)

Deep-research run (102 agents, claims adversarially verified 3-0 unless
noted) + targeted follow-ups.  Question: cheapest way to get time-resolved
galaxy/DM trajectories for synthetic data, with a MODIFIABLE force law,
~1000 independent ~75 Mpc boxes, ~3000 tracers, local CPU.
Visual summary: `figs_de/trajectory_options.html`.
What we built from it: `trajectories.py` (+ `figs_de/traj_*.html`).

## 1. The method ladder (all verified high-confidence)

| rung | what | accuracy | cost | source |
|---|---|---|---|---|
| Zel'dovich (have it) | 1 FFT, linear displacement | linear scales only | ~2 s / box | — |
| 2LPT | 2nd-order displacement | better ICs, still no orbits | ~2× ZA | arXiv:1301.0322 |
| **PM / FastPM** | mesh gravity + leapfrog | nonlinear web, no halo interiors | ~10–50 force steps | arXiv:1603.00476-family |
| **COLA** | PM *around* the LPT solution | full N-body P(k) to 2% on BAO/RSD scales, ~1000× faster than N-body; ≥~10 steps or halos "puff up" | 61 CPU-s for 64³/128 Mpc; 15 CPU-h for 512³ | arXiv:1506.03737 (L-PICOLA), arXiv:1301.0322 |
| sCOLA | tiled COLA, embarrassingly parallel | OK down to ~50 Mpc/h tiles | — | arXiv:1502.07751, arXiv:2003.04925 |
| COCA (2025) | NN-emulated frame + real forces ("ML-safe") | COLA accuracy with ~8 force evals | ~2.3× faster than COLA | A&A 694 (arXiv:2409.02154) |

Scale check for DarkStar: our box (75 Mpc, 64³ mesh, 262k particles) is far
below every benchmark above — **seconds per universe**; a 1000-universe
campaign is CPU-hours-to-days, not cluster time.

## 2. Differentiable / pip-installable implementations (verified)

| code | framework | install | notes |
|---|---|---|---|
| **JaxPM** | JAX, MIT | `pip install jaxpm` (v0.1.6, 2025-06) | most modification-friendly: `pm_forces()` is ~150 readable lines — the natural place to inject a custom force; vmap-batchable over universes |
| pmwd | JAX | pip from source (not on PyPI) | adjoint method → low memory; active (pushed 2026-06) |
| DISCO-DJ | JAX, GPL-3 | pip from GitHub | 2025 state of the art: arbitrary-order nLPT + BullFrog/FastPM integrators; %-level P(k) at k~0.2 with 6 steps for 512³ (seconds on GPU); CPU works but GPU "highly recommended" |
| FlowPM | TensorFlow | `pip install flowpm` (2021) | verified still running on CPU in 2026; superseded by the JAX codes |
| FML COLASolver | C++ | source | the one code exposing NON-Newtonian physics — but only specific modified-gravity families (f(R), nDGP, symmetron + screening), **not arbitrary pairwise forces** |

**Key verified negative: no existing tool natively supports arbitrary
user-injected pairwise force laws.**  The options are (a) fork JaxPM's
short force routine, (b) FML if the law fits its MG family (ours doesn't —
class-table pair forces are not in any MG family), (c) own PM stepper.

## 3. Public databases (targeted verification, not full adversarial pass)

| database | contents | trajectories? | access |
|---|---|---|---|
| **Quijote** | 17,100 fiducial + 32,768 BSQ N-body sims, >1 PB | few snapshots per sim | Globus CLI / Binder — [docs](https://quijote-simulations.readthedocs.io/en/latest/access.html) |
| **CAMELS** | 4,233 sims (2,049 N-body), 25 Mpc/h boxes, 350 TB, 143,922 snapshots | **34 snapshots per sim, z=6→0** — real time-resolved histories | Globus / Jupyter — [docs](https://camels.readthedocs.io/en/latest/data_access.html), [release paper](https://arxiv.org/abs/2201.01300) |
| IllustrisTNG / EAGLE / Millennium / AbacusSummit / Uchuu | large hydro/N-body | snapshot-based; heavier per-sim volumes | web APIs / bulk |

CAMELS is the best external match to our shape (thousands of small
independent boxes, dense snapshots = trajectories).  **But every database
is fixed-gravity ΛCDM(+baryons)** — useless for the modifiable-law core of
DarkStar; their role is realism reference / pretraining / eval-transfer.

## 4. Recommendation (synthesis, medium confidence) — and what we did

For 1000 × 75 Mpc × 3000 tracers with custom pair forces on local CPU, the
verified recommendation is a **minimal in-house PM/COLA stepper on top of
the existing ICs**, since (i) the scale is computationally trivial
(seconds-to-minutes per box — 9M pairwise interactions per step is nothing)
and (ii) no tool provides the force hook anyway.  JaxPM is the upgrade
path if GPU batching/differentiability becomes valuable.

Implemented in `trajectories.py`: momentum-form KDK leapfrog PM
(CIC + FFT Poisson), Zel'dovich ICs at a=0.1 from the SAME matched
white-noise fields, the DiscretePairLaw injected as a per-step force on
tagged galaxy tracers (β × gravity rms), full trajectory recording.
Validated against the growth ODE (linear-theory growth reproduced + the
expected mild nonlinear excess).  Measured: 48³ = 4.6 s, 64³ + pair law =
32 s per universe → 1000 universes ≈ 1.3–9 CPU-hours (embarrassingly
parallel).  Next rung if needed: add the COLA trick (integrate the residual
around the known ZA trajectory) to cut steps ~3× — straightforward since
`dark_energy.growth` already provides D(a).

Figures: `traj_3d.html` (animated galaxy trajectories, class-colored),
`traj_web2d.html` (the laminate forming, a=0.1→1),
`traj_compare.html` (ZA vs PM at matched ICs — the realism rung).
