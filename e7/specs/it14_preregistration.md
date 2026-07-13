# it14 pre-registration — 2×2×2 tail-mechanism factorial

Registered 2026-07-13, before any it14 arm was launched. The design, endpoints,
thresholds, guardrails, seeds policy, and decision table below transcribe the
external reference reviewer's adjudicated recommendation (Codex gpt-5.6-sol,
round-6 verdict, session `019f5be4`, section 3) verbatim-faithfully; nothing in
this file may be edited after the first arm starts.

## 0. Evidence base

- **ITERATIONS.md "it13 FULL 20k VERDICT"** — the it13 endpoint values every
  practical-effect threshold below anchors on: N=512 base-carried@σ2 = 0.60 and
  N=64/b2 T3 = 0.247 (both improved vs it12: 0.76 / 0.29, still large); the 20k
  reversal on trunk usefulness (trained trunk beats init-only on match fraction,
  0.361 vs 0.304), which strengthens keeping all three factors; and the
  same-galaxy retrieval regression (11.5% → ~6.7% top-1 @N=512), adjudicated a
  real readout-level regression of undetermined cause — hence a guardrail, not a
  factor.
- **ITERATIONS.md "it13 2k FACTORIAL + codex round-3 NO-GO" and "it13 D2 repaired
  smoke VERIFIED"** — establish D (fraction mass + pred bound, full-Poisson
  fraction NLL) as the control architecture all arms share.
- **Codex round-5 adjudications** (`.local/reports/codex_round5_strategy.md`) —
  factor ranking (supervision gate first: fix the discontinuity before capacity),
  the mass-pressure ramp RETIRED (no positive cell; at most a 1-seed post-factorial
  micro-arm), and the tail-evaluator specification.
- **Measurement instrument**: `e7/eval_tail_alloc.py` — σ_j-relative T_t at
  t∈{2,3,5} with GT-KDE baseline and excess, near-mass TV conditional on T3=0,
  mean-only allocation companion, out-of-canvas mass separate, per
  N×band×first_active strata, deterministic per-(galaxy, view, band, replicate)
  seeds (common random numbers across checkpoints and arms), galaxy-clustered
  bootstrap CIs. Unit-tested in `e7/tests/test_tail_alloc.py`; probe scoring
  parity locked by TM7 (`e7/tests/test_it13_contract.py`), probe metrics carry
  `probe/semantics_version=2`.

## 1. Design

Confirm the round-5 2×2×2 factorial. Do **not** add retrieval as a fourth factor.

Freeze the levels before launch:

| Factor | Level 0 | Level 1 |
|---|---|---|
| A: soft cap-gate | Off | On |
| B: K | K=1 | Previously specified K>1 value |
| C: S2 growth | Off/fixed | Round-5 growth schedule |

Run all eight `000…111` arms with the fraction gauge, trained trunk, optimizer,
20k schedule, panels, and initialization protocol held fixed. Any accepted it13.1
calibrator must be frozen and applied identically to every arm so it cannot
confound factorial effects.

## 2. Seeds policy

Use blocked seeds. Three seeds per arm is appropriate for inferential factorial
claims. If compute permits only one seed per arm, call it a **screening
factorial** and confirm the control and provisional winner on at least three
fresh matched seeds before promotion.

## 3. Co-primary endpoints

Two co-primary tail endpoints, both lower-is-better:

- **P1:** N=512 base-carried@σ2.
- **P2:** N=64/b2 T3.

Analyze paired factorial contrasts, clustering the bootstrap at galaxy — not row
or slot — level. Minimum practical effects, based on the it13 endpoints:

- **P1:** at least **−0.06** absolute (10% relative improvement from 0.60).
- **P2:** at least **−0.025** absolute (≈10% relative improvement from 0.247).

Require the paired 95% CI to favor improvement. A factor improving one endpoint
must not worsen the other by more than **half** its corresponding
practical-effect threshold (non-inferiority margin).

Secondary efficacy endpoint: predeclared mean and worst-cell allocation TV over
the fixed cells.

## 4. Guardrails

- Chamfer: no more than **+0.010** versus matched control.
- Match fraction: no more than **−0.020** absolute versus control.
- Pred-bound escape ≤ 2%; `max_r` ≤ 1.25.
- RankMe ≥ 20; retain decoder shuffle sensitivity.
- Existing `cons_1`, `mass_far`, gateable `r2n`, Geo-ridge, and T-E11/band2 gates.
- Report the N=64/b0 KL and mass cells separately.
- Deployment promotion still requires ≤3% mass at every registered N on an
  independent panel, even if the factorial conclusion itself is valid.
- Retrieval (round-6 §4): the Q2 discriminating probe (slot-matched aligned
  codes → rank-64 learned metric, identity-disjoint CV, 20% relative
  non-inferiority margin vs the it12 learned-probe top-1, shallow-nonlinear
  fallback) changes only this guardrail and whether a later identity-preservation
  experiment is required — never the factors.

## 5. Decision table

| Evidence pattern | Decision |
|---|---|
| A improves P1 by the practical threshold, preserves P2 and guardrails | Enable soft cap-gate. |
| B improves P2, preserves P1 and guardrails | Select K>1. |
| C improves either primary endpoint and preserves structure | Enable S2 growth. |
| Weak main effects but a practical, replicated interaction | Select the interacting combination; do not interpret its factors independently. |
| One tail improves but the other breaches its non-inferiority margin | Reject that factor/combination. |
| Tail improves but chamfer/match/safety/code-use guardrails fail | Reject for promotion. |
| Several arms are statistically and practically equivalent | Choose the arm with the fewest enabled mechanisms, then lower compute. |
| No factor reaches a practical threshold | Retain the it13 control architecture; pursue calibration separately. |
| Only deployment mass improves | Attribute that result to calibration, not to the tail-mechanism factorial. |
| Retrieval probe confirms genuine loss | Factorial science may continue, but withhold model promotion and test identity preservation in a separate targeted experiment — not a post-hoc ninth factor. |

## 6. Rationale kept on record

The 20k reversal on trunk usefulness strengthens the case for keeping all three
factors: there is now enough learned structural behavior for their interactions
to be meaningful. The residual 0.60/0.247 tail values argue against removing
cap-gate, K, or S2 growth prematurely.
