# it13 plan: latent-only generative contract repair (converged, 2026-07-12)

> STATUS 2026-07-12 evening: Phase 1 COMPLETE (results in ITERATIONS.md
> "it12 POST-RUN AUDIT" + addendum). Phase-1 outcomes that bind later phases:
> (a) pred bound = drop-in (use it; no-bound has a 3-5% escapee tail at N≥64);
> (b) sliced flip NOT needed (band0→oct2 = 0.11/−0.12 < 0.3 bar);
> (c) strong-F7 REFUTED (T-E11 slot codes carry local content, R² 0.67-0.91 vs
>     shuffled ≈0) → it14's live branch is OBJECTIVE/DECODER-USAGE, not encoder
>     capacity; the trunk itself is code-blind and init-dominated (init-only
>     beats it on chamfer; 20 eval steps diverge) → trained-longer-anneal trunk
>     is an it14-candidate arm;
> (d) fine field at N=512 is UNSUPERVISED (cap gate: S2·K=96 can never pass) —
>     a capacity/scoring decision it13 does NOT change (flagged for it14).
> Phase 2 code LANDED (mass_param=fraction structural N̂ mass + struct_bound;
> suite 142 passed/2 skipped, battery e7/tests/test_it13_contract.py).
> Phase 3 factorial RUNNING (e7/scripts/it13_orchestrate.sh, runs it13_2k_*).

Provenance: it12 post-run audit by two independent reviewers (Claude loss audit +
GPT-5.6-sol project review, session 019f56cb), then a two-round design argument
(session 019f56d8). All code claims verified against source. No capability bet
in it13; encoder-decomposition capability work is it14, selected by the T-E10/
T-E11 factorial below.

## Verified defects driving the plan

- **D1 train/decode mass divergence (HIGH)**: training composes with detached
  `base_scale = N/m_base` (train_e7.py:437-443); `decode_bands` composes without
  it (model.py:158-166). Deployed decoder carries raw base mass ≈1.155·N,
  drifting monotonically (1.006@6k → 1.155@20k, unconverged). Detached renorm is
  not placement-only: KL/NLL retain a within-step raw-mass gradient; 2b (0.3)
  only sets a moving equilibrium. Contradicts MODEL.md "decoder never sees N".
- **D2 structure-trunk x_bound leak (HIGH)**: GT-derived `half` (2.5·anchor.scale
  /frame_scale + max region σ) enters the trunk forward as a radial projection
  (train_e7.py:398,706; structure_decoder.py:254) — geometry outside the
  bottleneck, contradicting structure_decoder.py:121.
- **D3 eval stack not transport/galaxy-aware**: probe re-sums cumulative C_j
  (probe.py:117-118) and lacks the first_active cap rescue → logged probe R²
  (incl. −1359) is artifact; eval_info_matrix `<=j` rows double-count prefixes;
  eval_retrieval needs laminate labels; run_verification.sh targets the legacy
  laminate banks + dense objective. Only strict reload + equivariance currently
  count for it12.
- **D4 invalid bar**: `kl_j_minus_floor` compares mass-N generalized KL (jittered
  σ, gate-weighted) against a unit-weighted LOO relative-L2 octave floor —
  different objective/sampling/weighting; "below floor" is indicative only.
- **D5 monitors**: purity includes extent-inactive rows (population mismatch vs
  overlap); VICReg var/cov not content-gated (arm5 spec:259 violated) — possible
  RankMe inflation without structure; struct_chamfer logs are single-random-N
  snapshots (never compare to it11's per-N 0.274 without binning).
- **D6 alarm**: cons_1 doubled 0.023→0.079 over the final 8k with flat kl_1/kl_2
  — CUMULATIVE_SPEC's base-compensation signature. Base-alone KL not yet
  measured. RankMe diagnosis: code_zero ≈1.0 / code_shuffle ≈0.002-0.07 →
  codes global-informative but weakly slot-specific ("shared style + anchors").
- Non-defects confirmed: transport conservation exact (mass_ratio_2 ≡ 1.000);
  refine() sg-boundary and child mass exactness; smooth_mixture mass-exact under
  jitter; mmd_sigma_rel normalizer exact; P0 "band-0 only" was never implemented
  in the pyramid path (fix docs, do NOT build band-unlock — it12 was healthy
  with all bands live; revisit only if base-alone KL shows late interference).

## Phase 1 — complete the it12 audit (eval-only, existing ckpt, THIS week)

Checkpoint immutable: e7/runs/it12_full20k/checkpoints/step_20000_final.pt.
Counterfactual behaviors = explicit eval modes (pinned seeds/revision).

1. Fix probe: use C_j directly + `cap_ok | first_active==j` rescue; report
   per-view median/quantile R² (raw-decode AND N̂-renormalized modes).
2. Fix eval_info_matrix: direct C_j rows; report ΔR²(C_j vs C_{j-1}).
3. Galaxy/pyramid-aware run_verification; grouped same-galaxy cross-view
   retrieval (bank v2 literal same-star views; global identity check only, NOT
   a decomposition gate — pooled slot-mean rewards shared style).
4. Fixed-set base-alone KL binned by N and first_active (raw + mass-normalized),
   C_1-vs-blurred-C_2, child offset/width saturation, fraction entropy → decides
   D6: weight sweep OK iff cons_1 drops without hurting normalized base KL/fine
   KL; ARCHITECTURAL response forced iff normalized base KL deteriorates while
   finer C_j improve (Pareto conflict → more/better-isolated base capacity).
5. Deployment-semantics eval_nll on bank_galaxy10k (falsifier: deployed
   mass ≈ 1.155).
6. Structure ablations: {cascade,blob} × {no-bound, GT-bound, predicted-bound}
   + fixed-anchor code shuffle. Escape tail at N=8 under no-bound ⇒ use the
   detached code-predicted bound in it13 (do not attempt heroic removal).
7. T-E10 trained-code leakage + NEW T-E11 slot-conditional bar (predict each
   slot's own written-node target from its code; detached-Sinkhorn ownership
   targets, no labels needed).

## Phase 2 — it13 code changes (single conceptual change-set: contract parity)

- **Density**: base head emits masked-softmax mass FRACTIONS π_k; amplitudes
  w_k = N̂·π_k/V_k with V_k = (2π)^{3/2}/det L_k ⇒ ∫ρ = N̂ by construction;
  widths become pure shape (no mass channel); N̂ = exp(predicted logN) from the
  code-conditioned head (GT-N remains a LOSS TARGET only — same status as any
  supervised head; not circular). Remove GT base_scale and raw-mass 2b; keep an
  N̂ calibration loss. first_active stays keep_mask-derived (conceded: already
  bottleneck-clean); it selects the per-band N̂_j. Exact train/decode
  composition parity regression test.
- **Structure**: preferred = drop x_bound (if Phase-1 ablation is stable);
  fallback = detached code-predicted bound b̂ = 2.5·r̂_rms + max_j σ_region,j
  with r̂_rms = sqrt(Σ_i exp(2·logσ̂_i)) (matches anchor.py RMS definition).
  HIGHEST-RISK element (agreed): N=8 escape into the exact-zero MMD-gradient
  region — watch binned Chamfer/MMD tails at 2k.
- Docs: fix phase narrative (P0 band-unlock never existed in pyramid path);
  note kl_j_minus_floor is indicative only; purity restricted to live rows.
- NOT in it13 (deferred to it14/objective iteration): content-weighted VICReg,
  band-silencing semantics, v2 U-Net read, slot-local ownership objective.

## Phase 3 — runs

- 2k causal smoke FACTORIAL (4 cells): it12-semantics control (old 2k ckpt
  valid only if flag-off seeded step fingerprint reproduces exactly, else
  rerun) / mass-only / bound-only / both. Purpose: feasibility + early
  interaction (width collapse, N̂ miscalibration, escape, gradient-budget
  competition) — NOT late-effect attribution (shared encoder + clip budget make
  that impossible at 2k; if a late 20k regression is unlocalizable by the
  branch-specific readouts, the combined run is causally ambiguous — say so and
  isolate in a follow-up).
- ONE 20k with both repairs. Debug bars: train/decode mixtures bit-match;
  mass(C_j)/N̂ = 1 to fp32; N̂ calibration unbiased (by N and first_active);
  no structure escape/MMD blowup; normalized base-alone KL and cons_1
  non-regressing; strict reload + equivariance exact. Full-run bars: deployed
  mass within 2-3% with NO late monotone drift; base-alone normalized KL
  non-inferior (fixed held-out set); no it12-like late cons_1 rise; struct MMD
  monotone + Chamfer reported BY N; code-zero stays high while code-shuffle/
  T-E11 do not degrade; all corrected readouts run from the verification
  script.

## it14 selection (after it13 lands)

2×2 factorial at 2k: {v1, v2 U-Net read} × {aggregate-only, slot-local
detached-Sinkhorn ownership objective}. The factorial makes an arm ELIGIBLE,
never victorious — objective fully pre-specified (weights/schedule/controls
frozen before curves). Eligibility bars (all required): (1) T-E11 improvement
beyond matched-arm seed spread on fixed held-out; (2) shuffled-ownership
negative control removes it; (3) fixed-anchor code permutation becomes
materially more damaging with code-zero still strong (RankMe/pooled retrieval
alone do NOT count); (4) direction holds ≥2 seeds × {N=64, N=512}; (5) no
regression in corrected KL/NLL, base-alone KL, cons_j, equivariance, mass,
structure beyond control envelope; (6) v2 additionally needs coarse-target
retention ≈ flat read + mid-octave squeeze removed (spec blockers). Winner =
the single it14 20k capability bet vs the it13 baseline; if v2×local-objective
only wins as an interaction, do NOT bundle — targeted follow-up debug or the
simpler arm. Capacity-limited T-E10/E11 ⇒ v2 read; objective-limited ⇒
slot-local ownership + content-weighted VICReg; neither ⇒ cheapest purity dial
(sliced reads).
