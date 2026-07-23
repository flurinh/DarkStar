"""E7 configuration — one container for the whole Phase-0 pipeline.

The config OWNS the single ``LevelSpec`` that Phase 0 uses, so the slot module,
the density decoder and the loss all read the SAME kmax / temperature / sigma
band instead of re-deriving them from scattered magic numbers (E7.md §C — a
per-level bandwidth that lives in one place is what keeps coarse broad and stops
smear once P1 adds a fine level).

The routing/physical channel partition is pinned HERE (E7.md §G): the VICReg
floor may only ever touch ``routing_slice`` columns; ``physical_slice`` columns
(radial extent, dispersion, moment magnitudes) and the pseudoscalar are exempt so
a floor can never whiten a scale channel. ``EncoderOut.routing_slice`` /
``physical_slice`` and ``SlotSet.routing_slice`` / ``physical_slice`` are filled
from these fields.

Forward-compatible P1/P2 fields are present but left at inert defaults so nothing
downstream has to special-case their absence.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Tuple, Union

from .types import LevelSpec


@dataclass
class E7Config:
    # ── data / loader (reuse train.GPUBankLoader) ───────────────────────────
    bank_path: str = "data/bank_e7big.pt"
    bank_cache: str = ""                     # RESERVED — nothing reads it yet (E7Sampler never loads a cache; B6)
    n_range: Tuple[int, int] = (32, 64)      # uniform-N microbatches drawn in this range
    cutoff: float = 1.0                      # radius-graph cutoff — in the BANK'S PHYSICAL UNITS. WARNING
                                             # (ARCHITECTURE.md T3): a fixed physical cutoff breaks on data with a
                                             # different NN spacing (DarkStar webs: NN≈2-3 Mpc → deg=0 at 1.0);
                                             # set ~2x the typical NN distance, or make it scale-relative.
    seed: int = 0
    edge_knn_fallback: int = 0               # it11: union the radius graph with symmetric kNN(k) —
                                             # the galaxy isolation fallback (GALAXY_CONSTANTS.md:
                                             # <2%-isolated rule unsatisfiable; 18.7% isolated at
                                             # cutoff 2.0/N=512 is periphery physics). 0 = legacy.

    # ── backend ─────────────────────────────────────────────────────────────
    backend: str = "cuet"                    # 'cuet' (CUDA) | 'ref' (pure-torch, CPU/CI). make_backend() falls back.

    # ── encoder irreps / channel partition (frozen; must tile node_inv) ──────
    c0e: int = 32                            # #even-scalar invariant channels (node_inv width)
    c0o: int = 4                             # #pseudoscalar (0o) channels — chirality, norm-exempt
    cv: int = 4                              # #1o vector channels (co-rotate); emitted, optional in P0
    routing_dim: int = 24                    # node_inv[:, :24]  → VICReg-eligible (learned/mixable)
    physical_dim: int = 8                    # node_inv[:, 24:32] → radial/dispersion magnitudes, VICReg-exempt
    num_rbf: int = 16                        # radial basis count for the local shell features
    encoder_depth: int = 0                   # it8: message-passing layers AFTER the hop-1 featurizer
                                             # (0 = legacy single-hop). ~5 hops ≈ 15-30 Mpc receptive
                                             # field ≈ a laminate; l1 iterated = persistent direction,
                                             # v·r̂ folds it back into storable 0e code channels
    encoder_mp_hidden: int = 128             # MP message/update MLP width
    encoder_arch: str = "painn"              # "painn" (2-body gated-vector MP) | "mace" (it8.2:
                                             # many-body symmetric contractions per layer, l<=2 states
                                             # incl. 2e tidal channels; deeper than chem-MACE because
                                             # the target is LARGE-SCALE gravitational fields)
    mace_channels: int = 16                  # A/S-basis channels per irrep
    moment_bins: int = 6                     # #RBF shells used for the pseudoscalar triple products

    # ── pyramid (Phase 1 = coarse→fine bands; one entry = Phase-0 single band) ──
    # each band: (kmax, region_sigma, target_sigma). region_sigma = k-means proximity scale
    # (coarse=large → big regions, fine=small → tight); target_sigma = KDE smoothing of that
    # band's cumulative low-pass target (coarse=heavy smoothing → envelope, fine=light → detail).
    band_kmax: Tuple[int, ...] = (3, 12)
    band_region_sigma: Tuple[float, ...] = (0.85, 0.35)
    band_target_sigma: Tuple[float, ...] = (0.55, 0.22)
    band_weight: Tuple[float, ...] = (1.0, 1.0)
    level_mask_prob: float = 0.3             # prob of dropping the fine band in decode (nested-decode training)

    # ── slots ────────────────────────────────────────────────────────────────
    kmax: int = 6                            # single-band fallback slot budget (non-pyramid path)
    slot_dim: int = 64
    slot_iters: int = 3
    temperature: float = 0.5                 # Sinkhorn entropic sharpness (lower = harder assignment)
    slot_sinkhorn_iters: int = 3
    slot_content_weight: float = 1.0         # weight of the content term vs. spatial proximity in the k-means
    slot_adaptive: bool = True               # K(N)∝N^(2/3) size-adaptivity; False = fixed K=kmax (clean A/Bs)

    # ── density decoder / target ────────────────────────────────────────────
    # decoder primitive — how a slot renders density. NONE hardcode a shape:
    #   'isotropic'   : round blob (mean+width) — 0th/1st order, the Phase-0 placeholder
    #   'anisotropic' : oriented ellipsoid (mean+covariance) — general 2nd-order local shape
    #   'field'       : per-slot LEARNED implicit field g((q-μ)/σ, code) — ANY local shape, zero assumption
    decoder_primitive: str = "anisotropic"
    # ── contract v2 (it5): decoder-predicted anchors ────────────────────────
    # The encoder's attention centroids are GT-derived geometry; handing them to the
    # decoder exempts the constellation from the learned bottleneck (measured: ridge
    # code→center R² ≈ 0.1 on it4). With predict_centers the decoder infers every
    # anchor from the CODES via cross-band set attention; encoder centers are blended
    # in only during the training α-ramp and are OUT of the decode path at α=1.
    pos_in_values: bool = False              # inject pos_can (frame-RELATIONAL coords: PCA of the cloud
                                             # itself) into the slot value path so codes CAN carry geometry
    predict_centers: bool = False            # decode kernels anchor on ĉ = geometry_head(codes)
    geo_dim: int = 0                         # geometry-head internal width (0 = slot_dim). The decoder
                                             # param budget lever: user rule ≈5M encoder / ≤1M decoder
    # ── it6: physical-scale semantics (T4 lands; user rule: NO per-sample scale
    # normalization — the pair-law/dark-energy signal lives at absolute Mpc scales) ──
    physical_frame: bool = False             # pos_can divided by frame_scale (GLOBAL const, zero info)
                                             # instead of anchor.scale; band σ then mean Mpc/frame_scale
    frame_scale: float = 10.0                # numerics-only global divisor (Mpc); sample-independent
    band_gate_gamma: float = 3.0             # band b OFF for a sample iff 2·R_rms < γ·σ_target_b (Mpc)
                                             # capacity K(N)∝N^(2/3) unchanged — existence is orthogonal
    global_head: float = 0.0                 # >0: per-band GlobalHead aux loss weight (log N + log PCA
                                             # half-extents from each band's latents alone; user it6.1)
    multi_sigma: int = 0                     # >0: replace band-tied prefix loss with M variational-σ
                                             # draws scoring the TOTAL mixture (requires target_norm=mass)
    # ── it9: the 4-prong synthesis (sigma/README.md is the derivation) ──────
    objective: str = "multi_sigma"           # "multi_sigma" (it6.1 total-mixture) | "pyramid" (it9:
                                             # views-that-agree — each band ALONE through the shared
                                             # decoder vs its own σ_b target; collapse unrepresentable)
    pyr_kl: float = 1.0                      # prong 1: per-band generalized KL (exact objective; the
                                             # 1/λ-weighted L2 is its 2nd-order expansion)
    pyr_nll: float = 0.1                     # prong 2: Poisson NLL at the GT sources on the TOTAL
                                             # mixture (∫ρ̂ analytic via mixture_mass; evaluator-grade
                                             # pull; terminal objective only for a future source band)
    pyr_cons: float = 0.1                    # prong 3: semigroup consistency — adjacent bands blurred
                                             # by the SAME σ must agree (GT-free glue)
    pyr_sigma_jitter: float = 1.5            # per-band σ draw: logU[σ_b/κ, σ_b·κ]
    pyr_mass: float = 0.3                    # prong 2b: ANALYTIC per-band mass calibration
                                             # Σ_b(∫ρ̂_b/N − 1)² — every band is a view of the same
                                             # unit-mass-per-galaxy field and smoothing conserves mass
                                             # (T1), so m_b = N is a theorem of the design; the KL
                                             # can't see spike mass between sparse queries and the
                                             # NLL's LINEAR mass pressure lets the log-term buy extra
                                             # source mass (measured drift to 2.8N) — this quadratic
                                             # analytic anchor pins it exactly, at zero query cost.
                                             # Stiff (0.3) is principled: m_b = N is EXACT at the
                                             # design optimum, so the weight cannot distort it — it
                                             # only suppresses young-placement mass inflation
                                             # (measured equilibrium 1.8-2.1N at weight 0.1).
    nll_eps: float = 1e-4                    # background intensity floor (physical: void density)
    width_sigmoid: bool = False              # it9 audit fix: decoder width heads use sigmoid-bounded
                                             # ranges instead of hard clamp (exact-zero gradient at
                                             # saturation freezes kernels under Adam — verified frozen
                                             # bit-exact for 3000 steps). False = legacy clamp so
                                             # pre-it9 checkpoints evaluate byte-identically.
    encoder_cuet_layers: int = 99            # hybrid depth (it9.5): first K layers full equivariant
                                             # MACE/cuet (refined LOCAL info), the rest invariant
                                             # _AggLayers (propagated SUMMARIES, long-range, cheap).
                                             # 99 = all-equivariant (legacy/it8 ckpt compat).
    struct_weight: float = 0.0               # prong 5 (it9.5): siamese STRUCTURE trunk — e6a
                                             # relaxation reads {codes, ĉ, keep} → N particles in the
                                             # SHARED canonical frame; chamfer + sorted-pairdist with
                                             # trajectory deep supervision. 0 = off (ckpt compat).
    struct_steps: int = 5                    # relaxation steps (loss on every step)
    struct_max_graphs: int = 8               # trunk graphs per micro (O(N²) relaxation — cap memory)
    struct_pair_budget: int = 1 << 19        # K·N² pair-activation cap for the trunk micro (memory
                                             # blocker fix: K=8@N=512 was ~54GiB). 2^19 → K=2@512:
                                             # PROFILED 2026-07-08 — 2^20 sits ON the OOM cliff
                                             # (n_sel=512 draws peak 28.4-29.2GB over the 24.5GB base
                                             # path, OOMed 1-of-7 draws); 2^19 peaks 24.2GB, ~2% cost.
    struct_checkpoint: bool = True           # activation-checkpoint each relaxation step (numerically
                                             # identical; one step's O(N²·F) pairs live at a time)
    # ── it12 unified σ-anneal trunk (specs/unify_race.md + unify_warmstart.md) ──
    struct_objective: str = "chamfer"        # "chamfer" legacy e6a | "anneal" it12: per-step closed-
                                             # form σ_t-MMD on a log ladder (race: matched 1.000 vs
                                             # 0.68 — the weighted chamfer is a local-minimum trap)
    struct_init: str = "blob"                # "blob" legacy | "cascade" it12 'sample the anchors':
                                             # largest-remainder replication of C_last kernels
                                             # (detached; 4.6-11× closer start, coarse phase redundant)
    struct_sigma_end_nn: float = 0.3         # anneal endpoint = η·median NN spacing (race: 1:1 pins
                                             # at ≤0.5·NN, RMSD optimal ~0.3·NN, degrades below ~0.05)
    struct_anneal_hi: float = 2.0            # anneal start = this × per-sample canonical RMS (fp32
                                             # caveat: gradients hard-zero at 20.5σ — must cover init)
    mace_bounded: bool = False               # it9 hardening: LayerNorm on MACE contraction invariants
                                             # (trT³ is cubic — fp32 overflow risk) + tanh-bounded
                                             # equivariant gates. False = legacy (it8 ckpt compat).
    sigma_responsibility: float = 0.0        # >0: per draw, render ONLY bands with target_σ_b >= θ·σ_draw
                                             # (θ = this value; 0.5 typical). Coarse fields must be explained
                                             # by coarse bands ALONE — kills the b3-tiling band collapse
                                             # (mass-conserving smoothing launders sharp mass into coarse);
                                             # fine draws still use the full mixture (count advantage is
                                             # legitimate there). 0 = off (total mixture at every draw).
    # ── it10: cumulative/innovation composition via TRANSPORT (e7/CUMULATIVE_SPEC.md).
    # Each band SPLITS the detached prefix's kernels into softmax-fraction children
    # (mass exact at every level — R1 is a theorem of the parameterization, not a
    # calibrated equilibrium), Mahalanobis-bounded offsets, parent-relative widths
    # with EXACT identity init (C_j ≡ C_{j-1} at raw zero — semigroup starts at 0).
    # Per-sample base truncation (volume-tied depth): C_{j_min} = that band's base
    # render, gated+concatenated — the masked cumsum over the band axis. Signed-DoG
    # was REJECTED (judge-verified: density_kl is silently unbounded below on signed
    # fields; clip-laundering; penalty–discovery conflict — see spec §0).
    compose: str = "views"                   # "views" legacy | "transport" it10 cumulative
    children_per_kernel: int = 4             # c children per prefix kernel
    child_offset_alpha: float = 2.0          # Mahalanobis reach of child offsets
    child_frac_floor: float = 0.0            # f_min mix; 0 = plain softmax (v1); >0 = T18 revival
    child_centroid: bool = False             # subtract fraction-weighted mean offset (RG bookkeeping
                                             # ONLY — judge: it WORSENS σ0 leak; never a safety device)
    child_width_mode: str = "parent"         # "parent" (identity init, T14) | "band" (raced fallback)
    base_mass_renorm: bool = False           # detached (N/m_base) rescale of base weights (zero-query
                                             # exact R1); v2 flag — flip iff mass_ratio_base drifts >2-3%
    # ── it13 contract repair (e7/specs/it13_contract_repair_plan.md) ──
    mass_param: str = "amplitude"            # "amplitude" legacy (softplus weights; mass = a free gauge,
                                             # disciplined by 2b + train-only GT renorm — the it12 D1
                                             # train/decode divergence) | "fraction" it13 STRUCTURAL mass:
                                             # π = masked softmax over the band's S·K kernels, w_k =
                                             # N̂·π_k/V_k with V_k the kernel volume ⇒ ∫ρ̂ = N̂ exactly,
                                             # widths are pure shape, train ≡ decode, N̂ = a count head on
                                             # the codes (GT N is a LOSS TARGET only — 2b becomes the N̂
                                             # calibration with no trainer change). base_mass_renorm must
                                             # be off (nothing left to renorm).
    struct_bound: str = "gt"                 # "gt" legacy x_bound = GT-derived half (it12 audit: a
                                             # contract-v2 leak, D2) | "pred" detached code-predicted
                                             # b̂ = 2.5·r̂_rms + max σ_region from the global head's
                                             # log-extents (audit: drop-in — chamfer within 0.002 of gt)
                                             # | "none" no projection (audit: 3-5% escapee tail at N≥64)
    disc_kernels: int = 0                    # v2 discovery kernels per band (0 = pure transport)
    disc_mass_frac: float = 0.10             # β: hard discovery budget Σm_disc ≤ β·N per level
    target_norm: str = "mean"                # "mean" legacy unit-mean | "mass" it6.1 physical KDE (unit
                                             # galaxy mass, σ-independent total) + per-sample relative L2
    cap_gate_eta: float = 0.5                # SCORE band b only if S_b·K >= η·min(N,(2R/σ_b)^1.5): fine σ
                                             # unscoreable at large N (kernels ≪ structures), so large N
                                             # trains coarse, small N trains fine (user rule). Loss-side
                                             # only — the band's latents still exist and render.
    cap_gate_mode: str = "hard"              # "hard" legacy binary eligibility | "soft" it14:
                                             # score partial coverage with min((S_b·K)/(η·need), 1);
                                             # first-active rescue remains full weight in both modes
    center_distill: float = 0.5              # aux ‖ĉ − sg(c_enc)‖² weight (loss-side bootstrap, like KDE targets)
    center_distill_rel: float = 0.0          # RELATIONAL distill: (‖ĉᵢ−ĉⱼ‖ − sg‖cᵢ−cⱼ‖)² over live pairs —
                                             # pose-invariant (user proposal); NB it leaves rotation/translation/
                                             # REFLECTION free, so the density loss must register the constellation
    field_hidden: int = 64                   # neural-field MLP width (decoder_primitive='field')
    field_code_dim: int = 24                 # slot-code projection fed to the field
    field_window: float = 1.0                # RESERVED — not plumbed to the decoder (support is learned; B6)
    kernels_per_slot: int = 1
    sigma_floor: float = 0.25
    sigma_ceil: float = 1.5
    chi_gate_dim: int = 3                    # RESERVED — decoder's χ-gate is disabled (zeros; see B5/T1)
    n_query: int = 512                       # #density evaluation points per graph
    density_checkpoint: bool = False         # activation-checkpoint ragged density renders (exact
                                             # recompute-for-memory trade; it14 K2×S2 envelope)
    query_jitter: float = 0.15               # gaussian jitter on particle-seeded query points (canonical units)
    query_bbox_frac: float = 0.5             # fraction of queries drawn as uniform bbox fill vs jittered particles
    target_sigma: float = 0.5                # heavy coarse smoothing width for the single-band KDE target

    # ── it12: encoder decomposition — scale-anchored band reads (judge decision,
    # e7/specs/encoder_decomposition_spec.md §2/§3/§6). ALL defaults = legacy
    # byte-identical (band reads OFF); the per-band read path activates iff
    # band_tap, band_read_cutoffs or band_phys_mask is non-legacy. Ladder-unit
    # RULES only (cutoffs = σ_{j−1}, scales = {σ_j, σ_{j−1}}) — no kpc constants
    # in code (arm 6 two-model doctrine); galaxy values live in GALAXY_CONSTANTS. ──
    band_tap: Tuple[int, ...] = ()           # per-band encoder depth tap (galaxy: (4,1,-1));
                                             # -1 = pre-MP routing slice. Band-j codes cannot
                                             # contain content computed deeper than tap_j and
                                             # band-j grads cannot reach layers above tap_j.
                                             # () = legacy (all bands read the final layer).
    band_read_cutoffs: Optional[Tuple[float, ...]] = None
                                             # per-band radius_edges cutoff for the kde read, in
                                             # BANK physical units — the σ_{j−1} octave-reach rule
                                             # (galaxy: (8.0, 4.0, 1.26)); the cutoff doubles as
                                             # the coarse Gaussian-count scale. None = reads OFF.
    band_read_scales: int = 2                # count scales per band = {σ_j, σ_{j−1}} (only 2 wired)
    band_read_vocab: str = "kde"             # read vocabulary (arm 4); inert while cutoffs=None
    band_read_mode: str = "augment"          # "augment" = taps ⊕ phys ⊕ pseudo ⊕ kde ⊕ scale_cond;
                                             # "sliced" (v2 purity dial): bands 0..nb−2 read
                                             # [kde_j ⊕ 8-dim routing stub ⊕ scale_cond] only
    band_read_knn_cap: int = 0               # >0: keep only the k NEAREST in-cutoff neighbors per
                                             # node (deterministic cost cap; 0 = exact, no cap)
    band_phys_mask: bool = False             # bands ≥1 zero the BROADCAST physical columns
                                             # (|dip|, |quad|) — local stats only for fine bands
    band_scale_cond: bool = True             # append log(2·R_rms/σ_j) — the gate variable as an
                                             # EXPLICIT covariate (arm 5 §3/§4). Takes effect only
                                             # when the per-band read path is active (legacy-safe).
    gate_content: str = "off"                # "weights": w_j = clip((X_j−1)/(κ−1), floor, 1) from
                                             # the LOO-KDE octave excess multiplies prong-1's
                                             # per-band per-sample KL weights (SCORING only —
                                             # never composition/slot counts/Sinkhorn/shapes)
    gate_kappa: float = 2.0                  # κ: X_j at which a band counts at full weight
    gate_wfloor: float = 0.1                 # w floor — no band is ever gradient-dead
    slot_adaptive_exp: Union[Tuple[float, ...], float] = 2.0 / 3.0
                                             # it12 addendum (divisor rule): per-band (or scalar)
                                             # exponent in K(N)=clamp(round(kmax·(N/n_ref)^exp),
                                             # k_min, kmax). 2/3 = legacy constant-fidelity;
                                             # galaxy fine band: 1.0 with kmax sized so
                                             # S_fine ≈ N/4 (nodes-per-latent 4-6 with overlap).

    # ── loss weights ────────────────────────────────────────────────────────
    w_l2: float = 1.0
    w_mmd: float = 0.1                       # NOT wired into phase0_step (density_mmd_loss exists; B4)
    w_vicreg_var: float = 0.0                # floors OFF for now (ramp in only after competition warms, §G)
    w_vicreg_cov: float = 0.0

    # ── phase / optim ───────────────────────────────────────────────────────
    phase: int = 0
    lr: float = 3e-4
    steps: int = 2000
    warmup: int = 100
    grad_clip: float = 1.0
    eval_every: int = 200
    amp: bool = False                        # fp32 in P0 (keeps the 1e-4 equivariance tolerance meaningful)
    seed_run: int = 0

    def __post_init__(self) -> None:
        assert self.c0e == self.routing_dim + self.physical_dim, (
            f"routing_dim({self.routing_dim}) + physical_dim({self.physical_dim}) "
            f"must tile node_inv width c0e({self.c0e}) exactly")
        assert 0 < self.moment_bins <= self.num_rbf
        assert self.kmax >= 2 and self.slot_iters >= 1
        # it9.5 blocker fix (minor): the hybrid-depth knob was unvalidated — a
        # negative value silently built an all-_AggLayer stack; and the painn
        # branch ignores it entirely (warned at encoder init, not an error).
        assert self.encoder_cuet_layers >= 0, (
            f"encoder_cuet_layers must be >= 0 (got {self.encoder_cuet_layers})")
        assert self.struct_pair_budget > 0 and self.struct_steps >= 1
        # ── it10 (CUMULATIVE_SPEC.md §5.1) ──
        assert self.compose in ("views", "transport"), self.compose
        assert self.child_width_mode in ("parent", "band"), self.child_width_mode
        if self.compose == "transport":
            assert self.children_per_kernel >= 2
            assert self.decoder_primitive == "anisotropic", \
                "transport refinement needs anisotropic parents (prec_chol)"
            # consistency is near-structural under transport (identity init ⇒
            # residual starts at 0) — demote the VIEWS default 0.1 to a monitor
            # weight; an explicit non-default CLI value is respected.
            if self.pyr_cons == 0.1:
                self.pyr_cons = 0.01
        # ── it12 (encoder_decomposition_spec.md §6.1) ──
        nb = len(self.band_kmax)
        if self.band_tap:
            assert len(self.band_tap) == nb, \
                f"band_tap needs one entry per band ({nb}), got {self.band_tap}"
            assert all(t == -1 or 0 <= t < self.encoder_depth for t in self.band_tap), \
                f"band_tap entries must lie in [-1, encoder_depth), got {self.band_tap}"
            assert all(a >= b for a, b in zip(self.band_tap, self.band_tap[1:])), \
                f"band_tap must be non-increasing (coarse reads deepest), got {self.band_tap}"
        if self.band_read_cutoffs is not None:
            assert len(self.band_read_cutoffs) == nb, \
                f"band_read_cutoffs needs one entry per band ({nb})"
            assert all(c > 0 for c in self.band_read_cutoffs)
            assert self.band_read_scales == 2, \
                "only the {σ_j, σ_{j−1}} two-scale vocabulary is wired (spec §2)"
            assert self.band_read_vocab == "kde", self.band_read_vocab
        assert self.band_read_mode in ("augment", "sliced"), self.band_read_mode
        if self.band_read_mode == "sliced":
            assert self.band_read_cutoffs is not None, \
                "sliced mode reads kde_j only — it requires band_read_cutoffs"
        assert self.gate_content in ("off", "weights"), self.gate_content
        assert self.gate_kappa > 1.0, "gate_kappa must exceed 1 (w = (X−1)/(κ−1))"
        assert 0.0 < self.gate_wfloor <= 1.0
        assert self.cap_gate_mode in ("hard", "soft"), self.cap_gate_mode
        if isinstance(self.slot_adaptive_exp, tuple):
            assert len(self.slot_adaptive_exp) == nb, \
                f"slot_adaptive_exp tuple needs one entry per band ({nb})"
            assert all(e > 0 for e in self.slot_adaptive_exp)
        else:
            assert self.slot_adaptive_exp > 0
        # it12 σ-anneal trunk
        assert self.struct_objective in ("chamfer", "anneal"), self.struct_objective
        assert self.struct_init in ("blob", "cascade"), self.struct_init
        assert 0.0 < self.struct_sigma_end_nn <= 1.0 and self.struct_anneal_hi > 0
        if self.struct_init == "cascade":
            assert self.compose == "transport", \
                "cascade warm start needs the transport cumulative (C_last)"
        # it13 contract repair
        assert self.mass_param in ("amplitude", "fraction"), self.mass_param
        assert self.struct_bound in ("gt", "pred", "none"), self.struct_bound
        if self.mass_param == "fraction":
            assert not self.base_mass_renorm, \
                "mass_param='fraction' pins mass structurally — base_mass_renorm has nothing to renorm"
        if self.struct_bound == "pred":
            assert self.global_head > 0, \
                "struct_bound='pred' reads the global head's log-extents — enable global_head"

    # ── derived contracts ───────────────────────────────────────────────────
    @property
    def routing_slice(self) -> Tuple[int, int]:
        return (0, self.routing_dim)

    @property
    def physical_slice(self) -> Tuple[int, int]:
        return (self.routing_dim, self.c0e)

    @property
    def slot_content_dim(self) -> int:
        """Content width for spatial slots: even invariants ⊕ pseudoscalar (position is
        handled explicitly by the slot CENTER, not fed as a feature)."""
        return self.c0e + self.c0o

    # ── it12 derived contracts (getattr-guarded: checkpoints pickle the config
    # INSTANCE, so pre-it12 ckpts restore without these attributes — the class
    # methods must degrade to legacy semantics on them) ──
    @property
    def band_reads_active(self) -> bool:
        """True iff any band reads per-band content (taps / kde reads / phys mask).
        band_scale_cond alone does NOT activate — its default True is legacy-inert."""
        return (bool(getattr(self, "band_tap", ()))
                or getattr(self, "band_read_cutoffs", None) is not None
                or bool(getattr(self, "band_phys_mask", False)))

    def band_read_dim(self, j: int) -> int:
        """kde_j width: [logc_{σ_j}, logc_{σ_j} − sg(logc_{σ_{j−1}}), log1p(deg_j)]
        (+ log1p anchor radius for band 0)."""
        if getattr(self, "band_read_cutoffs", None) is None:
            return 0
        return 3 + (1 if j == 0 else 0)

    def band_content_dim(self, j: int) -> int:
        """Per-band slot content width (spec §2 composition; legacy when inactive)."""
        if not self.band_reads_active:
            return self.slot_content_dim
        kde = self.band_read_dim(j)
        sc = 1 if getattr(self, "band_scale_cond", True) else 0
        if (getattr(self, "band_read_mode", "augment") == "sliced"
                and j < len(self.band_kmax) - 1):
            return kde + 8 + sc                     # kde_j ⊕ routing stub ⊕ scale_cond
        return self.c0e + self.c0o + kde + sc

    def band_specs(self) -> list:
        """The pyramid: one LevelSpec per band, coarse (level 0) → fine (level L-1)."""
        specs = []
        for i, (k, rs, ts) in enumerate(zip(self.band_kmax, self.band_region_sigma, self.band_target_sigma)):
            w = self.band_weight[i] if i < len(self.band_weight) else 1.0
            specs.append(LevelSpec(level=i, kmax=k, pool_ratio=1.0, temperature=self.temperature,
                                   sigma_floor=self.sigma_floor, sigma_ceil=self.sigma_ceil,
                                   region_sigma=rs, target_sigma=ts, weight=w))
        return specs

    def level0(self) -> LevelSpec:
        """The single frozen coarse LevelSpec that slots/decoder/loss all share.

        pool_ratio=1.0 encodes the Phase-0 decision to feed RAW nodes as the
        coarse token set (no coarsening module yet — that is P1)."""
        return LevelSpec(
            level=0,
            kmax=self.kmax,
            pool_ratio=1.0,
            temperature=self.temperature,
            sigma_floor=self.sigma_floor,
            sigma_ceil=self.sigma_ceil,
        )
