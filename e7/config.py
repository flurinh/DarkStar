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
from typing import Tuple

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

    # ── backend ─────────────────────────────────────────────────────────────
    backend: str = "cuet"                    # 'cuet' (CUDA) | 'ref' (pure-torch, CPU/CI). make_backend() falls back.

    # ── encoder irreps / channel partition (frozen; must tile node_inv) ──────
    c0e: int = 32                            # #even-scalar invariant channels (node_inv width)
    c0o: int = 4                             # #pseudoscalar (0o) channels — chirality, norm-exempt
    cv: int = 4                              # #1o vector channels (co-rotate); emitted, optional in P0
    routing_dim: int = 24                    # node_inv[:, :24]  → VICReg-eligible (learned/mixable)
    physical_dim: int = 8                    # node_inv[:, 24:32] → radial/dispersion magnitudes, VICReg-exempt
    num_rbf: int = 16                        # radial basis count for the local shell features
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
    field_hidden: int = 64                   # neural-field MLP width (decoder_primitive='field')
    field_code_dim: int = 24                 # slot-code projection fed to the field
    field_window: float = 1.0                # RESERVED — not plumbed to the decoder (support is learned; B6)
    kernels_per_slot: int = 1
    sigma_floor: float = 0.25
    sigma_ceil: float = 1.5
    chi_gate_dim: int = 3                    # RESERVED — decoder's χ-gate is disabled (zeros; see B5/T1)
    n_query: int = 512                       # #density evaluation points per graph
    query_jitter: float = 0.15               # gaussian jitter on particle-seeded query points (canonical units)
    query_bbox_frac: float = 0.5             # fraction of queries drawn as uniform bbox fill vs jittered particles
    target_sigma: float = 0.5                # heavy coarse smoothing width for the single-band KDE target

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
