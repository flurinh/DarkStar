"""E7 integration contract — the frozen interfaces every module compiles against.

Pinning these NOW (before any axis is implemented) is what lets the encoder / slot pyramid /
density decoder / losses / eval be built and tested independently. Canonical conventions:

  • keep_mask semantics: True = LIVE slot/node, False = padded/pruned. (One convention everywhere.)
  • Kmax is FIXED-shape per level; the variable count is expressed by keep_mask, never by reshaping.
  • AnchorContext is computed ONCE on the FULL cloud and PASSED into encode(anchor=…); it is NEVER
    recomputed on a masked subset (recomputing it is the drift bug — see E7.md §A).
  • routing vs physical channel partition: VICReg floors touch ONLY routing channels; physical-magnitude
    channels (radial extent, dispersion, moment magnitudes, pseudoscalar) are EXEMPT (E7.md §G).

Batched, padded, fixed-shape tensors (uniform-N microbatch from the bank loader). B=batch, N=max nodes,
S=Kmax slots (per level), D=code width, L=#pyramid levels.
"""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Optional, Tuple
import torch


# ─────────────────────────── A. anchor / frame ───────────────────────────
@dataclass(frozen=True)
class AnchorContext:
    """Shared, drift-free reference computed ONCE on the full cloud (E7.md §A)."""
    anchor: torch.Tensor          # [B,3] centroid (weighted) over the FULL set
    scale: torch.Tensor           # [B]   radial scale sqrt(mean|r̃|²) — FIXED physical norm for l>0
    node_mask: torch.Tensor       # [B,N] True = real node


@dataclass(frozen=True)
class CanonicalFrame:
    """Proper-rotation frame (det=+1) for placing/reading density; handedness preserved."""
    R: torch.Tensor               # [B,3,3] proper rotation (det=+1); world = R @ canonical
    confidence: torch.Tensor      # [B]   low when PCA eigenvalues near-degenerate → gate frame-sensitive metrics


# ─────────────────────────── encoder output ───────────────────────────
@dataclass(frozen=True)
class EncoderOut:
    """Equivariant node features (irreps) + O(N) multipole moments about the anchor (E7.md §A)."""
    node_inv: torch.Tensor        # [B,N,C0e] even scalar invariants (routing + physical)
    node_pseudo: torch.Tensor     # [B,N,C0o] pseudoscalar (0o) — chirality; sign-preserved, norm-exempt
    node_vec: Optional[torch.Tensor]  # [B,N,Cv,3] 1o/1e vector channels (co-rotate) or None if unused downstream
    moments: torch.Tensor         # [B, Mdim] per-graph multipole irreps (dipole 1o ⊕ trace 0e ⊕ quadrupole 2e)
    node_mask: torch.Tensor       # [B,N]
    # which columns of node_inv are ROUTING (VICReg-eligible) vs PHYSICAL (exempt) — frozen partition
    routing_slice: Tuple[int, int]
    physical_slice: Tuple[int, int]
    # it12 band reads: depth taps {tap_index: [B,N,routing_dim]} collected per
    # cfg.band_tap (−1 = pre-MP routing slice); None when taps are off (legacy)
    taps: Optional[dict] = None


# ─────────────────────────── B/C. pyramid + slots ───────────────────────────
@dataclass(frozen=True)
class LevelSpec:
    """One pyramid level's static description (E7.md §C lever 1 + §B bandwidth)."""
    level: int                    # 0 = coarse (apex side) … L-1 = fine
    kmax: int                     # fixed slot budget for this level
    pool_ratio: float             # coarsening resolution (super-nodes / nodes)
    temperature: float            # slot-attention temperature (broad coarse → tight fine)
    sigma_floor: float            # density kernel width floor for this band
    sigma_ceil: float
    region_sigma: float = 0.0     # k-means proximity scale (coarse=large, fine=small); the coarseness RULE
    target_sigma: float = 0.0     # KDE smoothing of THIS band's cumulative low-pass target
    weight: float = 1.0           # loss weight for this band's prefix reconstruction


@dataclass(frozen=True)
class SlotSet:
    """Competitive slots for ONE level (E7.md §B). Order carries NO information (exchangeable)."""
    codes: torch.Tensor           # [B,S,D] slot codes (content)
    keep_mask: torch.Tensor       # [B,S]   True = LIVE (AdaSlot); padded slots are False
    attn: torch.Tensor            # [B,S,Ntok] balanced-OT assignment (competition) — for purity/eval
    level: int
    routing_slice: Tuple[int, int]   # code columns that are routing (VICReg-eligible)
    physical_slice: Tuple[int, int]  # physical-magnitude columns (VICReg-exempt)
    centers: Optional[torch.Tensor] = None  # [B,S,3] canonical-space slot centers (spatial slots); Gaussian anchor


@dataclass(frozen=True)
class SlotPyramidOut:
    levels: Tuple[SlotSet, ...]   # one SlotSet per pyramid level
    relations: Optional[torch.Tensor]  # slot–slot relation summary if slot self-attn ran, else None


# ─────────────────────────── D. density decoder / targets ───────────────────────────
@dataclass(frozen=True)
class GaussianMixture:
    """Per-slot additive Gaussians in the CANONICAL frame (E7.md §D).

    prec_chol is the ANISOTROPIC upgrade: a lower-triangular Cholesky factor L of the
    precision (Σ⁻¹ = L Lᵀ), so a kernel can elongate/orient along an arm or pyramid face
    instead of being a round blob. The covariance is reflection-EVEN (a metric); chirality
    stays in chi_gate. If prec_chol is None, log_sigma gives an isotropic kernel."""
    means: torch.Tensor           # [B,S,K,3] kernel centers (canonical frame)
    log_sigma: torch.Tensor       # [B,S,K]   isotropic width (0e); used only if prec_chol is None
    weights: torch.Tensor         # [B,S,K]   non-negative mixture mass (0e)
    chi_gate: torch.Tensor        # [B,S,K,3] χ-gated mean offset — DISABLED: the decoder always
                                  # emits zeros (parity carrier removed as a content leak;
                                  # see ARCHITECTURE.md T1/B5 for the chirality implications)
    keep_mask: torch.Tensor       # [B,S] live slots
    prec_chol: Optional[torch.Tensor] = None  # [B,S,K,3,3] lower-tri precision Cholesky (anisotropic)


@dataclass(frozen=True)
class BandTarget:
    """Cumulative low-pass density target for a level (both sides non-negative — signed-residual fix)."""
    level: int
    query: torch.Tensor           # [B,Q,3] evaluation points (canonical frame)
    target: torch.Tensor          # [B,Q]   smoothed density at this level, self-energy normalized


@dataclass(frozen=True)
class DecoderOut:
    mixtures: Tuple[GaussianMixture, ...]   # per level
    density_at_query: Tuple[torch.Tensor, ...]  # [B,Q] predicted density per level (Σ over slots)


# ─────────────────────────── top-level forward output ───────────────────────────
@dataclass(frozen=True)
class E7Output:
    enc: EncoderOut
    frame: CanonicalFrame
    slots: SlotPyramidOut
    dec: Optional[DecoderOut]     # None in decoder-free eval
    aux: dict = field(default_factory=dict)   # monitors (rankme, entropy, E[K], χ-rms, grad-ratios)
    pred_centers: Optional[Tuple[torch.Tensor, ...]] = None  # contract v2: geometry-head anchors per band
                                                             # (None when decode=False or head disabled)
