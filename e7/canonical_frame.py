"""Canonical frame (E7.md §A) — makes density reconstruction well-posed.

An invariant latent cannot fix orientation, so we recover it from the DATA: PCA of
the anchored second moment. Two rules keep it usable and chirality-safe:

  1. PROPER rotation only (det=+1). The first two axes are the top-2 principal
     directions; the THIRD is FORCED by e₃ = e₁×e₂ — never sign-flipped
     independently, because an independent flip would make det=−1 (a reflection)
     and silently launder handedness into the frame.
  2. Axis signs come from the third moment (skew), Σ mᵢ(r̃ᵢ·eₐ)³, which is
     INVARIANT under both rotation and reflection of the input. Hence canonical
     coordinates are rotation-invariant (well-posed recon) while the frame refuses
     to encode reflection — chirality is left to the pseudoscalar channel, by design.

``confidence`` is the smallest normalized eigen-gap; it is low for near-spherical /
axisymmetric clouds so frame-sensitive metrics can be gated (E7.md §F).
"""
from __future__ import annotations

from typing import Optional

import torch

from .types import AnchorContext, CanonicalFrame
from .anchor import anchor_relative


def canonical_frame(
    pos: torch.Tensor,                 # [B,N,3]
    ctx: AnchorContext,
    chi: Optional[torch.Tensor] = None,   # [B] graph pseudoscalar (reserved tiebreaker; unused in P0)
    mass: Optional[torch.Tensor] = None,  # [B,N]
    skew_eps: float = 1e-6,
) -> CanonicalFrame:
    B = pos.shape[0]
    m = ctx.node_mask.to(pos.dtype)
    if mass is not None:
        m = m * mass
    msum = m.sum(dim=1).clamp_min(1e-8)                          # [B]
    rt = anchor_relative(pos, ctx)                              # [B,N,3]

    # weighted second moment C = Σ mᵢ r̃ᵢ⊗r̃ᵢ / Σ mᵢ
    C = torch.einsum("bn,bni,bnj->bij", m, rt, rt) / msum.reshape(B, 1, 1)
    evals, evecs = torch.linalg.eigh(C)                          # ascending; evecs columns
    # Defensive detach (ARCHITECTURE.md): the frame is a data-dependent
    # canonicalization, not a learnable path. Today no gradient reaches here
    # (pos never requires grad), but eigh's backward diverges as 1/(λi−λj)
    # for near-degenerate clouds — if a future caller (JEPA predictor,
    # learned augmentation) makes pos differentiable, this detach prevents
    # silent NaN gradients through near-spherical samples.
    evals, evecs = evals.detach(), evecs.detach()
    # descending order → columns [major, mid, minor]
    evals = evals.flip(-1)                                       # [B,3]
    V = evecs.flip(-1)                                           # [B,3,3] columns are axes

    # projections of every node onto each candidate axis: proj[b,n,a] = r̃ᵢ·eₐ
    proj = torch.einsum("bni,bia->bna", rt, V)                   # [B,N,3]
    m3 = torch.einsum("bn,bna->ba", m, proj ** 3)               # weighted 3rd moment [B,3]
    sign = torch.sign(m3)
    # fallback where skew ≈ 0: sign of the largest-|projection| coordinate
    absproj = (proj * m.unsqueeze(-1)).abs()
    nstar = absproj.argmax(dim=1)                               # [B,3] node index per axis
    fb = torch.sign(torch.gather(proj, 1, nstar.unsqueeze(1)).squeeze(1))  # [B,3]
    degenerate = m3.abs() < skew_eps
    sign = torch.where(degenerate, fb, sign)
    sign = torch.where(sign == 0, torch.ones_like(sign), sign)

    e1 = V[..., 0] * sign[:, 0:1]                               # [B,3]
    e2 = V[..., 1] * sign[:, 1:2]
    e3 = torch.cross(e1, e2, dim=-1)                            # forced → det(R)=+1
    R = torch.stack([e1, e2, e3], dim=-1)                       # [B,3,3] columns = axes

    # confidence = smallest RELATIVE adjacent eigen-gap (low ⇒ a near-degenerate axis pair
    # ⇒ ambiguous frame). Each gap is normalized LOCALLY (by the larger of the pair), not by
    # λ_max — otherwise a genuinely anisotropic cloud whose minor axis is small looks as
    # degenerate as a sphere.
    lam = evals.clamp_min(1e-12)                                # descending [λ0,λ1,λ2]
    gap1 = (lam[:, 0] - lam[:, 1]) / lam[:, 0]
    gap2 = (lam[:, 1] - lam[:, 2]) / lam[:, 1]
    confidence = torch.minimum(gap1, gap2).clamp(0.0, 1.0)
    # lower confidence further where any axis sign came from the skew fallback
    confidence = torch.where(degenerate.any(dim=1), confidence * 0.5, confidence)
    return CanonicalFrame(R=R, confidence=confidence)


def to_canonical(pts: torch.Tensor, frame: CanonicalFrame, ctx: AnchorContext) -> torch.Tensor:
    """world → canonical: x_can = Rᵀ (x − anchor). pts [B,*,3]."""
    shifted = pts - ctx.anchor.reshape(ctx.anchor.shape[0], *([1] * (pts.dim() - 2)), 3)
    return torch.einsum("bji,b...j->b...i", frame.R, shifted)   # Rᵀ · shifted


def from_canonical(pts: torch.Tensor, frame: CanonicalFrame, ctx: AnchorContext) -> torch.Tensor:
    """canonical → world: x = anchor + R x_can."""
    rot = torch.einsum("bij,b...j->b...i", frame.R, pts)
    return rot + ctx.anchor.reshape(ctx.anchor.shape[0], *([1] * (pts.dim() - 2)), 3)
