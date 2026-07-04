"""Shared, drift-free anchor (E7.md §A) — the structural fix for the E6 drift bug.

The anchor (mass-weighted centroid of the FULL cloud) is computed ONCE here and
returned as an ``AnchorContext`` that is threaded downstream. Nothing else is
allowed to take the mean: the encoder and the canonical frame both receive this
same ``AnchorContext``. A masked / JEPA context view must pass the full-cloud
anchor in, never recompute it on the visible subset (E7.md §A pitfall).

All geometry is anchor-relative → translation-invariant by construction. The
radial ``scale`` is a FIXED physical normalizer (RMS radius) reused to
non-dimensionalize every l>0 quantity, so LayerNorm never has to touch a
geometric channel (E7.md §G).
"""
from __future__ import annotations

from typing import Optional

import torch

from .types import AnchorContext


def compute_anchor(
    pos: torch.Tensor,                 # [B,N,3]
    node_mask: torch.Tensor,           # [B,N] True = real node
    mass: Optional[torch.Tensor] = None,  # [B,N] weights; uniform if None
) -> AnchorContext:
    """anchor = Σ mᵢ xᵢ / Σ mᵢ over LIVE nodes; scale = sqrt(Σ mᵢ|r̃ᵢ|² / Σ mᵢ)."""
    m = node_mask.to(pos.dtype)
    if mass is not None:
        m = m * mass
    msum = m.sum(dim=1, keepdim=True).clamp_min(1e-8)          # [B,1]
    anchor = (m.unsqueeze(-1) * pos).sum(dim=1) / msum          # [B,3]
    rt = pos - anchor.unsqueeze(1)                              # [B,N,3]
    r2 = (rt * rt).sum(dim=-1)                                  # [B,N]
    scale = ((m * r2).sum(dim=1) / msum.squeeze(1)).clamp_min(1e-12).sqrt()  # [B]
    return AnchorContext(anchor=anchor, scale=scale, node_mask=node_mask)


def anchor_relative(pos: torch.Tensor, ctx: AnchorContext) -> torch.Tensor:
    """r̃ = x − anchor, in physical units. [B,N,3]"""
    return pos - ctx.anchor.unsqueeze(1)


def normalized_relative(pos: torch.Tensor, ctx: AnchorContext) -> torch.Tensor:
    """r̃ / scale — non-dimensional, for l>0 irreps (scale is the fixed physical norm)."""
    return anchor_relative(pos, ctx) / ctx.scale.reshape(-1, 1, 1).clamp_min(1e-8)
