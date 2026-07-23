"""Capacity-supervision weights for the it14 tail-mechanism factorial.

The legacy gate is binary: a band is scored only when its rendered kernel
capacity reaches ``eta * need``.  The it14 soft arm keeps the same capacity
definition but replaces that discontinuity with a clipped coverage weight.
The coarsest content-live band remains fully supervised in both modes so no
sample can lose every density gradient.
"""
from __future__ import annotations

import torch


def capacity_score_weights(
    keep_mask: torch.Tensor,
    n_live: torch.Tensor,
    radius: torch.Tensor,
    sigma_phys: float,
    kernels_per_slot: int,
    eta: float,
    first_active: torch.Tensor,
    band: int,
    mode: str = "hard",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return per-sample scoring weights and raw capacity coverage.

    ``coverage = (S_b * K) / (eta * min(N, (2R/sigma_b)^1.5))``.

    - ``hard`` reproduces the legacy boolean gate exactly: weight 1 when
      coverage >= 1, otherwise 0.
    - ``soft`` uses ``min(coverage, 1)`` so partially covered bands receive a
      proportional gradient instead of none.
    - In both modes, ``band == first_active`` is rescued to weight 1.
    - Content-dead rows (no kept slots) always receive weight 0.

    The returned coverage is 1 when ``eta <= 0`` because capacity gating is
    disabled in that case.
    """
    if mode not in ("hard", "soft"):
        raise ValueError(f"capacity gate mode must be 'hard' or 'soft', got {mode!r}")
    if kernels_per_slot < 1:
        raise ValueError("kernels_per_slot must be >= 1")
    if sigma_phys <= 0:
        raise ValueError("sigma_phys must be > 0")

    live = keep_mask.any(dim=1)
    dtype = radius.dtype
    if eta <= 0:
        coverage = torch.ones_like(radius, dtype=dtype)
        return live.to(dtype), coverage

    capacity = keep_mask.sum(dim=1).to(dtype) * float(kernels_per_slot)
    need = torch.minimum(
        n_live.to(dtype),
        (2.0 * radius / float(sigma_phys)).clamp_min(0.0).pow(1.5),
    )
    threshold = float(eta) * need
    coverage = capacity / threshold.clamp_min(torch.finfo(dtype).tiny)
    rescue = first_active.eq(int(band))
    if mode == "hard":
        # Preserve the legacy comparison itself, not merely its algebraic
        # quotient, so hard-mode boundary behavior is bit-for-bit unchanged.
        weights = (capacity >= threshold).to(dtype)
    else:
        weights = coverage.clamp(min=0.0, max=1.0)
    weights = torch.maximum(weights, rescue.to(dtype))
    return weights * live.to(dtype), coverage
