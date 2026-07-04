"""Spatial competitive slots (E7.md §B/§C) — differentiable balanced k-means.

The load-bearing anti-collapse mechanism. Each slot carries an explicit
canonical-space CENTER μ_s plus a content code; nodes are assigned by spatial
proximity (+ a light content term), the assignment is balanced by SINKHORN
(entropic optimal transport → each slot owns ~equal mass = coverage, nodes fully
assigned, bounded overlap), and centers move to the assigned centroid. So slots own
TIGHT, non-overlapping spatial regions — unlike diffuse learned slot attention,
which collapses to identical attention (proven in the Phase-0 diagnosis: emergent
softmax competition gave overlap 0.96 / purity 0.31; this gives 0.17 / 0.73).

The region scale is the coarseness RULE σ = R·k^(−1/3) (coords are R-normalized, so a
band passes its own region_sigma): coarse band = few slots, large σ (big regions);
fine band = many slots, small σ (tight regions). Coverage + bounded overlap are
STRUCTURAL (from Sinkhorn), not soft penalties.
"""
from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .types import LevelSpec, SlotSet


def sinkhorn_plan(logits: torch.Tensor, nmask: torch.Tensor,
                  temperature: float, iters: int,
                  slot_keep: Optional[torch.Tensor] = None) -> torch.Tensor:
    """Balanced entropic-OT assignment. logits [B,S,N] → transport plan P [B,S,N]:
    node marginals = 1 (each node fully assigned over LIVE slots), slot marginals ≈
    live_nodes/live_slots (balanced COVERAGE over the active slots only). slot_keep [B,S]
    (True=live) masks pruned slots so the AdaSlot-style variable count is respected while
    tensors stay fixed-shape. No soft penalty needed — coverage + overlap are structural."""
    B, S, N = logits.shape
    neg = torch.finfo(logits.dtype).min
    la = (logits / max(temperature, 1e-4)).masked_fill(~nmask.unsqueeze(1), neg)
    if slot_keep is not None:
        la = la.masked_fill(~slot_keep.unsqueeze(-1), neg)                  # dead slots get no mass
        n_slots = slot_keep.sum(dim=1, keepdim=True).clamp_min(1).to(logits.dtype)  # [B,1]
    else:
        n_slots = torch.full((B, 1), float(S), device=logits.device, dtype=logits.dtype)
    live = nmask.sum(dim=1, keepdim=True).clamp_min(1).to(logits.dtype)     # [B,1]
    log_row = (live / n_slots).clamp_min(1e-6).log().unsqueeze(1)           # [B,1,1] target per-slot mass
    for _ in range(iters):
        la = la - la.logsumexp(dim=1, keepdim=True)                          # node marginal → 1
        la = la.masked_fill(~nmask.unsqueeze(1), neg)
        la = la - la.logsumexp(dim=2, keepdim=True) + log_row               # slot marginal → live/live_slots
        # ARCHITECTURE.md B1: the row-norm maps a constant -inf-ish dead row to
        # exactly log_row (full target mass), RESURRECTING pruned slots — they
        # must be re-killed every iteration or AdaSlot is a silent no-op.
        if slot_keep is not None:
            la = la.masked_fill(~slot_keep.unsqueeze(-1), neg)
    la = la - la.logsumexp(dim=1, keepdim=True)                             # final node-norm
    la = la.exp().masked_fill(~nmask.unsqueeze(1), 0.0)
    if slot_keep is not None:
        la = la.masked_fill(~slot_keep.unsqueeze(-1), 0.0)
    return la


def _fps_init(coords: torch.Tensor, node_mask: torch.Tensor, k: int) -> torch.Tensor:
    """Farthest-point seeds on canonical coords → [B,k,3] initial slot centers (well-spread).

    PERMUTATION-INVARIANT: the first seed is the live node FARTHEST FROM THE CENTROID
    (an order-independent choice), not node 0 — otherwise the whole partition would
    depend on node ordering, breaking slot exchangeability. Every later pick is a
    deterministic function of the invariant coords, so the seed set is invariant to
    node permutation (ties are measure-zero)."""
    B, N, _ = coords.shape
    dev = coords.device
    m = node_mask.to(coords.dtype)
    seeds = torch.zeros(B, k, 3, device=dev, dtype=coords.dtype)
    centroid = (coords * m.unsqueeze(-1)).sum(1) / m.sum(1, keepdim=True).clamp_min(1e-8)   # [B,3] invariant
    d0 = torch.where(node_mask, ((coords - centroid.unsqueeze(1)) ** 2).sum(-1),
                     torch.full((B, N), -1.0, device=dev))
    cur = torch.gather(coords, 1, d0.argmax(1).view(B, 1, 1).expand(B, 1, 3)).squeeze(1)      # farthest-from-centroid
    best = torch.full((B, N), float("inf"), device=dev)
    for i in range(k):
        seeds[:, i] = cur
        dist = ((coords - cur.unsqueeze(1)) ** 2).sum(-1)
        best = torch.minimum(best, dist)
        masked = torch.where(node_mask, best, torch.full_like(best, -1.0))
        cur = torch.gather(coords, 1, masked.argmax(1).view(B, 1, 1).expand(B, 1, 3)).squeeze(1)
    return seeds


class SpatialSlotAttention(nn.Module):
    """One competitive band: balanced k-means with content. Returns a typed SlotSet
    whose ``centers`` are the canonical-space region centers (the decoder's Gaussian
    anchor). Slots are exchangeable within a band: iid content init, symmetric update."""

    def __init__(self, kmax: int, content_dim: int, slot_dim: int, num_iters: int = 3,
                 temperature: float = 0.5, sinkhorn_iters: int = 3, content_weight: float = 1.0,
                 adaptive: bool = True, n_ref: int = 256, k_min: int = 2):
        super().__init__()
        self.kmax = kmax                                      # UPPER BOUND on slots (over-provisioned)
        self.slot_dim = slot_dim
        self.num_iters = num_iters
        self.temperature = temperature
        self.sinkhorn_iters = sinkhorn_iters
        self.content_weight = content_weight
        self.adaptive = adaptive                              # K(N) ∝ N^(2/3) (constant fidelity)
        self.n_ref = n_ref                                    # N at which the band uses its full kmax
        self.k_min = k_min
        self.sigma = kmax ** (-1.0 / 3.0)                      # coarseness-rule fallback (R-normalized coords)
        self.eps = 1e-8
        self.slot_mu = nn.Parameter(torch.randn(1, 1, slot_dim) * 0.02)
        self.slot_logsigma = nn.Parameter(torch.zeros(1, 1, slot_dim))
        self.project_in = nn.Linear(content_dim, slot_dim)
        self.norm_in = nn.LayerNorm(slot_dim)
        self.norm_slots = nn.LayerNorm(slot_dim)
        self.norm_pre_mlp = nn.LayerNorm(slot_dim)
        self.to_q = nn.Linear(slot_dim, slot_dim, bias=False)
        self.to_k = nn.Linear(slot_dim, slot_dim, bias=False)
        self.to_v = nn.Linear(slot_dim, slot_dim, bias=False)
        self.gru = nn.GRUCell(slot_dim, slot_dim)
        self.mlp = nn.Sequential(nn.Linear(slot_dim, slot_dim * 2), nn.ReLU(),
                                 nn.Linear(slot_dim * 2, slot_dim))

    def active_k(self, n_live: int) -> int:
        """K(N) = clamp(round(kmax·(N/n_ref)^(2/3)), k_min, kmax) — count scales with size."""
        if not self.adaptive:
            return self.kmax
        k = round(self.kmax * (max(n_live, 1) / self.n_ref) ** (2.0 / 3.0))
        return int(min(self.kmax, max(self.k_min, k)))

    def forward(self, node_feat, coords, node_mask, level: LevelSpec) -> SlotSet:
        B, N, _ = coords.shape
        device, dtype = node_feat.device, node_feat.dtype
        x = self.norm_in(self.project_in(node_feat))
        k = self.to_k(x)
        v = self.to_v(x)
        nmask = node_mask.to(torch.bool)
        scale = self.slot_dim ** -0.5

        # size-adaptive count PER SAMPLE (ARCHITECTURE.md B3: was computed from
        # batch element 0 only — silently wrong for padded / mixed-N batches)
        keep_mask = torch.zeros(B, self.kmax, dtype=torch.bool, device=device)
        n_live_b = nmask.sum(dim=1)                            # [B]
        for b in range(B):
            keep_mask[b, :self.active_k(int(n_live_b[b]))] = True

        centers = _fps_init(coords, nmask, self.kmax)          # [B,S,3] (only first K used)
        mu = self.slot_mu.expand(B, self.kmax, -1)
        sig = F.softplus(self.slot_logsigma).expand(B, self.kmax, -1)
        # ARCHITECTURE.md B8: noise only in training — randn at eval made the
        # gate metrics nondeterministic for identical weights
        noise = (torch.randn(B, self.kmax, self.slot_dim, device=device,
                             dtype=dtype) if self.training
                 else torch.zeros(B, self.kmax, self.slot_dim, device=device,
                                  dtype=dtype))
        content = mu + sig * noise
        sigma = level.region_sigma if level.region_sigma > 0 else self.sigma  # coarseness rule per band

        attn = None
        for _ in range(self.num_iters):
            prev = content
            q = self.to_q(self.norm_slots(content))            # [B,S,D]
            dist2 = ((coords.unsqueeze(1) - centers.unsqueeze(2)) ** 2).sum(-1)   # [B,S,N]
            content_aff = torch.einsum("bsd,bnd->bsn", q, k) * scale              # [B,S,N]
            logits = -dist2 / (2.0 * sigma ** 2) + self.content_weight * content_aff
            attn = sinkhorn_plan(logits, nmask, self.temperature, self.sinkhorn_iters, keep_mask)
            wsum = attn.sum(dim=-1, keepdim=True).clamp_min(self.eps)
            centers = torch.einsum("bsn,bnc->bsc", attn / wsum, coords)           # centroid update
            agg = torch.einsum("bsn,bnd->bsd", attn / wsum, v)
            content = self.gru(agg.reshape(-1, self.slot_dim),
                               prev.reshape(-1, self.slot_dim)).reshape(B, self.kmax, self.slot_dim)
            content = content + self.mlp(self.norm_pre_mlp(content))
        return SlotSet(codes=content, keep_mask=keep_mask, attn=attn, level=level.level,
                       routing_slice=(0, self.slot_dim), physical_slice=(self.slot_dim, self.slot_dim),
                       centers=centers)
