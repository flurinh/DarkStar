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


def sinkhorn_plan_ragged(logits: torch.Tensor, batch: torch.Tensor, B: int,
                         counts: torch.Tensor, temperature: float, iters: int,
                         slot_keep: torch.Tensor) -> torch.Tensor:
    """it7 ragged twin of sinkhorn_plan. logits [ΣN,S] (node-major), batch [ΣN],
    slot_keep [B,S] → plan [ΣN,S]: node marginal 1 over live slots; slot marginal
    live_nodes/live_slots per graph. Same masking/resurrection-kill semantics."""
    neg = torch.finfo(logits.dtype).min
    la = (logits / max(temperature, 1e-4)).masked_fill(~slot_keep[batch], neg)
    n_slots = slot_keep.sum(dim=1).clamp_min(1).to(logits.dtype)             # [B]
    log_row = (counts.to(logits.dtype) / n_slots).clamp_min(1e-6).log()      # [B]

    def seg_lse(v):                                             # [ΣN,S] → [B,S]
        m = torch.full((B, v.shape[1]), neg / 2, device=v.device, dtype=v.dtype)
        m = m.scatter_reduce(0, batch.unsqueeze(-1).expand_as(v), v, reduce="amax")
        se = v.new_zeros(B, v.shape[1]).index_add_(0, batch, (v - m[batch]).exp())
        return m + se.clamp_min(1e-30).log()

    for _ in range(iters):
        la = la - la.logsumexp(dim=1, keepdim=True)             # node marginal → 1
        la = la - seg_lse(la)[batch] + log_row[batch].unsqueeze(-1)   # slot marginal
        la = la.masked_fill(~slot_keep[batch], neg)             # re-kill dead slots (B1)
    la = la - la.logsumexp(dim=1, keepdim=True)
    return la.exp().masked_fill(~slot_keep[batch], 0.0)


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
                 adaptive: bool = True, n_ref: int = 256, k_min: int = 2,
                 pos_features: bool = False, adaptive_exp: float = 2.0 / 3.0):
        super().__init__()
        # contract v2: append pos_can (+radius) to the VALUE path so codes CAN carry
        # geometry. Frame-RELATIONAL coordinates (the PCA frame is a function of the
        # constellation itself) — codes stay invariant to the input pose.
        self.pos_features = pos_features
        self.kmax = kmax                                      # UPPER BOUND on slots (over-provisioned)
        self.slot_dim = slot_dim
        self.num_iters = num_iters
        self.temperature = temperature
        self.sinkhorn_iters = sinkhorn_iters
        self.content_weight = content_weight
        self.adaptive = adaptive                              # K(N) ∝ N^exp (2/3 = constant fidelity)
        self.adaptive_exp = adaptive_exp                      # it12 divisor rule: exp 1.0 + kmax≈n_ref/4
                                                              # gives the fine band S ≈ N/4 (4-6 nodes/latent)
        self.n_ref = n_ref                                    # N at which the band uses its full kmax
        self.k_min = k_min
        self.sigma = kmax ** (-1.0 / 3.0)                      # coarseness-rule fallback (R-normalized coords)
        self.eps = 1e-8
        self.slot_mu = nn.Parameter(torch.randn(1, 1, slot_dim) * 0.02)
        self.slot_logsigma = nn.Parameter(torch.zeros(1, 1, slot_dim))
        self.project_in = nn.Linear(content_dim + (4 if pos_features else 0), slot_dim)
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
        """K(N) = clamp(round(kmax·(N/n_ref)^exp), k_min, kmax) — count scales with
        size; exp = adaptive_exp (default 2/3 = legacy constant-fidelity rule)."""
        if not self.adaptive:
            return self.kmax
        k = round(self.kmax * (max(n_live, 1) / self.n_ref) ** self.adaptive_exp)
        return int(min(self.kmax, max(self.k_min, k)))

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict,
                              missing_keys, unexpected_keys, error_msgs):
        """it12 ckpt-compat: a legacy checkpoint's project_in.weight has fewer
        INPUT columns than a band whose content grew (kde read ⊕ scale covariate
        append AFTER the legacy columns). Zero-pad the new columns so the loaded
        model is bit-exact legacy on the legacy features (0-weight × new feature
        ≡ 0). With pos_features the trailing 4 coord/radius columns are kept
        trailing — the pad is inserted BEFORE them."""
        key = prefix + "project_in.weight"
        w = state_dict.get(key)
        tgt = self.project_in.weight
        if (w is not None and w.dim() == 2 and w.shape[0] == tgt.shape[0]
                and w.shape[1] < tgt.shape[1]):
            pad = w.new_zeros(w.shape[0], tgt.shape[1] - w.shape[1])
            if self.pos_features:                              # [content | pad | coords,r]
                state_dict[key] = torch.cat([w[:, :-4], pad, w[:, -4:]], dim=1)
            else:
                state_dict[key] = torch.cat([w, pad], dim=1)
        super()._load_from_state_dict(state_dict, prefix, local_metadata, strict,
                                      missing_keys, unexpected_keys, error_msgs)

    def forward(self, node_feat, coords, node_mask, level: LevelSpec) -> SlotSet:
        B, N, _ = coords.shape
        device, dtype = node_feat.device, node_feat.dtype
        if self.pos_features:
            node_feat = torch.cat([node_feat, coords,
                                   coords.norm(dim=-1, keepdim=True)], dim=-1)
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
        # ACTIVE-K SLICING (it5c speed round): compute only the live slot columns.
        # Dead (keep=False) slots were pure waste — masked out of the Sinkhorn plan,
        # zero-massed in decode, pad-masked in the geometry head — yet the GRU/MLP
        # still ran on all kmax of them (measured: 22% of the N=8 micro-step).
        # Uniform-N batches make the batch-max K tight; downstream is keep-driven,
        # so a smaller S is semantically identical (bit-checked in slice_ref).
        S = max(int(keep_mask.sum(dim=1).max()), self.k_min)
        keep_mask = keep_mask[:, :S]

        centers = _fps_init(coords, nmask, S)                  # [B,S,3]
        mu = self.slot_mu.expand(B, S, -1)
        sig = F.softplus(self.slot_logsigma).expand(B, S, -1)
        # ARCHITECTURE.md B8: noise only in training — randn at eval made the
        # gate metrics nondeterministic for identical weights
        noise = (torch.randn(B, S, self.slot_dim, device=device,
                             dtype=dtype) if self.training
                 else torch.zeros(B, S, self.slot_dim, device=device,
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
                               prev.reshape(-1, self.slot_dim)).reshape(B, S, self.slot_dim)
            content = content + self.mlp(self.norm_pre_mlp(content))
        return SlotSet(codes=content, keep_mask=keep_mask, attn=attn, level=level.level,
                       routing_slice=(0, self.slot_dim), physical_slice=(self.slot_dim, self.slot_dim),
                       centers=centers)

    @staticmethod
    def _bucket_aff(q: torch.Tensor, kf: torch.Tensor, counts: torch.Tensor) -> torch.Tensor:
        """aff[n,s] = q[graph(n),s,:]·kf[n,:] WITHOUT materializing q[batch] [ΣN,S,D]
        (einsum-of-gather autograd-saves that — 4.5 GiB/band-iter at N=512×288, the
        it7 perf-gate OOM). Bucket graphs by size → one bmm per distinct N: backward
        saves only the small bmm inputs, exactly like the dense path."""
        from .ragged import size_buckets
        out = kf.new_empty(kf.shape[0], q.shape[1])
        for n, gsel, idx in size_buckets(counts, kf.device):
            kb = kf[idx]                                        # [G,n,D]
            out[idx.reshape(-1)] = torch.bmm(kb, q[gsel].transpose(1, 2)
                                             ).reshape(-1, q.shape[1])
        return out

    @staticmethod
    def _seg_weighted(aw: torch.Tensor, feat: torch.Tensor, counts: torch.Tensor,
                      B: int, S: int) -> torch.Tensor:
        """Σ_n aw[n,s]·feat[n,:] per (graph, slot) → [B,S,F] via size-bucketed bmm:
        backward saves only the small bmm inputs (the chunked outer-product version
        autograd-retained [ΣN,c,F] transients — the it7 perf-gate OOM)."""
        from .ragged import size_buckets
        F_ = feat.shape[-1]
        out = feat.new_zeros(B, S, F_)
        for n, gsel, idx in size_buckets(counts, feat.device):
            out[gsel] = torch.bmm(aw[idx].transpose(1, 2), feat[idx])   # [G,S,F]
        return out

    # ─────────────── it7 ragged path (RAGGED_PLAN.md module 3) ───────────────
    # Same weights — slots stay DENSE [B,S,D] (S small); only the NODE side is
    # ragged: logits/plan are node-major [ΣN,S]. SlotSet.attn carries the ragged
    # plan (consumers in the ragged trainer are keep/codes/centers-driven).
    def forward_ragged(self, node_feat: torch.Tensor, coords: torch.Tensor,
                       batch: torch.Tensor, counts: torch.Tensor,
                       level: LevelSpec) -> SlotSet:
        B = counts.shape[0]
        device, dtype = node_feat.device, node_feat.dtype
        if self.pos_features:
            node_feat = torch.cat([node_feat, coords,
                                   coords.norm(dim=-1, keepdim=True)], dim=-1)
        x = self.norm_in(self.project_in(node_feat))            # [ΣN,D]
        kf = self.to_k(x)
        vf = self.to_v(x)
        keep_mask = torch.zeros(B, self.kmax, dtype=torch.bool, device=device)
        for b in range(B):
            keep_mask[b, :self.active_k(int(counts[b]))] = True
        S = max(int(keep_mask.sum(dim=1).max()), self.k_min)
        keep_mask = keep_mask[:, :S]
        # FPS init: size-bucketed batched dense helper (per-graph loops were the
        # it7 perf-gate hotspot: 288 graphs x 48 iters of micro-kernels)
        from .ragged import size_buckets
        centers = coords.new_zeros(B, S, 3)
        for n, gsel, idx in size_buckets(counts, device):
            cb = coords[idx]                                    # [G,n,3]
            centers[gsel] = _fps_init(cb, torch.ones(len(gsel), n, dtype=torch.bool,
                                                     device=device), S)
        mu = self.slot_mu.expand(B, S, -1)
        sig = F.softplus(self.slot_logsigma).expand(B, S, -1)
        noise = (torch.randn(B, S, self.slot_dim, device=device, dtype=dtype)
                 if self.training else
                 torch.zeros(B, S, self.slot_dim, device=device, dtype=dtype))
        content = mu + sig * noise
        sigma = level.region_sigma if level.region_sigma > 0 else self.sigma

        attn = None
        for _ in range(self.num_iters):
            prev = content
            q = self.to_q(self.norm_slots(content))             # [B,S,D]
            dist2 = ((coords.unsqueeze(1) - centers[batch]) ** 2).sum(-1)   # [ΣN,S]
            aff = self._bucket_aff(q, kf, counts) * (self.slot_dim ** -0.5)
            logits = -dist2 / (2.0 * sigma ** 2) + self.content_weight * aff
            attn = sinkhorn_plan_ragged(logits, batch, B, counts,
                                        self.temperature, self.sinkhorn_iters, keep_mask)
            wsum = attn.new_zeros(B, S).index_add_(0, batch, attn).clamp_min(self.eps)
            aw = attn / wsum[batch]                             # [ΣN,S]
            centers = self._seg_weighted(aw, coords, counts, B, S)
            agg = self._seg_weighted(aw, vf, counts, B, S)      # [B,S,D]
            content = self.gru(agg.reshape(-1, self.slot_dim),
                               prev.reshape(-1, self.slot_dim)).reshape(B, S, self.slot_dim)
            content = content + self.mlp(self.norm_pre_mlp(content))
        return SlotSet(codes=content, keep_mask=keep_mask, attn=attn, level=level.level,
                       routing_slice=(0, self.slot_dim), physical_slice=(self.slot_dim, self.slot_dim),
                       centers=centers)
