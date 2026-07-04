"""Phase-0 objective + decoder-free monitors (E7.md §E/§F/§G).

Primary = coarse density reconstruction (L2 + light MMD) against a heavily-smoothed
KDE target. The target is a CUMULATIVE low-pass density (non-negative), matching the
non-negative Gaussian mixture — never a signed DoG band-pass a non-negative mixture
can't represent (§C signed-residual fix). It is mass-normalized per level so the
coarse band can't dominate by carrying more mass (§G).

VICReg var/cov exist but are weight-0 in Phase 0 — floors stabilize a working
routing, they do not bootstrap one, so they ramp in only after competition warms
(§G). RankMe / purity / overlap / active-K are MONITORS: returned for the gate,
never added to the loss (optimizing them re-introduces the PCA objective, §F).
"""
from __future__ import annotations

from typing import Optional, Tuple

import torch

from .types import BandTarget, DecoderOut, SlotSet
from .config import E7Config


# ─────────────────────────────── targets / recon ────────────────────────────
def smoothed_target_density(pos_can: torch.Tensor, query: torch.Tensor,
                            node_mask: torch.Tensor, sigma: float,
                            mass: Optional[torch.Tensor] = None, level: int = 0,
                            normalize: bool = True) -> BandTarget:
    """KDE ρ(q) = Σ_i m_i exp(−|q−x_i|²/2σ²) over live nodes, evaluated at query pts. [B,Q].

    normalize=True rescales each band's target to unit MEAN over the query set. This is
    REQUIRED for the cumulative pyramid to be well-posed: without it, a broad-σ (coarse)
    target has ~σ³ more total mass than a sharp-σ (fine) target, so the cumulative prefix
    would already sit far above the fine target and the fine band could only help by
    subtracting (impossible for non-negative kernels)."""
    m = node_mask.to(pos_can.dtype)
    if mass is not None:
        m = m * mass
    d2 = torch.cdist(query, pos_can) ** 2                       # [B,Q,N]
    g = torch.exp(-d2 / (2.0 * sigma * sigma))
    target = (g * m.unsqueeze(1)).sum(dim=-1)                   # [B,Q]
    if normalize:
        target = target / target.mean(dim=1, keepdim=True).clamp_min(1e-8)
    else:
        target = target / m.sum(dim=1, keepdim=True).clamp_min(1e-8)
    return BandTarget(level=level, query=query, target=target)


def density_l2_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return ((pred - target) ** 2).mean(dim=-1)                  # [B]


def density_mmd_loss(pred: torch.Tensor, target: torch.Tensor, query: torch.Tensor,
                     sigmas=(0.1, 0.2, 0.4), max_pts: int = 128) -> torch.Tensor:
    """Kernel-weighted discrepancy: (p−t)ᵀ K (p−t)/Q² with multi-σ Gaussian K on
    the query coords. Subsampled to max_pts to bound the Q×Q cost."""
    B, Q = pred.shape
    if Q > max_pts:
        idx = torch.linspace(0, Q - 1, max_pts, device=pred.device).long()
        pred, target, query = pred[:, idx], target[:, idx], query[:, idx]
        Q = max_pts
    diff = (pred - target).unsqueeze(1)                         # [B,1,Q]
    d2 = torch.cdist(query, query) ** 2                         # [B,Q,Q]
    out = pred.new_zeros(B)
    for s in sigmas:
        K = torch.exp(-d2 / (2.0 * s * s))
        out = out + torch.einsum("biq,bqp,bip->b", diff, K, diff) / (Q * Q)
    return out / len(sigmas)


def phase0_density_loss(dec: DecoderOut, targets: Tuple[BandTarget, ...],
                        cfg: E7Config) -> Tuple[torch.Tensor, dict]:
    total = 0.0
    logs = {}
    for lvl, (pred, tgt) in enumerate(zip(dec.density_at_query, targets)):
        l2 = density_l2_loss(pred, tgt.target).mean()
        mmd = density_mmd_loss(pred, tgt.target, tgt.query).mean()
        total = total + cfg.w_l2 * l2 + cfg.w_mmd * mmd
        logs[f"l2_{lvl}"] = float(l2.detach())
        logs[f"mmd_{lvl}"] = float(mmd.detach())
    return total, logs


# ─────────────────────────────── VICReg floors (OFF in P0) ──────────────────
def _routing(codes: torch.Tensor, sl: Tuple[int, int]) -> torch.Tensor:
    return codes[..., sl[0]:sl[1]]


def vicreg_var(slots: SlotSet, gamma: float = 1.0) -> torch.Tensor:
    z = _routing(slots.codes, slots.routing_slice)[slots.keep_mask]   # [Nlive, Dr]
    if z.numel() == 0 or z.shape[-1] == 0:
        return z.new_zeros(())
    std = z.var(dim=0, unbiased=False).clamp_min(1e-8).sqrt()
    return torch.relu(gamma - std).mean()


def vicreg_cov(slots: SlotSet) -> torch.Tensor:
    z = _routing(slots.codes, slots.routing_slice)[slots.keep_mask]
    if z.shape[0] < 2 or z.shape[-1] == 0:
        return z.new_zeros(())
    z = z - z.mean(dim=0, keepdim=True)
    C = (z.T @ z) / (z.shape[0] - 1)
    off = C - torch.diag(torch.diag(C))
    return (off ** 2).sum() / z.shape[-1]


# NB: coverage + bounded overlap are NOT losses — they are STRUCTURAL, produced by the
# Sinkhorn balanced-OT inside SpatialSlotAttention. (An earlier softmax-competition path
# needed load-balance/entropy penalties; that path and its losses were removed.)


# ─────────────────────────────── monitors (never a loss) ────────────────────
@torch.no_grad()
def rankme(slots: SlotSet, eps: float = 1e-7) -> float:
    z = slots.codes[slots.keep_mask]                            # [Nlive, D]
    if z.shape[0] < 2:
        return 0.0
    sv = torch.linalg.svdvals(z.float())
    p = sv / sv.sum().clamp_min(eps) + eps
    return float(torch.exp(-(p * p.log()).sum()))


@torch.no_grad()
def slot_purity(attn: torch.Tensor, labels: torch.Tensor,
                node_mask: torch.Tensor) -> Tuple[float, float]:
    """attn [B,S,N] softmax-over-slots; labels [B,N] int component ids. Assign each
    node to argmax slot; purity = node-weighted majority-label fraction, and the
    chance-normalized (purity−rand)/(1−rand)."""
    B, S, N = attn.shape
    nmask = node_mask.to(torch.bool)
    assign = attn.argmax(dim=1)                                 # [B,N] slot per node
    tot_correct, tot_nodes, rand_sum = 0.0, 0.0, 0.0
    for b in range(B):
        m = nmask[b]
        lab = labels[b][m].long()
        asg = assign[b][m]
        if lab.numel() == 0:
            continue
        C = int(lab.max().item()) + 1
        for s in range(S):
            sel = asg == s
            if sel.sum() == 0:
                continue
            counts = torch.bincount(lab[sel], minlength=C)
            tot_correct += float(counts.max().item())
        tot_nodes += float(lab.numel())
        pc = torch.bincount(lab, minlength=C).float() / lab.numel()
        rand_sum += float((pc * pc).sum()) * lab.numel()
    if tot_nodes == 0:
        return 0.0, 0.0
    purity = tot_correct / tot_nodes
    rand = rand_sum / tot_nodes
    norm = (purity - rand) / max(1.0 - rand, 1e-6)
    return purity, norm


@torch.no_grad()
def slot_overlap(attn: torch.Tensor, keep_mask: torch.Tensor) -> float:
    """Mean histogram-intersection between slots' node-normalized attention
    distributions: Σ_n min(p_s[n], p_t[n]) over slot pairs. 1 ⇒ identical support
    (no partition), 0 ⇒ disjoint support (clean partition). Unlike raw cosine, this
    is NOT dominated by the shared softmax-uniform background."""
    B, S, N = attn.shape
    p = attn / attn.sum(dim=-1, keepdim=True).clamp_min(1e-8)    # [B,S,N] each slot → dist over nodes
    inter = torch.minimum(p.unsqueeze(2), p.unsqueeze(1)).sum(dim=-1)   # [B,S,S]
    eye = torch.eye(S, device=attn.device, dtype=torch.bool).unsqueeze(0)
    # ARCHITECTURE.md B9: restrict to LIVE slot pairs — keep_mask was accepted
    # and ignored, so dead/padded slots were averaged into the gate metric
    live = keep_mask.unsqueeze(2) & keep_mask.unsqueeze(1)              # [B,S,S]
    sel = live & ~eye
    if int(sel.sum()) == 0:
        return 0.0
    return float(inter[sel].mean())


@torch.no_grad()
def active_k(slots: SlotSet, attn: torch.Tensor, thresh: float = 0.02) -> float:
    """#slots whose fraction of total attention mass exceeds thresh (mean over batch)."""
    mass = attn.sum(dim=-1)                                      # [B,S]
    frac = mass / mass.sum(dim=-1, keepdim=True).clamp_min(1e-8)
    return float((frac > thresh).float().sum(dim=-1).mean())
