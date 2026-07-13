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

import math
from typing import Optional, Tuple

import torch

from .types import BandTarget, DecoderOut, SlotSet
from .config import E7Config


# ─────────────────────────────── targets / recon ────────────────────────────
def smoothed_target_density(pos_can: torch.Tensor, query: torch.Tensor,
                            node_mask: torch.Tensor, sigma: float,
                            mass: Optional[torch.Tensor] = None, level: int = 0,
                            normalize: bool = True, mode: str = "mean") -> BandTarget:
    """KDE ρ(q) = Σ_i m_i K_σ(q−x_i) over live nodes, evaluated at query pts. [B,Q].

    mode="mean" (legacy): UNNORMALIZED kernels; normalize=True rescales to unit MEAN
    over the query set — REQUIRED there for the cumulative pyramid (broad σ has ~σ³
    more total mass), but it makes the target amplitude depend on how much empty
    canvas the queries cover (it6: canvases vary ~27× in volume → the loss silently
    reweights samples by included void).

    mode="mass" (it6.1): PROPERLY NORMALIZED Gaussian kernels — each galaxy carries
    mass 1 at EVERY σ, so total mass is σ-independent, the pyramid is well-posed
    with NO canvas rescaling, density is physical (a dwarf in a void keeps its true
    mass bump), and total mass becomes learnable. Pair with density_l2_rel."""
    m = node_mask.to(pos_can.dtype)
    if mass is not None:
        m = m * mass
    d2 = torch.cdist(query, pos_can) ** 2                       # [B,Q,N]
    g = torch.exp(-d2 / (2.0 * sigma * sigma))
    if mode == "mass":
        g = g / (2.0 * math.pi * sigma * sigma) ** 1.5          # true density kernel
        return BandTarget(level=level, query=query,
                          target=(g * m.unsqueeze(1)).sum(dim=-1))
    target = (g * m.unsqueeze(1)).sum(dim=-1)                   # [B,Q]
    if normalize:
        target = target / target.mean(dim=1, keepdim=True).clamp_min(1e-8)
    else:
        target = target / m.sum(dim=1, keepdim=True).clamp_min(1e-8)
    return BandTarget(level=level, query=query, target=target)


def density_l2_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return ((pred - target) ** 2).mean(dim=-1)                  # [B]


def density_kl(pred: torch.Tensor, target: torch.Tensor,
               eps: float = 1e-8) -> torch.Tensor:
    """Generalized KL between intensities, per sample [B], normalized per unit
    target mass: Σ_q [t·log(t/p) − t + p] / Σ_q t. THE exact objective of the
    σ-study (§3): its 2nd-order expansion is the 1/λ-weighted L2; its gradient
    (1 − t/p) is relative ⇒ voids and dwarfs weigh like clusters. t=0 regions
    contribute +p (hallucinated-mass penalty) with xlogy-safe zero for t·log t.
    Numerics (audit-verified):
    • λ = pred + ε ADDITIVE background — clamp_min(ε) would zero the log-term
      gradient below ε (dead zone: no pull toward uncovered mass); additive ε
      keeps the capture gradient 1 − t/λ ≈ −t/ε alive everywhere.
    • t floored inside the ratio only: xlogy's backward w.r.t. the ratio is
      t/r = 0/0 = NaN where t underflows to exact 0 — the floor keeps the
      forward exact (xlogy(0,·)=0) and makes that branch's gradient 0."""
    lam = pred + eps
    t = target
    kl = torch.xlogy(t, (t.clamp_min(1e-30) / lam).clamp_min(1e-30)) - t + lam  # [B,Q]
    return kl.sum(dim=-1) / t.sum(dim=-1).clamp_min(eps)          # [B]


def density_l2_rel(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Per-sample RELATIVE L2 — scale-free across samples without distorting
    within-sample structure (mass-mode companion: physical densities vary ~N/V)."""
    return (((pred - target) ** 2).mean(dim=-1)
            / (target ** 2).mean(dim=-1).clamp_min(1e-12))      # [B]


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


# ──────────────── volume-tied U-Net depth (it9.5 cumulative composition) ────────────
def band_suffix(scale: torch.Tensor, target_sigmas, gamma: float):
    """Per-sample contiguous ACTIVE band suffix — the volume→depth map.

    A region's volume decides which physical scales it can carry: band j is live iff
    the sample spans at least γ target-widths at that scale, act[b,j] = 2·R_rms ≥
    γ·σ_j (`scale` and `target_sigmas` in the SAME physical units). σ_j is strictly
    decreasing (coarse→fine), so act is monotone in j — the active set is a suffix
    {j_min..L-1} BY CONSTRUCTION (asserted here, since the cumulative composition's
    base-truncation semantics silently break if a ladder violates it). The FINEST
    band is always live (fallback: a sample must never lose every band — the dead-
    sample fraction on real banks is nonzero for any γ ladder).

    Returns (act [B,L] bool, j_min [B] long — the base band / U-Net depth = L−j_min).
    """
    sig = [float(s) for s in target_sigmas]
    assert all(a > b for a, b in zip(sig, sig[1:])), \
        f"band_suffix needs strictly decreasing target_sigmas (coarse→fine), got {sig}"
    act = (2.0 * scale.reshape(-1, 1)
           >= gamma * scale.new_tensor(sig).reshape(1, -1))       # [B,L]
    act[:, -1] = True                                             # finest always live
    j_min = act.to(torch.uint8).argmax(dim=1)                     # first True
    return act, j_min


# ──────────────── it12 content gate (encoder_decomposition_spec §3; arm 5) ────────────
# Rule: EXTENT decides what exists (band_suffix, byte-identical above), CONTENT
# decides what counts — soft per-sample weights on the scoring only. Everything
# here is a pure, deterministic, label-free function of positions: the surrogate
# RNG is seeded by a hash of the sorted rounded coords (bit-identical train/eval,
# permutation-invariant, independent of torch's global RNG state).
def content_weights(X: torch.Tensor, kappa: float = 2.0,
                    floor: float = 0.1) -> torch.Tensor:
    """w_j = clip((X_j − 1)/(κ − 1), floor, 1). X [.., L] → w [.., L]. The floor
    keeps every band gradient-alive (a rare view with real fine content must be
    able to wake band 2 up); w=1 at X=κ (full weight at threshold excess)."""
    w = (X - 1.0) / max(float(kappa) - 1.0, 1e-6)
    return w.clamp(min=float(floor), max=1.0)


def content_prefix(X: torch.Tensor, kappa: float = 2.0):
    """Monotonized content statistic for any HARD use (v1 consumes weights only).

    D_j = max_{k≥j} X_k is non-increasing in j, so [D_j ≥ κ] is a contiguous
    PREFIX {0..j_max} BY CONSTRUCTION (raw per-octave liveness breaks contiguity
    in 48–74% of views; measured content is coarse-anchored). Returns (D, on)."""
    D = X.flip(-1).cummax(dim=-1).values.flip(-1)               # [.., L]
    return D, D >= kappa


def hard_live_bands(act: torch.Tensor, j_min: torch.Tensor,
                    content_on: torch.Tensor) -> torch.Tensor:
    """Hard-live = extent suffix ∩ content prefix, base band forced live —
    {j_min .. max(j_max, j_min)}, contiguous and non-empty by construction."""
    live = act & content_on
    live[torch.arange(act.shape[0], device=act.device), j_min] = True
    return live


def _octave_excess_one(x64: torch.Tensor, sigmas, m_sub: int,
                       gen: torch.Generator):
    """Core per-sample statistic on PRE-SORTED float64 CPU coords x64 [n,3].

    Per band j (coarse f=σ_j against c=σ_{j−1}; band 0 uses one ladder step
    above σ_0): E_j = mean((ρ_f−ρ_c)²)/mean(ρ_f²) over the unit-weighted LOO
    KDE at M≤m_sub subsampled own nodes — the exact density_l2_rel cost of
    predicting ZERO innovation for that octave. E0_j = the same on ONE
    zero-innovation surrogate (uniform node resample + jitter
    sqrt(σ_{j−1}²−σ_j²): its fine-σ field equals the real field at exactly
    σ_{j−1}). X_j = E_j/E0_j > 1 ⇔ the octave carries innovation the coarser
    field does not explain. Returns (X [L], E [L]) float64."""
    n = x64.shape[0]
    L = len(sigmas)
    X = torch.zeros(L, dtype=torch.float64)
    E = torch.zeros(L, dtype=torch.float64)
    if n < 2:
        return X, E

    def _loo_rel_l2(pts, f, c):
        m = min(m_sub, pts.shape[0])
        qi = torch.randperm(pts.shape[0], generator=gen)[:m]
        q = pts[qi]
        d2 = torch.cdist(q, pts) ** 2                            # [m, n]
        nn = pts.shape[0] - 1
        rho = []
        for s in (f, c):
            k = torch.exp(-d2 / (2.0 * s * s)) / (2.0 * math.pi * s * s) ** 1.5
            rho.append((k.sum(dim=1) - (2.0 * math.pi * s * s) ** -1.5)
                       / max(nn, 1))                             # LOO: self term off
        den = (rho[0] ** 2).mean()
        if float(den) < max(1e-280, 1e-6 * float((rho[1] ** 2).mean())):
            # the fine-σ field has no meaningful support (every node isolated
            # at scale f — kernels underflow; carries < 1e-6 of the coarse
            # field's energy): the octave is content-DEAD, not infinitely
            # excessive; report zero cost, X hits the w-floor.
            return torch.zeros((), dtype=torch.float64)
        return ((rho[0] - rho[1]) ** 2).mean() / den

    sig = [float(s) for s in sigmas]
    for j in range(L):
        f = sig[j]
        c = sig[j - 1] if j > 0 else (sig[0] * (sig[0] / sig[1]) if L > 1
                                      else 2.0 * sig[0])         # one ladder step above σ₀
        E[j] = _loo_rel_l2(x64, f, c)
        jit = math.sqrt(max(c * c - f * f, 0.0))
        idx = torch.randint(0, n, (n,), generator=gen)           # uniform resample
        xs = x64[idx] + jit * torch.randn(n, 3, generator=gen, dtype=torch.float64)
        e0 = _loo_rel_l2(xs, f, c)
        X[j] = (E[j] / e0.clamp_min(1e-30)).clamp_max(1e6) if float(E[j]) > 0 \
            else torch.zeros((), dtype=torch.float64)
    return X, E


def octave_excess(pos: torch.Tensor, sigmas, m_sub: int = 128):
    """Per-sample octave excess X_j = E_j/E0_j (+ the zero-innovation loss floor
    E_j, spec §3(b)). pos [n,3] in the SAME physical units as ``sigmas``
    (coarse→fine). Deterministic: computed in float64 on CPU, node-permutation-
    invariant (nodes lex-sorted on rounded coords; the hash of that byte string
    seeds the surrogate RNG). Returns (X [L], E [L]) float32 on pos.device."""
    import hashlib
    import numpy as np
    arr = np.asarray(pos.detach().cpu(), dtype=np.float64)
    keys = np.round(arr, 6)
    order = np.lexsort((keys[:, 2], keys[:, 1], keys[:, 0]))
    seed = int.from_bytes(hashlib.blake2b(keys[order].tobytes(),
                                          digest_size=8).digest(),
                          "little") & ((1 << 63) - 1)
    gen = torch.Generator().manual_seed(seed)
    x64 = torch.from_numpy(np.ascontiguousarray(arr[order]))
    X, E = _octave_excess_one(x64, sigmas, m_sub, gen)
    return (X.to(device=pos.device, dtype=torch.float32),
            E.to(device=pos.device, dtype=torch.float32))


def octave_excess_ragged(x: torch.Tensor, counts: torch.Tensor, sigmas,
                         m_sub: int = 128):
    """Batched wrapper over a ragged concat x [ΣN,3] → (X [B,L], E [B,L])."""
    starts = torch.cat([counts.new_zeros(1), counts.cumsum(0)[:-1]])
    Xs, Es = [], []
    for b in range(counts.shape[0]):
        X, E = octave_excess(x[starts[b]:starts[b] + counts[b]], sigmas, m_sub)
        Xs.append(X)
        Es.append(E)
    return torch.stack(Xs), torch.stack(Es)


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
