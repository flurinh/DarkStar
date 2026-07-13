"""Anchor-relative equivariant encoder (E7.md §A).

Emits ``EncoderOut``:
  • node_inv   [B,N,c0e]  even scalar invariants, split routing ⊕ physical
  • node_pseudo[B,N,c0o]  pseudoscalars (0o) — chirality; sign-preserving, norm-exempt
  • node_vec   [B,N,cv,3] 1o vectors (co-rotate); emitted, optional for P0 slots
  • moments    [B,9]      per-graph multipoles about the anchor: dipole(1o) ⊕ trace(0e) ⊕ quadrupole(2e)

Design invariants enforced structurally:
  • O(N) moments — the 2nd moment is Σ r̃⊗r̃ (single-node), never an O(N²) pairwise sum (§A).
  • Parity — plain-EGNN invariants are handedness-blind, so a real 0o channel carries the
    triple-product pseudoscalar; it uses a bias-free projection + tanh (odd) so sign flips
    cleanly under reflection and is never fed through a norm that discards sign (§A/§G).
  • Physical channels bypass the learned mixer and are normalized only by AnchorContext.scale,
    so a later VICReg floor can never whiten a scale channel (§G).
  • cuet is exercised HERE on the real forward path: the routing invariants are mixed by
    backend 0e→0e linears (equivariant-trivially, but genuine cuet kernels on GPU).
"""
from __future__ import annotations

import itertools
import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .types import AnchorContext, EncoderOut
from .config import E7Config
from .irreps_backend import IrrepsBackend, _mat3_to_vec5

MOMENT_IRREPS = "1x1o + 1x0e + 1x2e"   # dipole ⊕ trace ⊕ quadrupole (packs EncoderOut.moments[B,9])


def _cosine_envelope(dist: torch.Tensor, cutoff: float) -> torch.Tensor:
    """Smooth 1→0 cutoff (Behler); exact 0 at/after cutoff."""
    x = (dist / max(cutoff, 1e-6)).clamp(max=1.0)
    return 0.5 * (torch.cos(math.pi * x) + 1.0)


def multipole_moments(rt: torch.Tensor, node_mask: torch.Tensor, scale: torch.Tensor):
    """O(N) multipoles about the anchor. rt=[B,N,3] anchor-relative (physical units).

    Returns (moments[B,9] packed as MOMENT_IRREPS, dipole[B,3], quad[B,3,3])."""
    m = node_mask.to(rt.dtype)                                   # [B,N]
    s = scale.clamp_min(1e-8)                                    # [B]
    dipole = (m.unsqueeze(-1) * rt).sum(dim=1) / s.unsqueeze(-1)          # [B,3]  (1o, /scale)
    r2 = (rt * rt).sum(dim=-1)                                   # [B,N]
    trace = (m * r2).sum(dim=1) / (s ** 2)                       # [B]     (0e, /scale²)
    Q = torch.einsum("bn,bni,bnj->bij", m, rt, rt) / (s ** 2).reshape(-1, 1, 1)  # [B,3,3]
    eye = torch.eye(3, device=rt.device, dtype=rt.dtype)
    Q = Q - (Q.diagonal(dim1=-2, dim2=-1).sum(-1) / 3.0).reshape(-1, 1, 1) * eye  # traceless (2e)
    quad5 = _mat3_to_vec5(Q)                                     # [B,5]
    moments = torch.cat([dipole, trace.unsqueeze(-1), quad5], dim=-1)    # [B,9]
    return moments, dipole, Q


def _sym2_vec5(outer: torch.Tensor) -> torch.Tensor:
    """[...,3,3] → traceless-symmetric 5-vector (2e), shared convention with
    _mat3_to_vec5 (applied to the symmetrized, trace-removed part)."""
    sym = 0.5 * (outer + outer.transpose(-1, -2))
    tr = sym.diagonal(dim1=-2, dim2=-1).sum(-1)
    eye = torch.eye(3, device=outer.device, dtype=outer.dtype)
    sym = sym - (tr / 3.0).unsqueeze(-1).unsqueeze(-1) * eye
    return _mat3_to_vec5(sym.reshape(-1, 3, 3)).reshape(*outer.shape[:-2], 5)


def _vec5_mat3(v5: torch.Tensor) -> torch.Tensor:
    """Exact inverse of irreps_backend._mat3_to_vec5 for traceless-symmetric input:
    vec5 = [m00, m11, m01, m02, m12], with m22 = −m00−m11 implied."""
    m00, m11, m01, m02, m12 = v5.unbind(-1)
    m = torch.stack([m00, m01, m02,
                     m01, m11, m12,
                     m02, m12, -m00 - m11], dim=-1)
    return m.reshape(*v5.shape[:-1], 3, 3)


class _MACELayer(nn.Module):
    """it8.2: MACE-flavored many-body layer, kept DEEP for large-scale fields.

    Per layer: (a) geometric A-basis — radial-weighted sums of Y_l(r̂) l≤2 per node
    (2-body one-particle sums); (b) propagated S-basis — radial-weighted sums of
    NEIGHBOR STATES (h,v,t) so range grows with depth (chem-MACE stops at 2 layers;
    gravitational context must reach laminate scale, hence 3-4+); (c) symmetric
    Cartesian contractions of A⊕S up to correlation 3 (filament/sheet vocabulary:
    v·v, vᵀTv, tr T³, ...); (d) gated equivariant updates of h (0e), v (1o),
    t (2e — the per-node TIDAL channel). Physical block + pseudoscalars bypass."""

    def __init__(self, h_dim: int, cv: int, ct: int, num_rbf: int, n_ch: int, hidden: int,
                 bounded: bool = False):
        super().__init__()
        self.cv, self.ct, self.n_ch = cv, ct, n_ch
        self.bounded = bounded
        self.w0 = nn.Linear(num_rbf, n_ch, bias=False)          # radial mixes per irrep
        self.w1 = nn.Linear(num_rbf, n_ch, bias=False)
        self.w2 = nn.Linear(num_rbf, n_ch, bias=False)
        self.ws = nn.Linear(num_rbf, n_ch, bias=False)          # state-propagation weights
        self.mix_h = nn.Linear(h_dim, n_ch, bias=False)         # neighbor-state channelizers
        self.mix_v = nn.Linear(cv, n_ch, bias=False)
        self.mix_t = nn.Linear(ct, n_ch, bias=False)
        # invariants fed to the scalar update: per channel
        # [A0, S0, |A1|², |V1|², A1·V1, vᵀT̂v, tr(T̂²), tr(T̂³)] → 8·n_ch
        self.upd_h = nn.Sequential(nn.Linear(h_dim + 8 * n_ch, hidden), nn.SiLU(),
                                   nn.Linear(hidden, h_dim))
        self.norm = nn.LayerNorm(h_dim)
        # it9 hardening (mace_bounded): the contraction invariants are CUBIC in
        # the A-basis (trT^3) — raw they can overflow fp32 after a few layers of
        # growth. GROUP-wise norm (8 groups of n_ch, matching the concat order
        # of the 8 invariant families): a single joint LayerNorm lets one
        # exploding family monopolize the per-node normalizer and squash the
        # other seven (audit-verified with |V1|² scaled 40×). Invariants only →
        # equivariance untouched. Identity when off = exact it8 checkpoint
        # compatibility (nn.Identity carries no params → old ckpts load strict).
        self.norm_inv = nn.GroupNorm(8, 8 * n_ch) if bounded else nn.Identity()
        self.gate_v = nn.Linear(h_dim, 2 * n_ch)                # invariant gates for 1o updates
        self.out_v = nn.Linear(n_ch, cv, bias=False)
        self.gate_t = nn.Linear(h_dim, 2 * n_ch)                # invariant gates for 2e updates
        self.out_t = nn.Linear(n_ch, ct, bias=False)

    def forward(self, h, v, t, src, dst, rbf_e, rhat, deg_safe):
        M = h.shape[0]
        d1 = deg_safe.reshape(-1, 1, 1)
        # geometric A-basis (2-body sums; Y1 = r̂, Y2 = traceless r̂⊗r̂)
        y2 = _sym2_vec5(rhat.unsqueeze(-1) * rhat.unsqueeze(-2))            # [E,5]
        A0 = h.new_zeros(M, self.n_ch).index_add_(0, dst, self.w0(rbf_e)) \
            / deg_safe.unsqueeze(-1)
        A1 = h.new_zeros(M, self.n_ch, 3).index_add_(
            0, dst, self.w1(rbf_e).unsqueeze(-1) * rhat.unsqueeze(1)) / d1
        A2 = h.new_zeros(M, self.n_ch, 5).index_add_(
            0, dst, self.w2(rbf_e).unsqueeze(-1) * y2.unsqueeze(1)) / d1
        # propagated S-basis (neighbor STATES — the range-extension term)
        wse = self.ws(rbf_e)                                               # [E,n_ch]
        S0 = h.new_zeros(M, self.n_ch).index_add_(
            0, dst, wse * self.mix_h(h)[src]) / deg_safe.unsqueeze(-1)
        vm = torch.einsum("evd,cv->ecd", v[src], self.mix_v.weight)        # [E,n_ch,3]
        V1 = h.new_zeros(M, self.n_ch, 3).index_add_(
            0, dst, wse.unsqueeze(-1) * vm) / d1
        tm = torch.einsum("etd,ct->ecd", t[src], self.mix_t.weight)        # [E,n_ch,5]
        T2 = h.new_zeros(M, self.n_ch, 5).index_add_(
            0, dst, wse.unsqueeze(-1) * tm) / d1
        # symmetric contractions (correlation ≤ 3), per channel
        T2m = _vec5_mat3(A2)                                               # [M,c,3,3]
        vTv = torch.einsum("mcd,mcde,mce->mc", A1, T2m, A1)                # 3-body angle scalar
        trT2 = torch.einsum("mcde,mced->mc", T2m, T2m)
        trT3 = torch.einsum("mcde,mcef,mcfd->mc", T2m, T2m, T2m)
        inv = torch.cat([A0, S0, (A1 * A1).sum(-1), (V1 * V1).sum(-1),
                         (A1 * V1).sum(-1), vTv, trT2, trT3], dim=-1)      # [M,8c]
        inv = self.norm_inv(inv)
        h = self.norm(h + self.upd_h(torch.cat([h, inv], dim=-1)))
        ga = self.gate_v(h)
        if self.bounded:
            ga = torch.tanh(ga)                                    # bounded gates:
        ga = ga.reshape(M, 2, self.n_ch)
        Tv = torch.einsum("mcde,mce->mcd", T2m, A1)                        # 2e⊗1o→1o (3-body)
        v = v + self.out_v((ga[:, 0].unsqueeze(-1) * A1
                            + ga[:, 1].unsqueeze(-1) * Tv).transpose(1, 2)).transpose(1, 2)
        gt = self.gate_t(h)
        if self.bounded:
            gt = torch.tanh(gt)                                    # state growth tamed
        gt = gt.reshape(M, 2, self.n_ch)
        vv2 = _sym2_vec5(A1.unsqueeze(-1) * A1.unsqueeze(-2))              # 1o⊗1o→2e
        t = t + self.out_t((gt[:, 0].unsqueeze(-1) * A2
                            + gt[:, 1].unsqueeze(-1) * vv2).transpose(1, 2)).transpose(1, 2)
        return h, v, t


class _MPLayer(nn.Module):
    """it8 deep-encoder layer (PaiNN-lite): invariant messages + gated vector
    messages on the edge list. All edge scalars are E(3)-invariant; vector updates
    are linear in (v_j, r̂) with invariant coefficients → SE(3)-equivariant, and
    reflection-even on the scalar path (v·r̂ products are odd·odd). The physical
    block and the pseudoscalars stay OUTSIDE the stack (§G / parity contracts)."""

    def __init__(self, h_dim: int, cv: int, num_rbf: int, hidden: int):
        super().__init__()
        self.cv = cv
        m_in = 2 * h_dim + num_rbf + 2 * cv
        self.msg = nn.Sequential(nn.Linear(m_in, hidden), nn.SiLU(),
                                 nn.Linear(hidden, h_dim + 2 * cv))
        self.upd = nn.Sequential(nn.Linear(2 * h_dim, hidden), nn.SiLU(),
                                 nn.Linear(hidden, h_dim))
        self.norm = nn.LayerNorm(h_dim)

    def forward(self, h, v, src, dst, rbf_e, rhat, deg_safe):
        vdotr_i = torch.einsum("ecd,ed->ec", v[dst], rhat)      # [E,cv] invariant (odd·odd)
        vdotr_j = torch.einsum("ecd,ed->ec", v[src], rhat)
        z = torch.cat([h[dst], h[src], rbf_e, vdotr_i, vdotr_j], dim=-1)
        m = self.msg(z)
        m0, ga, gb = m[:, :h.shape[1]], m[:, h.shape[1]:h.shape[1] + self.cv], \
            m[:, h.shape[1] + self.cv:]
        agg0 = h.new_zeros(h.shape).index_add_(0, dst, m0) / deg_safe.unsqueeze(-1)
        m1 = ga.unsqueeze(-1) * v[src] + gb.unsqueeze(-1) * rhat.unsqueeze(1)   # [E,cv,3]
        agg1 = v.new_zeros(v.shape).index_add_(0, dst, m1) / deg_safe.reshape(-1, 1, 1)
        h = self.norm(h + self.upd(torch.cat([h, agg0], dim=-1)))
        v = v + agg1
        return h, v


class _AggLayer(nn.Module):
    """it9.5 hybrid depth (user directive): layers past the equivariant core do
    GENERAL information aggregation — invariant-only messages on h, no
    cuet/tensor ops. The cuet layers (1-2) produce refined LOCAL equivariant
    info; these layers then propagate SUMMARIES of it to long range cheaply
    (laminate/halo-scale context). h is 0e-only, so touching only h preserves
    equivariance trivially; v/t states pass through untouched."""

    def __init__(self, h_dim: int, num_rbf: int, hidden: int):
        super().__init__()
        self.msg = nn.Sequential(nn.Linear(2 * h_dim + num_rbf, hidden), nn.SiLU(),
                                 nn.Linear(hidden, h_dim))
        self.upd = nn.Sequential(nn.Linear(2 * h_dim, hidden), nn.SiLU(),
                                 nn.Linear(hidden, h_dim))
        self.norm = nn.LayerNorm(h_dim)

    def forward(self, h, src, dst, rbf_e, deg_safe):
        m = self.msg(torch.cat([h[dst], h[src], rbf_e], dim=-1))
        agg = h.new_zeros(h.shape).index_add_(0, dst, m) / deg_safe.unsqueeze(-1)
        return self.norm(h + self.upd(torch.cat([h, agg], dim=-1)))


def _knn_cap_edges(src: torch.Tensor, dst: torch.Tensor, d: torch.Tensor, k: int):
    """it12 band-read cost cap: keep only each dst node's k NEAREST in-cutoff
    edges. DETERMINISTIC (stable sorts; distance ties broken by edge order) —
    the spec's stochastic inverse-probability variant is deliberately not used
    (a deterministic nearest-k keeps the Gaussian sums' dominant terms and the
    T-E6 determinism contract). Returns the filtered (src, dst, d)."""
    order = torch.argsort(d, stable=True)
    order = order[torch.argsort(dst[order], stable=True)]       # dst-major, d-ascending
    ds = dst[order]
    first = torch.ones_like(ds, dtype=torch.bool)
    first[1:] = ds[1:] != ds[:-1]
    seg_starts = torch.nonzero(first).reshape(-1)               # [n_seg]
    segid = torch.cumsum(first.to(torch.long), 0) - 1
    rank = torch.arange(ds.numel(), device=ds.device) - seg_starts[segid]
    keep = order[rank < k].sort().values                        # original edge order —
    return src[keep], dst[keep], d[keep]                        # a no-op cap is bit-exact


class EquivariantEncoder(nn.Module):
    def __init__(self, cfg: E7Config, backend: IrrepsBackend):
        super().__init__()
        self.cfg = cfg
        self.backend = backend
        self.cutoff = cfg.cutoff
        self.edge_knn = getattr(cfg, "edge_knn_fallback", 0)    # it11: kNN-union isolation fallback
        self.num_rbf = cfg.num_rbf
        self.moment_bins = cfg.moment_bins
        self.register_buffer("rbf_centers", torch.linspace(0.0, cfg.cutoff, cfg.num_rbf))
        self.rbf_width = cfg.cutoff / max(cfg.num_rbf, 1)

        triples = list(itertools.combinations(range(cfg.moment_bins), 3))
        self.register_buffer("moment_triples", torch.tensor(triples, dtype=torch.long)
                             if triples else torch.zeros(0, 3, dtype=torch.long))
        self.n_triples = len(triples)

        # raw even invariants width: [radial, d_mean, d_std, d_min, d_max, deg, rbf_mean(K), |dip|, trace, |quad|]
        self.raw_dim = 6 + cfg.num_rbf + 3
        hidden = max(cfg.routing_dim, 32)
        # cuet 0e→0e linears on the routing (invariant) path
        self.lin_in = backend.linear(f"{self.raw_dim}x0e", f"{hidden}x0e", bias=True)
        self.lin_out = backend.linear(f"{hidden}x0e", f"{cfg.routing_dim}x0e", bias=True)
        # pseudoscalar projection: n_triples → c0o, BIAS-FREE (keeps the sign-flip exact)
        self.pseudo_proj = nn.Linear(max(self.n_triples, 1), cfg.c0o, bias=False)
        # vector channels: r̃/scale ⊕ (cv-1) shell-moment vectors → cv
        self.n_vec_shells = max(cfg.cv - 1, 0)
        # it8: deep stack — updates ROUTING scalars + vectors only (physical block
        # and pseudoscalars bypass, per §G and the parity contract). arch:
        # "painn" = gated 2-body vector MP; "mace" = many-body symmetric
        # contractions per layer + propagated states (kept DEEP for large-scale
        # gravitational context, unlike 2-layer chem-MACE), with 2e tidal states.
        self.arch = cfg.encoder_arch
        if cfg.encoder_depth > 0 and cfg.encoder_arch == "mace":
            # hybrid depth: the first encoder_cuet_layers are full equivariant
            # MACE (refined local info); the rest are invariant _AggLayers
            # (propagated summaries — long-range context without tensor ops)
            n_eq = min(cfg.encoder_depth,
                       getattr(cfg, "encoder_cuet_layers", cfg.encoder_depth))
            self.mp_layers = nn.ModuleList(
                [_MACELayer(cfg.routing_dim, cfg.cv, cfg.cv, cfg.num_rbf,
                            cfg.mace_channels, cfg.encoder_mp_hidden,
                            bounded=getattr(cfg, "mace_bounded", False))
                 for _ in range(n_eq)]
                + [_AggLayer(cfg.routing_dim, cfg.num_rbf, cfg.encoder_mp_hidden)
                   for _ in range(cfg.encoder_depth - n_eq)])
        else:
            if (cfg.encoder_depth > 0 and cfg.encoder_arch == "painn"
                    and getattr(cfg, "encoder_cuet_layers", 99) != 99):
                import warnings
                warnings.warn("encoder_cuet_layers is a MACE-only knob — the painn "
                              "stack ignores it (all layers equivariant)", stacklevel=2)
            self.mp_layers = nn.ModuleList(
                _MPLayer(cfg.routing_dim, cfg.cv, cfg.num_rbf, cfg.encoder_mp_hidden)
                for _ in range(cfg.encoder_depth))

    def _run_mp(self, routing, node_vec, src, dst, rbf_e, rhat, n_nodes,
                collect: frozenset = frozenset()):
        """Shared by the dense and ragged paths — parity by construction.

        it12 band taps: ``collect`` names the depths whose h-state to store —
        taps[li] = h AFTER mp_layers[li]; tap −1 = the PRE-MP routing slice (the
        h input). Taps read the h stream only (every h-update input is
        rotation-invariant and parity-EVEN, judge audit §0.7 — any tap is legal
        0e). Returns (h, v, taps)."""
        deg = routing.new_zeros(n_nodes).index_add_(
            0, dst, torch.ones_like(dst, dtype=routing.dtype)).clamp_min(1.0)
        h, v = routing, node_vec
        taps = {}
        if -1 in collect:
            taps[-1] = h
        if self.arch == "mace":
            t = routing.new_zeros(n_nodes, v.shape[1], 5)      # 2e tidal state, cold start
            for li, layer in enumerate(self.mp_layers):
                if isinstance(layer, _AggLayer):
                    h = layer(h, src, dst, rbf_e, deg)
                else:
                    h, v, t = layer(h, v, t, src, dst, rbf_e, rhat, deg)
                if li in collect:
                    taps[li] = h
            return h, v, taps
        for li, layer in enumerate(self.mp_layers):
            h, v = layer(h, v, src, dst, rbf_e, rhat, deg)
            if li in collect:
                taps[li] = h
        return h, v, taps

    # ---- local geometry (dense, padded; O(N²) memory but N≤64) ----
    def _edges(self, pos, node_mask):
        B, N, _ = pos.shape
        disp = pos.unsqueeze(2) - pos.unsqueeze(1)              # [B,N,N,3] (i←j: row i, col j) = x_i - x_j
        dist = disp.norm(dim=-1)                                # [B,N,N]
        valid = node_mask.unsqueeze(1) & node_mask.unsqueeze(2)  # both real
        eye = torch.eye(N, dtype=torch.bool, device=pos.device).unsqueeze(0)
        adj = (dist < self.cutoff) & valid & ~eye
        if self.edge_knn > 0 and N > 1:                         # it11 isolation fallback —
            kk = min(self.edge_knn, N - 1)                      # parity with radius_edges
            big = torch.finfo(dist.dtype).max
            dm = dist.masked_fill(eye | ~valid, big)
            nn_idx = dm.topk(kk, dim=-1, largest=False).indices
            ka = torch.zeros_like(adj)
            ka.scatter_(-1, nn_idx, True)
            ka = (ka | ka.transpose(1, 2)) & valid & ~eye       # padded rows can pick junk
            adj = adj | ka
        return disp, dist, adj

    def forward(self, pos: torch.Tensor, anchor: AnchorContext,
                edge_index: Optional[torch.Tensor] = None) -> EncoderOut:
        cfg = self.cfg
        B, N, _ = pos.shape
        nm = anchor.node_mask
        s = anchor.scale.clamp_min(1e-8)                        # [B]
        rt = pos - anchor.anchor.unsqueeze(1)                   # [B,N,3] physical
        rtn = rt / s.reshape(B, 1, 1)                           # normalized

        disp, dist, adj = self._edges(pos, nm)
        a = adj.to(pos.dtype)                                   # [B,N,N]
        deg = a.sum(dim=-1)                                     # [B,N]
        deg_safe = deg.clamp_min(1.0)

        # RBF over neighbor distances, envelope-weighted
        rbf = torch.exp(-((dist.unsqueeze(-1) - self.rbf_centers) / self.rbf_width) ** 2)
        rbf = rbf * _cosine_envelope(dist, self.cutoff).unsqueeze(-1)      # [B,N,N,K]
        rbf = rbf * a.unsqueeze(-1)
        rbf_mean = rbf.sum(dim=2) / deg_safe.unsqueeze(-1)                 # [B,N,K]

        # neighbor-distance stats (masked)
        big = self.cutoff * 10.0
        d_masked = torch.where(adj, dist, torch.zeros_like(dist))
        d_sum = d_masked.sum(dim=-1)
        d_mean = d_sum / deg_safe
        d2 = (d_masked ** 2).sum(dim=-1) / deg_safe
        d_std = (d2 - d_mean ** 2).clamp_min(1e-8).sqrt()
        d_min = torch.where(adj, dist, torch.full_like(dist, big)).min(dim=-1).values
        d_min = torch.where(deg > 0, d_min, torch.zeros_like(d_min))
        d_max = torch.where(adj, dist, torch.zeros_like(dist)).max(dim=-1).values
        radial = rtn.norm(dim=-1)                                          # [B,N] |r̃|/scale

        # global moment magnitudes (broadcast, physical)
        moments, dipole, Q = multipole_moments(rt, nm, anchor.scale)
        dip_mag = dipole.norm(dim=-1)                                      # [B]
        trace = moments[:, 3]
        quad_mag = Q.reshape(B, -1).norm(dim=-1)                           # [B]
        gbc = lambda v: v.reshape(B, 1).expand(B, N)                       # noqa: E731

        raw = torch.stack([radial, d_mean, d_std, d_min, d_max, deg / 8.0,
                           gbc(dip_mag), gbc(trace), gbc(quad_mag)], dim=-1)  # [B,N,9]
        raw = torch.cat([raw[..., :6], rbf_mean, raw[..., 6:]], dim=-1)       # [B,N, 9+K]
        raw = raw * nm.unsqueeze(-1).to(raw.dtype)

        # routing invariants via cuet 0e linears (+SiLU on invariants)
        h = F.silu(self.lin_in(raw))
        routing = self.lin_out(h)                                          # [B,N,routing_dim]
        # physical block (bypasses the mixer → not whitenable): first physical_dim magnitudes
        phys_pool = torch.stack([radial, d_mean, d_std, d_min, d_max, deg / 8.0,
                                 gbc(dip_mag), gbc(quad_mag)], dim=-1)      # [B,N,8]
        physical = phys_pool[..., :cfg.physical_dim]
        node_inv = torch.cat([routing, physical], dim=-1)                  # [B,N,c0e]

        # pseudoscalars: RBF-shell vector moments → triple products (sign-preserving)
        node_pseudo = self._pseudoscalars(disp, rbf, deg_safe, B, N)       # [B,N,c0o]

        # 1o vectors: r̃/scale ⊕ shell moment vectors (co-rotate).
        # ARCHITECTURE.md B10: pass the MASKED rbf (adjacency applied) — the old
        # unmasked _rbf_full let self-pairs and padded nodes contaminate shells.
        node_vec = self._vectors(rbf, rtn, deg_safe, B, N, disp)           # [B,N,cv,3]

        collect = self._tap_collect()
        taps = None
        if len(self.mp_layers) > 0:                            # it8 deep stack (dense path)
            b_i, i_i, j_i = adj.nonzero(as_tuple=True)
            dst_d = b_i * N + i_i
            src_d = b_i * N + j_i
            rbf_e = rbf[b_i, i_i, j_i]
            rhat = disp[b_i, i_i, j_i] / dist[b_i, i_i, j_i].clamp_min(1e-8).unsqueeze(-1)
            h2, v2, taps_f = self._run_mp(node_inv[..., :cfg.routing_dim].reshape(B * N, -1),
                                          node_vec.reshape(B * N, cfg.cv, 3),
                                          src_d, dst_d, rbf_e, rhat, B * N,
                                          collect=collect)
            node_inv = torch.cat([h2.reshape(B, N, -1),
                                  node_inv[..., cfg.routing_dim:]], dim=-1)
            node_vec = v2.reshape(B, N, cfg.cv, 3)
            if collect:
                taps = {t: h.reshape(B, N, -1) * nm.unsqueeze(-1).to(h.dtype)
                        for t, h in taps_f.items()}
        elif collect:                                          # depth 0: only tap −1 is
            r0 = (node_inv[..., :cfg.routing_dim]              # legal (config-asserted);
                  * nm.unsqueeze(-1).to(node_inv.dtype))       # pre-MP == final routing
            taps = {t: r0 for t in collect}

        node_inv = node_inv * nm.unsqueeze(-1).to(node_inv.dtype)
        node_pseudo = node_pseudo * nm.unsqueeze(-1).to(node_pseudo.dtype)
        node_vec = node_vec * nm.reshape(B, N, 1, 1).to(node_vec.dtype)

        return EncoderOut(
            node_inv=node_inv, node_pseudo=node_pseudo, node_vec=node_vec,
            moments=moments, node_mask=nm,
            routing_slice=cfg.routing_slice, physical_slice=cfg.physical_slice,
            taps=taps,
        )

    def _shell_moments(self, disp, rbf, deg_safe, B, N):
        """Per-node RBF-shell vector moments m_k[i] = Σ_j rbf_k · (disp_ij/cutoff) / Σ_j rbf_k."""
        k = self.moment_bins
        w = rbf[..., :k]                                          # [B,N,N,k]
        rel = disp / max(self.cutoff, 1e-6)                      # [B,N,N,3]
        numer = torch.einsum("bijk,bijc->bikc", w, rel)          # [B,N,k,3]
        denom = w.sum(dim=2).clamp_min(1e-8).unsqueeze(-1)       # [B,N,k,1]
        return numer / denom                                     # [B,N,k,3]

    def _pseudoscalars(self, disp, rbf, deg_safe, B, N):
        if self.n_triples == 0:
            return disp.new_zeros(B, N, self.cfg.c0o)
        mom = self._shell_moments(disp, rbf, deg_safe, B, N)     # [B,N,k,3]
        # unit-normalize each shell's mean direction so the triple product is O(1)
        # and well-scaled (raw mean-direction vectors nearly cancel → ~1e-7, unlearnable).
        # normalization is parity-even: sign-flip under reflection + rotation-invariance intact.
        mom_hat = mom / mom.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        tri = self.moment_triples
        a = mom_hat[:, :, tri[:, 0]]                             # [B,N,T,3]
        b = mom_hat[:, :, tri[:, 1]]
        c = mom_hat[:, :, tri[:, 2]]
        chi = (torch.cross(a, b, dim=-1) * c).sum(dim=-1)        # [B,N,T] pseudoscalars ∈ [-1,1]
        return torch.tanh(self.pseudo_proj(chi))                 # bias-free proj + odd activation

    def _vectors(self, rbf, rtn, deg_safe, B, N, disp):
        vecs = [rtn]                                             # [B,N,3]
        if self.n_vec_shells > 0:
            mom = self._shell_moments(disp, rbf, deg_safe, B, N)  # masked rbf (B10)
            for i in range(self.n_vec_shells):
                vecs.append(mom[:, :, i % self.moment_bins])
        return torch.stack(vecs, dim=2)                          # [B,N,cv,3]

    # ─────────────────── it7 ragged path (RAGGED_PLAN.md module 2) ───────────────────
    # SAME weights/buffers — a second forward on edge lists, not a second module.
    # Kills the dense [B,N,N,K] tensors: all neighbor stats become E-sized scatters.
    def forward_ragged(self, x: torch.Tensor, batch: torch.Tensor, counts: torch.Tensor,
                       anchor_pos: torch.Tensor, scale: torch.Tensor):
        """x [ΣN,3] physical, batch [ΣN], counts [B]; anchor_pos [B,3], scale [B].
        Returns dict(node_inv[ΣN,c0e], node_pseudo[ΣN,c0o], node_vec[ΣN,cv,3],
        moments[B,9]) — flattened twins of EncoderOut."""
        from .ragged import radius_edges
        cfg = self.cfg
        Bg = counts.shape[0]
        M = x.shape[0]
        s = scale.clamp_min(1e-8)
        rt = x - anchor_pos[batch]                              # [ΣN,3] physical
        rtn = rt / s[batch].unsqueeze(-1)

        ei = radius_edges(x, batch, counts, self.cutoff,
                          knn=self.edge_knn)                    # [2,E] (j=src, i=dst), exact
        src, dst = ei[0], ei[1]
        disp = x[dst] - x[src]                                  # x_i − x_j (dense row-i convention)
        dist = disp.norm(dim=-1)                                # [E]
        env = _cosine_envelope(dist, self.cutoff)
        rbf = torch.exp(-((dist.unsqueeze(-1) - self.rbf_centers) / self.rbf_width) ** 2)
        rbf = rbf * env.unsqueeze(-1)                           # [E,K]

        ones = torch.ones_like(dist)
        deg = x.new_zeros(M).index_add_(0, dst, ones)           # [ΣN]
        deg_safe = deg.clamp_min(1.0)
        rbf_mean = (x.new_zeros(M, self.num_rbf).index_add_(0, dst, rbf)
                    / deg_safe.unsqueeze(-1))
        d_sum = x.new_zeros(M).index_add_(0, dst, dist)
        d_mean = d_sum / deg_safe
        d2 = x.new_zeros(M).index_add_(0, dst, dist ** 2) / deg_safe
        d_std = (d2 - d_mean ** 2).clamp_min(1e-8).sqrt()
        big = self.cutoff * 10.0
        d_min = torch.full_like(deg, big).scatter_reduce_(0, dst, dist, reduce="amin")
        d_min = torch.where(deg > 0, d_min, torch.zeros_like(d_min))
        d_max = torch.zeros_like(deg).scatter_reduce_(0, dst, dist, reduce="amax")
        radial = rtn.norm(dim=-1)                               # [ΣN]

        # O(N) global moments, segment form (parity with multipole_moments)
        cw = counts.to(x.dtype)
        dipole = (x.new_zeros(Bg, 3).index_add_(0, batch, rt)) / s.unsqueeze(-1)
        trace = (x.new_zeros(Bg).index_add_(0, batch, (rt * rt).sum(-1))) / (s ** 2)
        outer = rt.unsqueeze(-1) * rt.unsqueeze(-2)
        Q = x.new_zeros(Bg, 3, 3).index_add_(0, batch, outer) / (s ** 2).reshape(-1, 1, 1)
        eye = torch.eye(3, device=x.device, dtype=x.dtype)
        Q = Q - (Q.diagonal(dim1=-2, dim2=-1).sum(-1) / 3.0).reshape(-1, 1, 1) * eye
        moments = torch.cat([dipole, trace.unsqueeze(-1), _mat3_to_vec5(Q)], dim=-1)
        dip_mag, quad_mag = dipole.norm(dim=-1), Q.reshape(Bg, -1).norm(dim=-1)
        gb = lambda v: v[batch]                                 # noqa: E731

        raw9 = torch.stack([radial, d_mean, d_std, d_min, d_max, deg / 8.0,
                            gb(dip_mag), gb(trace), gb(quad_mag)], dim=-1)
        raw = torch.cat([raw9[..., :6], rbf_mean, raw9[..., 6:]], dim=-1)   # [ΣN, 9+K]

        h = F.silu(self.lin_in(raw))
        routing = self.lin_out(h)
        phys_pool = torch.stack([radial, d_mean, d_std, d_min, d_max, deg / 8.0,
                                 gb(dip_mag), gb(quad_mag)], dim=-1)
        node_inv = torch.cat([routing, phys_pool[..., :cfg.physical_dim]], dim=-1)

        # shell moments per node: Σ_e w_k·(disp/cutoff) / Σ_e w_k   [ΣN,k,3]
        k = self.moment_bins
        w = rbf[:, :k]
        rel = disp / max(self.cutoff, 1e-6)
        numer = x.new_zeros(M, k, 3).index_add_(0, dst, w.unsqueeze(-1) * rel.unsqueeze(1))
        denom = x.new_zeros(M, k).index_add_(0, dst, w).clamp_min(1e-8).unsqueeze(-1)
        mom = numer / denom
        if self.n_triples == 0:
            node_pseudo = x.new_zeros(M, cfg.c0o)
        else:
            mh = mom / mom.norm(dim=-1, keepdim=True).clamp_min(1e-6)
            tri = self.moment_triples
            chi = (torch.cross(mh[:, tri[:, 0]], mh[:, tri[:, 1]], dim=-1)
                   * mh[:, tri[:, 2]]).sum(dim=-1)
            node_pseudo = torch.tanh(self.pseudo_proj(chi))
        vecs = [rtn] + [mom[:, i % k] for i in range(self.n_vec_shells)]
        node_vec = torch.stack(vecs, dim=1)                     # [ΣN,cv,3]
        collect = self._tap_collect()
        taps = {}
        if len(self.mp_layers) > 0:                            # it8 deep stack (ragged path)
            rhat = disp / dist.clamp_min(1e-8).unsqueeze(-1)
            h2, v2, taps = self._run_mp(node_inv[:, :cfg.routing_dim], node_vec,
                                        src, dst, rbf, rhat, M, collect=collect)
            node_inv = torch.cat([h2, node_inv[:, cfg.routing_dim:]], dim=-1)
            node_vec = v2
        elif collect:                                          # depth 0: pre-MP == final
            taps = {t: node_inv[:, :cfg.routing_dim] for t in collect}
        return dict(node_inv=node_inv, node_pseudo=node_pseudo,
                    node_vec=node_vec, moments=moments, taps=taps)

    # ─────────────── it12 scale-anchored band reads (encoder_decomposition_spec §2/§6) ───────────────
    def _tap_collect(self) -> frozenset:
        return frozenset(getattr(self.cfg, "band_tap", ()) or ())

    def band_reads_ragged(self, x: torch.Tensor, batch: torch.Tensor,
                          counts: torch.Tensor, anchor_pos: torch.Tensor,
                          live_mask: Optional[torch.Tensor] = None):
        """Per-band resolution-matched Euclidean KDE read (arm 4 F2+F3). Returns
        list of [ΣN, d_j] (d_j = 3, band 0 = 4), or None when reads are off.

        Per live band j: edge list at cutoff c_j = band_read_cutoffs[j] (the
        σ_{j−1} octave-reach rule — c_j doubles as the coarse count scale);
        features = log1p Gaussian-smoothed counts in the INNOVATION form
        [logc_{σ_j}, logc_{σ_j} − sg(logc_{σ_{j−1}})] (the sg() matches
        CUMULATIVE_SPEC's detached-prefix convention) ⊕ log1p(deg_j); band 0
        adds log1p(anchor radius). All statistics are functions of pairwise
        distances and |x − anchor| ⇒ E(3)-invariant, parity-even 0e; NO
        statistic with sub-σ_j resolution enters bands 0..nb−2 (F3). No new
        parameters. x/anchor_pos/cutoffs in BANK physical units.

        live_mask [B, nb] (optional): rows of graphs where band j is dead are
        zeroed; a band dead EVERYWHERE skips its edge build entirely (the
        gate-live cost rule, spec §2)."""
        from .ragged import radius_edges
        cfg = self.cfg
        cuts = getattr(cfg, "band_read_cutoffs", None)
        if cuts is None:
            return None
        nb = len(cfg.band_kmax)
        M = x.shape[0]
        fs = cfg.frame_scale if getattr(cfg, "physical_frame", False) else 1.0
        kcap = int(getattr(cfg, "band_read_knn_cap", 0))
        reads = []
        for j in range(nb):
            d_j = 3 + (1 if j == 0 else 0)
            if live_mask is not None and not bool(live_mask[:, j].any()):
                reads.append(x.new_zeros(M, d_j))
                continue
            c_j = float(cuts[j])
            sig_j = float(cfg.band_target_sigma[j]) * fs        # BANK units
            ei = radius_edges(x, batch, counts, c_j)            # [2,E] exact; the finest
            src, dst = ei[0], ei[1]                             # band's c_j ≤ cfg.cutoff
            d = (x[dst] - x[src]).norm(dim=-1)                  # could reuse+mask the
            if kcap > 0:                                        # encoder list (perf, later)
                src, dst, d = _knn_cap_edges(src, dst, d, kcap)
            gf = x.new_zeros(M).index_add_(0, dst, torch.exp(-d * d / (2.0 * sig_j * sig_j)))
            gc = x.new_zeros(M).index_add_(0, dst, torch.exp(-d * d / (2.0 * c_j * c_j)))
            logc_f = torch.log1p(gf)
            logc_c = torch.log1p(gc)
            deg = x.new_zeros(M).index_add_(0, dst, torch.ones_like(d))
            cols = [logc_f, logc_f - logc_c.detach(), torch.log1p(deg)]
            if j == 0:
                cols.append(torch.log1p((x - anchor_pos[batch]).norm(dim=-1)))
            r = torch.stack(cols, dim=-1)                       # [ΣN, d_j]
            if live_mask is not None:
                r = r * live_mask[:, j].to(r.dtype)[batch].unsqueeze(-1)
            reads.append(r)
        return reads

    def graph_pseudoscalar(self, enc: EncoderOut) -> torch.Tensor:
        """Pooled χ per graph [B] for the reflection audit / frame tiebreaker."""
        m = enc.node_mask.to(enc.node_pseudo.dtype).unsqueeze(-1)
        pooled = (enc.node_pseudo * m).sum(dim=1) / m.sum(dim=1).clamp_min(1e-8)
        return pooled.sum(dim=-1)                                # [B]
