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


class EquivariantEncoder(nn.Module):
    def __init__(self, cfg: E7Config, backend: IrrepsBackend):
        super().__init__()
        self.cfg = cfg
        self.backend = backend
        self.cutoff = cfg.cutoff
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

    # ---- local geometry (dense, padded; O(N²) memory but N≤64) ----
    def _edges(self, pos, node_mask):
        B, N, _ = pos.shape
        disp = pos.unsqueeze(2) - pos.unsqueeze(1)              # [B,N,N,3] (i←j: row i, col j) = x_i - x_j
        dist = disp.norm(dim=-1)                                # [B,N,N]
        valid = node_mask.unsqueeze(1) & node_mask.unsqueeze(2)  # both real
        adj = (dist < self.cutoff) & valid
        adj = adj & ~torch.eye(N, dtype=torch.bool, device=pos.device).unsqueeze(0)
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

        node_inv = node_inv * nm.unsqueeze(-1).to(node_inv.dtype)
        node_pseudo = node_pseudo * nm.unsqueeze(-1).to(node_pseudo.dtype)
        node_vec = node_vec * nm.reshape(B, N, 1, 1).to(node_vec.dtype)

        return EncoderOut(
            node_inv=node_inv, node_pseudo=node_pseudo, node_vec=node_vec,
            moments=moments, node_mask=nm,
            routing_slice=cfg.routing_slice, physical_slice=cfg.physical_slice,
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

    def graph_pseudoscalar(self, enc: EncoderOut) -> torch.Tensor:
        """Pooled χ per graph [B] for the reflection audit / frame tiebreaker."""
        m = enc.node_mask.to(enc.node_pseudo.dtype).unsqueeze(-1)
        pooled = (enc.node_pseudo * m).sum(dim=1) / m.sum(dim=1).clamp_min(1e-8)
        return pooled.sum(dim=-1)                                # [B]
