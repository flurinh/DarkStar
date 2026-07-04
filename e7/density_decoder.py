"""Additive per-slot density decoder (E7.md §D).

Each live slot emits a few Gaussians in the CANONICAL frame; the sum over slots is
the predicted density. The decoder is deliberately TINY (shallow heads, few
kernels) so it cannot ignore the slots and reconstruct from a global prior — the
classic latent-collapse failure a strong decoder causes.

Chirality status (ARCHITECTURE.md T1/B5 — read before trusting parity here):
the χ-gated mean offset that used to be the reflection-odd carrier was REMOVED
as a content leak; ``GaussianMixture.chi_gate`` is now always zeros. The only
surviving parity pathway is whatever 0o content the slot CODES carry into
``head_mean`` — and that pathway is not structurally guaranteed (the 0o
channels pass through a biased Linear + LayerNorm in the slot module). If the
data's handedness matters at decode time, a real slot-level parity term must
be re-introduced. Weight (mass ≥ 0) and width are reflection-even 0e; the
mixture is non-negative everywhere, matching the cumulative low-pass target.
"""
from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .types import CanonicalFrame, GaussianMixture, SlotSet


class AdditiveDensityDecoder(nn.Module):
    def __init__(self, slot_dim: int, kernels_per_slot: int = 1,
                 sigma_floor: float = 0.25, sigma_ceil: float = 1.5,
                 primitive: str = "anisotropic", field_hidden: int = 64,
                 field_code_dim: int = 24):
        # (B5/B6: the dead chi_gate_dim / field_window args were removed — the
        # former was never used, the latter never referenced by the body.)
        super().__init__()
        self.K = kernels_per_slot
        self.log_sfloor = math.log(sigma_floor)
        self.log_sceil = math.log(sigma_ceil)
        self.primitive = primitive                        # 'isotropic' | 'anisotropic' | 'field'
        self.anisotropic = primitive == "anisotropic"
        h = max(slot_dim // 2, 16)
        self.trunk = nn.Sequential(nn.Linear(slot_dim, h), nn.ReLU())
        self.head_mean = nn.Linear(h, self.K * 3)         # kernel offset from the slot center
        self.head_logsigma = nn.Linear(h, self.K)         # isotropic fallback
        self.head_prec = nn.Linear(h, self.K * 6)         # anisotropic: lower-tri precision Cholesky
        self.head_weight = nn.Linear(h, self.K)
        if primitive == "field":
            # LEARNABLE SHAPE: one shared implicit field g((q−μ)/σ, code) → density, so a slot
            # can become a ring / filament / blob — whatever its region is — with NO hardcoded
            # shape family. Shared across bands = self-similar generator (σ sets the scale).
            self.field_pe_freqs = 5                            # Fourier features on l (MLPs can't learn a ring raw)
            pe_dim = 3 + 3 * 2 * self.field_pe_freqs
            self.field_proj = nn.Linear(slot_dim, field_code_dim)
            self.field_g = nn.Sequential(                      # SINGLE non-negativity gate (softplus at the end)
                nn.Linear(pe_dim + field_code_dim, field_hidden), nn.SiLU(),
                nn.Linear(field_hidden, field_hidden), nn.SiLU(),
                nn.Linear(field_hidden, field_hidden), nn.SiLU(),
                nn.Linear(field_hidden, 1))
            # locality is a WIDE, ANISOTROPIC, code-conditioned cap — NOT a spherical window.
            # A fixed isotropic window would attenuate exactly the off-center, non-spherical mass
            # a ring/filament needs → it would put the Gaussian assumption back in as a mask.
            self.field_support = nn.Linear(slot_dim, 6)       # lower-tri Cholesky of the support precision

    def forward(self, slots: SlotSet, base_sigma: float = 1.0) -> GaussianMixture:
        # NO global-χ / frame side-channel: the decoder's ONLY inputs are the slot bottleneck
        # (codes + centers) and the base_sigma config. Chirality must be earned by the slots —
        # node_pseudo (0o) is already aggregated into the codes — not patched in globally
        # (that was a content leak: it let the slots stay blind to handedness).
        codes = slots.codes                                # [B,S,D]
        B, S, _ = codes.shape
        z = self.trunk(codes)                              # [B,S,h]
        means = self.head_mean(z).reshape(B, S, self.K, 3)
        if slots.centers is not None:
            means = means * 0.3 * base_sigma + slots.centers.unsqueeze(2)
        log_sigma = self.head_logsigma(z).reshape(B, S, self.K)
        log_sigma = self.log_sfloor + (self.log_sceil - self.log_sfloor) * torch.sigmoid(log_sigma)
        weights = torch.nn.functional.softplus(self.head_weight(z)).reshape(B, S, self.K)
        weights = weights * slots.keep_mask.unsqueeze(-1).to(weights.dtype)

        prec_chol = None
        if self.anisotropic:
            # per-kernel lower-tri Cholesky of the precision (Σ⁻¹=LLᵀ), base scale 1/base_sigma.
            # diag>0 (softplus) sets per-axis inverse-width; off-diag rotates/shears the ellipsoid.
            raw = self.head_prec(z).reshape(B, S, self.K, 6)
            inv = 1.0 / max(base_sigma, 1e-4)
            diag = F.softplus(raw[..., :3] + 0.5).clamp(0.2, 6.0) * inv    # [B,S,K,3]
            off = torch.tanh(raw[..., 3:]) * inv                          # [B,S,K,3] bounded shear
            L = codes.new_zeros(B, S, self.K, 3, 3)
            L[..., 0, 0] = diag[..., 0]; L[..., 1, 1] = diag[..., 1]; L[..., 2, 2] = diag[..., 2]
            L[..., 1, 0] = off[..., 0]; L[..., 2, 0] = off[..., 1]; L[..., 2, 1] = off[..., 2]
            prec_chol = L
        return GaussianMixture(means=means, log_sigma=log_sigma, weights=weights,
                               chi_gate=means.new_zeros(B, S, self.K, 3),  # no global-χ carrier (leak removed)
                               keep_mask=slots.keep_mask, prec_chol=prec_chol)

    def decode_density(self, slots: SlotSet, query: torch.Tensor, base_sigma: float = 1.0):
        """Render this band's density at the query points. Returns (density[B,Q], mix_or_None).
        Primitive-agnostic: Gaussian mixture (mix returned for viz) or learnable field (None)."""
        if self.primitive == "field":
            return self._field_density(slots, query, base_sigma), None
        mix = self.forward(slots, base_sigma)
        return eval_density(mix, query), mix

    def _field_density(self, slots: SlotSet, query: torch.Tensor, base_sigma: float) -> torch.Tensor:
        codes, centers = slots.codes, slots.centers          # [B,S,D], [B,S,3]
        B, S, _ = codes.shape
        Q = query.shape[1]
        l = (query.unsqueeze(1) - centers.unsqueeze(2)) / max(base_sigma, 1e-4)   # [B,S,Q,3] local coord
        # Fourier features on l so the MLP can represent a ring / periodic radial shape
        freqs = (2.0 ** torch.arange(self.field_pe_freqs, device=l.device, dtype=l.dtype)) * math.pi
        lf = l.unsqueeze(-1) * freqs                                              # [B,S,Q,3,F]
        pe = torch.cat([l, lf.sin().flatten(-2), lf.cos().flatten(-2)], dim=-1)   # [B,S,Q, 3+3·2F]
        cp = self.field_proj(codes).unsqueeze(2).expand(B, S, Q, -1)              # [B,S,Q,fcd]
        raw = self.field_g(torch.cat([pe, cp], dim=-1)).squeeze(-1)              # [B,S,Q] shape function
        # ANISOTROPIC learned support (wide init) — window = exp(−½‖Sᵀl‖²), S code-conditioned.
        s = self.field_support(codes)                                            # [B,S,6]
        diag = F.softplus(s[..., :3] - 0.5).clamp(0.1, 2.0)                       # small precision → WIDE support
        off = torch.tanh(s[..., 3:]) * 0.5
        S_ = codes.new_zeros(B, S, 3, 3)
        S_[..., 0, 0] = diag[..., 0]; S_[..., 1, 1] = diag[..., 1]; S_[..., 2, 2] = diag[..., 2]
        S_[..., 1, 0] = off[..., 0]; S_[..., 2, 0] = off[..., 1]; S_[..., 2, 1] = off[..., 2]
        sl = torch.einsum("bsji,bsqj->bsqi", S_, l)                              # Sᵀl [B,S,Q,3]
        window = torch.exp(-0.5 * (sl * sl).sum(-1))                             # anisotropic locality cap (single non-neg gate is below)
        dens = F.softplus(raw) * window * slots.keep_mask.unsqueeze(-1).to(codes.dtype)  # [B,S,Q] non-negative
        return dens.sum(dim=1)                                                    # [B,Q] sum over slots


def eval_density(mix: GaussianMixture, query: torch.Tensor) -> torch.Tensor:
    """Σ_s keep_s Σ_k w·exp(−½ Mahalanobis). query [B,Q,3] canonical frame → [B,Q].
    Anisotropic (prec_chol): Mahalanobis = ‖Lᵀ(q−μ)‖². Isotropic fallback otherwise."""
    B, S, K, _ = mix.means.shape
    q = query.reshape(B, 1, 1, query.shape[1], 3)          # [B,1,1,Q,3]
    mu = mix.means.unsqueeze(3)                             # [B,S,K,1,3]
    d = q - mu                                             # [B,S,K,Q,3]
    if mix.prec_chol is not None:
        # m_i = Σ_j L[j,i] d_j = (Lᵀ d)_i ; Mahalanobis = ‖m‖²
        m = torch.einsum("bskji,bskqj->bskqi", mix.prec_chol, d)
        quad = (m ** 2).sum(dim=-1)                         # [B,S,K,Q]
    else:
        d2 = (d ** 2).sum(dim=-1)
        sigma2 = (2.0 * mix.log_sigma).exp().unsqueeze(-1).clamp_min(1e-8)
        quad = d2 / sigma2
    g = torch.exp(-0.5 * quad)                              # [B,S,K,Q]
    w = (mix.weights * mix.keep_mask.unsqueeze(-1).to(mix.weights.dtype)).unsqueeze(-1)  # [B,S,K,1]
    return (w * g).sum(dim=(1, 2))                          # [B,Q]
