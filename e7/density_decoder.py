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
                 field_code_dim: int = 24, width_sigmoid: bool = False,
                 compose: str = "views", children_per_kernel: int = 4,
                 child_offset_alpha: float = 2.0, child_frac_floor: float = 0.0,
                 child_centroid: bool = False, child_width_mode: str = "parent",
                 mass_param: str = "amplitude"):
        # (B5/B6: the dead chi_gate_dim / field_window args were removed — the
        # former was never used, the latter never referenced by the body.)
        super().__init__()
        self.K = kernels_per_slot
        # ── it10 transport composition (e7/CUMULATIVE_SPEC.md §1) ──
        # Non-base bands REFINE the detached prefix: each prefix kernel splits into
        # c children whose softmax fractions sum its mass exactly (R1 structural),
        # offsets live in the parent's Mahalanobis ball, widths are parent-relative
        # with EXACT identity at raw zero (T14). Modules built ONLY for
        # compose != "views" so pre-it10 checkpoints strict-load byte-identically.
        assert compose in ("views", "transport"), compose
        assert child_width_mode in ("parent", "band"), child_width_mode
        self.compose = compose
        self.c_child = children_per_kernel
        self.child_alpha = child_offset_alpha
        self.child_frac_floor = child_frac_floor
        self.child_centroid = child_centroid
        self.child_width_mode = child_width_mode
        if compose == "transport":
            assert children_per_kernel >= 2, "transport needs >=2 children per kernel"
            h = max(slot_dim // 2, 16)
            c = children_per_kernel
            self.parent_embed = nn.Linear(11, h)          # φ_p featurization
            self.ctx_mix = nn.Linear(h, h)                # slot-context mixing (reuses trunk)
            self.child_frac = nn.Linear(h, c)             # zeros → uniform fractions
            self.child_off = nn.Linear(h, 3 * c)          # std 1e-2 → symmetry break (T22)
            self.child_prec = nn.Linear(h, 6 * c)         # zeros → identity widths
            nn.init.zeros_(self.child_frac.weight); nn.init.zeros_(self.child_frac.bias)
            nn.init.normal_(self.child_off.weight, std=1e-2); nn.init.zeros_(self.child_off.bias)
            nn.init.zeros_(self.child_prec.weight); nn.init.zeros_(self.child_prec.bias)
        # it9 audit fix: hard clamp on the width heads has EXACT-ZERO gradient at
        # saturation — Adam momentum overshoots into the dead zone and the kernel
        # width freezes for the rest of training (verified bit-exact over 3000
        # steps; the NLL prong's spike incentive actively drives into the bound).
        # Sigmoid-bounded mapping keeps a live gradient everywhere; init-matched
        # offsets (-1.8709 / -1.4084) reproduce the legacy value at raw=0.
        # False = legacy clamp so pre-it9 checkpoints evaluate byte-identically.
        self.width_sigmoid = width_sigmoid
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
        # ── it13 structural mass (it13_contract_repair_plan.md Phase 2) ──
        # head_weight logits become masked-softmax mass FRACTIONS π over the
        # band's S·K kernels; w_k = N̂·π_k/V_k ⇒ ∫ρ̂ = N̂ by construction (the
        # amplitude gauge and the it12 train/decode divergence both vanish;
        # widths become pure shape). N̂ = exp(count head on masked-mean pooled
        # trunk features) — a function of the bottleneck only; GT N stays a
        # loss target (prong 2b ≡ N̂ calibration, unchanged trainer math).
        # Modules built only in fraction mode → legacy ckpts strict-load.
        assert mass_param in ("amplitude", "fraction"), mass_param
        self.mass_param = mass_param
        if mass_param == "fraction":
            self.count_head = nn.Sequential(nn.Linear(h, h), nn.GELU(),
                                            nn.Linear(h, 1))
            nn.init.zeros_(self.count_head[-1].weight)
            nn.init.constant_(self.count_head[-1].bias, 4.0)   # e⁴ ≈ 55 ≈ mid-bank N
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
        prec_chol = None
        if self.anisotropic:
            # per-kernel lower-tri Cholesky of the precision (Σ⁻¹=LLᵀ), base scale 1/base_sigma.
            # diag>0 (softplus) sets per-axis inverse-width; off-diag rotates/shears the ellipsoid.
            raw = self.head_prec(z).reshape(B, S, self.K, 6)
            inv = 1.0 / max(base_sigma, 1e-4)
            if self.width_sigmoid:
                diag = (0.2 + 5.8 * torch.sigmoid(raw[..., :3] - 1.8709)) * inv
            else:
                diag = F.softplus(raw[..., :3] + 0.5).clamp(0.2, 6.0) * inv    # [B,S,K,3]
            off = torch.tanh(raw[..., 3:]) * inv                          # [B,S,K,3] bounded shear
            L = codes.new_zeros(B, S, self.K, 3, 3)
            L[..., 0, 0] = diag[..., 0]; L[..., 1, 1] = diag[..., 1]; L[..., 2, 2] = diag[..., 2]
            L[..., 1, 0] = off[..., 0]; L[..., 2, 0] = off[..., 1]; L[..., 2, 1] = off[..., 2]
            prec_chol = L

        if self.mass_param == "fraction":
            # it13: masked-softmax fractions × predicted count / kernel volume —
            # ∫ρ̂ = N̂ exactly for ANY widths; a fully-dead band renders zero.
            logit = self.head_weight(z).reshape(B, S * self.K)
            km = slots.keep_mask.unsqueeze(-1).expand(B, S, self.K).reshape(B, S * self.K)
            logit = logit.masked_fill(~km, float("-inf"))
            pi = torch.softmax(logit, dim=-1)
            pi = torch.nan_to_num(pi, nan=0.0).reshape(B, S, self.K)      # all-dead → 0
            keepf = slots.keep_mask.to(z.dtype).unsqueeze(-1)
            pool = (z * keepf).sum(1) / keepf.sum(1).clamp_min(1.0)       # [B,h]
            n_hat = self.count_head(pool).clamp(-2.0, 9.0).exp()          # [B,1] ∈ [e⁻²,e⁹]
            if prec_chol is not None:
                vol = (2.0 * math.pi) ** 1.5 \
                    / torch.diagonal(prec_chol, dim1=-2, dim2=-1).prod(-1).clamp_min(1e-30)
            else:
                vol = (2.0 * math.pi * (2.0 * log_sigma).exp()) ** 1.5
            weights = n_hat.unsqueeze(-1) * pi / vol
            weights = weights * slots.keep_mask.unsqueeze(-1).to(weights.dtype)
        else:
            weights = torch.nn.functional.softplus(self.head_weight(z)).reshape(B, S, self.K)
            weights = weights * slots.keep_mask.unsqueeze(-1).to(weights.dtype)
        return GaussianMixture(means=means, log_sigma=log_sigma, weights=weights,
                               chi_gate=means.new_zeros(B, S, self.K, 3),  # no global-χ carrier (leak removed)
                               keep_mask=slots.keep_mask, prec_chol=prec_chol)

    def refine(self, slots: SlotSet, parent_mix: GaussianMixture,
               sigma_prev: float, sigma_j: float) -> GaussianMixture:
        """it10 transport (CUMULATIVE_SPEC.md §1): split every kernel of the DETACHED
        prefix into c children. Mass is exact BY CONSTRUCTION (softmax fractions ×
        parent's analytic mass → child weights derived FROM mass, calibration-free);
        offsets live in the parent's Mahalanobis ball (α reach); widths are parent-
        relative with EXACT identity at raw zero, so C_j ≡ C_{j-1} at init (T14) and
        the semigroup residual starts at 0. All parent tensors are detached HERE —
        this is the sg[·] boundary of the cumulative composition (no gradient path
        from any band's loss into any coarser band's kernels, T15)."""
        assert self.compose == "transport", "refine() requires compose='transport'"
        assert parent_mix.prec_chol is not None, "transport needs anisotropic parents"
        assert slots.centers is not None
        B, Sp, Kp, _ = parent_mix.means.shape
        M, c = Sp * Kp, self.c_child
        mu_p = parent_mix.means.detach().reshape(B, M, 3)
        L_p = parent_mix.prec_chol.detach().reshape(B, M, 3, 3)
        w_p = parent_mix.weights.detach().reshape(B, M)
        keep_flat = parent_mix.keep_mask.unsqueeze(-1).expand(B, Sp, Kp).reshape(B, M)
        w_p = w_p * keep_flat.to(w_p.dtype)                     # dead parents → massless children
        diag_p = torch.diagonal(L_p, dim1=-2, dim2=-1)          # [B,M,3] > 0
        m_p = w_p * (2.0 * math.pi) ** 1.5 / diag_p.prod(-1).clamp_min(1e-30)

        # φ_p: parent geometry in band units (σ-ratio = the base_sigma conditioning
        # that keeps ONE shared head across bands — R6 self-similar grammar)
        offd_p = torch.stack([L_p[..., 1, 0], L_p[..., 2, 0], L_p[..., 2, 1]], dim=-1)
        d2 = ((mu_p.unsqueeze(2) - slots.centers.detach().unsqueeze(1)) ** 2).sum(-1)  # [B,M,S]
        live = slots.keep_mask.unsqueeze(1)                     # [B,1,S]
        d2m = d2.masked_fill(~live, float("inf"))
        any_live = live.any(dim=2)                              # [B,1] → broadcast over M
        near = d2m.argmin(dim=2)                                # [B,M] (0 if none live)
        c_near = torch.gather(slots.centers.detach(), 1,
                              near.unsqueeze(-1).expand(B, M, 3))
        rel = torch.where(any_live.unsqueeze(-1), (mu_p - c_near) / max(sigma_prev, 1e-8),
                          torch.zeros_like(mu_p))
        phi = torch.cat([m_p.clamp_min(1e-30).log().unsqueeze(-1),
                         diag_p.clamp_min(1e-30).log(),
                         offd_p * sigma_j,
                         rel,
                         torch.full_like(m_p, sigma_prev / max(sigma_j, 1e-8)).unsqueeze(-1)],
                        dim=-1)                                 # [B,M,11]
        # slot context: distance-gated mix of the band's LIVE slot codes through the
        # EXISTING shared trunk (gradients reach band-j codes → the encoder learns
        # from band j's loss through the refinement it drives)
        a = torch.softmax(-d2m / (2.0 * max(sigma_prev, 1e-8) ** 2), dim=2)
        a = torch.nan_to_num(a, nan=0.0)                        # all-dead-slot samples → zero ctx
        ctx = torch.einsum("bms,bsh->bmh", a, self.trunk(slots.codes))
        e_p = F.silu(self.parent_embed(phi) + self.ctx_mix(ctx))  # [B,M,h]

        f = torch.softmax(self.child_frac(e_p), dim=-1)         # [B,M,c] Σ=1 ⇒ R1 exact
        if self.child_frac_floor > 0:                           # T18 revival floor
            fm = self.child_frac_floor
            f = (1.0 - c * fm) * f + fm
        u = torch.tanh(self.child_off(e_p)).reshape(B, M, c, 3)
        if self.child_centroid:                                 # RG bookkeeping flag ONLY
            u = u - (f.unsqueeze(-1) * u).sum(dim=2, keepdim=True)
        # offset in the PARENT's Mahalanobis ball: μ_c = μ_p + α·(L_pᵀ)⁻¹ u
        Lt = L_p.transpose(-1, -2).unsqueeze(2).expand(B, M, c, 3, 3)
        x = torch.linalg.solve_triangular(Lt, u.unsqueeze(-1), upper=True).squeeze(-1)
        mu_c = mu_p.unsqueeze(2) + self.child_alpha * x         # [B,M,c,3]
        raw = self.child_prec(e_p).reshape(B, M, c, 6)
        if self.child_width_mode == "parent":                   # identity at raw 0 (T14)
            diag_c = diag_p.unsqueeze(2) * torch.exp(torch.tanh(raw[..., :3]) * math.log(6.0))
            offd_c = offd_p.unsqueeze(2) + torch.tanh(raw[..., 3:]) / max(sigma_j, 1e-8)
        else:                                                   # "band": raced fallback map
            diag_c = torch.exp(torch.tanh(raw[..., :3]) * math.log(6.0)) / max(sigma_j, 1e-8)
            offd_c = torch.tanh(raw[..., 3:]) / max(sigma_j, 1e-8)
        L_c = e_p.new_zeros(B, M, c, 3, 3)
        L_c[..., 0, 0] = diag_c[..., 0]; L_c[..., 1, 1] = diag_c[..., 1]; L_c[..., 2, 2] = diag_c[..., 2]
        L_c[..., 1, 0] = offd_c[..., 0]; L_c[..., 2, 0] = offd_c[..., 1]; L_c[..., 2, 1] = offd_c[..., 2]
        # weight FROM mass: mass(child i) = f_i · m_p exactly, whatever the widths do
        w_c = f * m_p.unsqueeze(-1) * diag_c.prod(-1) / (2.0 * math.pi) ** 1.5
        Mc = M * c
        return GaussianMixture(
            means=mu_c.reshape(B, Mc, 1, 3),
            log_sigma=e_p.new_zeros(B, Mc, 1),
            weights=w_c.reshape(B, Mc, 1),
            chi_gate=e_p.new_zeros(B, Mc, 1, 3),
            keep_mask=keep_flat.unsqueeze(-1).expand(B, M, c).reshape(B, Mc),
            prec_chol=L_c.reshape(B, Mc, 1, 3, 3))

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
        if self.width_sigmoid:
            diag = 0.1 + 1.9 * torch.sigmoid(s[..., :3] - 1.4084)                # small precision → WIDE support
        else:
            diag = F.softplus(s[..., :3] - 0.5).clamp(0.1, 2.0)                   # small precision → WIDE support
        off = torch.tanh(s[..., 3:]) * 0.5
        S_ = codes.new_zeros(B, S, 3, 3)
        S_[..., 0, 0] = diag[..., 0]; S_[..., 1, 1] = diag[..., 1]; S_[..., 2, 2] = diag[..., 2]
        S_[..., 1, 0] = off[..., 0]; S_[..., 2, 0] = off[..., 1]; S_[..., 2, 1] = off[..., 2]
        sl = torch.einsum("bsji,bsqj->bsqi", S_, l)                              # Sᵀl [B,S,Q,3]
        window = torch.exp(-0.5 * (sl * sl).sum(-1))                             # anisotropic locality cap (single non-neg gate is below)
        dens = F.softplus(raw) * window * slots.keep_mask.unsqueeze(-1).to(codes.dtype)  # [B,S,Q] non-negative
        return dens.sum(dim=1)                                                    # [B,Q] sum over slots


def smooth_mixture(mix: GaussianMixture, sigma: float) -> GaussianMixture:
    """The σ-inflation transform alone (Σ→Σ+σ²I + mass-conserving factor) — query-
    independent, so dense and ragged evaluation share it (it7 module 4)."""
    if sigma <= 0:
        return mix
    B, S, K, _ = mix.means.shape
    if mix.prec_chol is not None:
        L = mix.prec_chol.reshape(B * S * K, 3, 3)
        if not torch.isfinite(L).all():                        # diagnosable, not a
            raise RuntimeError("smooth_mixture: non-finite prec_chol "
                               "(upstream NaN — check loss/lr)")
        eye = torch.eye(3, device=L.device, dtype=L.dtype)
        # PUSH-THROUGH route (it9.5): P(I+σ²P)⁻¹ = L(I+σ²LᵀL)⁻¹Lᵀ — Cholesky +
        # triangular solves ONLY. Replaces the eigen route, whose batched GPU
        # eigh dies in cusolverDnXsyevBatched on sm_120 at batch ≳ 3.5k
        # (CUSOLVER_STATUS_INVALID_VALUE at step 0 of the it9.5 smoke; the
        # earlier battery rejected naive double-inversion and Woodbury for
        # fp32 cancellation — this form is products-only, no subtraction:
        # Q = I + σ²LᵀL ⪰ I is always well-posed, G = L·Lq⁻ᵀ, P₂ = GGᵀ is SPD
        # by construction, and the mass factor is EXACT:
        # w' = w·det(Q)^{-1/2} = w/Πdiag(Lq).
        Q = eye + (sigma ** 2) * (L.transpose(-1, -2) @ L)
        Lq = torch.linalg.cholesky(0.5 * (Q + Q.transpose(-1, -2)))
        GT = torch.linalg.solve_triangular(Lq, L.transpose(-1, -2), upper=False)
        P2 = GT.transpose(-1, -2) @ GT                             # = L Q⁻¹ Lᵀ
        P2 = 0.5 * (P2 + P2.transpose(-1, -2))
        # SELECTIVE relative jitter (it11 crash fix, codex-corrected): galaxy
        # canonical σ ~6e-3 → precisions ~1e6, where fp32 symmetrization rounding
        # (~eps·‖P2‖) makes cholesky hit a tiny negative eigenvalue. A BLANKET
        # jitter broke the heat-semigroup composition under extreme conditioning
        # (T10): mean-diagonal × 1e-6 can dwarf λ_min. So: factor with cholesky_ex
        # and floor ONLY the matrices that actually failed, escalating from 8·eps.
        # Exact for every choleskyable element; mass exact regardless (w_fac below
        # reads the FINAL L2).
        L2, info = torch.linalg.cholesky_ex(P2)
        if bool((info > 0).any()):
            dscale = P2.diagonal(dim1=-2, dim2=-1).mean(-1).clamp_min(1e-30)
            k = 8.0 * torch.finfo(P2.dtype).eps
            while bool((info > 0).any()):
                if k > 1.0:
                    raise RuntimeError("smooth_mixture: cholesky unrecoverable "
                                       "(upstream degeneracy — check widths/loss)")
                bad = (info > 0).to(P2.dtype).reshape(-1, 1, 1)
                P2 = P2 + bad * (k * dscale.reshape(-1, 1, 1)) * eye
                L2, info = torch.linalg.cholesky_ex(P2)
                k *= 8.0
        # Mass-exact weight factor from the FINAL L2 (codex finding, 2026-07-09):
        # deriving w_fac from Lq while jittering P2 afterwards broke m' = m under
        # conditioning. The exact identity is w' = w·det(L2)/det(L), which holds
        # for ANY L2 — jittered or not: the jitter perturbs SHAPE only, mass never
        # (T1/T13). Unjittered, det(L2) = det(L)/det(Lq) recovers the old factor.
        w_fac = (torch.diagonal(L2, dim1=-2, dim2=-1).prod(-1)
                 / torch.diagonal(L, dim1=-2, dim2=-1).prod(-1).clamp_min(1e-30)) \
            .reshape(B, S, K)
        return GaussianMixture(means=mix.means, log_sigma=mix.log_sigma,
                               weights=mix.weights * w_fac, chi_gate=mix.chi_gate,
                               keep_mask=mix.keep_mask,
                               prec_chol=L2.reshape(B, S, K, 3, 3))
    var = (2.0 * mix.log_sigma).exp() + sigma ** 2
    w_fac = ((2.0 * mix.log_sigma).exp() / var) ** 1.5
    return GaussianMixture(means=mix.means, log_sigma=0.5 * var.log(),
                           weights=mix.weights * w_fac, chi_gate=mix.chi_gate,
                           keep_mask=mix.keep_mask, prec_chol=None)


def mass_gate(mix: GaussianMixture, sel: torch.Tensor) -> GaussianMixture:
    """Zero the mixture's weights for de-selected samples (sel [B] bool) — the
    keep_mask trick at sample granularity. Gradient-inert where gated (w·0)."""
    w = mix.weights * sel.to(mix.weights.dtype).reshape(-1, 1, 1)
    return GaussianMixture(means=mix.means, log_sigma=mix.log_sigma, weights=w,
                           chi_gate=mix.chi_gate, keep_mask=mix.keep_mask,
                           prec_chol=mix.prec_chol)


def flat_kernels(mix: GaussianMixture) -> GaussianMixture:
    """[B,S,K,·] → kernel-granular [B,S·K,1,·] (keep_mask expanded per kernel) so
    mixtures of different slot counts concatenate on ONE axis."""
    B, S, K, _ = mix.means.shape
    M = S * K
    return GaussianMixture(
        means=mix.means.reshape(B, M, 1, 3),
        log_sigma=mix.log_sigma.reshape(B, M, 1),
        weights=mix.weights.reshape(B, M, 1),
        chi_gate=mix.chi_gate.reshape(B, M, 1, 3),
        keep_mask=mix.keep_mask.unsqueeze(-1).expand(B, S, K).reshape(B, M),
        prec_chol=None if mix.prec_chol is None else mix.prec_chol.reshape(B, M, 1, 3, 3))


def cat_kernels(a: GaussianMixture, b: GaussianMixture) -> GaussianMixture:
    """Concatenate two mixtures on the kernel axis (both flattened first)."""
    a, b = flat_kernels(a), flat_kernels(b)
    assert (a.prec_chol is None) == (b.prec_chol is None)
    return GaussianMixture(
        means=torch.cat([a.means, b.means], dim=1),
        log_sigma=torch.cat([a.log_sigma, b.log_sigma], dim=1),
        weights=torch.cat([a.weights, b.weights], dim=1),
        chi_gate=torch.cat([a.chi_gate, b.chi_gate], dim=1),
        keep_mask=torch.cat([a.keep_mask, b.keep_mask], dim=1),
        prec_chol=None if a.prec_chol is None
        else torch.cat([a.prec_chol, b.prec_chol], dim=1))


def assert_nonneg_mixture(mix: GaussianMixture, where: str = "") -> None:
    """T19 guard: signed fields must NEVER reach a log-scored prong — density_kl is
    silently UNBOUNDED BELOW on them (judge-verified: λ=−10 → loss −80.08, gradient
    +1 INTO the dig). Call sites are debug-mode (a .min() is a GPU sync)."""
    w = mix.weights * mix.keep_mask.unsqueeze(-1).to(mix.weights.dtype)
    assert float(w.min()) >= 0.0, \
        f"negative mixture weight reached a log-scored path ({where})"


def compose_cumulative(decoder, slotsets, base_mixes, band_specs, first_active,
                       base_scale: Optional[torch.Tensor] = None):
    """it10 masked cumsum over the band axis (CUMULATIVE_SPEC.md §1):

        C_j = cat( mass_gate(base_mixes[j], first_active == j),
                   decoder.refine(slotsets[j], C_{j-1}, σ_{j-1}, σ_j) )

    Per sample b: first_active(b)==j ⇒ the prefix has zero mass ⇒ every child is
    massless AND gradient-inert (∂w_c/∂θ ∝ m_p = 0) ⇒ C_j = that band's base render
    — EXACT per-sample base truncation with one refine call per band, no chain
    enumeration, valid under mixed-N ragged batches (R5). first_active(b)<j ⇒ the
    base half is gated to zero ⇒ C_j = children(C_{j-1}). Returns [C_0..C_{L-1}]."""
    cums = []
    C = None
    for j, (ss, bm, spec) in enumerate(zip(slotsets, base_mixes, band_specs)):
        if base_scale is not None:
            # base_mass_renorm (v2 flag): detached (N/m_base) rescale — cumulative
            # mass becomes EXACTLY N at zero query cost (R1 made literal)
            bm = GaussianMixture(means=bm.means, log_sigma=bm.log_sigma,
                                 weights=bm.weights * base_scale.reshape(-1, 1, 1),
                                 chi_gate=bm.chi_gate, keep_mask=bm.keep_mask,
                                 prec_chol=bm.prec_chol)
        base = mass_gate(bm, first_active == j)
        if C is None:
            C = flat_kernels(base)
        else:
            ch = decoder.refine(ss, C, band_specs[j - 1].target_sigma,
                                spec.target_sigma)
            C = cat_kernels(base, ch)
        cums.append(C)
    return cums


def mixture_mass(mix: GaussianMixture) -> torch.Tensor:
    """Analytic total mass per graph [B]: ∫ρ̂ = Σ_{s,k} w·(2π)^{3/2}·|Σ|^{1/2}.
    Anisotropic: |Σ|^{1/2} = 1/Πdiag(L) (Σ⁻¹ = LLᵀ). The Poisson-NLL normalizer
    (it9 prong 2) and the σ-slider's conserved quantity — closed form, no MC."""
    w = mix.weights * mix.keep_mask.unsqueeze(-1).to(mix.weights.dtype)   # [B,S,K]
    if mix.prec_chol is not None:
        detL = torch.diagonal(mix.prec_chol, dim1=-2, dim2=-1).prod(-1)   # [B,S,K]
        vol = (2.0 * math.pi) ** 1.5 / detL.clamp_min(1e-30)
    else:
        vol = (2.0 * math.pi * (2.0 * mix.log_sigma).exp()) ** 1.5
    return (w * vol).sum(dim=(1, 2))                                      # [B]


def eval_density_ragged(mix: GaussianMixture, query: torch.Tensor,
                        qbatch: torch.Tensor) -> torch.Tensor:
    """it7: query [ΣQ,3] + qbatch [ΣQ] → density [ΣQ]; each query sees ONLY its
    own graph's kernels (gather by qbatch — no cross-graph work, no padding)."""
    mu = mix.means[qbatch]                                      # [ΣQ,S,K,3]
    d = query.reshape(-1, 1, 1, 3) - mu
    if mix.prec_chol is not None:
        m = torch.einsum("qskji,qskj->qski", mix.prec_chol[qbatch], d)
        quad = (m ** 2).sum(dim=-1)                             # [ΣQ,S,K]
    else:
        sigma2 = (2.0 * mix.log_sigma).exp()[qbatch].clamp_min(1e-8)
        quad = (d ** 2).sum(dim=-1) / sigma2
    g = torch.exp(-0.5 * quad)
    w = (mix.weights * mix.keep_mask.unsqueeze(-1).to(mix.weights.dtype))[qbatch]
    return (w * g).sum(dim=(1, 2))                              # [ΣQ]


def eval_density_smoothed(mix: GaussianMixture, query: torch.Tensor,
                          sigma: float) -> torch.Tensor:
    """it6 P4: render the SAME mixture at coarser resolution σ — analytic Gaussian
    smoothing ρ ⊛ G_σ (per kernel Σ → Σ + σ²I, with the mass-conserving determinant
    factor). This is what decouples evaluation resolution from latent storage: one
    sharp mixture, scored at any σ; the coarse-σ terms keep long-range gradient
    (they widen every kernel's support) while fine-σ terms sharpen. σ<=0 = identity."""
    return eval_density(smooth_mixture(mix, sigma), query)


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
