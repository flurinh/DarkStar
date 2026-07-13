"""E7 forward assembly (Phase 0).

anchor → equivariant encoder → canonical frame → single-level competitive slots →
additive density decoder → E7Output. The SAME AnchorContext is computed once and
threaded into BOTH the encoder and the frame (the drift guard, E7.md §A); a masked
/ JEPA caller passes ``anchor=`` to reuse the full-cloud anchor instead of
recomputing it on the visible subset.

Import direction is ONE-WAY: e7 imports from model/*, nothing under model/* imports
e7 (keeps the e6 code loadable) — asserted by tests/test_regression_e6.py.
"""
from __future__ import annotations

import math
from dataclasses import replace
from typing import Optional

import torch
import torch.nn as nn

from .types import AnchorContext, E7Output, SlotPyramidOut, DecoderOut
from .config import E7Config
from .irreps_backend import make_backend
from .anchor import compute_anchor
from .canonical_frame import canonical_frame, to_canonical
from .equivariant_encoder import EquivariantEncoder
from .slots import SpatialSlotAttention
from .density_decoder import AdditiveDensityDecoder, eval_density
from .geometry_head import SlotGeometryHead, GlobalHead
from .losses import rankme, active_k


def compose_band_contents(cfg: E7Config, node_inv: torch.Tensor,
                          node_pseudo: torch.Tensor, taps, reads, scale_pn):
    """it12 per-band slot content (encoder_decomposition_spec §2) — ONE composer
    shared by the dense forward and both ragged trainer steps (parity by
    construction). Works on [.., C] tensors (flat [ΣN,C] or padded [B,N,C]).

      content_j = cat[ tap_h(j) | shared h,   # band-j codes cannot contain
                                              # content deeper than tap_j
                       physical (masked),     # bands ≥1 drop the BROADCAST
                                              # |dip|/|quad| under band_phys_mask
                       pseudoscalars,         # 0o bypass — chirality is scale-free
                       kde_j,                 # resolution-matched band read
                       log(2·R_rms/σ_j) ]     # explicit scale covariate

    taps: {tap: [.., routing_dim]} or None; reads: list of [.., d_j] or None;
    scale_pn: [..] = 2·R_rms per node in BANK physical units."""
    nb = len(cfg.band_kmax)
    rd = cfg.routing_dim
    routing = node_inv[..., :rd]
    phys = node_inv[..., rd:]
    band_tap = getattr(cfg, "band_tap", ()) or ()
    fs = cfg.frame_scale if getattr(cfg, "physical_frame", False) else 1.0
    mode = getattr(cfg, "band_read_mode", "augment")
    contents = []
    for j in range(nb):
        h = taps[band_tap[j]] if band_tap else routing
        p = phys
        if getattr(cfg, "band_phys_mask", False) and j >= 1 and phys.shape[-1] > 6:
            # zero (not slice) the broadcast columns — widths stay uniform, the
            # dominant coarse-impurity channel is cut (phys_pool cols 6,7)
            m = phys.new_ones(phys.shape[-1])
            m[6:] = 0.0
            p = phys * m
        scale_col = None
        if getattr(cfg, "band_scale_cond", True):
            sig_j = float(cfg.band_target_sigma[j]) * fs
            scale_col = (scale_pn / max(sig_j, 1e-8)).clamp_min(1e-8) \
                .log().unsqueeze(-1)
        if mode == "sliced" and j < nb - 1:
            # v2 purity dial: availability-pure coarse read — kde ⊕ 8-dim
            # routing stub ⊕ scale covariate only (band nb−1 keeps the full stack, F5)
            parts = [reads[j], h[..., :8]]
        else:
            parts = [h, p, node_pseudo]
            if reads is not None:
                parts.append(reads[j])
        if scale_col is not None:
            parts.append(scale_col)
        contents.append(torch.cat(parts, dim=-1))
    return contents


class E7Model(nn.Module):
    def __init__(self, cfg: E7Config):
        super().__init__()
        self.cfg = cfg
        self.backend = make_backend(cfg.backend)
        self.encoder = EquivariantEncoder(cfg, self.backend)
        self.band_specs = cfg.band_specs()                     # coarse → fine pyramid (1 entry = single band)
        # it12: per-band content width (legacy slot_content_dim when reads off)
        # and per-band adaptive slot-count exponent (addendum "divisor rule";
        # scalar 2/3 = legacy constant-fidelity K(N) ∝ N^(2/3))
        _exp = getattr(cfg, "slot_adaptive_exp", 2.0 / 3.0)
        if not isinstance(_exp, tuple):
            _exp = (float(_exp),) * len(self.band_specs)
        self.bands = nn.ModuleList([
            SpatialSlotAttention(
                kmax=spec.kmax, content_dim=cfg.band_content_dim(j), slot_dim=cfg.slot_dim,
                num_iters=cfg.slot_iters, temperature=cfg.temperature,
                sinkhorn_iters=cfg.slot_sinkhorn_iters, content_weight=cfg.slot_content_weight,
                adaptive=cfg.slot_adaptive, pos_features=cfg.pos_in_values,
                adaptive_exp=_exp[j])
            for j, spec in enumerate(self.band_specs)])
        # contract v2: anchors are INFERRED from codes, not copied from the encoder
        self.geometry = (SlotGeometryHead(cfg.slot_dim, len(self.band_specs),
                                          model_dim=cfg.geo_dim)
                         if cfg.predict_centers else None)
        self.global_head = (GlobalHead(cfg.slot_dim, len(self.band_specs))
                            if cfg.global_head > 0 else None)
        # ONE decoder SHARED across bands — same shape template rendered at each scale
        # (the self-similar generator; base_sigma sets the scale per band).
        # (B5/B6: dead chi_gate_dim / field_window knobs no longer plumbed through)
        # it9.5 siamese second arm (user): e6a relaxation trunk, wired when
        # struct_weight > 0 — reads ONLY {codes, ĉ, keep} in the shared
        # canonical frame (contract v2), like the density trunk
        self.structure = None
        if getattr(cfg, "struct_weight", 0.0) > 0:
            from .structure_decoder import StructureDecoder
            self.structure = StructureDecoder(
                slot_dim=cfg.slot_dim, n_steps=getattr(cfg, "struct_steps", 5),
                cutoff=1.0,
                checkpoint_steps=getattr(cfg, "struct_checkpoint", True))
        self.decoder = AdditiveDensityDecoder(
            slot_dim=cfg.slot_dim, kernels_per_slot=cfg.kernels_per_slot,
            sigma_floor=cfg.sigma_floor, sigma_ceil=cfg.sigma_ceil,
            primitive=cfg.decoder_primitive, field_hidden=cfg.field_hidden,
            field_code_dim=cfg.field_code_dim,
            width_sigmoid=getattr(cfg, "width_sigmoid", False),
            compose=getattr(cfg, "compose", "views"),
            children_per_kernel=getattr(cfg, "children_per_kernel", 4),
            child_offset_alpha=getattr(cfg, "child_offset_alpha", 2.0),
            child_frac_floor=getattr(cfg, "child_frac_floor", 0.0),
            child_centroid=getattr(cfg, "child_centroid", False),
            child_width_mode=getattr(cfg, "child_width_mode", "parent"),
            mass_param=getattr(cfg, "mass_param", "amplitude"))

    def decode_bands(self, slotsets, query: torch.Tensor, center_alpha: float = 1.0,
                     pred_centers=None):
        """Render every band at the query points → (DecoderOut, pred_centers|None).

        Contract v2 (cfg.predict_centers): kernels anchor on ĉ = geometry(codes). The
        encoder centroids are blended in ONLY during the training α-ramp; at α=1 they
        are structurally out of the path (bit-independence — test_predicted_centers)."""
        use = list(slotsets)
        if self.geometry is not None:
            if pred_centers is None:
                pred_centers = self.geometry(use)
            a = float(min(max(center_alpha, 0.0), 1.0))
            use = [replace(ss, centers=(ph if a >= 1.0
                                        else (1.0 - a) * ss.centers + a * ph))
                   for ss, ph in zip(use, pred_centers)]
        if getattr(self.cfg, "compose", "views") == "transport":
            # it10 (CUMULATIVE_SPEC.md §5.4): density_at_query[j] is the CUMULATIVE
            # C_j — a documented semantic change: eval_info_matrix off-diagonals
            # become refinement curves (the intended reading).
            from .density_decoder import compose_cumulative
            base_mixes = [self.decoder(ss, base_sigma=(spec.region_sigma or self.cfg.sigma_ceil))
                          for ss, spec in zip(use, self.band_specs)]
            act_any = torch.stack([ss.keep_mask.any(dim=1) for ss in use], dim=1)
            first_active = act_any.to(torch.uint8).argmax(dim=1)
            cums = compose_cumulative(self.decoder, use, base_mixes,
                                      self.band_specs, first_active)
            per_band = [eval_density(C, query) for C in cums]
            return DecoderOut(mixtures=tuple(cums),
                              density_at_query=tuple(per_band)), pred_centers
        mixes, per_band = [], []
        for ss, spec in zip(use, self.band_specs):
            bs = spec.region_sigma or self.cfg.sigma_ceil
            d, mix = self.decoder.decode_density(ss, query, base_sigma=bs)  # slot bottleneck only
            per_band.append(d)                             # PER-BAND density (cumulative built in the loss)
            mixes.append(mix)
        return DecoderOut(mixtures=tuple(mixes), density_at_query=tuple(per_band)), pred_centers

    def _dense_band_reads(self, pos: torch.Tensor, node_mask: torch.Tensor,
                          anchor_pos: torch.Tensor):
        """Dense adapter for the it12 kde reads: flatten live nodes → the ONE
        ragged implementation → scatter back to padded [B,N,d_j] (parity by
        construction; padded rows stay zero)."""
        if getattr(self.cfg, "band_read_cutoffs", None) is None:
            return None
        B, N, _ = pos.shape
        nm = node_mask.to(torch.bool)
        counts = nm.sum(dim=1)
        x = pos[nm]                                            # [ΣN,3] b-major order
        batch = torch.arange(B, device=pos.device).unsqueeze(1).expand(B, N)[nm]
        reads = self.encoder.band_reads_ragged(x, batch, counts, anchor_pos)
        out = []
        for r in reads:
            pad = pos.new_zeros(B, N, r.shape[-1])
            pad[nm] = r
            out.append(pad)
        return out

    def band_density(self, slotsets, level: int, query: torch.Tensor,
                     center_alpha: float = 1.0) -> torch.Tensor:
        """One band's density through the FULL decode path (geometry head included) —
        the usage probes must perturb codes through ĉ, not around it."""
        dec, _ = self.decode_bands(slotsets, query, center_alpha=center_alpha)
        return dec.density_at_query[level]

    def forward(self, pos: torch.Tensor, node_mask: torch.Tensor, *,
                anchor: Optional[AnchorContext] = None,
                query: Optional[torch.Tensor] = None, decode: bool = True,
                frame=None, center_alpha: float = 1.0) -> E7Output:
        if anchor is None:
            anchor = compute_anchor(pos, node_mask)            # ONCE, full cloud

        enc = self.encoder(pos, anchor)
        chi = self.encoder.graph_pseudoscalar(enc)             # [B] — MONITOR ONLY (reflection audit); never fed to decode
        if frame is None:                                      # B11: caller may pass the frame in
            frame = canonical_frame(pos, anchor)               # proper-rotation frame; does not use chi

        # canonical coords (SE(3)-invariant) are the SPATIAL signal the slots partition by
        pos_can = to_canonical(pos, frame, anchor)
        if self.cfg.physical_frame:
            # it6: NO per-sample normalization — frame_scale is a global constant
            # (zero per-sample info; extent must travel through the codes)
            pos_can_n = pos_can / self.cfg.frame_scale
        else:
            pos_can_n = pos_can / anchor.scale.reshape(-1, 1, 1).clamp_min(1e-8)
        if self.cfg.band_reads_active:
            # it12 scale-anchored band reads: per-band content (taps ⊕ masked
            # physical ⊕ pseudo ⊕ kde_j ⊕ scale covariate) — same composer as
            # the ragged trainer steps
            reads = self._dense_band_reads(pos, anchor.node_mask, anchor.anchor)
            B_, N_ = pos.shape[0], pos.shape[1]
            scale_pn = (2.0 * anchor.scale).reshape(B_, 1).expand(B_, N_)
            contents = compose_band_contents(self.cfg, enc.node_inv, enc.node_pseudo,
                                             enc.taps, reads, scale_pn)
            nmf = anchor.node_mask.unsqueeze(-1)
            slotsets = [band(c * nmf.to(c.dtype), pos_can_n, anchor.node_mask, spec)
                        for band, c, spec in zip(self.bands, contents, self.band_specs)]
        else:
            content = torch.cat([enc.node_inv, enc.node_pseudo], dim=-1)      # invariants ⊕ 0o
            # one competitive band per pyramid level (coarse → fine), each at its region scale
            slotsets = [band(content, pos_can_n, anchor.node_mask, spec)
                        for band, spec in zip(self.bands, self.band_specs)]
        if self.cfg.physical_frame:
            # it6 CONTENT GATE: a band exists for a sample only if the sample spans
            # >= γ target-widths at that scale (an N=8 constellation is one blob to an
            # 8 Mpc band — its coarse latents are OFF, not repurposed as fine capacity).
            # anchor.scale (Mpc) is used ONLY as this gate — never as a normalizer.
            for j, spec in enumerate(self.band_specs):
                if (getattr(self.cfg, "compose", "views") == "transport"
                        and j == len(self.band_specs) - 1):
                    continue        # it10: finest band ALWAYS live (band_suffix fallback —
                    #                 a sample must never lose every band; measured 36%
                    #                 of N=8 galaxy views would otherwise go dead)
                sig_mpc = spec.target_sigma * self.cfg.frame_scale
                act = (2.0 * anchor.scale >= self.cfg.band_gate_gamma * sig_mpc)   # [B]
                if not bool(act.all()):
                    slotsets[j] = replace(slotsets[j],
                                      keep_mask=slotsets[j].keep_mask & act.unsqueeze(1))
        slots_out = SlotPyramidOut(levels=tuple(slotsets), relations=None)

        dec, pred_centers = None, None
        if decode:
            if query is None:
                query = pos_can_n                              # default: particle positions (normalized canonical)
            dec, pred_centers = self.decode_bands(slotsets, query, center_alpha=center_alpha)

        s0 = slotsets[0]
        aux = {
            "rankme": rankme(s0),
            "active_k": active_k(s0, s0.attn),
            "chi_rms": float(chi.detach().pow(2).mean().clamp_min(0).sqrt()),
            "frame_conf": float(frame.confidence.mean()),
        }
        return E7Output(enc=enc, frame=frame, slots=slots_out, dec=dec, aux=aux,
                        pred_centers=pred_centers)
