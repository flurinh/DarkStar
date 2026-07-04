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
from .losses import rankme, active_k


class E7Model(nn.Module):
    def __init__(self, cfg: E7Config):
        super().__init__()
        self.cfg = cfg
        self.backend = make_backend(cfg.backend)
        self.encoder = EquivariantEncoder(cfg, self.backend)
        self.band_specs = cfg.band_specs()                     # coarse → fine pyramid (1 entry = single band)
        self.bands = nn.ModuleList([
            SpatialSlotAttention(
                kmax=spec.kmax, content_dim=cfg.slot_content_dim, slot_dim=cfg.slot_dim,
                num_iters=cfg.slot_iters, temperature=cfg.temperature,
                sinkhorn_iters=cfg.slot_sinkhorn_iters, content_weight=cfg.slot_content_weight,
                adaptive=cfg.slot_adaptive)
            for spec in self.band_specs])
        # ONE decoder SHARED across bands — same shape template rendered at each scale
        # (the self-similar generator; base_sigma sets the scale per band).
        # (B5/B6: dead chi_gate_dim / field_window knobs no longer plumbed through)
        self.decoder = AdditiveDensityDecoder(
            slot_dim=cfg.slot_dim, kernels_per_slot=cfg.kernels_per_slot,
            sigma_floor=cfg.sigma_floor, sigma_ceil=cfg.sigma_ceil,
            primitive=cfg.decoder_primitive, field_hidden=cfg.field_hidden,
            field_code_dim=cfg.field_code_dim)

    def forward(self, pos: torch.Tensor, node_mask: torch.Tensor, *,
                anchor: Optional[AnchorContext] = None,
                query: Optional[torch.Tensor] = None, decode: bool = True,
                frame=None) -> E7Output:
        if anchor is None:
            anchor = compute_anchor(pos, node_mask)            # ONCE, full cloud

        enc = self.encoder(pos, anchor)
        chi = self.encoder.graph_pseudoscalar(enc)             # [B] — MONITOR ONLY (reflection audit); never fed to decode
        if frame is None:                                      # B11: caller may pass the frame in
            frame = canonical_frame(pos, anchor)               # proper-rotation frame; does not use chi

        # canonical coords (SE(3)-invariant) are the SPATIAL signal the slots partition by
        pos_can = to_canonical(pos, frame, anchor)
        pos_can_n = pos_can / anchor.scale.reshape(-1, 1, 1).clamp_min(1e-8)
        content = torch.cat([enc.node_inv, enc.node_pseudo], dim=-1)          # invariants ⊕ 0o
        # one competitive band per pyramid level (coarse → fine), each at its region scale
        slotsets = [band(content, pos_can_n, anchor.node_mask, spec)
                    for band, spec in zip(self.bands, self.band_specs)]
        slots_out = SlotPyramidOut(levels=tuple(slotsets), relations=None)

        dec = None
        if decode:
            if query is None:
                query = pos_can_n                              # default: particle positions (normalized canonical)
            mixes, per_band = [], []
            for ss, spec in zip(slotsets, self.band_specs):
                bs = spec.region_sigma or self.cfg.sigma_ceil
                d, mix = self.decoder.decode_density(ss, query, base_sigma=bs)  # slot bottleneck only
                per_band.append(d)                             # PER-BAND density (cumulative built in the loss)
                mixes.append(mix)
            dec = DecoderOut(mixtures=tuple(mixes), density_at_query=tuple(per_band))

        s0 = slotsets[0]
        aux = {
            "rankme": rankme(s0),
            "active_k": active_k(s0, s0.attn),
            "chi_rms": float(chi.detach().pow(2).mean().clamp_min(0).sqrt()),
            "frame_conf": float(frame.confidence.mean()),
        }
        return E7Output(enc=enc, frame=frame, slots=slots_out, dec=dec, aux=aux)
