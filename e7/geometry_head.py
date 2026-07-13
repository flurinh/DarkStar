"""Contract-v2 geometry head (it5): the decoder's own anchors.

Cross-band set attention over the slot CODES predicts every slot's center in the
normalized canonical frame — "K latent node anchors that can move and drag the
latents around", inferred instead of copied. The encoder's attention centroids
never reach the decode path at α=1 (acceptance: decode is bit-identical under
randomization of the encoder centers — tests/test_predicted_centers.py), so the
constellation must travel through the code bottleneck; this head is where the
inter-latent relationships get LEARNED rather than handed over.

Permutation-equivariant by construction: no positional encoding over slot index.
The only added token information is a band embedding — band membership is public
structure (like keep_mask), not geometry. Cross-band attention lets coarse slots
anchor the fine constellation hierarchically.
"""
from __future__ import annotations

from typing import Sequence, Tuple

import torch
import torch.nn as nn


class SlotGeometryHead(nn.Module):
    def __init__(self, slot_dim: int, num_bands: int, layers: int = 2, heads: int = 4,
                 model_dim: int = 0):
        super().__init__()
        d = model_dim or slot_dim                    # decoder-budget knob (cfg.geo_dim):
        self.in_proj = (nn.Identity() if d == slot_dim   # Identity keeps old ckpts loadable
                        else nn.Linear(slot_dim, d))
        self.band_emb = nn.Embedding(num_bands, d)
        self.blocks = nn.ModuleList(nn.ModuleDict(dict(
            ln1=nn.LayerNorm(d),
            attn=nn.MultiheadAttention(d, heads, batch_first=True),
            ln2=nn.LayerNorm(d),
            mlp=nn.Sequential(nn.Linear(d, d * 2), nn.GELU(),
                              nn.Linear(d * 2, d)),
        )) for _ in range(layers))
        self.out = nn.Linear(d, 3)
        nn.init.zeros_(self.out.weight)     # ĉ starts at the origin; the α-ramp and the
        nn.init.zeros_(self.out.bias)       # distill loss pull it out — never a wild init

    def forward(self, slotsets: Sequence) -> Tuple[torch.Tensor, ...]:
        """[SlotSet per band] → (ĉ [B,S_b,3] per band). Dead (padded) slots are masked
        out of the keys; k_min >= 2 guarantees at least one live key per sample."""
        toks = [self.in_proj(ss.codes) + self.band_emb.weight[l]
                for l, ss in enumerate(slotsets)]
        sizes = [t.shape[1] for t in toks]
        x = torch.cat(toks, dim=1)                            # [B, ΣS, D]
        pad = ~torch.cat([ss.keep_mask for ss in slotsets], dim=1)
        # all-dead row (every band content-gated OFF, it6): MHA with all keys padded
        # emits NaN — unmask key 0 as a sentinel; dead-slot outputs are unused anyway
        all_dead = pad.all(dim=1, keepdim=True)
        sent = torch.zeros_like(pad)
        sent[:, 0] = True
        pad = pad & ~(all_dead & sent)
        for blk in self.blocks:
            h = blk["ln1"](x)
            a, _ = blk["attn"](h, h, h, key_padding_mask=pad, need_weights=False)
            x = x + a
            x = x + blk["mlp"](blk["ln2"](x))
        c = self.out(x)                                       # [B, ΣS, 3]
        return tuple(c.split(sizes, dim=1))


class GlobalHead(nn.Module):
    """it6.1 (user): predict global scalars — log N and the log PCA-box half-extents
    (per-axis std of pos_can; the canonical axes ARE the PCA axes) — from EACH band's
    latent set ALONE. Every band views the same structure at its scale, so each must
    know the globals; the auxiliary loss enforces early learning, and these are the
    generative-time N/scale heads in embryo. Loss-side only — never a decode input."""

    def __init__(self, slot_dim: int, num_bands: int, hidden: int = 64):
        super().__init__()
        self.band_emb = nn.Embedding(num_bands, slot_dim)
        self.q = nn.Parameter(torch.randn(1, 1, slot_dim) * 0.02)
        self.att = nn.MultiheadAttention(slot_dim, 4, batch_first=True)
        self.mlp = nn.Sequential(nn.Linear(slot_dim, hidden), nn.GELU(),
                                 nn.Linear(hidden, 4))        # [logN, 3x log half-extent]

    def forward(self, ss, band: int) -> torch.Tensor:
        x = ss.codes + self.band_emb.weight[band]
        pad = ~ss.keep_mask
        all_dead = pad.all(dim=1, keepdim=True)               # gated-off band rows:
        sent = torch.zeros_like(pad)                          # sentinel key avoids NaN;
        sent[:, 0] = True                                     # rows masked in the loss
        pad = pad & ~(all_dead & sent)
        pooled, _ = self.att(self.q.expand(x.shape[0], 1, -1), x, x,
                             key_padding_mask=pad, need_weights=False)
        return self.mlp(pooled.squeeze(1))                    # [B,4]
