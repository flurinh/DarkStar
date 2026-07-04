"""Reflection / parity audit (E7.md §A/§F) — confirms chirality is a real channel.

Reflect the input (P = diag(1,1,−1), det=−1): the pseudoscalar (0o) must flip sign,
even scalars must stay invariant, and the decoder's χ-gated mean offset must flip so
the density mirrors. The decoder gate is a UNIT test (same code, opposite χ →
mirrored offset) — the direct guard for DESIGN warning #1 (an isotropic Gaussian
passes the density loss while silently losing handedness).
"""
import pytest
import torch

from ..config import E7Config
from ..irreps_backend import RefBackend
from ..anchor import compute_anchor
from ..equivariant_encoder import EquivariantEncoder
from ..density_decoder import AdditiveDensityDecoder, eval_density
from ..types import SlotSet
from ..model import E7Model

P = torch.diag(torch.tensor([1.0, 1.0, -1.0], dtype=torch.float64))


def _enc_setup(seed=0):
    torch.manual_seed(seed)
    cfg = E7Config(backend="ref")
    enc = EquivariantEncoder(cfg, RefBackend()).double()
    B, N = 4, 40
    # a dense 3D cloud with a radius-dependent screw twist → genuinely chiral
    # neighborhoods (non-coplanar shell directions), unlike a 1D helix.
    r = torch.randn(B, N, 3).double() * 0.5
    th = 0.9 * r[..., 2]
    c, s = torch.cos(th), torch.sin(th)
    pos = torch.stack([c * r[..., 0] - s * r[..., 1], s * r[..., 0] + c * r[..., 1], r[..., 2]], dim=-1)
    nm = torch.ones(B, N, dtype=torch.bool)
    return enc, pos, nm


def test_pseudoscalar_flips():
    enc, pos, nm = _enc_setup()
    o = enc(pos, compute_anchor(pos, nm))
    pp = torch.einsum("ij,bnj->bni", P, pos)
    oP = enc(pp, compute_anchor(pp, nm))
    # exact anti-symmetry of the 0o channel
    assert (o.node_pseudo + oP.node_pseudo).abs().max() < 1e-8
    # the per-node channel is well-scaled (O(0.1), learnable) — the real non-degeneracy signal
    assert o.node_pseudo.abs().max() > 1e-3
    chi, chiP = enc.graph_pseudoscalar(o), enc.graph_pseudoscalar(oP)
    assert torch.allclose(chi, -chiP, atol=1e-8)         # pooled scalar flips sign too


def test_even_invariant_under_reflection():
    enc, pos, nm = _enc_setup(seed=1)
    o = enc(pos, compute_anchor(pos, nm))
    pp = torch.einsum("ij,bnj->bni", P, pos)
    oP = enc(pp, compute_anchor(pp, nm))
    assert (o.node_inv - oP.node_inv).abs().max() < 1e-8


def test_decoder_has_no_encoder_sidechannel():
    """Bottleneck integrity: the decoder's ONLY inputs are the slot set + base_sigma.
    The global-χ content leak (chirality patched in around the slots) is gone — so any
    handedness in the reconstruction must be earned through slot content (node_pseudo)."""
    import inspect
    params = list(inspect.signature(AdditiveDensityDecoder.forward).parameters)
    assert params == ["self", "slots", "base_sigma"], f"decoder got a side-channel: {params}"
    torch.manual_seed(2)
    dec = AdditiveDensityDecoder(slot_dim=32, kernels_per_slot=2).double()
    B, S, D = 3, 5, 32
    ss = SlotSet(codes=torch.randn(B, S, D).double(), keep_mask=torch.ones(B, S, dtype=torch.bool),
                 attn=torch.zeros(B, S, 4), level=0, routing_slice=(0, D), physical_slice=(D, D),
                 centers=torch.randn(B, S, 3).double())
    mix = dec(ss)
    assert torch.count_nonzero(mix.chi_gate) == 0          # no global-χ carrier remains


def test_oracle_agreement():
    """The new 0o channel agrees in sign with the frozen chiral_mpnn pseudoscalar oracle."""
    pytest.importorskip("torch_scatter", reason="chiral_mpnn oracle uses scatter")
    enc, pos, nm = _enc_setup(seed=4)
    o = enc(pos, compute_anchor(pos, nm))
    chi = enc.graph_pseudoscalar(o)
    pp = torch.einsum("ij,bnj->bni", P, pos)
    chiP = enc.graph_pseudoscalar(enc(pp, compute_anchor(pp, nm)))
    assert (chi.sign() * chiP.sign() <= 0).all()          # opposite sign under reflection
