"""SO(3) equivariance gate (E7.md §A) — the load-bearing property.

Runs on RefBackend / CPU in float64 for a tight 1e-8 tolerance. A GPU-gated check
confirms the cuet forward path is invariant end-to-end.
"""
import math
import pytest
import torch

from ..config import E7Config
from ..irreps_backend import RefBackend
from ..anchor import compute_anchor
from ..canonical_frame import canonical_frame, to_canonical
from ..equivariant_encoder import EquivariantEncoder, MOMENT_IRREPS
from ..model import E7Model

TOL = 1e-8


def random_proper_rotations(n, dtype=torch.float64, seed=0):
    g = torch.Generator().manual_seed(seed)
    out = []
    for _ in range(n):
        Q, _ = torch.linalg.qr(torch.randn(3, 3, generator=g, dtype=dtype))
        if torch.det(Q) < 0:
            Q[:, 0] = -Q[:, 0]
        out.append(Q)
    return out


def _setup(seed=0):
    torch.manual_seed(seed)
    cfg = E7Config(backend="ref")
    enc = EquivariantEncoder(cfg, RefBackend()).double()
    B, N = 4, 40
    pos = (torch.randn(B, N, 3) * torch.tensor([2.0, 1.0, 0.6])).double() + torch.randn(B, 1, 3).double()
    nm = torch.ones(B, N, dtype=torch.bool)
    return cfg, enc, pos, nm


def test_node_inv_invariant():
    _, enc, pos, nm = _setup()
    R = random_proper_rotations(1)[0]
    o = enc(pos, compute_anchor(pos, nm))
    oR = enc(torch.einsum("ij,bnj->bni", R, pos), compute_anchor(torch.einsum("ij,bnj->bni", R, pos), nm))
    assert (oR.node_inv - o.node_inv).abs().max() < TOL


def test_moments_equivariant():
    _, enc, pos, nm = _setup()
    be = RefBackend()
    R = random_proper_rotations(1, seed=3)[0]
    o = enc(pos, compute_anchor(pos, nm))
    pr = torch.einsum("ij,bnj->bni", R, pos)
    oR = enc(pr, compute_anchor(pr, nm))
    assert (oR.moments - be.rotate(o.moments, MOMENT_IRREPS, R)).abs().max() < TOL


def test_node_vec_corotates():
    _, enc, pos, nm = _setup()
    R = random_proper_rotations(1, seed=5)[0]
    o = enc(pos, compute_anchor(pos, nm))
    pr = torch.einsum("ij,bnj->bni", R, pos)
    oR = enc(pr, compute_anchor(pr, nm))
    assert (oR.node_vec - torch.einsum("ij,bncj->bnci", R, o.node_vec)).abs().max() < TOL


def test_pseudoscalar_rotation_invariant():
    _, enc, pos, nm = _setup()
    R = random_proper_rotations(1, seed=7)[0]
    o = enc(pos, compute_anchor(pos, nm))
    pr = torch.einsum("ij,bnj->bni", R, pos)
    oR = enc(pr, compute_anchor(pr, nm))
    assert (oR.node_pseudo - o.node_pseudo).abs().max() < TOL


def test_canonical_coords_invariant():
    """Density reconstruction is well-posed: canonical coords absorb the rotation."""
    _, _, pos, nm = _setup(seed=2)
    R = random_proper_rotations(1, seed=9)[0]
    a = compute_anchor(pos, nm)
    can = to_canonical(pos, canonical_frame(pos, a), a)
    pr = torch.einsum("ij,bnj->bni", R, pos)
    aR = compute_anchor(pr, nm)
    canR = to_canonical(pr, canonical_frame(pr, aR), aR)
    assert (canR - can).abs().max() < 1e-6


@pytest.mark.skipif(not torch.cuda.is_available(), reason="cuet needs CUDA")
def test_cuet_forward_invariant():
    torch.manual_seed(0)
    cfg = E7Config(backend="cuet")
    m = E7Model(cfg).cuda()
    if m.backend.name != "cuet":
        pytest.skip("cuet backend not selected")
    B, N = 4, 40
    pos = torch.randn(B, N, 3, device="cuda")
    nm = torch.ones(B, N, dtype=torch.bool, device="cuda")
    Q, _ = torch.linalg.qr(torch.randn(3, 3, device="cuda"))
    if torch.det(Q) < 0:
        Q[:, 0] = -Q[:, 0]
    o = m(pos, nm, decode=False)
    oR = m(torch.einsum("ij,bnj->bni", Q, pos), nm, decode=False)
    assert (oR.enc.node_inv - o.enc.node_inv).abs().max() < 1e-3  # fp32 tol
