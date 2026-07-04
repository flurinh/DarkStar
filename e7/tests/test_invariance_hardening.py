"""Phase-A invariance hardening (roadmap): the partition/centers the DECODER sees must
be permutation-invariant and SE(3)-invariant, and the frame must flag its own degeneracy.
These test quantities the encoder-only so3 check misses (centers, assignment, frame)."""
import pytest
import torch

from ..config import E7Config
from ..model import E7Model
from ..anchor import compute_anchor
from ..canonical_frame import canonical_frame
from ..slots import _fps_init


def _aniso_cloud(B, N, seed=0):
    g = torch.Generator().manual_seed(seed)
    return (torch.randn(B, N, 3, generator=g, dtype=torch.float64)
            * torch.tensor([2.0, 1.0, 0.5], dtype=torch.float64)) + \
        torch.randn(B, 1, 3, generator=g, dtype=torch.float64)


def _rot(seed=1):
    g = torch.Generator().manual_seed(seed)
    Q, _ = torch.linalg.qr(torch.randn(3, 3, generator=g, dtype=torch.float64))
    if torch.det(Q) < 0:
        Q[:, 0] = -Q[:, 0]
    return Q


def test_fps_seed_permutation_invariant():
    """The pure FPS seeds must be identical under node permutation (the bug fix)."""
    torch.manual_seed(0)
    coords = torch.randn(2, 50, 3, dtype=torch.float64)
    mask = torch.ones(2, 50, dtype=torch.bool)
    perm = torch.randperm(50)
    s1 = _fps_init(coords, mask, 6)
    s2 = _fps_init(coords[:, perm], mask, 6)
    assert (s1 - s2).abs().max() < 1e-9


def _model():
    torch.manual_seed(7)
    return E7Model(E7Config(backend="ref")).double()


def test_partition_permutation_invariant():
    m = _model()
    pos = _aniso_cloud(3, 40)
    nm = torch.ones(3, 40, dtype=torch.bool)
    perm = torch.randperm(40)
    torch.manual_seed(123); o1 = m(pos, nm, decode=False)
    torch.manual_seed(123); o2 = m(pos[:, perm], nm, decode=False)
    for j in range(len(o1.slots.levels)):
        c1, c2 = o1.slots.levels[j].centers, o2.slots.levels[j].centers
        assert (c1 - c2).abs().max() < 1e-6, f"band {j} centers not permutation-invariant"
        a1 = o1.slots.levels[j].attn.argmax(1)
        a2 = o2.slots.levels[j].attn.argmax(1)
        assert (a1[:, perm] == a2).float().mean() > 0.99


def test_centers_and_assignment_so3_invariant():
    """The decoder consumes centers + assignment (canonical frame) — assert THOSE are
    rotation-invariant, not just node_inv."""
    m = _model()
    pos = _aniso_cloud(3, 40, seed=2)
    nm = torch.ones(3, 40, dtype=torch.bool)
    R = _rot(3)
    torch.manual_seed(55); o1 = m(pos, nm, decode=False)
    torch.manual_seed(55); o2 = m(torch.einsum("ij,bnj->bni", R, pos), nm, decode=False)
    for j in range(len(o1.slots.levels)):
        c1, c2 = o1.slots.levels[j].centers, o2.slots.levels[j].centers
        assert (c1 - c2).abs().max() < 1e-4, f"band {j} centers not SE(3)-invariant"
        a1 = o1.slots.levels[j].attn.argmax(1)
        a2 = o2.slots.levels[j].attn.argmax(1)
        assert (a1 == a2).float().mean() > 0.98


def test_rendered_width_tracks_band():
    """The RENDERED kernel width must track the band scale (coarse wider than fine),
    else the pyramid is decorative. Holds even at init (coupling is structural via
    base_sigma = region_sigma)."""
    torch.manual_seed(0)
    m = E7Model(E7Config(backend="ref"))
    B, N = 2, 48
    pos = torch.randn(B, N, 3)
    nm = torch.ones(B, N, dtype=torch.bool)
    o = m(pos, nm)                                              # decode=True
    widths = []
    for mix in o.dec.mixtures:
        L = mix.prec_chol
        cov = torch.linalg.inv(L @ L.transpose(-1, -2) + 1e-6 * torch.eye(3))
        wid = (cov.diagonal(dim1=-2, dim2=-1).sum(-1) / 3.0).clamp_min(1e-9).sqrt()
        w = mix.weights * mix.keep_mask.unsqueeze(-1)
        widths.append(float((wid * w).sum() / w.sum().clamp_min(1e-9)))
    assert widths[0] > widths[1] * 1.5, f"rendered widths don't separate by band: {widths}"


def test_frame_flags_degeneracy():
    """Near-spherical cloud → low frame confidence (the real invariance risk)."""
    torch.manual_seed(0)
    B, N = 4, 200
    sphere = torch.randn(B, N, 3, dtype=torch.float64)          # isotropic → degenerate axes
    aniso = sphere * torch.tensor([3.0, 1.0, 0.3], dtype=torch.float64)
    nm = torch.ones(B, N, dtype=torch.bool)
    conf_sphere = canonical_frame(sphere, compute_anchor(sphere, nm)).confidence
    conf_aniso = canonical_frame(aniso, compute_anchor(aniso, nm)).confidence
    assert conf_sphere.mean() < 0.15, f"sphere confidence too high: {conf_sphere.mean()}"
    assert conf_aniso.mean() > conf_sphere.mean() + 0.1     # anisotropic clearly higher
