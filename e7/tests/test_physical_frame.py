"""it6 physical-scale semantics tests (P1-P3, P5).

The rule: latents must carry physics at ABSOLUTE scales — per-sample RMS
normalization erases the pair-law observable. Under cfg.physical_frame the
canonical frame is centered+rotated Mpc divided by a GLOBAL constant only,
bands are gated per sample by physical content, and the query bbox comes from
the DECODED anchors, never the GT extent.
"""
import torch
from dataclasses import fields
from types import SimpleNamespace

from ..config import E7Config
from ..model import E7Model
from ..train_e7 import sample_query
from ..viz_html import _masked_rms_radius, _structure_init_radius


def _cfg(**kw):
    base = dict(backend="ref", physical_frame=True, frame_scale=10.0,
                band_gate_gamma=3.0, predict_centers=True, pos_in_values=True,
                band_kmax=(3, 12), band_region_sigma=(1.5, 0.25),
                band_target_sigma=(0.8, 0.13), band_weight=(1.0, 1.0))
    base.update(kw)
    return E7Config(**base)


def test_no_per_sample_scale_normalization():
    """Scale information must SURVIVE the frame: a x2 cloud yields visibly larger
    slot geometry under physical_frame, while normalized mode erases it exactly.
    (Exact x2 covariance is NOT expected — fixed physical σ partitions a bigger
    cloud differently; that is the point of physical bands.)"""
    torch.manual_seed(0)
    pos = torch.randn(1, 32, 3) * 3.0
    nm = torch.ones(1, 32, dtype=torch.bool)

    mn = E7Model(_cfg(physical_frame=False))
    mn.eval()
    with torch.no_grad():
        n1 = mn(pos, nm, decode=False).slots.levels[1].centers
        n2 = mn(pos * 2.0, nm, decode=False).slots.levels[1].centers
    # near-identical (the encoder's raw-pos RBF path is not exactly scale-invariant,
    # so content affinities shift the partition at the ~1e-4 level)
    assert torch.allclose(n1, n2, atol=2e-3), "normalized mode erases scale (sanity)"

    torch.manual_seed(0)
    mp = E7Model(_cfg())
    mp.eval()
    with torch.no_grad():
        p1 = mp(pos, nm, decode=False).slots.levels[1].centers
        p2 = mp(pos * 2.0, nm, decode=False).slots.levels[1].centers
    r = float(p2.norm(dim=-1).mean() / p1.norm(dim=-1).mean().clamp_min(1e-9))
    assert 1.4 < r < 2.8, f"physical frame must carry scale (got extent ratio {r})"


def test_band_content_gate():
    """A small constellation (RMS << coarse σ_target) must have its coarse band OFF
    and fine band ON; a large cloud keeps both."""
    torch.manual_seed(0)
    m = E7Model(_cfg())                       # coarse σ_t = 8 Mpc, fine = 1.3 Mpc
    m.eval()
    nm = torch.ones(1, 24, dtype=torch.bool)
    small = torch.randn(1, 24, 3) * 1.2       # RMS ~2 Mpc: 2*2 < 3*8 -> coarse OFF
    big = torch.randn(1, 24, 3) * 12.0        # RMS ~20: coarse ON
    with torch.no_grad():
        o_s = m(small, nm, decode=False)
        o_b = m(big, nm, decode=False)
    assert not bool(o_s.slots.levels[0].keep_mask.any()), "coarse band must gate OFF"
    assert bool(o_s.slots.levels[1].keep_mask.any()), "fine band must stay ON"
    assert bool(o_b.slots.levels[0].keep_mask.any()), "coarse band ON for large cloud"


def test_query_bbox_from_scale_cube():
    """bbox-fill queries fill the ±half_extent cube around the anchor — a per-sample
    SCALE scalar (canvas volume), not the GT min/max box (a GT shape descriptor)."""
    torch.manual_seed(0)
    B, Q = 2, 4000
    pos_can = torch.randn(B, 16, 3) * 0.2
    pos_can[:, 0] = 50.0                                       # GT outlier must not matter
    h = torch.tensor([0.8, 2.0])
    q = sample_query(pos_can, Q, jitter=0.0, bbox_frac=1.0, half_extent=h)
    for b in range(B):
        assert float(q[b].abs().max()) <= float(h[b]) + 1e-5
        assert float(q[b].abs().max()) >= 0.9 * float(h[b])    # actually fills the cube


def test_gated_band_decodes_zero_and_geometry_survives():
    """A gated-off band renders exactly zero mass; the geometry head tolerates a
    fully-dead band among its tokens (no NaN)."""
    torch.manual_seed(0)
    m = E7Model(_cfg())
    m.eval()
    nm = torch.ones(2, 24, dtype=torch.bool)
    small = torch.randn(2, 24, 3) * 1.6                        # RMS ~2.8: coarse OFF, fine ON
    with torch.no_grad():
        out = m(small, nm)                                      # decode=True
    assert float(out.dec.density_at_query[0].abs().max()) == 0.0
    assert torch.isfinite(out.dec.density_at_query[1]).all()
    assert all(torch.isfinite(p).all() for p in out.pred_centers)


def test_all_bands_gated_off_is_finite():
    """Degenerate tiny cloud: every band OFF → zero density, finite everywhere
    (the geometry head's all-dead sentinel)."""
    torch.manual_seed(0)
    m = E7Model(_cfg())
    m.eval()
    nm = torch.ones(2, 24, dtype=torch.bool)
    tiny = torch.randn(2, 24, 3) * 0.05
    with torch.no_grad():
        out = m(tiny, nm)
    for d in out.dec.density_at_query:
        assert torch.isfinite(d).all() and float(d.abs().max()) == 0.0
    assert all(torch.isfinite(p).all() for p in out.pred_centers)


def test_flags_off_unchanged():
    names = {f.name for f in fields(E7Config)}
    assert {"physical_frame", "frame_scale", "band_gate_gamma"} <= names
    m = E7Model(E7Config(backend="ref"))                       # defaults: off
    assert m.cfg.physical_frame is False


def test_structure_overlay_init_radius_matches_canonical_units():
    """The GT/pred structure overlay must initialize in the same units as pc_all:
    physical frame uses Mpc/frame_scale; normalized frame is already unit RMS."""
    anchor = SimpleNamespace(scale=torch.tensor([2.0, 5.0]))
    phys = SimpleNamespace(cfg=SimpleNamespace(physical_frame=True, frame_scale=10.0))
    norm = SimpleNamespace(cfg=SimpleNamespace(physical_frame=False, frame_scale=10.0))
    assert torch.allclose(_structure_init_radius(phys, anchor), torch.tensor([0.2, 0.5]))
    assert torch.equal(_structure_init_radius(norm, anchor), torch.ones(2))


def test_structure_scale_diagnostic_uses_masked_rms_radius():
    pts = torch.tensor([[[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0], [99.0, 0.0, 0.0]]])
    mask = torch.tensor([[True, True, False]])
    assert torch.allclose(_masked_rms_radius(pts, mask), torch.tensor([1.0]))
    assert torch.allclose(_masked_rms_radius(2.0 * pts, mask), torch.tensor([2.0]))
