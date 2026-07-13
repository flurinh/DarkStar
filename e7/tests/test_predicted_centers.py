"""Contract v2 (it5) acceptance tests.

The amended no-leakage contract: the decoder may consume ONLY {codes, keep_mask}.
The encoder's attention centroids (GT-derived geometry) must not reach the decode
path — anchors are inferred from codes by the geometry head. Acceptance = decode is
BIT-IDENTICAL under randomization of the encoder centers at α=1 (the e6b test,
applied to centers), and the head is permutation-equivariant over slots.
"""
import torch
from dataclasses import replace

from ..config import E7Config
from ..model import E7Model


def _forward(cfg, seed=0, B=2, N=32):
    torch.manual_seed(seed)
    model = E7Model(cfg).eval()
    pos = torch.randn(B, N, 3)
    nm = torch.ones(B, N, dtype=torch.bool)
    with torch.no_grad():
        out = model(pos, nm)
    return model, out


def test_decode_bit_identical_under_center_randomization():
    """α=1 decode must not depend on the encoder centers AT ALL (bit-identity)."""
    cfg = E7Config(backend="ref", predict_centers=True, pos_in_values=True)
    model, out = _forward(cfg)
    q = torch.randn(2, 40, 3) * 0.5
    sets = list(out.slots.levels)
    junk = [replace(ss, centers=torch.randn_like(ss.centers)) for ss in sets]
    with torch.no_grad():
        d1, p1 = model.decode_bands(sets, q)
        d2, p2 = model.decode_bands(junk, q)
    for a, b in zip(d1.density_at_query, d2.density_at_query):
        assert torch.equal(a, b), "encoder centers leaked into the α=1 decode path"
    for a, b in zip(p1, p2):
        assert torch.equal(a, b)                          # ĉ is a function of codes only


def test_center_randomization_has_power_without_head():
    """The test above must be able to FAIL: without predict_centers the same
    randomization must change the decode (otherwise bit-identity proves nothing)."""
    cfg = E7Config(backend="ref", predict_centers=False)
    model, out = _forward(cfg)
    q = torch.randn(2, 40, 3) * 0.5
    sets = list(out.slots.levels)
    junk = [replace(ss, centers=ss.centers + torch.randn_like(ss.centers)) for ss in sets]
    with torch.no_grad():
        d1, _ = model.decode_bands(sets, q)
        d2, _ = model.decode_bands(junk, q)
    assert any(not torch.equal(a, b)
               for a, b in zip(d1.density_at_query, d2.density_at_query))


def test_alpha_blend_and_ramp_endpoints():
    """α=0 must reproduce the encoder-center decode exactly (safe ramp start)."""
    cfg = E7Config(backend="ref", predict_centers=True, pos_in_values=True)
    model, out = _forward(cfg)
    q = torch.randn(2, 40, 3) * 0.5
    sets = list(out.slots.levels)
    with torch.no_grad():
        d0, _ = model.decode_bands(sets, q, center_alpha=0.0)
        for ss, spec, a in zip(sets, model.band_specs, d0.density_at_query):
            bs = spec.region_sigma or model.cfg.sigma_ceil
            dref, _ = model.decoder.decode_density(ss, q, base_sigma=bs)
            assert torch.allclose(a, dref, atol=0), "α=0 must equal the encoder-center decode"


def test_geometry_head_permutation_equivariant():
    cfg = E7Config(backend="ref", predict_centers=True, pos_in_values=True)
    model, out = _forward(cfg)
    sets = list(out.slots.levels)
    S0 = sets[0].codes.shape[1]
    torch.manual_seed(7)
    perm = torch.randperm(S0)
    permuted = [replace(sets[0], codes=sets[0].codes[:, perm],
                        keep_mask=sets[0].keep_mask[:, perm],
                        attn=sets[0].attn[:, perm],
                        centers=sets[0].centers[:, perm])] + sets[1:]
    with torch.no_grad():
        p1 = model.geometry(sets)
        p2 = model.geometry(permuted)
    assert torch.allclose(p2[0], p1[0][:, perm], atol=1e-5)
    assert torch.allclose(p2[1], p1[1], atol=1e-5)        # other bands unaffected


def test_flags_off_is_exactly_baseline():
    """Defaults must leave the it4 model untouched: no head, pred_centers=None."""
    cfg = E7Config(backend="ref")
    model, out = _forward(cfg)
    assert model.geometry is None
    assert out.pred_centers is None


def test_distill_loss_wired():
    from ..train_e7 import phase0_step
    torch.manual_seed(0)
    cfg = E7Config(backend="ref", predict_centers=True, pos_in_values=True,
                   center_distill=0.5, level_mask_prob=0.0)
    m = E7Model(cfg)
    data = {"pos_pad": torch.randn(2, 32, 3), "B": 2, "N": 32}
    _, logs, out, _ = phase0_step(m, data, cfg, phase=1, center_alpha=0.5)
    assert out.pred_centers is not None
    assert "center_distill" in logs and logs["center_distill"] >= 0
    assert all(f"center_err_{j}" in logs for j in range(len(m.band_specs)))
