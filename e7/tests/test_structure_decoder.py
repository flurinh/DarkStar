"""it6 structure trunk unit tests (CPU, no training).

Contract: the trunk consumes ONLY {codes, ĉ, keep, band_tag, node_mask} — verified
by construction (signature) and behaviorally (slot-permutation invariance, blob
determinism). Losses: canonical-frame Chamfer and sorted pair-distance sanity.
"""
import torch

from ..structure_decoder import (StructureDecoder, mindist_blob,
                                 chamfer_canonical, sorted_pairdist_mse)


def _inputs(B=2, S=9, N=24, D=32, seed=0):
    g = torch.Generator().manual_seed(seed)
    codes = torch.randn(B, S, D, generator=g)
    anchors = torch.randn(B, S, 3, generator=g) * 0.7
    keep = torch.ones(B, S, dtype=torch.bool)
    band = torch.tensor([0, 0, 0, 1, 1, 1, 2, 2, 2])
    nm = torch.ones(B, N, dtype=torch.bool)
    return codes, anchors, keep, band, nm


def test_cardinality_and_trajectory():
    dec = StructureDecoder(slot_dim=32, n_steps=4).eval()
    codes, anchors, keep, band, nm = _inputs()
    with torch.no_grad():
        out = dec(codes, anchors, keep, band, nm)
    assert out["x"].shape == (2, 24, 3)
    assert len(out["traj"]) == 4
    assert out["claim"].shape == (2, 9, 24)
    assert torch.isfinite(out["x"]).all()


def test_deterministic():
    dec = StructureDecoder(slot_dim=32).eval()
    codes, anchors, keep, band, nm = _inputs()
    with torch.no_grad():
        a = dec(codes, anchors, keep, band, nm)["x"]
        b = dec(codes, anchors, keep, band, nm)["x"]
    assert torch.equal(a, b)


def test_slot_permutation_invariance():
    """Permuting (codes, anchors, keep, band) together must not change the output —
    the read is a sum over latents; nothing may key on slot ORDER."""
    dec = StructureDecoder(slot_dim=32, coarse_first=False).eval()
    codes, anchors, keep, band, nm = _inputs()
    g = torch.Generator().manual_seed(3)
    perm = torch.randperm(9, generator=g)
    with torch.no_grad():
        a = dec(codes, anchors, keep, band, nm)["x"]
        b = dec(codes[:, perm], anchors[:, perm], keep[:, perm], band[perm], nm)["x"]
    assert torch.allclose(a, b, atol=1e-5)


def test_blob_init_deterministic_and_spaced():
    b1 = mindist_blob(64, 0.2)
    b2 = mindist_blob(64, 0.2)
    assert torch.equal(b1, b2)
    d = torch.cdist(b1, b1) + torch.eye(64) * 1e9
    assert abs(float(d.min()) - 0.2) < 1e-5


def test_dead_slots_ignored():
    """Padded (keep=False) slots must not influence the relaxation."""
    dec = StructureDecoder(slot_dim=32, coarse_first=False).eval()
    codes, anchors, keep, band, nm = _inputs()
    keep2 = keep.clone()
    keep2[:, -2:] = False
    codes2 = codes.clone()
    codes2[:, -2:] = 999.0                                      # junk in DEAD slots
    anchors2 = anchors.clone()
    anchors2[:, -2:] = -999.0
    with torch.no_grad():
        a = dec(codes, anchors, keep2, band, nm)["x"]
        b = dec(codes2, anchors2, keep2, band, nm)["x"]
    assert torch.allclose(a, b, atol=1e-6)


def test_curriculum_unlocks_from_first_live_band():
    """Blocker fix (it9.5): a sample whose coarse bands are content-gated OFF must
    see its own coarsest LIVE band from step 0 — the absolute-band-index unlock
    left such samples with all-False visibility (unclaimed, unpulled) while still
    supervised. Constructed check: with bands {0,1,2} and band 0+1 dead, the step-0
    visibility must include band 2 slots."""
    dec = StructureDecoder(slot_dim=32, n_steps=3)
    codes, anchors, keep, band, nm = _inputs()
    keep_gated = keep.clone()
    keep_gated[:, band <= 1] = False                             # only band 2 lives
    nb = int(band.max()) + 1
    live = torch.stack([(keep_gated & (band.unsqueeze(0) == j)).any(1) for j in range(nb)], 1)
    first_live = live.to(torch.uint8).argmax(1)
    vis0 = dec._visible(band, keep_gated, step=0, n_steps=3, first_live=first_live)
    assert bool(vis0.any()), "step-0 visibility empty for content-gated sample"
    assert torch.equal(vis0, keep_gated)                         # base = band 2, its slots visible
    # ungated sample still starts coarse-only
    vis_ug = dec._visible(band, keep, step=0, n_steps=3,
                          first_live=torch.zeros(2, dtype=torch.long))
    assert bool((vis_ug & (band.unsqueeze(0) > 0)).sum() == 0)


def test_visible_respects_forward_n_steps_override():
    """Blocker fix (minor): _visible used the CONSTRUCTOR n_steps even when forward
    ran with an override — the curriculum finished early/late. With n_steps=6 and
    an override of 3, the finest band must already be visible at step 2."""
    dec = StructureDecoder(slot_dim=32, n_steps=6)
    codes, anchors, keep, band, nm = _inputs()
    fl = torch.zeros(2, dtype=torch.long)
    vis = dec._visible(band, keep, step=2, n_steps=3, first_live=fl)
    assert bool((vis & (band.unsqueeze(0) == 2)).any())
    vis6 = dec._visible(band, keep, step=2, n_steps=6, first_live=fl)
    assert not bool((vis6 & (band.unsqueeze(0) == 2)).any())


def test_blob_cache_hit_and_identity():
    """Blocker fix (perf): make_init caches the deterministic FPS blob per N."""
    dec = StructureDecoder(slot_dim=32)
    a = dec.make_init(2, 24, torch.device("cpu"))
    assert len(dec._blob_cache) == 1
    b = dec.make_init(3, 24, torch.device("cpu"))
    assert len(dec._blob_cache) == 1 and torch.equal(a[0], b[0])


def test_rbf_alive_at_large_blob_radius():
    """Blocker fix (RBF underflow): at a blob radius ≫ the RBF cutoff the raw
    distances used to zero every shell feature; scale-relative distances keep the
    relaxation moving. Behavioral check: output differs from the init blob."""
    dec = StructureDecoder(slot_dim=32, n_steps=2).eval()
    codes, anchors, keep, band, nm = _inputs()
    with torch.no_grad():
        x0 = dec.make_init(2, 24, codes.device) * 50.0           # radius ~50× cutoff
        out = dec(codes, anchors * 50.0, keep, band, nm, x_init=x0)
    moved = (out["x"] - x0).norm(dim=-1)
    assert float(moved.mean()) > 1e-3, "relaxation frozen at large radius (RBF dead)"


def test_checkpointing_matches_and_grads_flow():
    """Memory fix: step checkpointing must be numerically identical and keep
    gradients flowing to codes and anchors."""
    torch.manual_seed(0)
    codes, anchors, keep, band, nm = _inputs()
    dec_a = StructureDecoder(slot_dim=32, n_steps=3, checkpoint_steps=True)
    dec_b = StructureDecoder(slot_dim=32, n_steps=3, checkpoint_steps=False)
    dec_b.load_state_dict(dec_a.state_dict())
    ca = codes.clone().requires_grad_(True)
    aa = anchors.clone().requires_grad_(True)
    cb = codes.clone().requires_grad_(True)
    ab = anchors.clone().requires_grad_(True)
    la = chamfer_canonical(dec_a(ca, aa, keep, band, nm)["x"],
                           torch.randn(2, 24, 3, generator=torch.Generator().manual_seed(7)), nm).mean()
    lb = chamfer_canonical(dec_b(cb, ab, keep, band, nm)["x"],
                           torch.randn(2, 24, 3, generator=torch.Generator().manual_seed(7)), nm).mean()
    la.backward()
    lb.backward()
    assert torch.allclose(la, lb, atol=1e-6)
    assert ca.grad is not None and float(ca.grad.abs().sum()) > 0
    assert aa.grad is not None and float(aa.grad.abs().sum()) > 0
    assert torch.allclose(ca.grad, cb.grad, atol=1e-5)
    assert torch.allclose(aa.grad, ab.grad, atol=1e-5)


def test_chamfer_and_pairdist_sanity():
    g = torch.Generator().manual_seed(0)
    gt = torch.randn(2, 20, 3, generator=g)
    nm = torch.ones(2, 20, dtype=torch.bool)
    assert float(chamfer_canonical(gt, gt, nm).max()) < 1e-6
    perm = torch.randperm(20, generator=g)
    assert float(sorted_pairdist_mse(gt[:, perm], gt, nm).max()) < 1e-10
    R = torch.linalg.qr(torch.randn(3, 3, generator=g)).Q      # rotation (up to sign)
    rot = torch.einsum("ij,bnj->bni", R, gt)
    assert float(sorted_pairdist_mse(rot, gt, nm).max()) < 1e-8   # shape loss is pose-free
    assert float(chamfer_canonical(rot, gt, nm).min()) > 0.1      # chamfer is NOT (frame matters)
