"""it9.5 volume-tied depth + galaxy-bank wiring (CPU, hermetic).

band_suffix is the volume→depth map (content gate made architectural): active bands
are a contiguous suffix {j_min..L-1}, the finest band never dies, and a ladder that
isn't strictly coarse→fine is rejected loudly (the cumulative composition's base-
truncation semantics silently break on a non-monotone ladder).

_bank_tensors is the one loader both sampler families use — laminate banks
(d['bank']) and galaxy volume-view banks (d['views'][n] = [galaxy][view] dicts)
must land in the identical {N: [num, N, 3]} shape.
"""
import pytest
import torch

from ..losses import band_suffix
from ..train_e7 import _bank_tensors, RaggedSampler, build_loader
from ..config import E7Config


# ─────────────────────────── band_suffix ───────────────────────────
def test_suffix_is_contiguous_and_fallback_live():
    # galaxy-ish ladder (kpc) and extents spanning the volume dial
    scale = torch.tensor([0.2, 0.55, 2.3, 14.0])        # R_rms (2·2.3 ≥ 3·1.5 → band 1 live)
    act, j_min = band_suffix(scale, target_sigmas=(6.0, 1.5, 0.4), gamma=3.0)
    # monotone suffix per row
    assert torch.equal(act, torch.tensor([[False, False, True],    # tiny: fine only (fallback)
                                          [False, False, True],    # N=8-ish: band 2
                                          [False, True, True],     # N=128-ish: bands 1-2
                                          [True, True, True]]))    # full galaxy: all
    assert torch.equal(j_min, torch.tensor([2, 2, 1, 0]))
    # suffix invariant: once active, stays active
    assert bool((act[:, 1:] >= act[:, :-1]).all())


def test_suffix_finest_always_live_even_when_gate_fails():
    scale = torch.tensor([1e-4])                         # smaller than every γσ
    act, j_min = band_suffix(scale, (6.0, 1.5, 0.4), gamma=3.0)
    assert bool(act[0, -1]) and int(j_min[0]) == 2


def test_suffix_rejects_nonmonotone_ladder():
    with pytest.raises(AssertionError):
        band_suffix(torch.ones(2), (1.0, 2.0, 0.5), gamma=3.0)


def test_suffix_matches_legacy_content_gate_on_live_bands():
    """Where the legacy per-band gate fires, the suffix must agree (the helper is the
    same rule made contiguous + fallback; on a monotone ladder they're identical
    except the forced finest band)."""
    g = torch.Generator().manual_seed(0)
    scale = torch.rand(64, generator=g) * 20.0
    sig = (6.0, 1.5, 0.4)
    act, _ = band_suffix(scale, sig, gamma=3.0)
    legacy = torch.stack([2.0 * scale >= 3.0 * s for s in sig], dim=1)
    assert torch.equal(act[:, :-1], legacy[:, :-1])
    assert bool((act[:, -1] >= legacy[:, -1]).all())


# ─────────────────────────── galaxy bank loader ───────────────────────────
def _fake_galaxy_bank(tmp_path):
    g = torch.Generator().manual_seed(0)
    views = {}
    for n in (8, 64):
        per_gal = []
        for _ in range(5):                                # 5 galaxies × 2 views
            per_gal.append([{"pos": torch.randn(n, 3, generator=g),
                             "mass": torch.rand(n, generator=g),
                             "comp": torch.zeros(n, dtype=torch.int8),
                             "sub": torch.zeros(n, dtype=torch.int16)}
                            for _ in range(2)])
        views[n] = per_gal
    p = str(tmp_path / "fake_galaxy.pt")
    torch.save({"views": views, "ns": (8, 64), "views_per_n": 2, "seed": 0}, p)
    return p


def test_bank_tensors_galaxy_format(tmp_path):
    p = _fake_galaxy_bank(tmp_path)
    bank = _bank_tensors(p)
    assert set(bank) == {8, 64}
    assert bank[8].shape == (10, 8, 3) and bank[64].shape == (10, 64, 3)


def test_bank_tensors_drops_ragged_undersized_views(tmp_path):
    """Real bank fact: ~0.6% of views are undersized — they must be filtered,
    not stacked (crash) or padded (phantom nodes in anchor/frame/KDE)."""
    g = torch.Generator().manual_seed(1)
    mk = lambda n: {"pos": torch.randn(n, 3, generator=g),
                    "mass": torch.rand(n, generator=g),
                    "comp": torch.zeros(n, dtype=torch.int8),
                    "sub": torch.zeros(n, dtype=torch.int16)}
    views = {64: [[mk(64), mk(49)], [mk(64), mk(64)]]}          # one undersized
    p = str(tmp_path / "ragged_galaxy.pt")
    torch.save({"views": views, "ns": (64,), "views_per_n": 2, "seed": 0}, p)
    bank = _bank_tensors(p)
    assert bank[64].shape == (3, 64, 3)


def test_bank_tensors_laminate_passthrough(tmp_path):
    p = str(tmp_path / "fake_lam.pt")
    torch.save({"bank": {16: torch.randn(7, 16, 3)}}, p)
    bank = _bank_tensors(p)
    assert set(bank) == {16} and bank[16].shape == (7, 16, 3)


def test_bank_tensors_rejects_unknown(tmp_path):
    p = str(tmp_path / "junk.pt")
    torch.save({"nope": 1}, p)
    with pytest.raises(ValueError):
        _bank_tensors(p)


def test_edge_knn_fallback_kills_isolation_and_is_legacy_noop():
    """it11: kNN-union edges — no isolated node at ANY cutoff; k=0 identical to
    legacy; dense _edges and ragged radius_edges agree edge-for-edge."""
    from ..ragged import radius_edges
    from ..equivariant_encoder import EquivariantEncoder
    from ..irreps_backend import make_backend
    g = torch.Generator().manual_seed(0)
    # two clusters + one far periphery point per graph → guaranteed isolation at r=1
    def cloud(n):
        c = torch.randn(n - 1, 3, generator=g) * 0.4
        return torch.cat([c, torch.tensor([[25.0, 0.0, 0.0]])])
    clouds = [cloud(12), cloud(12), cloud(20)]
    counts = torch.tensor([12, 12, 20])
    x = torch.cat(clouds)
    batch = torch.repeat_interleave(torch.arange(3), counts)
    ei0 = radius_edges(x, batch, counts, r=1.0, knn=0)
    deg0 = torch.zeros(44).index_add_(0, ei0[1], torch.ones(ei0.shape[1]))
    assert int((deg0 == 0).sum()) >= 3, "fixture lost its isolated periphery"
    ei3 = radius_edges(x, batch, counts, r=1.0, knn=3)
    deg3 = torch.zeros(44).index_add_(0, ei3[1], torch.ones(ei3.shape[1]))
    assert int((deg3 == 0).sum()) == 0, "kNN fallback left isolated nodes"
    assert float(deg3.min()) >= 3.0
    # union ⊇ radius edges; bounded growth
    s0 = set(map(tuple, ei0.t().tolist()))
    s3 = set(map(tuple, ei3.t().tolist()))
    assert s0 <= s3 and len(s3) <= len(s0) + 2 * 3 * 44
    # dense parity: same adjacency from the encoder's _edges
    cfg = E7Config(backend="ref", cutoff=1.0, edge_knn_fallback=3)
    enc = EquivariantEncoder(cfg, make_backend("ref"))
    pos = torch.stack([clouds[0], clouds[1]])                   # uniform-N dense batch
    nm = torch.ones(2, 12, dtype=torch.bool)
    _, _, adj = enc._edges(pos, nm)
    ei_d = radius_edges(pos.reshape(-1, 3), torch.repeat_interleave(torch.arange(2), torch.tensor([12, 12])),
                        torch.tensor([12, 12]), r=1.0, knn=3)
    dense_set = {(int(b) * 12 + int(j), int(b) * 12 + int(i))
                 for b, i, j in zip(*torch.nonzero(adj, as_tuple=True))}
    assert dense_set == set(map(tuple, ei_d.t().tolist())), "dense/ragged edge mismatch"
    # legacy no-op: knn=0 encoder builds the same graph as before the change
    cfg0 = E7Config(backend="ref", cutoff=1.0)
    enc0 = EquivariantEncoder(cfg0, make_backend("ref"))
    _, _, adj0 = enc0._edges(pos, nm)
    assert torch.equal(adj0, (torch.cdist(pos, pos) < 1.0)
                       & ~torch.eye(12, dtype=torch.bool).unsqueeze(0))


def test_samplers_speak_galaxy_bank(tmp_path):
    p = _fake_galaxy_bank(tmp_path)
    rs = RaggedSampler(p, torch.device("cpu"), seed=0, n_range=(8, 64), per_n=3)
    rb = rs.next()
    assert rb.num_graphs == 6                             # 2 sizes × 3
    assert int(rb.counts.sum()) == 3 * 8 + 3 * 64 == rb.x.shape[0]
    cfg = E7Config(bank_path=p)
    dl = build_loader(cfg, torch.device("cpu"), batch=4)
    d = dl.next(force_n=8)
    assert d["pos_pad"].shape == (4, 8, 3)
