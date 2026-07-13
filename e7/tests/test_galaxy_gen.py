"""Galaxy-bank contract tests (user spec 2026-07-08): variation, per-star
masses with a dominant BH, physics edges, single connected graph per galaxy,
BFS region sampling."""
import numpy as np
import torch

from galaxy_gen import (COMP_ARM, COMP_BH, COMP_GC, distance_edges,
                        giant_component, sample_params, sample_region_bfs,
                        sample_stars, sample_view)


def _params(seed=1, want_type=None):
    rng = np.random.default_rng(seed)
    for _ in range(200):
        p = sample_params(rng)
        if want_type is None or p["type"] == want_type:
            p["view_seed"] = 7
            return p
    raise AssertionError(f"type {want_type} never sampled")


def test_determinism():
    p = _params(3)
    a = sample_view(p, 256, 99)
    b = sample_view(p, 256, 99)
    assert torch.equal(a["pos"], b["pos"]) and torch.equal(a["mass"], b["mass"])
    assert torch.equal(a["edges"], b["edges"])


def test_bh_in_full_views():
    # a FULL-galaxy view (n >= 512 -> volume = whole population) must always
    # force-include the BH; it is the heaviest object wherever it appears.
    # (Local neighborhood views legitimately miss it — it sits at the center.)
    for seed in range(5):
        p = _params(seed)
        v = sample_view(p, 512, 11 + seed)
        assert v["bh_kept"], "BH missing from a full-galaxy view"
        bh = int((v["comp"] == COMP_BH).nonzero()[0])
        assert float(v["mass"][bh]) == float(v["mass"].max())
        # thinning keeps absolute masses: the BH share of a thinned view is
        # bh_frac/(bh_frac + (n/S)*(1-bh_frac)) — loose band across S 1k-10k
        share = float(v["mass"][bh] / v["mass"].sum())
        assert 0.03 < share < 0.85


def test_single_connected_graph():
    for seed in range(4):
        p = _params(seed + 10)
        v = sample_view(p, 300, 5 + seed)
        n = v["pos"].shape[0]
        keep = giant_component(n, v["edges"])
        assert bool(keep.all()), "view graph must be ONE connected component"
        assert n >= 0.7 * 300, "giant component unexpectedly small"
        # no self edges, i<j unique
        e = v["edges"]
        assert bool((e[0] < e[1]).all())
        assert e.shape[1] == torch.unique(e[0] * n + e[1]).numel()
        # distance graph stays sparse and hub-free (the old FORCE graph made
        # the heavy BH a universal hub — degree 318/512)
        deg = torch.zeros(n)
        deg.index_add_(0, e.reshape(-1), torch.ones(e.numel()))
        assert float(deg.mean()) < 20 and float(deg.max()) < 64


def test_edges_are_distance_knn():
    p = _params(2)
    v = sample_view(p, 128, 3)
    e, d = distance_edges(v["pos"], k=8)
    dd = (v["pos"][e[0]] - v["pos"][e[1]]).norm(dim=-1)
    assert torch.allclose(d, dd, rtol=1e-4)
    # kNN union property: every node is linked to its nearest neighbour
    D = torch.cdist(v["pos"], v["pos"])
    D.fill_diagonal_(torch.inf)
    nn = D.argmin(dim=1)
    n = v["pos"].shape[0]
    keys = set((e[0] * n + e[1]).tolist())
    for i in range(n):
        a, b = min(i, int(nn[i])), max(i, int(nn[i]))
        assert a * n + b in keys


def test_mass_conservation_exact():
    # audit regression: the old clip-renormalize lost up to 22% of mass at
    # small n; the water-fill contract is EXACT at every n
    for seed in range(6):
        p = _params(seed + 20)
        for n in (64, 128, 512):
            _, m, _, _ = sample_stars(p, n, seed=3)
            assert abs(float(m.sum()) - p["mass_scale"]) / p["mass_scale"] < 1e-6
            assert float(m[0]) == float(m.max())      # BH stays heaviest


def test_arm_stars_on_spiral():
    # audit regression: no radial-spoke artifact — every arm star sits at
    # r >= r_in and within a few widths of its declared log-spiral ridge
    p = _params(0, want_type="SB")
    pos, _, comp, sub = sample_stars(p, 4000, seed=9)
    am = comp == COMP_ARM
    r = np.hypot(pos[am, 0], pos[am, 1])
    r_in = 0.35 * p["r_d"]
    assert r.min() >= r_in - 1e-9
    phi = np.arctan2(pos[am, 1], pos[am, 0])
    ridge = (np.asarray(p["arm_phases"])[sub[am]]
             + np.log(r / r_in) / np.tan(p["pitch"]))
    dphi = np.angle(np.exp(1j * (phi - ridge)))
    assert np.percentile(np.abs(dphi), 99) < 4 * p["arm_width"]


def test_bridge_mode_keeps_everything():
    p = _params(5)
    v = sample_view(p, 300, 4, connect="bridge")
    n = v["pos"].shape[0]
    assert v["kept_frac"] == 1.0 and n == 300
    assert bool(giant_component(n, v["edges"]).all())


def test_volume_scale_dial():
    # N is a SCALE dial (user spec v2): n=8 -> tiny local neighborhood at full
    # sampling density; n=512 -> the whole galaxy, thinned. Same fixed stars.
    from galaxy_gen import galaxy_population
    p = _params(7)
    a, b = galaxy_population(p), galaxy_population(p)
    assert np.allclose(a[0], b[0]) and np.allclose(a[1], b[1])  # fixed realization
    e8 = [sample_view(p, 8, 30 + s)["extent_frac"] for s in range(6)]
    e512 = [sample_view(p, 512, 30 + s)["extent_frac"] for s in range(3)]
    assert np.mean(e8) < 0.5 * np.mean(e512), (e8, e512)
    assert 0.55 < np.mean(e512) <= 1.25       # full-galaxy coverage (thinned)
    v8 = sample_view(p, 8, 30)
    assert v8["pos"].shape[0] <= 8            # neighborhood is NOT thinned-down galaxy


def test_component_labels_spiral():
    p = _params(0, want_type="SB")
    pos, m, comp, sub = sample_stars(p, 2000, seed=5)
    present = set(comp.tolist())
    assert COMP_BH in present and COMP_ARM in present
    ai = sub[comp == COMP_ARM]
    assert int(ai.min()) >= 0 and int(ai.max()) < p["n_arms"]  # arm ids labeled
    gi = sub[comp == COMP_GC]
    if gi.size:
        assert int(gi.max()) < p["n_gc"]


def test_variation_across_bank():
    types = {_params(s)["type"] for s in range(40)}
    assert len(types) >= 4, f"morphology variation too low: {types}"
    scales = [_params(s)["mass_scale"] for s in range(40)]
    assert max(scales) / min(scales) > 20  # absolute-mass spread is real


def test_bfs_region():
    p = _params(4)
    v = sample_view(p, 400, 21)
    n = v["pos"].shape[0]
    rng = np.random.default_rng(0)
    ids, e = sample_region_bfs(v["edges"], n, seed_node=int(n // 2),
                               size=64, rng=rng)
    assert ids.numel() == 64
    # region graph connected (BFS ball minus trimmed leaves can fragment only
    # if trimming cut articulation nodes — the sampler must not allow that)
    keep = giant_component(64, e)
    assert bool(keep.all()), "BFS region must be connected"


def test_resampleable_any_n():
    p = _params(6)
    for n in (64, 200, 700):
        v = sample_view(p, n, 8)
        assert 0.6 * n <= v["pos"].shape[0] <= n
        assert v["mass"].shape[0] == v["pos"].shape[0] == v["comp"].shape[0]
        assert float(v["mass"].min()) > 0
