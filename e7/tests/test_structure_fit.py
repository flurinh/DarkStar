"""it4 postprocessing tests: recover the galactic structure (exactly N positions + graph)
from a decoded DENSITY alone — no training, no model, CPU-only.

Ground truth here is synthetic: we place N known 'galaxies', build the GaussianMixture a
perfect decoder would emit (one sharp kernel per galaxy), and require the deterministic
readout (grid → NMS → Lloyd, e7/density_to_graph.py) to give the structure back:
exact cardinality, 1:1 mutual-NN match, tight RMSD, matching graph, mass-proportional
allocation, bit-identical determinism, and a fully GT-free calibration path.
"""
import torch

from ..types import GaussianMixture
from ..density_to_graph import (fit_structure, extract_points, kernel_extents,
                                match_points, graph_metrics, fof_edges, bridge_edges,
                                graph_readout_mixtures, _components)


class _DummyModel:
    def __init__(self, compose):
        self.cfg = type("Cfg", (), {"compose": compose})()


def make_mixture(points: torch.Tensor, sigma=0.03, weights=None) -> GaussianMixture:
    """One isotropic kernel per point: the mixture an ideal decoder would emit."""
    n = points.shape[0]
    w = torch.ones(1, n, 1) if weights is None else weights.reshape(1, n, 1)
    L = torch.zeros(1, n, 1, 3, 3)
    L[..., 0, 0] = L[..., 1, 1] = L[..., 2, 2] = 1.0 / sigma
    return GaussianMixture(means=points.reshape(1, n, 1, 3),
                           log_sigma=torch.full((1, n, 1), float(torch.log(torch.tensor(sigma)))),
                           weights=w, chi_gate=torch.zeros(1, n, 1, 3),
                           keep_mask=torch.ones(1, n, dtype=torch.bool), prec_chol=L)


def spread_points(n: int, seed: int = 0, min_dist: float = 0.25) -> torch.Tensor:
    """Deterministic well-separated 'galaxies' in [-1,1]^3 (rejection from a seeded RNG)."""
    g = torch.Generator().manual_seed(seed)
    pts = []
    while len(pts) < n:
        c = torch.rand(3, generator=g) * 2 - 1
        if all((c - p).norm() >= min_dist for p in pts):
            pts.append(c)
    return torch.stack(pts)


def test_exact_cardinality():
    for n in (5, 8, 32, 64):
        pts = spread_points(n, seed=n)
        x, dom = fit_structure([make_mixture(pts)], n, grid=32)
        assert x.shape == (n, 3)
        assert dom.shape == (n,)


def test_recovers_known_structure():
    n = 32
    pts = spread_points(n, seed=1)
    x, _ = fit_structure([make_mixture(pts, sigma=0.03)], n, grid=48)
    pairs, frac, rmsd = match_points(pts, x)
    assert frac == 1.0, f"expected a perfect 1:1 mutual-NN match, got {frac}"
    assert rmsd < 0.03, f"matched RMSD {rmsd} not within one kernel sigma"


def test_recovered_graph_matches_gt_graph():
    n = 32
    pts = spread_points(n, seed=2)
    gt_edges, r_link, _ = fof_edges(pts)                      # same rule both sides
    x, _ = fit_structure([make_mixture(pts, sigma=0.03)], n, grid=48)
    met = graph_metrics(pts, x, gt_edges)
    met.pop("_edges")
    assert met["match_frac"] == 1.0
    assert met["chamfer_u"] < 0.03
    assert abs(met["edges_gt"] - met["edges_dec"]) <= max(2, 0.1 * met["edges_gt"])
    assert met["deg_hist_l1"] < 0.35
    assert met["len_hist_l1"] < 0.35


def test_deterministic():
    n = 24
    pts = spread_points(n, seed=3)
    mix = make_mixture(pts)
    x1, d1 = fit_structure([mix], n, grid=40)
    x2, d2 = fit_structure([mix], n, grid=40)
    assert torch.equal(x1, x2) and torch.equal(d1, d2)


def test_gt_free_calibration():
    """No GT information at all: bbox and seed spacing derive from the kernels."""
    n = 16
    pts = spread_points(n, seed=4) * 3.0 + 5.0                # shifted+scaled: bbox must adapt
    mix = make_mixture(pts, sigma=0.05)
    lo, hi = kernel_extents([mix])
    assert (lo < pts.amin(0)).all() and (hi > pts.amax(0)).all()
    x, _ = fit_structure([mix], n, grid=48)                   # bbox=None → kernel extents
    _, frac, rmsd = match_points(pts, x)
    assert frac == 1.0 and rmsd < 0.06


def test_mass_proportional_allocation():
    """3:1 mass split across two blobs → ~12/4 of 16 points (Lloyd quantizes MASS)."""
    centers = torch.tensor([[-1.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    mix = make_mixture(centers, sigma=0.15, weights=torch.tensor([3.0, 1.0]))
    x, _ = fit_structure([mix], 16, grid=48,
                         bbox=(torch.tensor([-2.0, -1.0, -1.0]), torch.tensor([2.0, 1.0, 1.0])))
    left = int((x[:, 0] < 0).sum())
    assert 10 <= left <= 14, f"expected ~12 of 16 points on the 3x-mass blob, got {left}"


def test_multi_band_input():
    """The readout consumes the CUMULATIVE band sum, which a trained model shapes toward
    the sharp target: peaks carry ~all mass, the envelope a small residual. The quantizer
    spends points proportionally to mass — so a 10% envelope share may cost ~1-2 of 16
    points (that proportionality is exactly why edge recovery measures training quality).
    Here: envelope 10% of total mass, sharp kernels 90% → near-complete recovery."""
    n = 16
    pts = spread_points(n, seed=5)
    m_coarse = (2 * torch.pi * 1.0 ** 2) ** 1.5              # unit-w kernel masses
    m_fine = (2 * torch.pi * 0.03 ** 2) ** 1.5
    coarse = make_mixture(pts.mean(0, keepdim=True), sigma=1.0,
                          weights=torch.tensor([0.1 / m_coarse]))
    fine = make_mixture(pts, sigma=0.03,
                        weights=torch.full((n,), 0.9 / (n * m_fine)))
    x, _ = fit_structure([coarse, fine], n, grid=48)
    _, frac, rmsd = match_points(pts, x)
    assert frac >= 0.85, f"expected >=14/16 galaxies recovered, got frac={frac}"
    assert rmsd < 0.08


def test_transport_graph_readout_uses_final_cumulative_only():
    """Transport decode_bands returns C_j cumulatives; graph readout must not sum
    C0+C1+... or the field gets prefix mass/scale inflated in the overlay."""
    mixes = ("C0", "C1", "C2")
    assert graph_readout_mixtures(_DummyModel("views"), mixes) == mixes
    assert graph_readout_mixtures(_DummyModel("transport"), mixes) == ("C2",)


def test_bridging_yields_connected_graph():
    pts = torch.cat([spread_points(8, seed=6), spread_points(8, seed=7) + 5.0])
    edges, _, _ = fof_edges(pts)                              # two far clusters → disconnected
    bridged, n_pre = bridge_edges(pts, edges)
    assert n_pre >= 2
    assert len(_components(pts.shape[0], bridged).unique()) == 1
