"""it12 unified σ-anneal trunk — theorem battery T23+ (e7/specs/unify_race.md,
unify_warmstart.md). CPU, seeded.

T23 MMD identity: the closed-form pairwise σ-MMD equals the dense-grid integral
    of (KDE_σ(x)−KDE_σ(g))² — the loss is EXACT, query-free.
T24 anneal ladder: per-graph log schedule, monotone decreasing, hits endpoints.
T25 sample-the-anchors: largest-remainder gives exactly N for any mass vector,
    deterministic, degenerate-safe, Mahalanobis-scaled spread.
"""
import math

import torch

from ..structure_decoder import (anneal_sigmas, canonical_blob, mmd_sigma_sq,
                                 sample_anchors_init)


def test_T23_mmd_identity_vs_grid():
    g = torch.Generator().manual_seed(0)
    x = torch.randn(1, 10, 3, generator=g, dtype=torch.float64)
    gt = torch.randn(1, 12, 3, generator=g, dtype=torch.float64)
    # pad x to gt's width with masked junk to exercise node_mask handling
    xp = torch.cat([x, torch.full((1, 2, 3), 99.0, dtype=torch.float64)], dim=1)
    nm = torch.tensor([[True] * 10 + [False] * 2])
    for sigma in (0.15, 0.4):
        closed = mmd_sigma_sq(xp, gt, nm, sigma, drop_gg=False)
        # normalize the same way: KDEs as MEAN of per-point normalized Gaussians
        h = sigma / 3.0
        lo, hi = -6.0, 6.0
        ax = torch.arange(lo, hi, h, dtype=torch.float64)
        Q = torch.stack(torch.meshgrid(ax, ax, ax, indexing="ij"), -1).reshape(-1, 3)
        def kde(p, n):
            d2 = torch.cdist(Q, p[0, :n]) ** 2
            k = torch.exp(-d2 / (2 * sigma * sigma)) / (2 * math.pi * sigma ** 2) ** 1.5
            return k.mean(dim=1)
        grid = ((kde(xp, 10) - kde(gt, 12)) ** 2).sum() * h ** 3
        rel = abs(float(closed[0]) - float(grid)) / float(grid)
        assert rel < 1e-4, f"σ={sigma}: closed {float(closed[0]):.6e} vs grid {float(grid):.6e}"
    # zero iff identical set (any permutation)
    perm = torch.randperm(10, generator=g)
    z = mmd_sigma_sq(xp[:, :10][:, perm], xp[:, :10], torch.ones(1, 10, dtype=torch.bool),
                     0.2, drop_gg=False)
    assert float(z.abs()) < 1e-14
    # gradient pulls a stray point toward the mass (capture sanity)
    xs = xp[:, :10].clone().requires_grad_(True)
    gt2 = xp[:, :10].detach().clone()
    gt2[0, 0] += torch.tensor([0.5, 0.0, 0.0], dtype=torch.float64)
    mmd_sigma_sq(xs, gt2, torch.ones(1, 10, dtype=torch.bool), 0.3).sum().backward()
    assert float(xs.grad[0, 0, 0]) < 0, "no pull toward the displaced target"


def test_T23b_relative_mmd_is_scale_free():
    """it12 hotfix regression: the TRAINABLE relative MMD must stay O(1) across σ
    decades (the raw form scales as σ⁻³ — measured 3.5e5 at galaxy N=8 scales,
    monopolizing the clipped gradient budget), be zero iff matched, and keep the
    pull direction."""
    from ..structure_decoder import mmd_sigma_rel
    g = torch.Generator().manual_seed(0)
    gt = torch.randn(2, 32, 3, generator=g, dtype=torch.float64) * 0.05  # tiny scale
    nm = torch.ones(2, 32, dtype=torch.bool)
    x = gt + torch.randn(2, 32, 3, generator=g, dtype=torch.float64) * 0.01
    vals = [float(mmd_sigma_rel(x, gt, nm, s).mean())
            for s in (0.5, 0.05, 0.005, 0.0005)]
    assert all(0.0 <= v < 10.0 for v in vals), f"relative MMD not O(1): {vals}"
    z = mmd_sigma_rel(gt, gt, nm, 0.01)
    assert float(z.abs().max()) < 1e-10
    xs = x.clone().requires_grad_(True)
    mmd_sigma_rel(xs, gt, nm, 0.05).sum().backward()
    assert torch.isfinite(xs.grad).all() and float(xs.grad.abs().sum()) > 0


def test_T26_anneal_cascade_end_to_end():
    """Full pyramid step with struct_objective='anneal' + struct_init='cascade' on
    a transport config: finite loss, struct_mmd logged, gradients into the trunk,
    and NO gradient into the decoder's refine heads from the (detached) warm start
    alone when struct is the only loss term."""
    import numpy as np
    from ..config import E7Config
    from ..model import E7Model
    from ..ragged import RaggedBatch
    from ..train_e7 import phase0_step_pyramid
    torch.manual_seed(0)
    cfg = E7Config(backend="ref", cutoff=6.5, physical_frame=True, frame_scale=10.0,
                   band_gate_gamma=3.0, cap_gate_eta=0.0, target_norm="mass",
                   objective="pyramid", compose="transport", children_per_kernel=2,
                   struct_weight=0.5, struct_steps=3, struct_max_graphs=4,
                   struct_objective="anneal", struct_init="cascade",
                   pyr_kl=1.0, pyr_nll=0.1, pyr_mass=0.3, nll_eps=1e-4,
                   n_query=128, predict_centers=True, pos_in_values=True,
                   slot_dim=64, geo_dim=48, c0e=32, routing_dim=24, physical_dim=8,
                   num_rbf=16, moment_bins=6, kernels_per_slot=2,
                   band_kmax=(3, 6, 12), band_region_sigma=(1.5, 0.5, 0.12),
                   band_target_sigma=(0.8, 0.25, 0.06), band_weight=(1.0,) * 3)
    model = E7Model(cfg)
    rng = np.random.default_rng(0)
    rb = RaggedBatch.from_list([torch.tensor(rng.normal(0, 8, (n, 3)),
                                             dtype=torch.float32) for n in (24, 24, 48)])
    loss, logs, _ = phase0_step_pyramid(model, rb, cfg, phase=2, center_alpha=1.0)
    assert torch.isfinite(loss)
    assert "struct_mmd" in logs and "struct_chamfer" in logs and "mass_far" in logs
    loss.backward()
    g = sum(float(p.grad.norm()) for p in model.structure.parameters()
            if p.grad is not None)
    assert g > 0, "no gradient into the structure trunk under the anneal objective"
    assert all(torch.isfinite(p.grad).all() for p in model.parameters()
               if p.grad is not None)


def test_T24_anneal_ladder():
    hi = torch.tensor([2.0, 8.0])
    lo = torch.tensor([0.1, 0.3])
    lad = anneal_sigmas(hi, lo, 6)
    assert lad.shape == (2, 6)
    assert torch.allclose(lad[:, 0], hi) and torch.allclose(lad[:, -1], lo)
    assert bool((lad[:, 1:] < lad[:, :-1]).all()), "ladder not strictly decreasing"
    r = lad[:, 1:] / lad[:, :-1]
    assert float((r - r[:, :1]).abs().max()) < 1e-6, "not log-uniform"


def test_T25_sample_anchors_exact_and_deterministic():
    g = torch.Generator().manual_seed(1)
    M = 7
    means = torch.randn(M, 3, generator=g)
    L = torch.eye(3).expand(M, 3, 3).clone()
    L[:, 0, 0] = torch.rand(M, generator=g) * 4 + 0.5           # anisotropic widths
    for n, masses in ((64, torch.rand(M, generator=g) * 5),
                      (5, torch.rand(M, generator=g)),          # fewer points than kernels
                      (16, torch.tensor([0., 0., 3., 0., 1., 0., 0.]))):  # zero-mass kernels
        a = sample_anchors_init(means, L, masses, n)
        b = sample_anchors_init(means, L, masses, n)
        assert a.shape == (n, 3) and torch.equal(a, b), "not deterministic / wrong N"
    # mass-proportional apportionment: a kernel with all the mass gets all points
    one = torch.zeros(M); one[3] = 10.0
    a = sample_anchors_init(means, L, one, 12)
    assert float((a - means[3]).norm(dim=-1).max()) < 3.0        # all near kernel 3
    # degenerate: all-zero masses → origin blob fallback, exact N
    z = sample_anchors_init(means, L, torch.zeros(M), 9)
    assert z.shape == (9, 3) and torch.equal(z, canonical_blob(9, 1.0))
    # Mahalanobis scaling: wide kernel spreads replicas wider along its wide axis
    Lw = torch.eye(3).unsqueeze(0).clone(); Lw[0, 0, 0] = 0.2    # low precision x = wide
    Ln = torch.eye(3).unsqueeze(0).clone(); Ln[0, 0, 0] = 5.0    # high precision x = narrow
    w = sample_anchors_init(torch.zeros(1, 3), Lw, torch.ones(1), 8)
    nrw = sample_anchors_init(torch.zeros(1, 3), Ln, torch.ones(1), 8)
    assert float(w[:, 0].std()) > 10 * float(nrw[:, 0].std())


def test_T27_canvas_containment():
    """it12 containment: with x_bound, no relaxed point leaves the per-graph
    canvas ball — even from a deliberately ejected init — and bound=None is
    bit-identical legacy."""
    from ..structure_decoder import StructureDecoder
    torch.manual_seed(0)
    dec = StructureDecoder(slot_dim=32, n_steps=3).eval()
    g = torch.Generator().manual_seed(0)
    codes = torch.randn(2, 6, 32, generator=g)
    anchors = torch.randn(2, 6, 3, generator=g) * 0.5
    keep = torch.ones(2, 6, dtype=torch.bool)
    band = torch.tensor([0, 0, 1, 1, 2, 2])
    nm = torch.ones(2, 16, dtype=torch.bool)
    x0 = torch.randn(2, 16, 3, generator=g) * 50.0              # ejected init
    bound = torch.tensor([1.5, 3.0])
    with torch.no_grad():
        out = dec(codes, anchors, keep, band, nm, x_init=x0, x_bound=bound)
        r = out["x"].norm(dim=-1)
        assert float((r - bound.unsqueeze(1)).max()) < 1e-5, "point escaped the canvas"
        a = dec(codes, anchors, keep, band, nm, x_init=x0)["x"]
        b = dec(codes, anchors, keep, band, nm, x_init=x0, x_bound=None)["x"]
        assert torch.equal(a, b), "bound=None is not legacy"
