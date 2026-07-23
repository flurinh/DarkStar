"""Pure-math tests for e7/eval_tail_alloc.py (CPU; the model path is GPU-only).

TA1  TV distance on known share vectors.
TA2  per-view seeds: deterministic, immutable-id-only, distinct across ids.
TA3  isotropic mixture sampling: mass weighting and per-kernel moments correct.
TA4  anisotropic sampling (precision Cholesky L: precision = L L^T, x = mu + L^-T z)
     reproduces the isotropic case when L = I/sigma.
TA5  GT-KDE baseline: single isolated star at sigma -> T_t = P(chi_3 > t)
     (t=3 approx 0.0293 — the round-5 sanity value).
TA6  near-mass TV conditional on T3=0: identical clouds -> 0; renormalization.
TA7  mean-only allocation companion vs the exact uniform reference.
TA8  galaxy-clustered bootstrap CI: degenerate and two-cluster cases.
TA9  N=512 carried-field rows are labeled distinctly from true fine fields.
TA10 frozen count calibration scales every cumulative level identically while
     preserving normalized kernel allocation.
"""
import math

import numpy as np
import torch

from ..density_decoder import mixture_mass
from ..eval_tail_alloc import (apply_count_calibrator, bootstrap_ci, kde_sample, kernel_masses,
                               mean_only_tv, near_share, nearest_stats,
                               sample_mixture, tail_curve, tv_distance,
                               view_seed, row_label)
from ..types import GaussianMixture


def _iso_mix(means, sigmas, masses):
    """[K] kernels, one view, isotropic, weights derived from target masses."""
    K = len(means)
    mu = torch.tensor(means, dtype=torch.float32).reshape(1, K, 1, 3)
    ls = torch.tensor(sigmas, dtype=torch.float32).log().reshape(1, K, 1)
    vol = (2.0 * math.pi * torch.tensor(sigmas, dtype=torch.float32) ** 2) ** 1.5
    w = (torch.tensor(masses, dtype=torch.float32) / vol).reshape(1, K, 1)
    return GaussianMixture(means=mu, log_sigma=ls, weights=w,
                           chi_gate=torch.zeros(1, K, 1, 3),
                           keep_mask=torch.ones(1, K, dtype=torch.bool),
                           prec_chol=None)


def test_TA1_tv_distance():
    p = torch.tensor([0.5, 0.5, 0.0], dtype=torch.float64)
    q = torch.tensor([0.0, 0.5, 0.5], dtype=torch.float64)
    assert tv_distance(p, p) == 0.0
    assert abs(tv_distance(p, q) - 0.5) < 1e-12
    assert abs(tv_distance(torch.tensor([1.0, 0.0]), torch.tensor([0.0, 1.0])) - 1.0) < 1e-12


def test_TA2_view_seed():
    s = view_seed(64, 2, 17, 1, rep=0)
    assert s == view_seed(64, 2, 17, 1, rep=0)          # deterministic
    others = {view_seed(64, 2, 17, 1, rep=1), view_seed(64, 1, 17, 1),
              view_seed(64, 2, 18, 1), view_seed(64, 2, 17, 0),
              view_seed(128, 2, 17, 1)}
    assert s not in others and len(others) == 5          # distinct per id
    assert 0 <= s < 2 ** 63


def test_TA3_isotropic_sampling_mass_and_moments():
    mix = _iso_mix(means=[(0, 0, 0), (10, 0, 0)], sigmas=[0.5, 0.5],
                   masses=[0.25, 0.75])
    m = kernel_masses(mix, 0)
    assert torch.allclose(m, torch.tensor([0.25, 0.75]), rtol=1e-5)
    g = torch.Generator().manual_seed(0)
    x = sample_mixture(mix, 0, 40000, g)
    right = x[:, 0] > 5.0
    assert abs(float(right.float().mean()) - 0.75) < 0.01   # mass weighting
    cloud = x[right] - torch.tensor([10.0, 0.0, 0.0])
    assert abs(float(cloud.std(dim=0).mean()) - 0.5) < 0.02  # per-kernel width
    assert float(cloud.mean(dim=0).abs().max()) < 0.02


def test_TA4_anisotropic_matches_isotropic():
    sig = 0.7
    mu = torch.zeros(1, 1, 1, 3)
    L = (torch.eye(3) / sig).reshape(1, 1, 1, 3, 3)
    vol = (2.0 * math.pi * sig ** 2) ** 1.5
    aniso = GaussianMixture(means=mu, log_sigma=torch.zeros(1, 1, 1),
                            weights=torch.full((1, 1, 1), 1.0 / vol),
                            chi_gate=torch.zeros(1, 1, 1, 3),
                            keep_mask=torch.ones(1, 1, dtype=torch.bool),
                            prec_chol=L)
    assert torch.allclose(kernel_masses(aniso, 0), torch.tensor([1.0]), rtol=1e-5)
    g = torch.Generator().manual_seed(1)
    x = sample_mixture(aniso, 0, 40000, g)
    cov = (x.T @ x) / x.shape[0]
    assert torch.allclose(cov, sig ** 2 * torch.eye(3), atol=0.02)


def test_TA5_gt_baseline_isolated_star():
    # one star: min-dist = |sigma z|, so T_t = P(chi_3 > t); t=3 -> ~0.0293
    gt = torch.zeros(1, 3)
    g = torch.Generator().manual_seed(2)
    x = kde_sample(gt, 1.0, 200000, g)
    _, mind, _ = nearest_stats(x, gt)
    t = tail_curve(mind, 1.0)
    chi3 = {2.0: 0.26146, 3.0: 0.02929, 5.0: 1.5e-5}     # 1 - P(chi2_3 <= t^2)
    assert abs(t[2.0] - chi3[2.0]) < 0.005
    assert abs(t[3.0] - chi3[3.0]) < 0.003
    assert t[5.0] < 5e-4


def test_TA6_near_tv_conditional():
    gt = torch.tensor([[0.0, 0, 0], [10.0, 0, 0]])
    g = torch.Generator().manual_seed(3)
    x = kde_sample(gt, 0.5, 20000, g)
    _, mind, near = nearest_stats(x, gt)
    sh = near_share((mind, near, 2), 0.5)
    assert sh is not None and abs(float(sh.sum()) - 1.0) < 1e-9
    assert tv_distance(sh, sh) == 0.0                    # identical clouds -> 0
    # a far-away extra sample changes nothing conditional on T3=0
    x2 = torch.cat([x, torch.full((1000, 3), 100.0)])
    _, mind2, near2 = nearest_stats(x2, gt)
    sh2 = near_share((mind2, near2, 2), 0.5)
    assert abs(tv_distance(sh, sh2)) < 1e-9
    # all samples far -> None (caller records NaN)
    _, mind3, near3 = nearest_stats(torch.full((10, 3), 100.0), gt)
    assert near_share((mind3, near3, 2), 0.001) is None


def test_TA7_mean_only_tv():
    gt = torch.tensor([[0.0, 0, 0], [10.0, 0, 0]])
    even = _iso_mix(means=[(0.1, 0, 0), (9.9, 0, 0)], sigmas=[3.0, 0.1],
                    masses=[0.5, 0.5])                   # widths must NOT matter
    assert abs(mean_only_tv(even, 0, gt)) < 1e-6
    greedy = _iso_mix(means=[(0.1, 0, 0), (0.2, 0, 0)], sigmas=[1.0, 1.0],
                      masses=[0.5, 0.5])                 # all mass on star 0
    assert abs(mean_only_tv(greedy, 0, gt) - 0.5) < 1e-6


def test_TA8_bootstrap_ci():
    mean, lo, hi = bootstrap_ci([1.0] * 8, [0, 0, 1, 1, 2, 2, 3, 3], n_boot=200, seed=0)
    assert mean == 1.0 and abs(lo - 1.0) < 1e-12 and abs(hi - 1.0) < 1e-12
    vals = [0.0, 0.0, 1.0, 1.0]
    mean, lo, hi = bootstrap_ci(vals, [0, 0, 1, 1], n_boot=500, seed=1)
    assert mean == 0.5 and 0.0 <= lo <= mean <= hi <= 1.0 and hi > lo
    # deterministic given the seed
    assert bootstrap_ci(vals, [0, 0, 1, 1], n_boot=500, seed=1) == (mean, lo, hi)
    # single cluster -> no CI, mean still reported
    mean, lo, hi = bootstrap_ci(vals, [0, 0, 0, 0], n_boot=100, seed=2)
    assert mean == 0.5 and math.isnan(lo) and math.isnan(hi)


def test_TA9_row_label():
    assert row_label(512, 1) == "base-carried@s1"
    assert row_label(512, 2) == "base-carried@s2"
    assert row_label(512, 0) == "b0"
    assert row_label(64, 2) == "b2"


def test_TA10_count_calibrator_scales_all_levels():
    c0 = _iso_mix(means=[(0, 0, 0), (1, 0, 0)], sigmas=[0.5, 0.5],
                  masses=[2.0, 6.0])
    c1 = _iso_mix(means=[(0, 0, 0), (1, 0, 0)], sigmas=[0.3, 0.3],
                  masses=[3.0, 5.0])
    cal = {"kind": "per_n", "params": {"8": math.log(2.0)}}
    scaled, factor = apply_count_calibrator([c0, c1], torch.tensor([8]), cal)
    assert torch.allclose(factor, torch.tensor([2.0]))
    assert torch.allclose(mixture_mass(scaled[0]), 2.0 * mixture_mass(c0))
    assert torch.allclose(mixture_mass(scaled[1]), 2.0 * mixture_mass(c1))
    # Normalized allocation is invariant to a global per-view mass correction.
    before = kernel_masses(c1, 0) / kernel_masses(c1, 0).sum()
    after = kernel_masses(scaled[1], 0) / kernel_masses(scaled[1], 0).sum()
    assert torch.allclose(before, after)
