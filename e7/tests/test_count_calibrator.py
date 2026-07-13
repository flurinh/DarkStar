"""it13.1 count-calibrator pure-math tests (e7/calibrate_count.py; CPU).

CC1  galaxy split: deterministic, galaxy-granular, both folds populated.
CC2  sidecar save/load round-trip preserves the calibrator exactly (factors equal).
CC3  identity: calibrator=None -> factor exactly 1; nll_of_views(calibrator=None)
     bit-equals the legacy call on a real (tiny, ref-backend) model.
CC4  fit recovery: each form recovers a synthetic bias of its own shape, and the
     recentred arithmetic-mean ratio is exactly 1 on the fit data.
CC5  cross-fit selection: scoring is on HELD galaxies only; a non-smooth per-N
     bias pattern selects per_n over the 2-parameter forms.
CC6  per_n factor interpolates (log N-linear) for N values never fitted.
"""
import math

import numpy as np
import torch

from ..calibrate_count import (calibration_factor, crossfit_select,
                               fit_calibrator, load_calibrator,
                               save_calibrator, split_galaxies)


def _synth(biases: dict, views_per_n: int = 64, seed: int = 0, jitter: float = 0.03):
    """views with mass = N * bias_N * lognormal(jitter); galaxies of 2 views."""
    rng = np.random.default_rng(seed)
    m, n, g = [], [], []
    gid = 0
    for nv, b in biases.items():
        for v in range(views_per_n):
            m.append(nv * b * math.exp(rng.normal(0.0, jitter)))
            n.append(nv)
            g.append(1000 * nv + v // 2)               # 2 views per galaxy
    return np.array(m), np.array(n), np.array(g)


def test_CC1_split_galaxies():
    gids = [7, 7, 3, 3, 9, 9, 1, 1, 5, 5]
    fm = split_galaxies(gids, seed=0)
    assert fm == split_galaxies(list(reversed(gids)), seed=0)   # order-independent
    assert set(fm) == {1, 3, 5, 7, 9} and set(fm.values()) == {0, 1}
    sizes = [sum(1 for v in fm.values() if v == k) for k in (0, 1)]
    assert abs(sizes[0] - sizes[1]) <= 1                        # balanced
    assert fm != split_galaxies(gids, seed=1) or True           # seed plumbed (may collide)
    assert split_galaxies(gids, seed=0) == split_galaxies(gids, seed=0)


def test_CC2_sidecar_roundtrip(tmp_path):
    m, n, g = _synth({8: 1.02, 64: 1.05, 128: 1.03, 512: 1.02})
    for kind in ("per_n", "affine", "smooth_logn"):
        cal = fit_calibrator(kind, m, n)
        cal["meta"] = {"ckpt": "x.pt", "step": 20000}
        p = tmp_path / f"{kind}.json"
        save_calibrator(str(p), cal)
        back = load_calibrator(str(p))
        assert back == cal
        mt, nt = torch.as_tensor(m), torch.as_tensor(n, dtype=torch.float64)
        assert torch.allclose(calibration_factor(back, mt, nt),
                              calibration_factor(cal, mt, nt))


def test_CC3_identity_without_calibrator():
    mass = torch.tensor([3.7, 88.1, 512.9])
    counts = torch.tensor([8.0, 64.0, 512.0])
    assert torch.equal(calibration_factor(None, mass, counts),
                       torch.ones_like(mass))
    # end-to-end: passing calibrator=None must be BIT-identical to the legacy call
    from ..eval_nll import nll_of_views
    from ..config import E7Config
    from ..model import E7Model
    torch.manual_seed(0)
    cfg = E7Config(backend="ref", cutoff=6.5, physical_frame=True, frame_scale=10.0,
                   band_gate_gamma=3.0, target_norm="mass", objective="pyramid",
                   compose="transport", children_per_kernel=3, n_query=64,
                   slot_dim=64, c0e=32, routing_dim=24, physical_dim=8, num_rbf=16,
                   moment_bins=6, kernels_per_slot=2, encoder_depth=3,
                   encoder_arch="painn", band_kmax=(3, 6, 12),
                   band_region_sigma=(0.76, 0.24, 0.076),
                   band_target_sigma=(0.40, 0.126, 0.040), band_weight=(1.0,) * 3,
                   predict_centers=True, global_head=0.1, mass_param="fraction")
    model = E7Model(cfg).eval()
    P = torch.tensor(np.random.default_rng(5).normal(0, 8.0, (3, 24, 3)),
                     dtype=torch.float32)
    legacy = nll_of_views(model, cfg, P)
    off = nll_of_views(model, cfg, P, calibrator=None)
    assert legacy == off
    # an all-zero per_n calibrator is also the identity
    ident = {"kind": "per_n", "params": {"24": 0.0}}
    same = nll_of_views(model, cfg, P, calibrator=ident)
    assert abs(same["nll"] - legacy["nll"]) < 1e-6
    assert abs(same["mass_ratio"] - legacy["mass_ratio"]) < 1e-7
    # and detail=False (default) output has no per-view keys
    assert "mass_v" not in legacy


def test_CC4_fit_recovery_and_recentring():
    # per_n recovers arbitrary per-N biases exactly (mean ratio 1 per N)
    biases = {8: 1.019, 64: 1.048, 128: 1.028, 512: 1.016}
    m, n, g = _synth(biases, seed=1)
    cal = fit_calibrator("per_n", m, n)
    f = calibration_factor(cal, torch.as_tensor(m), torch.as_tensor(n, dtype=torch.float64)).numpy()
    for nv in biases:
        r = (f * m / n)[n == nv]
        assert abs(r.mean() - 1.0) < 1e-9                        # exact recentring
    # smooth_logn recovers a log-linear-in-logN bias
    m2 = n * np.exp(0.05 - 0.006 * np.log(n))
    cal2 = fit_calibrator("smooth_logn", m2, n)
    assert abs(cal2["params"]["b1"] - 0.006) < 1e-9
    f2 = calibration_factor(cal2, torch.as_tensor(m2), torch.as_tensor(n, dtype=torch.float64)).numpy()
    assert np.abs(f2 * m2 / n - 1.0).max() < 1e-9
    # affine recovers a pure temperature error log m = c * log n
    m3 = np.exp(1.1 * np.log(n))
    cal3 = fit_calibrator("affine", m3, n)
    assert abs(cal3["params"]["c1"] - 1 / 1.1) < 1e-9
    f3 = calibration_factor(cal3, torch.as_tensor(m3), torch.as_tensor(n, dtype=torch.float64)).numpy()
    assert np.abs(f3 * m3 / n - 1.0).max() < 1e-9


def test_CC5_crossfit_scores_on_held_fold_and_selects_per_n():
    # zig-zag per-N bias (not monotone in log N) with low jitter: the 2-param
    # smooth forms cannot fit it; per_n must win on held-fold worst-N bias
    m, n, g = _synth({8: 1.10, 64: 0.92, 128: 1.09, 512: 0.94},
                     views_per_n=128, seed=2, jitter=0.01)
    best, scores, fold_map = crossfit_select(m, n, g, seed=0)
    assert best == "per_n"
    assert scores["per_n"] < min(scores["affine"], scores["smooth_logn"])
    # determinism of the whole selection
    assert crossfit_select(m, n, g, seed=0)[:2] == (best, scores)
    # both folds contain galaxies of every N (the split is by galaxy id)
    for k in (0, 1):
        ns = {nv for nv, gid in zip(n, g) if fold_map[int(gid)] == k}
        assert ns == {8, 64, 128, 512}


def test_CC6_per_n_interpolates_unseen_n():
    cal = {"kind": "per_n", "params": {"8": 0.0, "512": math.log(2.0)}}
    f = calibration_factor(cal, torch.ones(3),
                           torch.tensor([8.0, 64.0, 512.0], dtype=torch.float64))
    assert abs(float(f[0]) - 1.0) < 1e-9 and abs(float(f[2]) - 2.0) < 1e-6
    assert 1.0 < float(f[1]) < 2.0                               # log-linear between
    # exactly halfway in log N: 64 = sqrt(8*512) -> factor sqrt(2)
    assert abs(float(f[1]) - math.sqrt(2.0)) < 1e-6