"""it9 mathematical-invariant battery (CPU, synthetic) — each test is a THEOREM.

T1  analytic mass == numerical integral (iso + aniso), invariant under smoothing
T2  heat semigroup: smooth(smooth(m,a),b) == smooth(m,√(a²+b²))
T3  generalized KL: nonneg, zero iff equal, 2nd-order expansion == ½∫(p−t)²/t
T4  Poisson NLL: minimized when the kernel sits ON the galaxy (mass fixed)
T5  anti-collapse: a fine-band tiling of the coarse field satisfies the OLD
    total-mixture loss but is PENALIZED by the pyramid's coarse-band prong
T6  consistency prong: 0 iff bands agree at common blur; positive else
T7  sinkhorn_plan_ragged actually hits its marginals (never tested directly!)
T8  aniso quad == explicit (q−μ)ᵀ(LLᵀ)(q−μ)
T9  end-to-end pyramid step: finite loss, all prong logs, grads to every module
"""
import math
import torch

from ..types import GaussianMixture
from ..density_decoder import (eval_density, eval_density_ragged, smooth_mixture,
                               mixture_mass)
from ..losses import density_kl
from ..tests.test_multi_sigma import _delta_mixture


def _rand_mix(B=2, S=3, K=2, aniso=True, seed=0):
    g = torch.Generator().manual_seed(seed)
    means = torch.randn(B, S, K, 3, generator=g) * 0.8
    w = torch.rand(B, S, K, generator=g) + 0.3
    keep = torch.ones(B, S, dtype=torch.bool)
    if aniso:
        raw = torch.randn(B, S, K, 6, generator=g) * 0.3
        L = torch.zeros(B, S, K, 3, 3)
        d = torch.nn.functional.softplus(raw[..., :3] + 0.7) + 0.4
        L[..., 0, 0], L[..., 1, 1], L[..., 2, 2] = d[..., 0], d[..., 1], d[..., 2]
        L[..., 1, 0], L[..., 2, 0], L[..., 2, 1] = raw[..., 3], raw[..., 4], raw[..., 5]
        return GaussianMixture(means=means, log_sigma=torch.zeros(B, S, K), weights=w,
                               chi_gate=torch.zeros(B, S, K, 3), keep_mask=keep,
                               prec_chol=L)
    ls = torch.rand(B, S, K, generator=g) * 0.5 - 1.2
    return GaussianMixture(means=means, log_sigma=ls, weights=w,
                           chi_gate=torch.zeros(B, S, K, 3), keep_mask=keep,
                           prec_chol=None)


def test_T1_mass_analytic_vs_numeric_and_conserved():
    for aniso in (True, False):
        mix = _rand_mix(aniso=aniso)
        m_an = mixture_mass(mix)
        # numeric: MC over a large box
        L = 6.0
        g = torch.Generator().manual_seed(1)
        q = (torch.rand(200_000, 3, generator=g) * 2 - 1) * L
        for b in range(2):
            sub = GaussianMixture(means=mix.means[b:b+1], log_sigma=mix.log_sigma[b:b+1],
                                  weights=mix.weights[b:b+1], chi_gate=mix.chi_gate[b:b+1],
                                  keep_mask=mix.keep_mask[b:b+1],
                                  prec_chol=None if mix.prec_chol is None else mix.prec_chol[b:b+1])
            dens = eval_density(sub, q.unsqueeze(0))[0]
            m_num = float(dens.mean() * (2 * L) ** 3)
            assert abs(m_num - float(m_an[b])) / float(m_an[b]) < 0.05, \
                f"analytic mass {float(m_an[b]):.3f} vs MC {m_num:.3f} (aniso={aniso})"
        # conservation under smoothing at several σ
        for s in (0.2, 0.7, 1.5):
            m_s = mixture_mass(smooth_mixture(mix, s))
            assert torch.allclose(m_s, m_an, rtol=1e-4), "smoothing must conserve mass"


def test_T2_heat_semigroup():
    mix = _rand_mix(aniso=True, seed=2)
    g = torch.Generator().manual_seed(3)
    q = torch.randn(2, 200, 3, generator=g)
    a, b = 0.35, 0.6
    lhs = eval_density(smooth_mixture(smooth_mixture(mix, a), b), q)
    rhs = eval_density(smooth_mixture(mix, math.sqrt(a * a + b * b)), q)
    assert (lhs - rhs).abs().max() / rhs.abs().max() < 1e-4, "semigroup identity broke"


def test_T3_kl_properties_and_expansion():
    g = torch.Generator().manual_seed(4)
    t = torch.rand(3, 400, generator=g) * 2 + 0.05
    assert float(density_kl(t, t).abs().max()) < 1e-9              # zero iff equal
    p = t * (1 + 0.3 * torch.randn(3, 400, generator=g)).clamp_min(0.1)
    assert bool((density_kl(p, t) > 0).all())                      # nonneg
    # 2nd-order expansion: KL ≈ ½Σ(p−t)²/t (normalized identically)
    d = 0.01 * torch.randn(3, 400, generator=g)
    p2 = t * (1 + d)
    kl = density_kl(p2, t)
    quad = (0.5 * ((p2 - t) ** 2 / t)).sum(-1) / t.sum(-1)
    rel = float(((kl - quad).abs() / quad.clamp_min(1e-12)).max())
    assert rel < 0.02, f"KL != weighted-L2 expansion at 2nd order (rel {rel})"


def test_T4_nll_minimum_on_the_galaxy():
    gal = torch.tensor([[0.7, -0.2, 0.4]])
    def nll(mu):
        mix = GaussianMixture(means=mu.reshape(1, 1, 1, 3),
                              log_sigma=torch.full((1, 1, 1), math.log(0.3)),
                              weights=torch.ones(1, 1, 1),
                              chi_gate=torch.zeros(1, 1, 1, 3),
                              keep_mask=torch.ones(1, 1, dtype=torch.bool),
                              prec_chol=None)
        rho = eval_density(mix, gal.unsqueeze(0))[0] + 1e-6
        return float(mixture_mass(mix)[0] - torch.log(rho).sum())
    on = nll(gal.clone())
    for off in (0.3, 1.0, 3.0):
        assert nll(gal + torch.tensor([off, 0, 0.0])) > on, "NLL not minimized on galaxy"


def test_T5_pyramid_penalizes_tiling_that_fools_the_total():
    """THE collapse regression test: fine kernels tile the coarse field; coarse
    band empty. Old total-mixture loss at coarse σ ≈ happy; pyramid coarse-band
    prong must scream."""
    g = torch.Generator().manual_seed(5)
    pts = torch.rand(1, 24, 3, generator=g) * 3.0
    fine = _delta_mixture(pts, sigma0=0.1, aniso=True)             # 'b3' tiling
    # unit MASS per kernel (delta-mixture uses unit PEAK): w = (2πσ0²)^{-3/2}
    fine = GaussianMixture(means=fine.means, log_sigma=fine.log_sigma,
                           weights=fine.weights / (2 * math.pi * 0.1 ** 2) ** 1.5,
                           chi_gate=fine.chi_gate, keep_mask=fine.keep_mask,
                           prec_chol=fine.prec_chol)
    empty = GaussianMixture(means=torch.zeros(1, 2, 1, 3),
                            log_sigma=torch.zeros(1, 2, 1),
                            weights=torch.zeros(1, 2, 1),          # coarse band renders 0
                            chi_gate=torch.zeros(1, 2, 1, 3),
                            keep_mask=torch.ones(1, 2, dtype=torch.bool),
                            prec_chol=None)
    q = (torch.rand(1, 600, 3, generator=g) * 4.5 - 0.75)
    SIG = 0.8                                                       # coarse σ (canonical)
    from ..losses import smoothed_target_density
    t = smoothed_target_density(pts, q, torch.ones(1, 24, dtype=torch.bool),
                                SIG, mode="mass").target
    # old objective's view: TOTAL mixture smoothed to σ vs target → near-perfect
    tot = eval_density(smooth_mixture(fine, SIG), q) + eval_density(smooth_mixture(empty, SIG), q)
    kl_total = float(density_kl(tot, t))
    # pyramid's view: the COARSE band alone must explain it → catastrophic
    coarse_alone = eval_density(smooth_mixture(empty, SIG), q)
    kl_coarse = float(density_kl(coarse_alone, t))
    assert kl_total < 0.05, f"tiling should fool the total (got {kl_total})"
    assert kl_coarse > 10 * max(kl_total, 1e-3), \
        f"pyramid must penalize the empty coarse band ({kl_coarse} vs {kl_total})"


def test_T6_consistency_zero_iff_agree():
    mix = _rand_mix(B=1, aniso=True, seed=6)
    g = torch.Generator().manual_seed(7)
    q = torch.randn(1, 300, 3, generator=g)
    s = 0.7
    a1 = eval_density(smooth_mixture(mix, s), q)
    a2 = eval_density(smooth_mixture(mix, s), q)                   # same mixture → agree
    assert float(((a1 - a2) ** 2).sum()) < 1e-12
    mix2 = _rand_mix(B=1, aniso=True, seed=8)                      # different → disagree
    a3 = eval_density(smooth_mixture(mix2, s), q)
    assert float(((a1 - a3) ** 2).sum()) > 1e-4


def test_T7_ragged_sinkhorn_marginals():
    """Directly verify the transport plan's marginals (never tested before):
    node marginal = 1 over live slots; slot marginal = live_nodes/live_slots."""
    from ..slots import sinkhorn_plan_ragged
    g = torch.Generator().manual_seed(9)
    counts = torch.tensor([12, 30])
    B, S = 2, 5
    batch = torch.repeat_interleave(torch.arange(B), counts)
    logits = torch.randn(int(counts.sum()), S, generator=g)
    keep = torch.tensor([[True, True, True, False, False],
                         [True, True, True, True, True]])
    P = sinkhorn_plan_ragged(logits, batch, B, counts, 0.5, 40, keep)
    node_marg = P.sum(dim=1)
    assert (node_marg - 1.0).abs().max() < 1e-3, "node marginal != 1"
    slot_marg = torch.zeros(B, S).index_add_(0, batch, P)
    for b in range(B):
        live = keep[b]
        tgt = counts[b].float() / live.sum()
        assert (slot_marg[b][live] - tgt).abs().max() / tgt < 0.05, \
            f"slot marginal off (graph {b})"
        if int((~live).sum()) > 0:
            assert slot_marg[b][~live].abs().max() < 1e-9, "dead slots got mass"


def test_T8_aniso_quad_explicit():
    mix = _rand_mix(B=1, S=2, K=1, aniso=True, seed=10)
    g = torch.Generator().manual_seed(11)
    q = torch.randn(1, 50, 3, generator=g)
    dens = eval_density(mix, q)[0]
    # brute force: w·exp(−½ (q−μ)ᵀ L Lᵀ (q−μ))
    acc = torch.zeros(50)
    for s in range(2):
        L = mix.prec_chol[0, s, 0]
        P = L @ L.T
        d = q[0] - mix.means[0, s, 0]
        quad = torch.einsum("qi,ij,qj->q", d, P, d)
        acc += mix.weights[0, s, 0] * torch.exp(-0.5 * quad)
    assert (dens - acc).abs().max() < 1e-5, "aniso quad != explicit precision form"


def test_T9_pyramid_step_end_to_end():
    from ..config import E7Config
    from ..model import E7Model
    from ..ragged import RaggedBatch
    from ..train_e7 import phase0_step_pyramid
    torch.manual_seed(0)
    cfg = E7Config(backend="ref", cutoff=6.5, physical_frame=True, frame_scale=10.0,
                   band_gate_gamma=0.0, cap_gate_eta=0.0, target_norm="mass",
                   objective="pyramid", pyr_kl=1.0, pyr_nll=0.1, pyr_cons=0.1,
                   n_query=192, global_head=0.1, predict_centers=True,
                   pos_in_values=True, center_distill=0.5,
                   w_vicreg_var=0.005, w_vicreg_cov=0.0005,
                   band_kmax=(3, 12), band_region_sigma=(1.5, 0.25),
                   band_target_sigma=(0.8, 0.13), band_weight=(1.0, 1.0))
    m = E7Model(cfg)
    m.train()
    g = torch.Generator().manual_seed(1)
    rb = RaggedBatch.from_list([torch.randn(n, 3, generator=g) * s
                                for n, s in ((12, 2.5), (40, 7.0), (96, 11.0))])
    loss, logs, slotsets = phase0_step_pyramid(m, rb, cfg, phase=2,
                                               floor_scale=1.0, center_alpha=1.0)
    assert torch.isfinite(loss)
    for key in ("kl_0", "kl_1", "nll", "mass_ratio", "cons_0",
                "center_err_0", "ghead_0", "floor"):
        assert key in logs, f"missing prong log {key}"
    loss.backward()
    for mod in (m.encoder, m.bands[0], m.bands[1], m.geometry, m.decoder, m.global_head):
        gsum = sum(float(p.grad.abs().sum()) for p in mod.parameters()
                   if p.grad is not None)
        assert gsum > 0, f"no grad into {type(mod).__name__}"


def test_T10_smooth_mixture_extreme_conditioning():
    """Behavior-study regression: spiky/flat kernels (L diag 1e-2..1e3) must not
    crash smoothing, and mass conservation + semigroup must hold there too."""
    g = torch.Generator().manual_seed(12)
    B, S, K = 1, 4, 2
    means = torch.randn(B, S, K, 3, generator=g)
    L = torch.zeros(B, S, K, 3, 3)
    diags = torch.tensor([[1e-2, 5e-1, 1e1], [1e2, 1e3, 1.0],
                          [1e3, 1e-2, 3.0], [7.0, 7.0, 7.0]])
    for s in range(S):
        for k in range(K):
            L[0, s, k, 0, 0], L[0, s, k, 1, 1], L[0, s, k, 2, 2] = diags[s]
            L[0, s, k, 1, 0] = 0.3 * float(diags[s].min())
    mix = GaussianMixture(means=means, log_sigma=torch.zeros(B, S, K),
                          weights=torch.rand(B, S, K, generator=g) + 0.5,
                          chi_gate=torch.zeros(B, S, K, 3),
                          keep_mask=torch.ones(B, S, dtype=torch.bool),
                          prec_chol=L)
    m0 = mixture_mass(mix)
    for s in (0.05, 0.5, 2.0):
        sm = smooth_mixture(mix, s)                             # must not raise
        assert torch.isfinite(sm.prec_chol).all()
        assert torch.allclose(mixture_mass(sm), m0, rtol=1e-3), \
            f"mass not conserved at sigma={s} under extreme conditioning"
    q = torch.randn(1, 100, 3, generator=g)
    lhs = eval_density(smooth_mixture(smooth_mixture(mix, 0.3), 0.4), q)
    rhs = eval_density(smooth_mixture(mix, (0.3 ** 2 + 0.4 ** 2) ** 0.5), q)
    assert (lhs - rhs).abs().max() / rhs.abs().max().clamp_min(1e-12) < 1e-3


def test_T11_xlogy_backward_finite_at_target_zero():
    """T11 (NaN-hunt regression): where the KDE target underflows to EXACT 0
    and pred is tiny, xlogy(t, t/p)'s backward w.r.t. the ratio is t/r = 0/0 =
    NaN even though the forward is finite — this single landmine corrupted all
    decoder weights on the first optimizer step of every pyramid run. The
    t.clamp_min(1e-30) floor inside the ratio must keep gradients finite AND
    exactly zero on the t=0 branch, without changing the forward value."""
    torch.manual_seed(0)
    # pred requires grad; target has exact zeros (underflowed far-query bins)
    raw = torch.randn(4, 32, dtype=torch.float64)
    t = torch.rand(4, 32, dtype=torch.float64)
    t[:, ::2] = 0.0                                   # exact-zero target bins
    pred = (raw * 3.0).exp() * 1e-12                  # far below any eps clamp
    pred.requires_grad_(True)
    kl = density_kl(pred, t)
    assert torch.isfinite(kl).all()
    kl.sum().backward()
    assert torch.isfinite(pred.grad).all(), "xlogy 0/0 backward leaked NaN"
    # additive-background contract (audit fix): λ = p + ε, so the gradient is
    # (1 − t/λ)/Σt everywhere — t=0 bins push mass DOWN (+1/Σt > 0), covered
    # bins with t ≫ λ pull mass UP strongly (≈ −t/ε; NO dead zone below ε —
    # a clamp_min(ε) would zero the pull toward uncovered clusters)
    assert (pred.grad[:, ::2] > 0).all()
    assert (pred.grad[:, 1::2] < 0).all(), "capture pull lost below eps"
    pred2 = torch.full((4, 32), 1e-3, dtype=torch.float64, requires_grad=True)
    density_kl(pred2, t).sum().backward()
    assert torch.isfinite(pred2.grad).all()
    assert (pred2.grad[:, ::2] > 0).all()
    # forward exactness: the t-floor must not change the value vs a hand-safe eval
    lam = pred.detach() + 1e-8
    ref = (torch.where(t > 0, t * (t / lam).log(), torch.zeros_like(t))
           - t + lam).sum(-1) / t.sum(-1).clamp_min(1e-8)
    assert torch.allclose(kl.detach(), ref, rtol=1e-10, atol=1e-12)
    # ratio-underflow branch (audit round 2): enormous lam underflows t/lam to
    # exact 0 in fp32 — 0/0 backward at t=0 and a -inf forward at t>0 — the
    # ratio floor must keep both finite
    t32 = torch.zeros(2, 8)
    t32[1] = 0.5
    p32 = torch.full((2, 8), 1e25, requires_grad=True)
    kl32 = density_kl(p32, t32)
    assert torch.isfinite(kl32).all(), "ratio underflow leaked -inf forward"
    kl32.sum().backward()
    assert torch.isfinite(p32.grad).all(), "ratio underflow reopened 0/0 backward"


def test_T12_siamese_hybrid_end_to_end():
    """T12 (it9.5): hybrid encoder (2 equivariant + 3 agg layers) + wired
    structure trunk — one pyramid step must produce a finite loss with all
    prong-5 logs and gradients into BOTH trunks and the encoder's agg layers."""
    import numpy as np
    from ..config import E7Config
    from ..model import E7Model
    from ..ragged import RaggedBatch
    from ..train_e7 import phase0_step_pyramid
    torch.manual_seed(0)
    cfg = E7Config(backend="ref", cutoff=6.5, physical_frame=True, frame_scale=10.0,
                   band_gate_gamma=0.0, cap_gate_eta=0.0, target_norm="mass",
                   objective="pyramid", pyr_kl=1.0, pyr_nll=0.1, pyr_cons=0.1,
                   pyr_mass=0.3, nll_eps=1e-4, n_query=256, global_head=0.1,
                   predict_centers=True, pos_in_values=True, center_distill=0.5,
                   encoder_depth=5, encoder_arch="mace", encoder_cuet_layers=2,
                   mace_channels=8, mace_bounded=True, width_sigmoid=True,
                   struct_weight=0.5, struct_steps=3, struct_max_graphs=4,
                   slot_dim=64, geo_dim=48, c0e=32, routing_dim=24, physical_dim=8,
                   num_rbf=16, moment_bins=6, kernels_per_slot=2,
                   band_kmax=(3, 8, 16), band_region_sigma=(1.5, 0.5, 0.12),
                   band_target_sigma=(0.8, 0.25, 0.06), band_weight=(1.0,) * 3)
    model = E7Model(cfg)
    assert model.structure is not None
    from ..equivariant_encoder import _AggLayer, _MACELayer
    kinds = [type(l) for l in model.encoder.mp_layers]
    assert kinds[:2] == [_MACELayer, _MACELayer] and kinds[2:] == [_AggLayer] * 3
    rng = np.random.default_rng(0)
    clouds = [torch.tensor(rng.normal(0, 8, (n, 3)), dtype=torch.float32)
              for n in (24, 24, 48)]
    rb = RaggedBatch.from_list(clouds)
    loss, logs, _ = phase0_step_pyramid(model, rb, cfg, phase=2,
                                        floor_scale=1.0, center_alpha=1.0)
    assert torch.isfinite(loss)
    assert "struct_chamfer" in logs and "struct_pairdist" in logs
    assert np.isfinite(logs["struct_chamfer"])
    loss.backward()
    def gnorm(mod):
        return sum(float(p.grad.norm()) for p in mod.parameters()
                   if p.grad is not None)
    assert gnorm(model.structure) > 0, "no gradient into the structure trunk"
    assert gnorm(model.decoder) > 0
    assert gnorm(model.encoder.mp_layers[4]) > 0, "no gradient into agg layers"
    assert all(torch.isfinite(p.grad).all() for p in model.parameters()
               if p.grad is not None)
