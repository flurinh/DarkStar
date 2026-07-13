"""it10 theorem battery T13–T22 — transport cumulative composition
(e7/CUMULATIVE_SPEC.md §4; numbering continues test_it9_math's T1–T12).

The composition's four load-bearing claims, each pinned as a theorem:
  R1 mass is STRUCTURAL (children softmax-split the parent's analytic mass),
  R2 density ≥ 0 everywhere a log sees it (signed fields are an unbounded-below
     mine through the existing KL floors — T19 keeps the negative control),
  R3 scale purity is LOSS-TOPOLOGICAL (detached prefix; no coarse loss sees fine
     params — band-local; shared trunks are excluded and documented),
  R4 children are ordinary Gaussians (smooth_mixture / mixture_mass untouched).
All CPU, seeded.
"""
import math

import pytest
import torch

from ..config import E7Config
from ..density_decoder import (AdditiveDensityDecoder, assert_nonneg_mixture,
                               cat_kernels, compose_cumulative, eval_density,
                               flat_kernels, mass_gate, mixture_mass,
                               smooth_mixture)
from ..losses import density_kl
from ..types import LevelSpec, SlotSet


BANDS = ((2, 0.8, 0.5), (4, 0.3, 0.2), (6, 0.12, 0.08))     # (kmax, region σ, target σ)


def _specs():
    return [LevelSpec(level=i, kmax=k, pool_ratio=1.0, temperature=0.5,
                      sigma_floor=0.25, sigma_ceil=1.5, region_sigma=r, target_sigma=t)
            for i, (k, r, t) in enumerate(BANDS)]


def _decoder(c=3, floor=0.0, centroid=False, width_mode="parent", randomize=True,
             seed=0, dtype=torch.float32):
    torch.manual_seed(seed)
    dec = AdditiveDensityDecoder(slot_dim=32, kernels_per_slot=2,
                                 primitive="anisotropic", width_sigmoid=True,
                                 compose="transport", children_per_kernel=c,
                                 child_frac_floor=floor, child_centroid=centroid,
                                 child_width_mode=width_mode)
    if randomize:      # heads ship at (near-)identity init; theorems need generic raws
        g = torch.Generator().manual_seed(seed + 1)
        for lin in (dec.child_frac, dec.child_off, dec.child_prec):
            lin.weight.data = torch.randn(lin.weight.shape, generator=g) * 0.3
            lin.bias.data = torch.randn(lin.bias.shape, generator=g) * 0.1
    return dec.to(dtype)


def _slots(B, fa, seed=0, dtype=torch.float32):
    """Per-band SlotSets whose keep_mask realizes the given first_active pattern
    (bands coarser than fa[b] content-dead — the volume-tied suffix)."""
    g = torch.Generator().manual_seed(seed)
    out = []
    for j, (k, _, _) in enumerate(BANDS):
        codes = torch.randn(B, k, 32, generator=g, dtype=dtype)
        centers = torch.randn(B, k, 3, generator=g, dtype=dtype) * 0.6
        keep = torch.ones(B, k, dtype=torch.bool)
        keep &= (fa <= j).unsqueeze(1)                          # suffix activation
        out.append(SlotSet(codes=codes, keep_mask=keep,
                           attn=torch.ones(B, k, 4, dtype=dtype), level=j,
                           routing_slice=(0, 24), physical_slice=(24, 32),
                           centers=centers))
    return out


def _compose(dec, slotsets, fa):
    base = [dec(ss, base_sigma=sp.region_sigma) for ss, sp in zip(slotsets, _specs())]
    return base, compose_cumulative(dec, slotsets, base, _specs(), fa)


def _kernel_masses(mix):
    w = mix.weights * mix.keep_mask.unsqueeze(-1).to(mix.weights.dtype)
    detL = torch.diagonal(mix.prec_chol, dim1=-2, dim2=-1).prod(-1)
    return w * (2.0 * math.pi) ** 1.5 / detL.clamp_min(1e-30)   # [B,S,K]


# ───────────────────────── T13 — cumulative mass exactness (R1) ─────────────────────────
@pytest.mark.parametrize("dtype,tol", [(torch.float32, 1e-6), (torch.float64, 1e-12)])
def test_T13_cumulative_mass_exact(dtype, tol):
    """mixture_mass(C_j) == the base's mass at EVERY level, for every j_min pattern,
    invariant under smoothing; per-parent child masses sum to the parent's."""
    fa = torch.tensor([0, 1, 2, 0, 1])
    dec = _decoder(dtype=dtype)
    slotsets = _slots(5, fa, dtype=dtype)
    base, cums = _compose(dec, slotsets, fa)
    oh = torch.nn.functional.one_hot(fa, 3).to(dtype)
    m_base = (torch.stack([mixture_mass(b) for b in base], 1) * oh).sum(1).detach()
    for j, C in enumerate(cums):
        live = (fa <= j).to(dtype)                              # samples whose base arrived
        err = (mixture_mass(C) - m_base * live).abs() / m_base.clamp_min(1e-30)
        assert float(err.max()) < tol, f"level {j}: mass drift {float(err.max()):.3e}"
        # smoothing conserves it (T1). Tolerances are CONDITIONING-bound, not
        # transport-bound: the push-through Cholesky route squares the precision
        # (cond(LᵀL) ~ cond(P)²) and randomized two-level shear stacks reach
        # cond ~1e10 → ~1e-5 even in fp64. The unsmoothed check above is the
        # transport theorem (1e-6/1e-12-exact); this one guards integration.
        stol = 1e-3 if dtype == torch.float32 else 1e-4
        for sig in (0.05, 0.3, 1.7):
            errs = (mixture_mass(smooth_mixture(C, sig)) - m_base * live).abs() / m_base
            assert float(errs.max()) < stol, f"σ={sig} broke mass at level {j}"
    # per-parent exactness: children of parent m are the contiguous c-block
    ch = dec.refine(slotsets[1], cums[0], 0.5, 0.2)
    pm = _kernel_masses(cums[0]).reshape(5, -1)                 # [B,M]
    cm = _kernel_masses(ch).reshape(5, pm.shape[1], dec.c_child).sum(-1)
    err = (cm - pm).abs() / pm.clamp_min(1e-30)
    assert float(err.max()) < max(tol, 1e-6)


# ───────────────────────── T14 — identity containment ─────────────────────────
def test_T14_identity_init_contains_prefix():
    """Raw-zero heads ⇒ refine(C) renders pointwise EQUAL to C (the innovation is a
    refinement operator growing from zero; the semigroup residual starts at 0) —
    also the validation of the race-unverified parent-relative width map. One GD
    step must not increase the band loss."""
    fa = torch.zeros(4, dtype=torch.long)
    dec = _decoder(randomize=False, dtype=torch.float64)
    with torch.no_grad():                                       # exact zero (ships at std 1e-2)
        dec.child_off.weight.zero_()
    slotsets = _slots(4, fa, dtype=torch.float64)
    base, cums = _compose(dec, slotsets, fa)
    g = torch.Generator().manual_seed(3)
    q = torch.randn(4, 4096, 3, generator=g, dtype=torch.float64) * 3.0   # incl. far tails
    for j in (1, 2):
        a = eval_density(cums[j], q)
        b = eval_density(cums[j - 1], q)
        rel = (a - b).abs().max() / b.max().clamp_min(1e-30)
        assert float(rel) < 1e-12, f"identity broken at level {j}: rel {float(rel):.2e}"
        # prong-3 residual at identity == 0
        s = _specs()[j - 1].target_sigma
        r = (eval_density(smooth_mixture(cums[j], s), q)
             - eval_density(smooth_mixture(cums[j - 1], s), q)).abs().max()
        assert float(r) < 1e-12
    # one GD step on the refine heads does not increase the band-1 loss
    t = eval_density(smooth_mixture(cums[1], 0.2), q).detach() * 1.1 + 0.01
    def band_loss():
        _, cu = _compose(dec, slotsets, fa)
        return density_kl(eval_density(smooth_mixture(cu[1], 0.2), q), t).mean()
    l0 = band_loss()
    l0.backward()
    with torch.no_grad():
        for p in (dec.child_frac, dec.child_off, dec.child_prec):
            for w in p.parameters():
                if w.grad is not None:
                    w -= 1e-3 * w.grad
    assert float(band_loss()) <= float(l0) + 1e-12, "GD step increased the band loss at identity"


# ───────────────────────── T15 — loss-topology purity (R3, the collapse guard) ─────────
def test_T15_loss_topology_purity():
    """No gradient path from any band's loss into any coarser band's kernels or
    band-local params; the base loss never sees the refine heads. Shared trunks
    (encoder / decoder trunk / geometry head) are EXCLUDED — multi-task by design
    (judge caveat §0.1) — and asserted to receive gradient from both ends."""
    import numpy as np
    from ..model import E7Model
    from ..ragged import RaggedBatch
    from ..train_e7 import phase0_step_pyramid
    torch.manual_seed(0)
    cfg = E7Config(backend="ref", cutoff=6.5, physical_frame=True, frame_scale=10.0,
                   band_gate_gamma=3.0, cap_gate_eta=0.0, target_norm="mass",
                   objective="pyramid", compose="transport", children_per_kernel=3,
                   pyr_kl=1.0, pyr_nll=0.1, pyr_cons=0.1, pyr_mass=0.3,
                   nll_eps=1e-4, n_query=192, predict_centers=False,
                   slot_dim=64, c0e=32, routing_dim=24, physical_dim=8,
                   num_rbf=16, moment_bins=6, kernels_per_slot=2,
                   band_kmax=(3, 6, 12), band_region_sigma=(1.5, 0.5, 0.12),
                   band_target_sigma=(0.8, 0.25, 0.06), band_weight=(1.0,) * 3)
    model = E7Model(cfg)
    rng = np.random.default_rng(0)
    rb = RaggedBatch.from_list([torch.tensor(rng.normal(0, 8, (n, 3)),
                                             dtype=torch.float32) for n in (16, 24, 48)])
    # (a) L_base = a loss on C_{j_min} ALONE (the base level) → the refine heads are
    #     not even in its graph (grad None). Fixture decoder, fa=0 batch.
    dec = _decoder(seed=21)
    sl = _slots(3, torch.zeros(3, dtype=torch.long), seed=21)
    _, cu = _compose(dec, sl, torch.zeros(3, dtype=torch.long))
    q0 = torch.randn(3, 256, 3, generator=torch.Generator().manual_seed(22))
    density_kl(eval_density(smooth_mixture(cu[0], 0.5), q0),
               eval_density(smooth_mixture(cu[0], 0.5), q0).detach() * 1.2).mean().backward()
    for name in ("child_frac", "child_off", "child_prec", "parent_embed", "ctx_mix"):
        for w in getattr(dec, name).parameters():
            assert w.grad is None or float(w.grad.abs().max()) == 0.0, \
                f"base loss leaked into refine head {name}"
    # (a') children of a MASSLESS prefix are gradient-inert: an fa=1 batch scored at
    #      level 1 (C_1 = base_1 for every sample) must leave the refine heads with
    #      exactly-zero gradient even though refine() ran in the graph.
    dec2 = _decoder(seed=23)
    fa1 = torch.ones(3, dtype=torch.long)
    sl2 = _slots(3, fa1, seed=23)
    _, cu2 = _compose(dec2, sl2, fa1)
    density_kl(eval_density(smooth_mixture(cu2[1], 0.2), q0),
               eval_density(smooth_mixture(cu2[1], 0.2), q0).detach() * 1.2).mean().backward()
    for name in ("child_frac", "child_off", "child_prec"):
        for w in getattr(dec2, name).parameters():
            assert w.grad is None or float(w.grad.abs().max()) == 0.0, \
                f"massless-prefix children carried gradient through {name}"
    # (b) full model loss: refine heads and finest band DO train (mechanism live)
    torch.manual_seed(1)
    model.zero_grad(set_to_none=True)
    lf, _, _ = phase0_step_pyramid(model, rb, cfg, phase=2)
    lf.backward()
    got = sum(float(w.grad.abs().sum()) for name in ("child_frac", "child_off", "child_prec")
              for w in getattr(model.decoder, name).parameters() if w.grad is not None)
    assert got > 0, "refine heads receive no gradient from the full pyramid loss"
    # (c) perturbing the FINEST band's slot module leaves coarser cumulative renders
    #     bit-identical (composition purity at the module level)
    from ..anchor import compute_anchor  # noqa: F401  (imports kept minimal)
    from ..ragged import ragged_anchor, ragged_frame, ragged_to_canonical
    anchor = ragged_anchor(rb); frame = ragged_frame(rb, anchor)
    pc = ragged_to_canonical(rb, frame, anchor) / cfg.frame_scale
    er = model.encoder.forward_ragged(rb.x, rb.batch, rb.counts, anchor.anchor, anchor.scale)
    content = torch.cat([er["node_inv"], er["node_pseudo"]], dim=-1)
    def cum01():
        sl = [band.forward_ragged(content, pc, rb.batch, rb.counts, spec)
              for band, spec in zip(model.bands, model.band_specs)]
        base = [model.decoder(s, base_sigma=sp.region_sigma)
                for s, sp in zip(sl, model.band_specs)]
        fa = torch.zeros(rb.num_graphs, dtype=torch.long)
        cu = compose_cumulative(model.decoder, sl, base, model.band_specs, fa)
        qq = pc[:64].unsqueeze(0).expand(rb.num_graphs, 64, 3)
        return (eval_density(cu[0], qq), eval_density(cu[1], qq))
    model.eval()                     # slot content-init noise is train-only; the purity
    with torch.no_grad():            # diff must see PARAMETERS, not RNG state
        a0, a1 = cum01()
        for w in model.bands[2].parameters():
            w += 1.0
        b0, b1 = cum01()
    assert torch.equal(a0, b0) and torch.equal(a1, b1), \
        "finest-band params reached a coarser cumulative"


# ───────────────────────── T16 — multipole leak ladder ─────────────────────────
def test_T16_multipole_leak_ladder():
    """Coarse-visible transport decays with offset scale: squared rel-L2 of the
    σ_prev-smoothed render vs the parent falls with slope ≈2 (free) and ≥3.3
    (centroid-preserving: first moment killed ⇒ next order), ordering asserted."""
    torch.manual_seed(0)
    B, sig_prev = 1, 0.6
    mu = torch.zeros(B, 1, 1, 3, dtype=torch.float64)
    L = torch.eye(3, dtype=torch.float64).reshape(1, 1, 1, 3, 3).clone() / 0.25
    from ..types import GaussianMixture
    parent = GaussianMixture(means=mu, log_sigma=torch.zeros(B, 1, 1, dtype=torch.float64),
                             weights=torch.ones(B, 1, 1, dtype=torch.float64),
                             chi_gate=torch.zeros(B, 1, 1, 3, dtype=torch.float64),
                             keep_mask=torch.ones(B, 1, dtype=torch.bool),
                             prec_chol=L)
    g = torch.Generator().manual_seed(1)
    u = torch.randn(4, 3, generator=g, dtype=torch.float64)
    u = u / u.norm(dim=-1, keepdim=True)
    f = torch.tensor([0.4, 0.3, 0.2, 0.1], dtype=torch.float64)
    q = torch.randn(B, 8192, 3, generator=g, dtype=torch.float64) * 1.2
    ref = eval_density(smooth_mixture(parent, sig_prev), q)
    def leak(scale, centroid):
        uu = u * scale
        if centroid:
            uu = uu - (f.unsqueeze(-1) * uu).sum(0, keepdim=True)
        ch = GaussianMixture(
            means=(mu.reshape(1, 1, 1, 3) + uu.reshape(1, 4, 1, 3) * 0.25),
            log_sigma=torch.zeros(B, 4, 1, dtype=torch.float64),
            weights=(f.reshape(1, 4, 1) * torch.ones(B, 4, 1, dtype=torch.float64)
                     * parent.weights[0, 0, 0]),
            chi_gate=torch.zeros(B, 4, 1, 3, dtype=torch.float64),
            keep_mask=torch.ones(B, 4, dtype=torch.bool), prec_chol=L.expand(1, 4, 1, 3, 3))
        d = eval_density(smooth_mixture(ch, sig_prev), q)
        return float(((d - ref) ** 2).sum() / (ref ** 2).sum())
    scales = [0.05, 0.1, 0.2, 0.4]
    import numpy as np
    sl_free = np.polyfit(np.log(scales), np.log([leak(s, False) for s in scales]), 1)[0]
    sl_cent = np.polyfit(np.log(scales), np.log([leak(s, True) for s in scales]), 1)[0]
    assert 1.5 < sl_free < 2.6, f"free-transport leak slope {sl_free:.2f}"
    assert sl_cent > 3.3, f"centroid-preserving leak slope {sl_cent:.2f}"
    assert sl_cent > sl_free + 1.0


# ───────────────────────── T17 — positivity + NLL health (R2) ─────────────────────────
def test_T17_positivity_and_nll_health():
    fa = torch.tensor([0, 1, 2, 0])
    dec = _decoder(seed=7)
    slotsets = _slots(4, fa, seed=7)
    for p in dec.parameters():
        p.requires_grad_(True)
    base, cums = _compose(dec, slotsets, fa)
    C = cums[-1]
    assert float((C.weights * C.keep_mask.unsqueeze(-1)).min()) >= 0.0
    g = torch.Generator().manual_seed(8)
    q = torch.cat([torch.randn(4, 90000, 3, generator=g),
                   torch.randn(4, 10000, 3, generator=g) * 30.0], dim=1)  # far tails
    with torch.autograd.set_detect_anomaly(True):
        rho = eval_density(C, q)
        assert float(rho.min()) >= 0.0
        nll = -(rho + 1e-4).log().mean()
        assert torch.isfinite(nll)
        nll.backward()
    for p in dec.parameters():
        if p.grad is not None:
            assert torch.isfinite(p.grad).all()


# ───────────────────────── T18 — fraction-floor revival (R7) ─────────────────────────
def test_T18_fraction_floor_revival():
    fa = torch.zeros(2, dtype=torch.long)
    grads = {}
    for floor in (0.0, 0.01):
        dec = _decoder(c=3, floor=floor, randomize=False, seed=5)
        with torch.no_grad():                                   # rig: child 0 suppressed
            dec.child_frac.bias.copy_(torch.tensor([-20.0, 0.0, 0.0]))
        slotsets = _slots(2, fa, seed=5)
        base, cums = _compose(dec, slotsets, fa)
        ch = dec.refine(slotsets[1], cums[0], 0.5, 0.2)         # children only (no base cat)
        m = _kernel_masses(ch).reshape(2, -1, 3)                # [B,M,c] child masses
        if floor > 0:
            pm = _kernel_masses(cums[0]).reshape(2, -1)
            assert float((m[..., 0] - floor * pm).min()) > -1e-9, "floor violated"
        q = torch.randn(2, 512, 3, generator=torch.Generator().manual_seed(6))
        eval_density(ch, q).sum().backward()
        gw = dec.child_off.weight.grad.reshape(3, 3, -1)        # rows [c,3,h]; child 0 = [0]
        grads[floor] = float(gw[0].abs().sum())
    assert grads[0.01] > 100.0 * max(grads[0.0], 1e-30), \
        f"floor revival too weak: {grads[0.01]:.2e} vs {grads[0.0]:.2e}"


# ───────────────────────── T19 — signed-field negative control + guard ─────────────────
def test_T19_signed_field_mine_and_guard():
    """WHY signed innovations are banned (the way T5 pins the it8 collapse): through
    the EXISTING floors, the KL objective DECREASES as a negative dig deepens —
    silently unbounded below (judge: λ=−10 → −80.08, gradient +1 into the dig).
    And the shipped guard fires on any negated-weight mixture."""
    t = torch.zeros(1, 64, dtype=torch.float64)
    t[0, ::2] = 0.5
    dig = torch.full((1, 64), 2.0, dtype=torch.float64)
    l0 = float(density_kl(dig, t).sum())
    for lam in (-10.0, -100.0):
        d = dig.clone(); d[0, 1] = lam
        l = float(density_kl(d, t).sum())
        assert l < l0, "dig did not lower the loss — mine sealed?"
        l0 = l                                                   # deeper dig, lower loss
    from ..types import GaussianMixture
    bad = GaussianMixture(means=torch.zeros(1, 1, 1, 3),
                          log_sigma=torch.zeros(1, 1, 1),
                          weights=-torch.ones(1, 1, 1),
                          chi_gate=torch.zeros(1, 1, 1, 3),
                          keep_mask=torch.ones(1, 1, dtype=torch.bool),
                          prec_chol=torch.eye(3).reshape(1, 1, 1, 3, 3))
    with pytest.raises(AssertionError):
        assert_nonneg_mixture(bad, "T19")


# ───────────────────────── T20 — truncation/ragged equivalence ─────────────────────────
def test_T20_truncation_matches_sequential_reference():
    """gate+concat == the per-sample sequential chain, on a batch mixing every
    j_min; gated zero-mass kernels contribute exactly 0."""
    fa = torch.tensor([0, 1, 2])
    dec = _decoder(seed=11, dtype=torch.float64)
    slotsets = _slots(3, fa, seed=11, dtype=torch.float64)
    base, cums = _compose(dec, slotsets, fa)
    g = torch.Generator().manual_seed(12)
    q = torch.randn(3, 1024, 3, generator=g, dtype=torch.float64) * 2.0
    dens = [eval_density(C, q) for C in cums]

    def slice_ss(ss, b):
        return SlotSet(codes=ss.codes[b:b + 1], keep_mask=ss.keep_mask[b:b + 1],
                       attn=ss.attn[b:b + 1], level=ss.level,
                       routing_slice=ss.routing_slice, physical_slice=ss.physical_slice,
                       centers=ss.centers[b:b + 1])

    def slice_mix(mx, b):
        from ..types import GaussianMixture
        return GaussianMixture(means=mx.means[b:b + 1], log_sigma=mx.log_sigma[b:b + 1],
                               weights=mx.weights[b:b + 1], chi_gate=mx.chi_gate[b:b + 1],
                               keep_mask=mx.keep_mask[b:b + 1],
                               prec_chol=mx.prec_chol[b:b + 1])
    specs = _specs()
    for b in range(3):
        C = None
        for j in range(3):
            if j < int(fa[b]):
                continue
            if j == int(fa[b]):
                C = flat_kernels(slice_mix(base[j], b))          # the sample's own chain
            else:
                C = flat_kernels(dec.refine(slice_ss(slotsets[j], b), C,
                                            specs[j - 1].target_sigma,
                                            specs[j].target_sigma))
            ref = eval_density(C, q[b:b + 1])
            got = dens[j][b:b + 1]
            rel = (ref - got).abs().max() / ref.abs().max().clamp_min(1e-30)
            assert float(rel) < 1e-9, f"sample {b} level {j}: rel {float(rel):.2e}"
        for j in range(int(fa[b])):                              # pre-base levels: zero mass
            assert float(mixture_mass(cums[j])[b]) == 0.0
            assert float(dens[j][b].abs().max()) == 0.0


# ───────────────────────── T21 — checkpoint compatibility ─────────────────────────
def test_T21_views_ckpt_compat_and_seeded_step():
    """compose='views' builds NO transport modules (state_dict keys identical to a
    legacy decoder) and the views pyramid step still runs with the legacy log set."""
    legacy = AdditiveDensityDecoder(slot_dim=32, kernels_per_slot=2,
                                    primitive="anisotropic", width_sigmoid=True)
    views = AdditiveDensityDecoder(slot_dim=32, kernels_per_slot=2,
                                   primitive="anisotropic", width_sigmoid=True,
                                   compose="views", children_per_kernel=4)
    assert set(legacy.state_dict().keys()) == set(views.state_dict().keys())
    assert not any(k.startswith(("parent_embed", "ctx_mix", "child_"))
                   for k in views.state_dict())
    import numpy as np
    from ..model import E7Model
    from ..ragged import RaggedBatch
    from ..train_e7 import phase0_step_pyramid
    cfg = E7Config(backend="ref", cutoff=6.5, physical_frame=True, frame_scale=10.0,
                   band_gate_gamma=3.0, target_norm="mass", objective="pyramid",
                   n_query=128, slot_dim=64, c0e=32, routing_dim=24, physical_dim=8,
                   num_rbf=16, moment_bins=6, kernels_per_slot=2,
                   band_kmax=(3, 6), band_region_sigma=(1.5, 0.5),
                   band_target_sigma=(0.8, 0.25), band_weight=(1.0, 1.0))
    assert cfg.pyr_cons == 0.1, "views must keep the legacy consistency default"
    torch.manual_seed(0)
    model = E7Model(cfg)
    rng = np.random.default_rng(0)
    rb = RaggedBatch.from_list([torch.tensor(rng.normal(0, 8, (n, 3)),
                                             dtype=torch.float32) for n in (16, 32)])
    torch.manual_seed(2)
    l1, logs1, _ = phase0_step_pyramid(model, rb, cfg, phase=2)
    torch.manual_seed(2)
    l2, logs2, _ = phase0_step_pyramid(model, rb, cfg, phase=2)
    assert torch.equal(l1, l2) and logs1 == logs2               # seeded determinism
    assert "mass_ratio_0" in logs1 and "mass_ratio_1" in logs1  # legacy log set


def test_T21b_transport_default_demotes_consistency():
    cfg = E7Config(compose="transport", decoder_primitive="anisotropic")
    assert cfg.pyr_cons == 0.01
    cfg2 = E7Config(compose="transport", pyr_cons=0.05)
    assert cfg2.pyr_cons == 0.05                                # explicit value respected


# ───────────────────────── T22 — child symmetry break ─────────────────────────
def test_T22_child_symmetry_break():
    fa = torch.zeros(2, dtype=torch.long)
    # zero-init offsets: children coincide (the lock, documented)
    dec0 = _decoder(randomize=False, seed=9)
    with torch.no_grad():
        dec0.child_off.weight.zero_()
    slotsets = _slots(2, fa, seed=9)
    _, cums0 = _compose(dec0, slotsets, fa)
    ch = dec0.refine(slotsets[1], cums0[0], 0.5, 0.2)
    cmu = ch.means.reshape(2, -1, dec0.c_child, 3)
    assert float((cmu - cmu[:, :, :1]).abs().max()) == 0.0, "children moved at zero init"
    # shipped init (std 1e-2): children differ immediately
    dec1 = _decoder(randomize=False, seed=9)
    ch1 = dec1.refine(slotsets[1], cums0[0], 0.5, 0.2)
    cmu1 = ch1.means.reshape(2, -1, dec1.c_child, 3)
    assert float((cmu1 - cmu1[:, :, :1]).abs().max()) > 0.0, "symmetry not broken at ship init"
