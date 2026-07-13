"""it12 info-flow battery T-E1..T-E9 — scale-anchored band reads
(e7/specs/encoder_decomposition_spec.md §7; style mirrors test_compose.py).

The read design's load-bearing claims, each pinned:
  T-E1/E2  tap purity is STRUCTURAL — band-j losses cannot reach layers above
           tap_j (gradient topology), band-j content cannot contain them (bits),
  T-E3     every read is 0e (rotation/translation-invariant, parity-even;
           pseudoscalars flip), dense/ragged parity (shared _run_mp/composer),
  T-E4     resolution matching (arm 4 F3): bands 0..nb−2 carry NO statistic
           with sub-σ_j resolution — the class-namer "blind below σ_base",
  T-E5     the kde innovation column detaches its coarse term — the SAME sg[·]
           boundary as CUMULATIVE_SPEC's detached prefix,
  T-E6/E7  the content gate is a deterministic, label-free pure function of
           positions that NEVER touches activation, and its hard form is a
           contiguous prefix by construction,
  T-E8     the scale covariate log(2R_rms/σ_j) is wired (trivially readable),
  T-E9     all flags off = byte-identical legacy (state_dict keys, seeded
           phase0_step_pyramid, zero-pad ckpt hook).
T-E10 (trained leakage bars at 2k/20k) is a RUN-TIME bar, not a unit test —
recorded here as an explicit skip. All CPU, seeded, backend "ref".
"""
import math

import numpy as np
import pytest
import torch

from ..config import E7Config
from ..losses import (band_suffix, content_prefix, content_weights,
                      hard_live_bands, octave_excess, octave_excess_ragged)
from ..model import E7Model, compose_band_contents
from ..ragged import RaggedBatch, ragged_anchor, ragged_frame, ragged_to_canonical
from ..train_e7 import _band_contents_ragged, phase0_step_pyramid


# galaxy-shaped fixture ladder (BANK units): target σ (4.0, 1.26, 0.40) →
# canonical /frame_scale; cutoffs = σ_{j−1} octave-reach rule (8.0, 4.0, 1.26)
def _cfg(**kw):
    base = dict(backend="ref", cutoff=6.5, physical_frame=True, frame_scale=10.0,
                band_gate_gamma=3.0, cap_gate_eta=0.0, target_norm="mass",
                objective="pyramid", compose="transport", children_per_kernel=3,
                n_query=128, slot_dim=64, c0e=32, routing_dim=24, physical_dim=8,
                num_rbf=16, moment_bins=6, kernels_per_slot=2,
                encoder_depth=3, encoder_arch="painn",
                band_kmax=(3, 6, 12), band_region_sigma=(0.76, 0.24, 0.076),
                band_target_sigma=(0.40, 0.126, 0.040), band_weight=(1.0,) * 3)
    base.update(kw)
    return E7Config(**base)


TAPS = (2, 0, -1)
CUTS = (8.0, 4.0, 1.26)
IT12 = dict(band_tap=TAPS, band_read_cutoffs=CUTS,
            band_phys_mask=True, band_scale_cond=True)
SIG_PHYS = (4.0, 1.26, 0.40)


def _rb(sizes=(16, 24, 48), seed=0, scale=8.0):
    rng = np.random.default_rng(seed)
    return RaggedBatch.from_list([torch.tensor(rng.normal(0, scale, (n, 3)),
                                               dtype=torch.float32) for n in sizes])


def _contents(model, cfg, rb):
    anchor = ragged_anchor(rb)
    frame = ragged_frame(rb, anchor)
    pc = ragged_to_canonical(rb, frame, anchor) / cfg.frame_scale
    er = model.encoder.forward_ragged(rb.x, rb.batch, rb.counts,
                                      anchor.anchor, anchor.scale)
    return _band_contents_ragged(model, cfg, er, rb, anchor), er, anchor, pc


# ───────────────────── T-E1 — tap gradient purity (autograd, exact) ─────────────────────
def test_TE1_tap_gradient_purity():
    """grad(L_j, mp_layers[i].params) ≡ 0 for all i > tap_j; the −1 band's loss
    reaches only lin_in/lin_out + featurizer (no MP layer at all)."""
    torch.manual_seed(0)
    cfg = _cfg(**IT12)
    model = E7Model(cfg)
    rb = _rb()
    contents, _, _, _ = _contents(model, cfg, rb)
    for j, tap in enumerate(TAPS):
        model.zero_grad(set_to_none=True)
        contents[j].pow(2).sum().backward(retain_graph=True)
        for li, layer in enumerate(model.encoder.mp_layers):
            g = sum(float(p.grad.abs().sum()) for p in layer.parameters()
                    if p.grad is not None)
            if li > tap:
                assert g == 0.0, f"band {j} (tap {tap}) leaked grad into layer {li}"
            else:
                assert g > 0.0, f"band {j} (tap {tap}) has NO grad into layer {li}"
        # the featurizer trains from every band (lin_in is on every tap's path)
        g_in = sum(float(p.grad.abs().sum())
                   for p in model.encoder.lin_in.parameters() if p.grad is not None)
        assert g_in > 0.0, f"band {j}: featurizer got no gradient"


# ───────────────────── T-E2 — tap content purity (bits) ─────────────────────
def test_TE2_tap_content_purity():
    """Randomize mp_layers above tap_j → band-j content bit-identical (codes
    cannot CONTAIN deeper content — availability, not just gradients)."""
    torch.manual_seed(1)
    cfg = _cfg(**IT12)
    model = E7Model(cfg).eval()
    rb = _rb(seed=1)
    with torch.no_grad():
        ref, _, _, _ = _contents(model, cfg, rb)
        state = {k: v.clone() for k, v in model.state_dict().items()}
        for j, tap in enumerate(TAPS):
            model.load_state_dict(state)
            with torch.random.fork_rng():
                torch.manual_seed(77)
                for li, layer in enumerate(model.encoder.mp_layers):
                    if li > tap:
                        for p in layer.parameters():
                            p.add_(torch.randn_like(p))
            got, _, _, _ = _contents(model, cfg, rb)
            assert torch.equal(got[j], ref[j]), \
                f"band {j} content changed when layers above tap {tap} were randomized"
            for k, tk in enumerate(TAPS):                       # sanity: any band whose
                if tk > tap:                                    # tap is DEEPER moved
                    assert not torch.equal(got[k], ref[k]), \
                        f"band {k} (tap {tk}) unchanged though layer {tap + 1}+ randomized"
        model.load_state_dict(state)


# ───────────────────── T-E3 — read equivariance + dense/ragged parity ─────────────────────
def test_TE3_read_equivariance_and_parity():
    torch.manual_seed(2)
    cfg = _cfg(**IT12)
    model = E7Model(cfg).eval()
    enc = model.encoder
    rb = _rb(seed=2)
    with torch.no_grad():
        contents, er, anchor, _ = _contents(model, cfg, rb)
        reads = enc.band_reads_ragged(rb.x, rb.batch, rb.counts, anchor.anchor)
        # proper rotation → taps and kde slices invariant (0e)
        g = torch.Generator().manual_seed(3)
        Q, _ = torch.linalg.qr(torch.randn(3, 3, generator=g, dtype=torch.float64))
        Q = Q.to(torch.float32)
        if torch.det(Q) < 0:
            Q[:, 0] = -Q[:, 0]
        for T, name, tol_tap, tol_read in (
                (lambda x: x @ Q.T, "rotation", 1e-3, 2e-4),
                (lambda x: x + 7.5, "translation", 1e-3, 2e-4),
        ):
            rb2 = RaggedBatch(x=T(rb.x), batch=rb.batch, counts=rb.counts,
                              num_graphs=rb.num_graphs)
            a2 = ragged_anchor(rb2)
            er2 = enc.forward_ragged(rb2.x, rb2.batch, rb2.counts, a2.anchor, a2.scale)
            for t in er["taps"]:
                d = (er2["taps"][t] - er["taps"][t]).abs().max()
                assert d < tol_tap, f"tap {t} not invariant under {name}: {d:.2e}"
            r2 = enc.band_reads_ragged(rb2.x, rb2.batch, rb2.counts, a2.anchor)
            for j in range(3):
                d = (r2[j] - reads[j]).abs().max()
                assert d < tol_read, f"read {j} not invariant under {name}: {d:.2e}"
        # reflection: taps/reads parity-EVEN, content's pseudo columns sign-FLIP
        P = torch.diag(torch.tensor([1.0, 1.0, -1.0]))
        rbP = RaggedBatch(x=rb.x @ P.T, batch=rb.batch, counts=rb.counts,
                          num_graphs=rb.num_graphs)
        aP = ragged_anchor(rbP)
        erP = enc.forward_ragged(rbP.x, rbP.batch, rbP.counts, aP.anchor, aP.scale)
        for t in er["taps"]:
            assert (erP["taps"][t] - er["taps"][t]).abs().max() < 1e-3
        rP = enc.band_reads_ragged(rbP.x, rbP.batch, rbP.counts, aP.anchor)
        for j in range(3):
            assert (rP[j] - reads[j]).abs().max() < 2e-4
        c0e, c0o = cfg.c0e, cfg.c0o
        contentsP, _, _, _ = _contents(model, cfg, rbP)
        for j in range(3):
            ps, psP = contents[j][:, c0e:c0e + c0o], contentsP[j][:, c0e:c0e + c0o]
            assert (psP + ps).abs().max() < 1e-4, f"band {j} pseudo did not flip"
        # dense/ragged tap + read parity (shared _run_mp / one read implementation)
        B, N = 3, 32
        rng = np.random.default_rng(4)
        pos = torch.tensor(rng.normal(0, 8, (B, N, 3)), dtype=torch.float32)
        nm = torch.ones(B, N, dtype=torch.bool)
        from ..anchor import compute_anchor
        a_d = compute_anchor(pos, nm)
        out_d = enc(pos, a_d)
        rbd = RaggedBatch.from_padded(pos, nm)
        a_r = ragged_anchor(rbd)
        er_r = enc.forward_ragged(rbd.x, rbd.batch, rbd.counts, a_r.anchor, a_r.scale)
        for t in out_d.taps:
            d = (out_d.taps[t].reshape(B * N, -1) - er_r["taps"][t]).abs().max()
            assert d < 1e-4, f"dense/ragged tap {t} parity broke: {d:.2e}"
        # same anchor for both (dense vs ragged anchor computation differs in
        # the last ulp — not the read's concern): the adapter must be BITWISE
        # the ragged read
        rd = model._dense_band_reads(pos, nm, a_r.anchor)
        rr = enc.band_reads_ragged(rbd.x, rbd.batch, rbd.counts, a_r.anchor)
        for j in range(3):
            assert torch.equal(rd[j].reshape(B * N, -1), rr[j]), \
                f"dense read adapter is not the ragged read, band {j}"


# ───────────────────── T-E4 — sub-σ blindness (the class-namer) ─────────────────────
def test_TE4_sub_sigma_blindness():
    """Re-draw each σ_j-cell's internal layout preserving its mass centroid →
    band-0/1 kde slices move at ≲(spread/σ_j)² while the fine band responds
    at O(1) — bands 0..nb−2 carry no sub-σ_j statistic (arm 4 F3)."""
    torch.manual_seed(4)
    cfg = _cfg(**IT12)
    enc = E7Model(cfg).eval().encoder
    g = torch.Generator().manual_seed(5)
    # 4 clusters (tetrahedron, edge 5.0 — clear of every cutoff boundary),
    # 16 pts each at spread 0.15 ≪ σ_1 = 1.26
    C = torch.tensor([[0.0, 0.0, 0.0], [5.0, 0.0, 0.0],
                      [2.5, 4.330, 0.0], [2.5, 1.443, 4.082]])
    spread = 0.15

    def cloud(gen):
        off = torch.randn(4, 16, 3, generator=gen) * spread
        off = off - off.mean(dim=1, keepdim=True)               # centroids EXACT
        return (C.unsqueeze(1) + off).reshape(-1, 3)

    x0, x1 = cloud(g), cloud(g)                                 # independent redraws
    counts = torch.tensor([64])
    batch = torch.zeros(64, dtype=torch.long)
    anchor = torch.zeros(1, 3)
    r0 = enc.band_reads_ragged(x0, batch, counts, anchor)
    r1 = enc.band_reads_ragged(x1, batch, counts, anchor)
    # measure the COUNT columns only (0,1): band 0's anchor-radius column is
    # per-node first-order in δ by design (it is not a smoothed statistic)
    rel = [float((a[:, :2] - b[:, :2]).abs().max()
                 / a[:, :2].abs().max().clamp_min(1e-12))
           for a, b in zip(r0, r1)]
    assert rel[0] < 20.0 * (spread / SIG_PHYS[0]) ** 2, \
        f"band 0 read saw sub-σ structure: rel change {rel[0]:.2e}"
    assert rel[1] < 20.0 * (spread / SIG_PHYS[1]) ** 2, \
        f"band 1 read saw sub-σ structure: rel change {rel[1]:.2e}"
    assert rel[2] > 5.0 * rel[1] and rel[2] > 5e-2, \
        f"fine band did not respond to its own scale: {rel}"


def test_TE4b_knn_cap():
    """band_read_knn_cap keeps the k nearest in-cutoff edges: deg column caps at
    log1p(k); cap ≥ max degree reproduces the exact read bit-for-bit."""
    torch.manual_seed(5)
    rb = _rb(sizes=(48,), seed=6, scale=3.0)
    counts, batch = rb.counts, rb.batch
    anchor = torch.zeros(1, 3)
    enc_exact = E7Model(_cfg(**IT12)).eval().encoder
    r_exact = enc_exact.band_reads_ragged(rb.x, batch, counts, anchor)
    enc_cap = E7Model(_cfg(**{**IT12, "band_read_knn_cap": 4})).eval().encoder
    r_cap = enc_cap.band_reads_ragged(rb.x, batch, counts, anchor)
    for j in range(3):
        assert float(r_cap[j][:, 2].max()) <= math.log1p(4.0) + 1e-6
        assert (r_cap[j][:, 0] <= r_exact[j][:, 0] + 1e-6).all()  # subset of mass
    enc_big = E7Model(_cfg(**{**IT12, "band_read_knn_cap": 4096})).eval().encoder
    r_big = enc_big.band_reads_ragged(rb.x, batch, counts, anchor)
    for j in range(3):
        assert torch.equal(r_big[j], r_exact[j])


# ───────────────────── T-E5 — innovation detach (sg boundary) ─────────────────────
def test_TE5_innovation_detach():
    """The kde innovation column's gradient w.r.t. positions equals the raw
    fine-count column's — the sg(logc_coarse) term contributes EXACTLY zero
    (same boundary as CUMULATIVE_SPEC's detached prefix)."""
    cfg = _cfg(**IT12)
    enc = E7Model(cfg).eval().encoder
    rng = np.random.default_rng(7)
    x = torch.tensor(rng.normal(0, 2.0, (32, 3)), dtype=torch.float32,
                     requires_grad=True)
    counts = torch.tensor([32])
    batch = torch.zeros(32, dtype=torch.long)
    reads = enc.band_reads_ragged(x, batch, counts, torch.zeros(1, 3))
    for j in range(3):
        g_fine = torch.autograd.grad(reads[j][:, 0].sum(), x, retain_graph=True)[0]
        g_innov = torch.autograd.grad(reads[j][:, 1].sum(), x, retain_graph=True)[0]
        assert torch.equal(g_fine, g_innov), \
            f"band {j}: sg() coarse term leaked gradient into the innovation column"


# ───────────────────── T-E6 — gate determinism ─────────────────────
def test_TE6_gate_determinism():
    """X_j, E_j bit-identical across calls, independent of torch's global RNG
    state AND of node order (hash-seeded surrogate on lex-sorted coords);
    act/j_min byte-identical to legacy band_suffix (weights never touch
    activation); the gated step consumes the same RNG stream as gate-off."""
    rng = np.random.default_rng(8)
    pos = torch.tensor(rng.normal(0, 5.0, (100, 3)), dtype=torch.float32)
    X1, E1 = octave_excess(pos, SIG_PHYS)
    torch.manual_seed(4242)                                     # global RNG must not matter
    X2, E2 = octave_excess(pos, SIG_PHYS)
    assert torch.equal(X1, X2) and torch.equal(E1, E2)
    perm = torch.randperm(100)
    X3, E3 = octave_excess(pos[perm], SIG_PHYS)
    assert torch.equal(X1, X3) and torch.equal(E1, E3)
    # ragged wrapper == per-sample calls
    rb = _rb(seed=9)
    Xr, Er = octave_excess_ragged(rb.x, rb.counts, SIG_PHYS)
    off = 0
    for b, n in enumerate(rb.counts.tolist()):
        Xb, Eb = octave_excess(rb.x[off:off + n], SIG_PHYS)
        assert torch.equal(Xr[b], Xb) and torch.equal(Er[b], Eb)
        off += n
    # activation is untouched by the gate: act_frac logs identical off vs on,
    # and the gated step is seeded-deterministic
    cfg_off = _cfg()
    cfg_on = _cfg(gate_content="weights")
    torch.manual_seed(0)
    m_off = E7Model(cfg_off)
    torch.manual_seed(0)
    m_on = E7Model(cfg_on)
    torch.manual_seed(2)
    _, logs_off, _ = phase0_step_pyramid(m_off, rb, cfg_off, phase=2)
    torch.manual_seed(2)
    l_on, logs_on, _ = phase0_step_pyramid(m_on, rb, cfg_on, phase=2)
    torch.manual_seed(2)
    l_on2, logs_on2, _ = phase0_step_pyramid(m_on, rb, cfg_on, phase=2)
    assert torch.equal(l_on, l_on2) and logs_on == logs_on2
    for j in range(3):
        assert logs_on[f"act_frac_{j}"] == logs_off[f"act_frac_{j}"]
        assert f"gate_w_{j}" in logs_on and f"efloor_{j}" in logs_on
        assert f"gate_w_{j}" not in logs_off
    # extent machinery itself is byte-identical (legacy band_suffix untouched)
    scale = torch.tensor([1.0, 3.0, 14.0])
    act, j_min = band_suffix(scale, SIG_PHYS, gamma=3.0)
    act2, j_min2 = band_suffix(scale, SIG_PHYS, gamma=3.0)
    assert torch.equal(act, act2) and torch.equal(j_min, j_min2)


# ───────────────────── T-E7 — gate monotonicity (property test) ─────────────────────
def test_TE7_gate_monotonicity():
    g = torch.Generator().manual_seed(10)
    X = (torch.randn(200, 4, generator=g) * 1.2).exp()          # lognormal octave excess
    w = content_weights(X, kappa=2.0, floor=0.1)
    assert float(w.min()) >= 0.1 and float(w.max()) <= 1.0
    D, on = content_prefix(X, kappa=2.0)
    assert bool((D[:, :-1] >= D[:, 1:]).all()), "D_j must be non-increasing in j"
    oi = on.to(torch.int8)
    assert bool((oi[:, :-1] >= oi[:, 1:]).all()), "content-live must be a PREFIX"
    # extent-suffix ∩ content-prefix (+ forced base) is contiguous and non-empty
    sig = (4.0, 1.26, 0.40, 0.126)
    scale = (torch.rand(200, generator=g) * 20).clamp_min(0.05)
    act, j_min = band_suffix(scale, sig, gamma=3.0)
    D4, on4 = content_prefix(X, kappa=2.0)
    live = hard_live_bands(act, j_min, on4)
    for b in range(200):
        idx = torch.nonzero(live[b]).reshape(-1)
        assert idx.numel() >= 1, f"row {b} lost every band"
        assert int(idx[-1] - idx[0]) == idx.numel() - 1, \
            f"row {b} hard-live set not contiguous: {live[b].tolist()}"


# ───────────────────── T-E8 — scale covariate wiring ─────────────────────
def test_TE8_scale_covariate_wiring():
    """Linear probe of log(2R_rms/σ_j) from content_j → R² ≈ 1 (pins the
    plumbing — the covariate is an explicit column, arm 5 §4)."""
    torch.manual_seed(11)
    cfg = _cfg(**IT12)
    model = E7Model(cfg).eval()
    rng = np.random.default_rng(12)
    rb = RaggedBatch.from_list([torch.tensor(rng.normal(0, s, (24, 3)),
                                             dtype=torch.float32)
                                for s in (2.0, 5.0, 8.0, 14.0, 20.0)])
    with torch.no_grad():
        contents, _, anchor, _ = _contents(model, cfg, rb)
    for j in range(3):
        y = (2.0 * anchor.scale / SIG_PHYS[j]).log()[rb.batch].double()   # [ΣN]
        A = torch.cat([contents[j].double(),
                       torch.ones(contents[j].shape[0], 1, dtype=torch.float64)], 1)
        sol = torch.linalg.lstsq(A, y.unsqueeze(-1)).solution
        r2 = 1.0 - float(((A @ sol).squeeze(-1) - y).pow(2).sum()
                         / (y - y.mean()).pow(2).sum().clamp_min(1e-12))
        assert r2 > 0.999, f"band {j}: scale covariate not readable (R²={r2:.4f})"


# ───────────────────── T-E9 — ckpt / legacy byte-compat ─────────────────────
def test_TE9_legacy_byte_compat():
    """All it12 flags at defaults: no new params (state_dict keys AND shapes
    legacy), no new RNG draws, and one seeded phase0_step_pyramid step is
    byte-identical run-to-run. The encoder/slot surface (codes, centers, keep,
    act_frac, σ draws) is what it12 touches — pinned bitwise via double run;
    cross-process loss bits additionally verified against the pre-edit capture
    during the it12 landing (scratchpad fp_pre/fp_post, 2026-07-09)."""
    cfg = _cfg()                                                # every it12 field default
    torch.manual_seed(0)
    model = E7Model(cfg)
    keys = set(model.state_dict().keys())
    assert not any(("band_read" in k or "band_tap" in k or "kde" in k)
                   for k in keys)                               # reads/taps add NO params
    for band in model.bands:
        assert band.project_in.weight.shape == (cfg.slot_dim, cfg.slot_content_dim)
        assert band.adaptive_exp == 2.0 / 3.0                   # legacy rule
    # flags ON adds parameters ONLY through content width (same key set)
    torch.manual_seed(0)
    m_on = E7Model(_cfg(**IT12))
    assert set(m_on.state_dict().keys()) == keys
    rb = _rb()
    torch.manual_seed(2)
    l1, logs1, ss1 = phase0_step_pyramid(model, rb, cfg, phase=2)
    torch.manual_seed(2)
    l2, logs2, ss2 = phase0_step_pyramid(model, rb, cfg, phase=2)
    assert torch.equal(l1, l2) and logs1 == logs2
    for a, b in zip(ss1, ss2):
        assert torch.equal(a.codes, b.codes) and torch.equal(a.centers, b.centers)
        assert torch.equal(a.keep_mask, b.keep_mask)
    assert "kl_0" in logs1 and "mass_ratio_0" in logs1          # legacy log set
    assert not any(k.startswith(("gate_", "efloor")) for k in logs1)


def test_TE9b_zero_pad_ckpt_hook():
    """A legacy checkpoint strict-loads into a model whose content grew (kde ⊕
    scale covariate appended): the hook zero-pads project_in's new INPUT columns
    so the loaded model reproduces the legacy slot outputs exactly (0-weight ×
    new feature ≡ 0; the h/phys/pseudo columns are untouched)."""
    cfg_l = _cfg()
    cfg_r = _cfg(band_read_cutoffs=CUTS, band_scale_cond=True)  # reads only, no taps
    torch.manual_seed(0)
    m_l = E7Model(cfg_l).eval()
    m_r = E7Model(cfg_r).eval()
    m_r.load_state_dict(m_l.state_dict(), strict=True)          # hook pads in place
    for j, band in enumerate(m_r.bands):
        w = band.project_in.weight.detach()
        d_old = cfg_l.slot_content_dim
        assert torch.equal(w[:, :d_old], m_l.bands[j].project_in.weight)
        assert float(w[:, d_old:].abs().max()) == 0.0
    rb = _rb(seed=13)
    with torch.no_grad():
        anchor = ragged_anchor(rb)
        frame = ragged_frame(rb, anchor)
        pc = ragged_to_canonical(rb, frame, anchor) / cfg_l.frame_scale
        er = m_l.encoder.forward_ragged(rb.x, rb.batch, rb.counts,
                                        anchor.anchor, anchor.scale)
        content = torch.cat([er["node_inv"], er["node_pseudo"]], dim=-1)
        contents = _band_contents_ragged(m_r, cfg_r, er, rb, anchor)
        for j, (bl, br, spec) in enumerate(zip(m_l.bands, m_r.bands, m_l.band_specs)):
            sl = bl.forward_ragged(content, pc, rb.batch, rb.counts, spec)
            sr = br.forward_ragged(contents[j], pc, rb.batch, rb.counts, spec)
            torch.testing.assert_close(sr.codes, sl.codes, rtol=0.0, atol=0.0)
            torch.testing.assert_close(sr.centers, sl.centers, rtol=0.0, atol=0.0)
            assert torch.equal(sr.keep_mask, sl.keep_mask)


# ───────────────────── addendum — per-band adaptive slot-count exponent ─────────────────────
def test_adaptive_exponent_divisor_rule():
    """slot_adaptive_exp: default 2/3 reproduces legacy K(N) exactly; exponent
    1.0 at kmax = n_ref/4 gives the intended S_fine ≈ N/4 (nodes-per-latent
    4-6 with overlap); per-band tuple plumbs through the model."""
    from ..slots import SpatialSlotAttention
    legacy = SpatialSlotAttention(kmax=48, content_dim=36, slot_dim=32)
    for n in (8, 16, 64, 100, 256, 400, 512):
        expect = int(min(48, max(2, round(48 * (n / 256) ** (2.0 / 3.0)))))
        assert legacy.active_k(n) == expect
    lin = SpatialSlotAttention(kmax=64, content_dim=36, slot_dim=32,
                               adaptive_exp=1.0)                # kmax = n_ref/4
    for n in (64, 128, 256):
        assert lin.active_k(n) == max(2, n // 4)                # S = N/4 exactly
    assert lin.active_k(512) == 64                              # kmax clamp
    cfg = _cfg(slot_adaptive_exp=(2.0 / 3.0, 2.0 / 3.0, 1.0))
    model = E7Model(cfg)
    assert model.bands[0].adaptive_exp == 2.0 / 3.0
    assert model.bands[2].adaptive_exp == 1.0
    cfg_s = _cfg(slot_adaptive_exp=1.0)                         # scalar broadcast
    model_s = E7Model(cfg_s)
    assert all(b.adaptive_exp == 1.0 for b in model_s.bands)


def test_sliced_mode_shapes():
    """band_read_mode='sliced' (the v2 purity dial): bands 0..nb−2 read
    [kde_j ⊕ 8-dim routing stub ⊕ scale_cond]; band nb−1 keeps the full stack."""
    cfg = _cfg(band_read_mode="sliced", **IT12)
    assert cfg.band_content_dim(0) == 4 + 8 + 1
    assert cfg.band_content_dim(1) == 3 + 8 + 1
    assert cfg.band_content_dim(2) == cfg.c0e + cfg.c0o + 3 + 1
    torch.manual_seed(14)
    model = E7Model(cfg)
    rb = _rb(seed=14)
    contents, _, _, _ = _contents(model, cfg, rb)
    assert [c.shape[-1] for c in contents] == [13, 12, 40]
    torch.manual_seed(2)
    loss, _, _ = phase0_step_pyramid(model, rb, cfg, phase=2)
    assert torch.isfinite(loss)


@pytest.mark.skip(reason="T-E10 (trained leakage bars) is a 2k/20k RUN-TIME bar: "
                         "rerun the arm-1/arm-4 probes on TRAINED codes — the "
                         "(band × target) matrix is a standing eval, not a unit test "
                         "(spec §6 acceptance i–v).")
def test_TE10_trained_leakage_bars():
    pass
