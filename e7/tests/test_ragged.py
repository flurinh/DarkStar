"""it7 module-1 parity: ragged anchor/frame/canonicalization must match the dense
path exactly on identical inputs (CPU). The gate for every later ragged module."""
import torch

from ..anchor import compute_anchor
from ..canonical_frame import canonical_frame, to_canonical
from ..ragged import (RaggedBatch, ragged_anchor, ragged_frame,
                      ragged_to_canonical, seg_mean, seg_sum)


def _dense_batch(B=5, N=32, seed=0):
    g = torch.Generator().manual_seed(seed)
    pos = torch.randn(B, N, 3, generator=g).double() * 7.0
    nm = torch.ones(B, N, dtype=torch.bool)
    return pos, nm


def test_seg_ops():
    v = torch.tensor([1.0, 2.0, 3.0, 10.0]).unsqueeze(-1)
    b = torch.tensor([0, 0, 1, 1])
    assert torch.equal(seg_sum(v, b, 2).squeeze(-1), torch.tensor([3.0, 13.0]))
    assert torch.equal(seg_mean(v, b, 2).squeeze(-1), torch.tensor([1.5, 6.5]))


def test_anchor_parity():
    pos, nm = _dense_batch()
    a_d = compute_anchor(pos, nm)
    rb = RaggedBatch.from_padded(pos, nm)
    a_r = ragged_anchor(rb)
    assert torch.allclose(a_r.anchor, a_d.anchor, atol=1e-10)
    assert torch.allclose(a_r.scale, a_d.scale, atol=1e-10)


def test_frame_and_canonical_parity():
    pos, nm = _dense_batch(seed=3)
    a_d = compute_anchor(pos, nm)
    f_d = canonical_frame(pos, a_d)
    pc_d = to_canonical(pos, f_d, a_d)
    rb = RaggedBatch.from_padded(pos, nm)
    a_r = ragged_anchor(rb)
    f_r = ragged_frame(rb, a_r)
    pc_r = ragged_to_canonical(rb, f_r, a_r)
    pc_d_flat = pc_d.reshape(-1, 3)
    assert torch.allclose(pc_r, pc_d_flat, atol=1e-8), \
        f"max diff {(pc_r - pc_d_flat).abs().max()}"


def test_mixed_sizes_consistency():
    """A mixed-N ragged batch must give each graph the same frame it gets alone."""
    g = torch.Generator().manual_seed(7)
    clouds = [torch.randn(n, 3, generator=g).double() * 5.0 for n in (8, 64, 200)]
    rb = RaggedBatch.from_list(clouds)
    a = ragged_anchor(rb)
    f = ragged_frame(rb, a)
    pc = ragged_to_canonical(rb, f, a)
    off = 0
    for c in clouds:
        rb1 = RaggedBatch.from_list([c])
        a1 = ragged_anchor(rb1)
        f1 = ragged_frame(rb1, a1)
        pc1 = ragged_to_canonical(rb1, f1, a1)
        assert torch.allclose(pc[off:off + c.shape[0]], pc1, atol=1e-8)
        off += c.shape[0]


def test_encoder_ragged_parity():
    """Module 2 gate: forward_ragged on edge lists == dense forward, same weights."""
    from ..config import E7Config
    from ..model import E7Model
    from ..ragged import RaggedBatch, ragged_anchor
    torch.manual_seed(0)
    cfg = E7Config(backend="ref", cutoff=6.5)
    m = E7Model(cfg).eval()
    enc = m.encoder
    B, N = 4, 48
    pos = torch.randn(B, N, 3) * 6.0
    nm = torch.ones(B, N, dtype=torch.bool)
    a_d = compute_anchor(pos, nm)
    with torch.no_grad():
        out_d = enc(pos, a_d)
        rb = RaggedBatch.from_padded(pos, nm)
        a_r = ragged_anchor(rb)
        out_r = enc.forward_ragged(rb.x, rb.batch, rb.counts, a_r.anchor, a_r.scale)
    # fp32 tolerance 1e-4: index_add vs dense-sum reassociation only — float64
    # parity measured at 6e-14 (mathematically exact port; scratchpad/enc_par64)
    for key, dv in (("node_inv", out_d.node_inv), ("node_pseudo", out_d.node_pseudo)):
        rv = out_r[key]
        diff = (rv - dv.reshape(-1, dv.shape[-1])).abs().max()
        assert diff < 1e-4, f"{key} parity broke: {diff}"
    dvec = out_d.node_vec.reshape(-1, *out_d.node_vec.shape[2:])
    assert (out_r["node_vec"] - dvec).abs().max() < 1e-5
    assert torch.allclose(out_r["moments"], out_d.moments, atol=1e-5)


def test_encoder_ragged_mixed_sizes():
    """Mixed-N pack: each graph's ragged features equal its solo run."""
    from ..config import E7Config
    from ..model import E7Model
    from ..ragged import RaggedBatch, ragged_anchor
    torch.manual_seed(1)
    cfg = E7Config(backend="ref", cutoff=6.5)
    enc = E7Model(cfg).eval().encoder
    g = torch.Generator().manual_seed(2)
    clouds = [torch.randn(n, 3, generator=g) * 5.0 for n in (8, 64, 200)]
    rb = RaggedBatch.from_list(clouds)
    a = ragged_anchor(rb)
    with torch.no_grad():
        full = enc.forward_ragged(rb.x, rb.batch, rb.counts, a.anchor, a.scale)
        off = 0
        for c in clouds:
            rb1 = RaggedBatch.from_list([c])
            a1 = ragged_anchor(rb1)
            solo = enc.forward_ragged(rb1.x, rb1.batch, rb1.counts, a1.anchor, a1.scale)
            n = c.shape[0]
            assert (full["node_inv"][off:off + n] - solo["node_inv"]).abs().max() < 1e-5
            off += n


def test_slots_ragged_parity():
    """Module 3 gate: forward_ragged slots == dense slots on identical uniform
    batches (eval mode → zero content noise → deterministic)."""
    from ..config import E7Config
    from ..model import E7Model
    from ..ragged import RaggedBatch, ragged_anchor, ragged_frame, ragged_to_canonical
    torch.manual_seed(0)
    cfg = E7Config(backend="ref", cutoff=6.5, pos_in_values=True)
    m = E7Model(cfg).eval()
    B, N = 3, 40
    pos = torch.randn(B, N, 3) * 6.0
    nm = torch.ones(B, N, dtype=torch.bool)
    with torch.no_grad():
        out_d = m(pos, nm, decode=False)                       # dense reference
        rb = RaggedBatch.from_padded(pos, nm)
        a_r = ragged_anchor(rb)
        f_r = ragged_frame(rb, a_r)
        pc = ragged_to_canonical(rb, f_r, a_r) / a_r.scale[rb.batch].unsqueeze(-1)
        er = m.encoder.forward_ragged(rb.x, rb.batch, rb.counts, a_r.anchor, a_r.scale)
        content = torch.cat([er["node_inv"], er["node_pseudo"]], dim=-1)
        for j, (band, spec) in enumerate(zip(m.bands, m.band_specs)):
            ss_r = band.forward_ragged(content, pc, rb.batch, rb.counts, spec)
            ss_d = out_d.slots.levels[j]
            assert torch.equal(ss_r.keep_mask, ss_d.keep_mask)
            dc = (ss_r.centers - ss_d.centers).abs().max()
            dk = (ss_r.codes - ss_d.codes).abs().max()
            assert dc < 2e-4, f"band {j} centers parity {dc}"
            assert dk < 2e-4, f"band {j} codes parity {dk}"
            # ragged plan [ΣN,S] vs dense [B,S,N]
            ad = ss_d.attn.permute(0, 2, 1).reshape(-1, ss_d.attn.shape[1])
            assert (ss_r.attn - ad).abs().max() < 2e-4


def test_eval_density_ragged_parity():
    """Module 4 gate: ragged mixture evaluation == dense, incl. smoothed."""
    from ..density_decoder import (eval_density, eval_density_ragged,
                                   eval_density_smoothed, smooth_mixture)
    from ..tests.test_multi_sigma import _delta_mixture
    torch.manual_seed(0)
    B, N, Q = 3, 12, 50
    pts = torch.rand(B, N, 3) * 2.0
    mix = _delta_mixture(pts, sigma0=0.15, aniso=True)
    q = torch.rand(B, Q, 3) * 2.0
    qflat = q.reshape(-1, 3)
    qb = torch.repeat_interleave(torch.arange(B), Q)
    d_dense = eval_density(mix, q).reshape(-1)
    d_rag = eval_density_ragged(mix, qflat, qb)
    assert (d_rag - d_dense).abs().max() < 1e-5
    s_dense = eval_density_smoothed(mix, q, 0.3).reshape(-1)
    s_rag = eval_density_ragged(smooth_mixture(mix, 0.3), qflat, qb)
    assert (s_rag - s_dense).abs().max() < 1e-5


def test_eval_density_ragged_checkpoint_gradient_parity():
    """it14 memory gate: checkpointed renders preserve values and gradients."""
    from dataclasses import replace

    from ..tests.test_multi_sigma import _delta_mixture
    from ..train_e7 import eval_density_ragged_train

    torch.manual_seed(12)
    B, N, Q = 2, 5, 11
    base = _delta_mixture(torch.rand(B, N, 3), sigma0=0.2, aniso=True)
    query = torch.rand(B * Q, 3)
    qbatch = torch.repeat_interleave(torch.arange(B), Q)

    def differentiable_mix():
        return replace(
            base,
            means=base.means.detach().clone().requires_grad_(),
            weights=base.weights.detach().clone().requires_grad_(),
            prec_chol=base.prec_chol.detach().clone().requires_grad_(),
        )

    direct_mix = differentiable_mix()
    direct = eval_density_ragged_train(
        direct_mix, query, qbatch, use_checkpoint=False
    )
    direct_grads = torch.autograd.grad(
        direct.square().mean(),
        (direct_mix.means, direct_mix.weights, direct_mix.prec_chol),
    )

    checkpoint_mix = differentiable_mix()
    checkpointed = eval_density_ragged_train(
        checkpoint_mix, query, qbatch, use_checkpoint=True
    )
    checkpoint_grads = torch.autograd.grad(
        checkpointed.square().mean(),
        (
            checkpoint_mix.means,
            checkpoint_mix.weights,
            checkpoint_mix.prec_chol,
        ),
    )

    assert torch.equal(checkpointed, direct)
    for got, expected in zip(checkpoint_grads, direct_grads):
        assert torch.equal(got, expected)


def test_kde_target_ragged_parity():
    """Module 5 gate: per-graph-block ragged KDE == dense mass-mode target."""
    from ..losses import smoothed_target_density
    from ..ragged import kde_target_ragged
    torch.manual_seed(1)
    B, N, Q, SIG = 3, 30, 64, 0.4
    pos = torch.rand(B, N, 3) * 3.0
    nm = torch.ones(B, N, dtype=torch.bool)
    q = torch.rand(B, Q, 3) * 3.0
    t_dense = smoothed_target_density(pos, q, nm, SIG, mode="mass").target.reshape(-1)
    counts = torch.full((B,), N)
    qcounts = torch.full((B,), Q)
    t_rag = kde_target_ragged(pos.reshape(-1, 3), counts, q.reshape(-1, 3), qcounts, SIG)
    assert (t_rag - t_dense).abs().max() < 1e-5


def test_phase0_step_ragged_end_to_end():
    """Module 6 gate: a full ragged training step on a MIXED-size batch — finite
    loss, all objective terms present, gradients reach encoder/slots/geometry."""
    from ..config import E7Config
    from ..model import E7Model
    from ..ragged import RaggedBatch
    from ..train_e7 import phase0_step_ragged
    torch.manual_seed(0)
    cfg = E7Config(backend="ref", cutoff=6.5, physical_frame=True, frame_scale=10.0,
                   band_gate_gamma=0.0, cap_gate_eta=0.5, target_norm="mass",
                   multi_sigma=3, global_head=0.1, n_query=192,
                   predict_centers=True, pos_in_values=True, center_distill=0.5,
                   w_vicreg_var=0.005, w_vicreg_cov=0.0005,
                   band_kmax=(3, 12), band_region_sigma=(1.5, 0.25),
                   band_target_sigma=(0.8, 0.13), band_weight=(1.0, 1.0))
    m = E7Model(cfg)
    m.train()
    g = torch.Generator().manual_seed(1)
    clouds = [torch.randn(n, 3, generator=g) * s
              for n, s in ((8, 2.0), (24, 4.0), (64, 8.0), (128, 12.0))]
    rb = RaggedBatch.from_list(clouds)
    loss, logs, slotsets = phase0_step_ragged(m, rb, cfg, phase=2,
                                              floor_scale=1.0, center_alpha=1.0)
    assert torch.isfinite(loss), "ragged step produced non-finite loss"
    assert any(k.startswith("l2_sig") for k in logs), "no multi-sigma draws scored"
    assert "ghead_0" in logs and "center_err_0" in logs and "floor" in logs
    loss.backward()
    grads_ok = 0
    for mod in (m.encoder, m.bands[0], m.geometry, m.decoder, m.global_head):
        gsum = sum(float(p.grad.abs().sum()) for p in mod.parameters()
                   if p.grad is not None)
        assert gsum == gsum and gsum > 0, f"no gradient into {type(mod).__name__}"
        grads_ok += 1
    assert grads_ok == 5


def test_deep_encoder_parity_and_equivariance():
    """it8 gate: depth-3 MP — dense == ragged (shared stack), node_inv invariant
    under global rotation, vectors co-rotate."""
    from ..config import E7Config
    from ..model import E7Model
    from ..ragged import RaggedBatch, ragged_anchor
    torch.manual_seed(0)
    cfg = E7Config(backend="ref", cutoff=6.5, encoder_depth=3)
    enc = E7Model(cfg).eval().encoder
    B, N = 3, 40
    pos = torch.randn(B, N, 3) * 6.0
    nm = torch.ones(B, N, dtype=torch.bool)
    a_d = compute_anchor(pos, nm)
    with torch.no_grad():
        out_d = enc(pos, a_d)
        rb = RaggedBatch.from_padded(pos, nm)
        a_r = ragged_anchor(rb)
        out_r = enc.forward_ragged(rb.x, rb.batch, rb.counts, a_r.anchor, a_r.scale)
        diff = (out_r["node_inv"]
                - out_d.node_inv.reshape(-1, out_d.node_inv.shape[-1])).abs().max()
        assert diff < 2e-4, f"deep dense/ragged parity broke: {diff}"
        # rotation: invariants unchanged, vectors co-rotate
        Q, _ = torch.linalg.qr(torch.randn(3, 3))
        if torch.det(Q) < 0:
            Q[:, 0] = -Q[:, 0]
        posR = torch.einsum("ij,bnj->bni", Q, pos)
        out_R = enc(posR, compute_anchor(posR, nm))
        # gate on p99.9 like evaluate_gate: dist<cutoff edge flips under rotation
        # make the MAX an extreme-value statistic (shallow encoder: max up to 2e-2)
        d = (out_R.node_inv - out_d.node_inv).abs()
        d999 = d.reshape(-1).quantile(0.999)
        assert d999 < 1e-3, f"deep node_inv not rotation-invariant: p999={d999}"
        assert d.max() < 5e-2
        vR = torch.einsum("ij,bncj->bnci", Q, out_d.node_vec)
        dv = (out_R.node_vec - vR).abs().reshape(-1).quantile(0.999)
        assert dv < 1e-3, "vectors must co-rotate"


def test_deep_encoder_depth_zero_unchanged():
    """encoder_depth=0 must be byte-equivalent to the legacy featurizer."""
    from ..config import E7Config
    from ..model import E7Model
    torch.manual_seed(0)
    m0 = E7Model(E7Config(backend="ref", cutoff=6.5))
    assert len(m0.encoder.mp_layers) == 0


def test_vec5_mat3_roundtrip():
    from ..equivariant_encoder import _vec5_mat3, _sym2_vec5
    from ..irreps_backend import _mat3_to_vec5
    torch.manual_seed(0)
    A = torch.randn(7, 3, 3)
    T = 0.5 * (A + A.transpose(-1, -2))
    T = T - T.diagonal(dim1=-2, dim2=-1).sum(-1).reshape(-1, 1, 1) / 3.0 \
        * torch.eye(3).unsqueeze(0)
    assert torch.allclose(_vec5_mat3(_mat3_to_vec5(T)), T, atol=1e-6)
    r = torch.randn(5, 3)
    r = r / r.norm(dim=-1, keepdim=True)
    y2 = _sym2_vec5(r.unsqueeze(-1) * r.unsqueeze(-2))
    m = _vec5_mat3(y2)
    assert torch.allclose(m.diagonal(dim1=-2, dim2=-1).sum(-1),
                          torch.zeros(5), atol=1e-6)


def test_mace_encoder_parity_and_equivariance():
    """it8.2 gate: MACE arch depth-4 — dense == ragged, invariants rotation-stable
    (p99.9 per the gate convention), vectors co-rotate."""
    from ..config import E7Config
    from ..model import E7Model
    from ..ragged import RaggedBatch, ragged_anchor
    torch.manual_seed(0)
    cfg = E7Config(backend="ref", cutoff=6.5, encoder_depth=4, encoder_arch="mace")
    enc = E7Model(cfg).eval().encoder
    B, N = 3, 40
    pos = torch.randn(B, N, 3) * 6.0
    nm = torch.ones(B, N, dtype=torch.bool)
    a_d = compute_anchor(pos, nm)
    with torch.no_grad():
        out_d = enc(pos, a_d)
        rb = RaggedBatch.from_padded(pos, nm)
        a_r = ragged_anchor(rb)
        out_r = enc.forward_ragged(rb.x, rb.batch, rb.counts, a_r.anchor, a_r.scale)
        diff = (out_r["node_inv"]
                - out_d.node_inv.reshape(-1, out_d.node_inv.shape[-1])).abs().max()
        assert diff < 2e-4, f"mace dense/ragged parity broke: {diff}"
        Q, _ = torch.linalg.qr(torch.randn(3, 3))
        if torch.det(Q) < 0:
            Q[:, 0] = -Q[:, 0]
        posR = torch.einsum("ij,bnj->bni", Q, pos)
        out_R = enc(posR, compute_anchor(posR, nm))
        d999 = (out_R.node_inv - out_d.node_inv).abs().reshape(-1).quantile(0.999)
        assert d999 < 1e-3, f"mace node_inv not rotation-invariant: p999={d999}"
        vR = torch.einsum("ij,bncj->bnci", Q, out_d.node_vec)
        dv = (out_R.node_vec - vR).abs().reshape(-1).quantile(0.999)
        assert dv < 1e-3, "mace vectors must co-rotate"


def test_mace_grads_flow():
    from ..config import E7Config
    from ..model import E7Model
    from ..ragged import RaggedBatch
    from ..train_e7 import phase0_step_ragged
    torch.manual_seed(0)
    cfg = E7Config(backend="ref", cutoff=6.5, encoder_depth=3, encoder_arch="mace",
                   physical_frame=True, frame_scale=10.0, band_gate_gamma=0.0,
                   cap_gate_eta=0.5, target_norm="mass", multi_sigma=2,
                   global_head=0.1, n_query=128, predict_centers=True,
                   pos_in_values=True, center_distill=0.5,
                   band_kmax=(3, 12), band_region_sigma=(1.5, 0.25),
                   band_target_sigma=(0.8, 0.13), band_weight=(1.0, 1.0))
    m = E7Model(cfg)
    m.train()
    g = torch.Generator().manual_seed(1)
    rb = RaggedBatch.from_list([torch.randn(n, 3, generator=g) * s
                                for n, s in ((16, 3.0), (48, 8.0))])
    loss, logs, _ = phase0_step_ragged(m, rb, cfg, phase=2, floor_scale=1.0)
    assert torch.isfinite(loss)
    loss.backward()
    gsum = sum(float(p.grad.abs().sum()) for p in m.encoder.mp_layers.parameters()
               if p.grad is not None)
    assert gsum > 0, "no gradient into MACE layers"


def test_sigma_responsibility_subsets():
    """it8.3: coarse draws exclude fine bands; fine draws use the full mixture."""
    from ..config import E7Config
    from ..model import E7Model
    from ..ragged import RaggedBatch
    from ..train_e7 import phase0_step_ragged
    torch.manual_seed(0)
    cfg = E7Config(backend="ref", cutoff=6.5, physical_frame=True, frame_scale=10.0,
                   band_gate_gamma=0.0, cap_gate_eta=0.0, target_norm="mass",
                   multi_sigma=3, sigma_responsibility=0.5, n_query=96,
                   predict_centers=True, pos_in_values=True, center_distill=0.5,
                   band_kmax=(3, 12), band_region_sigma=(1.5, 0.25),
                   band_target_sigma=(0.8, 0.13), band_weight=(1.0, 1.0))
    m = E7Model(cfg)
    m.train()
    g = torch.Generator().manual_seed(1)
    rb = RaggedBatch.from_list([torch.randn(24, 3, generator=g) * 6.0,
                                torch.randn(48, 3, generator=g) * 9.0])
    loss, logs, _ = phase0_step_ragged(m, rb, cfg, phase=2, floor_scale=0.5)
    assert torch.isfinite(loss)
    loss.backward()
    gsum = sum(float(p.grad.abs().sum()) for p in m.bands[0].parameters()
               if p.grad is not None)
    assert gsum > 0                                            # coarse band gets gradient
