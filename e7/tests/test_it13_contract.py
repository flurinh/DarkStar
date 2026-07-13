"""it13 contract repair battery (e7/specs/it13_contract_repair_plan.md Phase 2).

T-M1  fraction mode: ∫ρ̂ = N̂ exactly (fp32) for every band render, any widths.
T-M2  σ-smoothing and cumulative composition preserve the pinned mass.
T-M3  train/decode parity: fraction mode composes WITHOUT base_scale everywhere
      — the trainer path and decode_bands agree bit-exactly on the cumulative
      mixtures (the it12 D1 divergence is structurally gone).
T-M4  legacy compat: mass_param='amplitude' builds no new modules (strict-load).
T-M5  config guards: fraction+renorm and pred-bound-without-global-head raise.
T-S1  struct_bound='pred': the trainer derives a detached code-predicted bound;
      end-to-end pyramid step with the trunk runs finite with no GT half in the
      trunk input.
All CPU, seeded, backend ref.
"""
import numpy as np
import pytest
import torch

from ..config import E7Config
from ..density_decoder import compose_cumulative, mixture_mass, smooth_mixture
from ..model import E7Model
from ..ragged import RaggedBatch, ragged_anchor, ragged_frame, ragged_to_canonical
from ..train_e7 import _band_contents_ragged, phase0_step_pyramid


def _cfg(**kw):
    base = dict(backend="ref", cutoff=6.5, physical_frame=True, frame_scale=10.0,
                band_gate_gamma=3.0, cap_gate_eta=0.0, target_norm="mass",
                objective="pyramid", compose="transport", children_per_kernel=3,
                n_query=128, slot_dim=64, c0e=32, routing_dim=24, physical_dim=8,
                num_rbf=16, moment_bins=6, kernels_per_slot=2,
                encoder_depth=3, encoder_arch="painn",
                band_kmax=(3, 6, 12), band_region_sigma=(0.76, 0.24, 0.076),
                band_target_sigma=(0.40, 0.126, 0.040), band_weight=(1.0,) * 3,
                predict_centers=True, global_head=0.1)
    base.update(kw)
    return E7Config(**base)


def _rb(sizes=(16, 24, 48), seed=0, scale=8.0):
    rng = np.random.default_rng(seed)
    return RaggedBatch.from_list([torch.tensor(rng.normal(0, scale, (n, 3)),
                                               dtype=torch.float32) for n in sizes])


def _pipeline(model, cfg, rb):
    from dataclasses import replace
    anchor = ragged_anchor(rb)
    frame = ragged_frame(rb, anchor)
    pc = ragged_to_canonical(rb, frame, anchor) / cfg.frame_scale
    er = model.encoder.forward_ragged(rb.x, rb.batch, rb.counts,
                                      anchor.anchor, anchor.scale)
    contents = _band_contents_ragged(model, cfg, er, rb, anchor)
    content = (torch.cat([er["node_inv"], er["node_pseudo"]], dim=-1)
               if contents is None else None)
    ss = []
    nb = len(model.band_specs)
    for j, (band, spec) in enumerate(zip(model.bands, model.band_specs)):
        s = band.forward_ragged(contents[j] if contents is not None else content,
                                pc, rb.batch, rb.counts, spec)
        if cfg.band_gate_gamma > 0 and not j == nb - 1:
            act_c = (2.0 * anchor.scale
                     >= cfg.band_gate_gamma * spec.target_sigma * cfg.frame_scale)
            s = replace(s, keep_mask=s.keep_mask & act_c.unsqueeze(1))
        ss.append(s)
    if model.geometry is not None:
        ss = [replace(s, centers=p) for s, p in zip(ss, model.geometry(ss))]
    mixes = [model.decoder(s, base_sigma=(sp.region_sigma or cfg.sigma_ceil))
             for s, sp in zip(ss, model.band_specs)]
    return ss, mixes, anchor, pc


def test_TM1_fraction_mass_exact():
    torch.manual_seed(0)
    cfg = _cfg(mass_param="fraction")
    model = E7Model(cfg).eval()
    ss, mixes, _, _ = _pipeline(model, cfg, _rb())
    for j, (s, mx) in enumerate(zip(ss, mixes)):
        live = s.keep_mask.any(dim=1)
        if not bool(live.any()):
            continue
        m = mixture_mass(mx)
        # recover the decoder's N̂ from the pooled trunk features
        z = model.decoder.trunk(s.codes)
        keepf = s.keep_mask.to(z.dtype).unsqueeze(-1)
        pool = (z * keepf).sum(1) / keepf.sum(1).clamp_min(1.0)
        n_hat = model.decoder.count_head(pool).clamp(-2.0, 9.0).exp().squeeze(-1)
        assert torch.allclose(m[live], n_hat[live], rtol=1e-5), \
            f"band {j}: mass {m[live]} != n_hat {n_hat[live]}"


def test_TM2_mass_survives_smoothing_and_composition():
    torch.manual_seed(1)
    cfg = _cfg(mass_param="fraction")
    model = E7Model(cfg).eval()
    ss, mixes, _, _ = _pipeline(model, cfg, _rb(seed=1))
    act_any = torch.stack([s.keep_mask.any(dim=1) for s in ss], dim=1)
    first_active = act_any.to(torch.uint8).argmax(dim=1)
    cums = compose_cumulative(model.decoder, ss, mixes, model.band_specs,
                              first_active)
    m_last = mixture_mass(cums[-1])
    for j, C in enumerate(cums):
        # levels before a sample's base are structurally EMPTY (mass 0);
        # from the base on, transport conserves the pinned N̂ exactly
        exp = m_last * (torch.arange(len(cums))[j] >= first_active).to(m_last.dtype)
        assert torch.allclose(mixture_mass(C), exp, rtol=1e-4, atol=1e-6), f"level {j}"
        sm = smooth_mixture(C, 0.3)
        assert torch.allclose(mixture_mass(sm), exp, rtol=1e-4, atol=1e-6), f"smoothed {j}"


def test_TM3_train_decode_parity():
    """The trainer's composition (fraction mode: no base_scale) must equal what
    E7Model.decode_bands deploys — the exact it12 D1 divergence, now structural.
    (Codex round-3: the first version compared the same helper to itself.)"""
    torch.manual_seed(2)
    cfg = _cfg(mass_param="fraction")
    model = E7Model(cfg).eval()
    ss, mixes, _, pc = _pipeline(model, cfg, _rb(seed=2))
    act_any = torch.stack([s.keep_mask.any(dim=1) for s in ss], dim=1)
    first_active = act_any.to(torch.uint8).argmax(dim=1)
    cums_train = compose_cumulative(model.decoder, ss, mixes, model.band_specs,
                                    first_active, base_scale=None)
    # deployment path: decode_bands re-renders from the SAME slotsets/centers
    q = pc[:1].reshape(1, 1, 3).expand(len(ss[0].codes), 1, 3)
    dec, _ = model.decode_bands(ss, q, center_alpha=1.0,
                                pred_centers=[s.centers for s in ss])
    for a, b in zip(cums_train, dec.mixtures):
        assert torch.allclose(a.weights, b.weights, rtol=0, atol=0)
        assert torch.allclose(a.means, b.means, rtol=0, atol=0)


def test_TM6_trainer_eval_nll_parity():
    """Fraction-mode trainer NLL must equal the deployment evaluator's
    (∫ρ̂ − Σlog ρ̂)/N on the same views (codex round-3 blocker: the bare log
    term inflates N̂ against the anchor — equilibrium N̂/N ≈ 1.145)."""
    torch.manual_seed(4)
    cfg = _cfg(mass_param="fraction")
    model = E7Model(cfg).eval()
    n = 24
    P = torch.tensor(np.random.default_rng(7).normal(0, 8.0, (3, n, 3)),
                     dtype=torch.float32)
    from ..eval_nll import nll_of_views
    r = nll_of_views(model, cfg, P)
    rb = RaggedBatch.from_list([P[v] for v in range(3)])
    with torch.no_grad():
        _, logs, _ = phase0_step_pyramid(model, rb, cfg, phase=2,
                                         floor_scale=0.0, center_alpha=1.0)
    assert abs(logs["nll"] - r["nll"]) < 1e-3, (logs["nll"], r["nll"])


def test_TM4_legacy_has_no_new_modules():
    torch.manual_seed(0)
    amp = E7Model(_cfg(mass_param="amplitude"))
    assert not any("count_head" in k for k in amp.state_dict()), \
        "amplitude mode must strict-load legacy checkpoints"
    fra = E7Model(_cfg(mass_param="fraction"))
    extra = {k for k in fra.state_dict()} - {k for k in amp.state_dict()}
    assert extra and all("count_head" in k for k in extra)


def test_TM5_config_guards():
    with pytest.raises(AssertionError):
        _cfg(mass_param="fraction", base_mass_renorm=True)
    with pytest.raises(AssertionError):
        _cfg(struct_bound="pred", global_head=0.0)


def test_TS1_pred_bound_end_to_end():
    torch.manual_seed(3)
    cfg = _cfg(mass_param="fraction", struct_bound="pred",
               struct_weight=0.5, struct_objective="anneal",
               struct_init="cascade", struct_steps=2, struct_max_graphs=2,
               struct_pair_budget=1 << 14)
    model = E7Model(cfg)
    rb = _rb(sizes=(16, 16, 24), seed=3)
    loss, logs, _ = phase0_step_pyramid(model, rb, cfg, phase=2,
                                        floor_scale=0.0, center_alpha=1.0)
    assert torch.isfinite(loss)
    loss.backward()   # gradient path intact through the bounded trunk
    if "struct_mmd" in logs:
        assert np.isfinite(logs["struct_mmd"])
