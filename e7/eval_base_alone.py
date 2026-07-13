"""it12 audit: base-alone KL on a fixed set, binned by (N, first_active).

CUMULATIVE_SPEC's mandatory monitor: the base render scored ALONE at its own σ.
The alarm read (it12: cons_1 doubled over the last 8k while kl_1/kl_2 stayed
flat) is 'innovation compensating the base' — decided here, not in the trainer:

  raw       deployment semantics (compose without base_scale — what decode does)
  massnorm  train semantics (detached N/m_base renorm — what the loss saw)

Also reports the finest cumulative's KL at σ_fine on the SAME samples (the
Pareto partner: an ARCHITECTURAL response is forced iff normalized base-alone
KL deteriorates while finer C_j improve — see it13_contract_repair_plan.md).

  python -m e7.eval_base_alone --ckpt <ckpt> --bank data/bank_galaxy10k.pt
"""
from __future__ import annotations
import argparse
import json

import torch

from .density_decoder import (compose_cumulative, eval_density_ragged,
                              mixture_mass, smooth_mixture)
from .eval_checkpoint import load_model
from .ragged import (RaggedBatch, kde_target_ragged, ragged_anchor,
                     ragged_frame, ragged_to_canonical, seg_sum)
from .train_e7 import _bank_tensors, _band_contents_ragged, sample_query_ragged


@torch.no_grad()
def base_alone(model, cfg, P: torch.Tensor, seed: int = 0xBA5E):
    dev = P.device
    rb = RaggedBatch.from_list([P[v] for v in range(P.shape[0])])
    B = rb.num_graphs
    anchor = ragged_anchor(rb)
    frame = ragged_frame(rb, anchor)
    pc = ragged_to_canonical(rb, frame, anchor) / cfg.frame_scale
    er = model.encoder.forward_ragged(rb.x, rb.batch, rb.counts,
                                      anchor.anchor, anchor.scale)
    contents = _band_contents_ragged(model, cfg, er, rb, anchor)
    content = (torch.cat([er["node_inv"], er["node_pseudo"]], dim=-1)
               if contents is None else None)
    from dataclasses import replace
    ss = []
    nb = len(model.band_specs)
    for j, (band, spec) in enumerate(zip(model.bands, model.band_specs)):
        s = band.forward_ragged(contents[j] if contents is not None else content,
                                pc, rb.batch, rb.counts, spec)
        if cfg.band_gate_gamma > 0 and not j == nb - 1:      # finest always live (transport)
            act_c = (2.0 * anchor.scale
                     >= cfg.band_gate_gamma * spec.target_sigma * cfg.frame_scale)
            s = replace(s, keep_mask=s.keep_mask & act_c.unsqueeze(1))
        ss.append(s)
    if model.geometry is not None:
        ss = [replace(s, centers=p) for s, p in zip(ss, model.geometry(ss))]
    mixes = [model.decoder(s, base_sigma=(sp.region_sigma or cfg.sigma_ceil))
             for s, sp in zip(ss, model.band_specs)]
    act_any = torch.stack([s.keep_mask.any(dim=1) for s in ss], dim=1)
    first_active = act_any.to(torch.uint8).argmax(dim=1)
    n_live = rb.counts.to(pc.dtype)

    masses = [mixture_mass(m) for m in mixes]
    oh = torch.nn.functional.one_hot(first_active, nb).to(pc.dtype)
    m_base = (torch.stack(masses, dim=1) * oh).sum(1)
    base_scale = (n_live / m_base.clamp_min(1e-6))
    modes = {"raw": compose_cumulative(model.decoder, ss, mixes, model.band_specs,
                                       first_active),
             "massnorm": compose_cumulative(model.decoder, ss, mixes,
                                            model.band_specs, first_active,
                                            base_scale=base_scale)}

    half = (2.5 * anchor.scale / cfg.frame_scale
            + max(s.region_sigma for s in model.band_specs))
    qpg = max(cfg.n_query // nb, 128)
    with torch.random.fork_rng(devices=[dev] if dev.type == "cuda" else []):
        torch.manual_seed(seed)
        if dev.type == "cuda":
            torch.cuda.manual_seed_all(seed)
        q, qb, qc = sample_query_ragged(
            pc, rb.batch, rb.counts, qpg,
            max(0.5 * min(s.target_sigma for s in model.band_specs), 0.02),
            cfg.query_bbox_frac, half)

    def _kl(cum, sig):
        t = kde_target_ragged(pc, rb.counts, q, qc, sig)
        p = eval_density_ragged(smooth_mixture(cum, sig), q, qb)
        lam = p + cfg.nll_eps
        klq = torch.xlogy(t, (t.clamp_min(1e-30) / lam).clamp_min(1e-30)) - t + lam
        return (pc.new_zeros(B).index_add_(0, qb, klq)
                / seg_sum(t, qb, B).clamp_min(1e-8))          # [B]

    rows = []
    for mode, cums in modes.items():
        kl_fine = _kl(cums[-1], model.band_specs[-1].target_sigma)
        for j, spec in enumerate(model.band_specs):
            sel = first_active == j
            if not bool(sel.any()):
                continue
            kb = _kl(cums[j], spec.target_sigma)              # C_j == base render on sel
            rows.append(dict(
                mode=mode, base_band=j, n_samples=int(sel.sum()),
                kl_base_alone=round(float(kb[sel].mean()), 4),
                kl_fine_cum=round(float(kl_fine[sel].mean()), 4),
                mass_ratio_base=round(float((m_base / n_live)[sel].mean()), 4)))
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--bank", default="data/bank_galaxy10k.pt")
    ap.add_argument("--n", type=int, nargs="+", default=[8, 64, 128, 512])
    ap.add_argument("--views", type=int, default=64)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args(argv)
    dev = torch.device(a.device)
    model, cfg, _ = load_model(a.ckpt, dev)
    bank = _bank_tensors(a.bank)
    for n in a.n:
        P = bank[n][: a.views].to(dev)
        for r in base_alone(model, cfg, P):
            print(json.dumps({"n": n, **r}))


if __name__ == "__main__":
    main()
