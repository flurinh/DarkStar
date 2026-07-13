"""it12 audit: structure-trunk ablations on a frozen checkpoint.

Grid (it13_contract_repair_plan.md Phase-1 item 6):
  init  ∈ {cascade, blob}
  bound ∈ {none, gt, pred}   (gt = the training-time GT-derived x_bound leak;
                              pred = detached code-predicted b̂ = 2.5·r̂_rms +
                              max σ_region, r̂ from the global head's log-extents)
  + shuffle: cascade/none with codes permuted across the batch (anchors fixed)

Questions: did the trunk learn 1:1 structure from codes, or does it rely on the
GT scale projection / density-derived init?  Falsifiers: chamfer/match_frac
collapse without the bound (watch the N=8 escape tail — the recorded zero-MMD-
gradient region), or shuffle ≈ intact (codes not load-bearing).

  python -m e7.eval_struct_ablation --ckpt <ckpt> --bank data/bank_galaxy10k.pt
"""
from __future__ import annotations
import argparse
import json

import torch

from .density_decoder import compose_cumulative, mixture_mass
from .density_to_graph import match_points
from .eval_checkpoint import load_model
from .ragged import RaggedBatch, ragged_anchor, ragged_frame, ragged_to_canonical
from .structure_decoder import chamfer_canonical, sample_anchors_init
from .train_e7 import _bank_tensors, _band_contents_ragged


@torch.no_grad()
def run_arms(model, cfg, P: torch.Tensor, steps: int = 0):
    dev = P.device
    V, N, _ = P.shape
    rb = RaggedBatch.from_list([P[v] for v in range(V)])
    anchor = ragged_anchor(rb)
    frame = ragged_frame(rb, anchor)
    pc = ragged_to_canonical(rb, frame, anchor) / cfg.frame_scale
    er = model.encoder.forward_ragged(rb.x, rb.batch, rb.counts,
                                      anchor.anchor, anchor.scale)
    contents = _band_contents_ragged(model, cfg, er, rb, anchor)
    content = (torch.cat([er["node_inv"], er["node_pseudo"]], dim=-1)
               if contents is None else None)
    from dataclasses import replace
    nb = len(model.band_specs)
    ss = []
    for j, (band, spec) in enumerate(zip(model.bands, model.band_specs)):
        s = band.forward_ragged(contents[j] if contents is not None else content,
                                pc, rb.batch, rb.counts, spec)
        if cfg.band_gate_gamma > 0 and not j == nb - 1:
            act_c = (2.0 * anchor.scale
                     >= cfg.band_gate_gamma * spec.target_sigma * cfg.frame_scale)
            s = replace(s, keep_mask=s.keep_mask & act_c.unsqueeze(1))
        ss.append(s)
    pred_centers = model.geometry(ss)
    ss = [replace(s, centers=p) for s, p in zip(ss, pred_centers)]
    mixes = [model.decoder(s, base_sigma=(sp.region_sigma or cfg.sigma_ceil))
             for s, sp in zip(ss, model.band_specs)]
    act_any = torch.stack([s.keep_mask.any(dim=1) for s in ss], dim=1)
    first_active = act_any.to(torch.uint8).argmax(dim=1)
    cums = compose_cumulative(model.decoder, ss, mixes, model.band_specs,
                              first_active)

    starts = torch.cat([rb.counts.new_zeros(1), rb.counts.cumsum(0)[:-1]])
    gt_pos = torch.stack([pc[starts[g]:starts[g] + N] for g in range(V)])
    codes_c = torch.cat([s.codes for s in ss], dim=1)
    keep_c = torch.cat([s.keep_mask for s in ss], dim=1)
    anch_c = torch.cat([p for p in pred_centers], dim=1)
    band_tag = torch.cat([torch.full((s.codes.shape[1],), j, dtype=torch.long,
                                     device=dev) for j, s in enumerate(ss)])
    nmask = torch.ones(V, N, dtype=torch.bool, device=dev)
    r_g = (anchor.scale / cfg.frame_scale).reshape(-1, 1, 1).to(pc.dtype)
    half_gt = (2.5 * anchor.scale / cfg.frame_scale
               + max(s.region_sigma for s in model.band_specs))

    # detached code-predicted bound (fallback design, plan Phase-2): the global
    # head's log-extents at the sample's base band → r̂_rms
    gh = torch.stack([model.global_head(s, j) for j, s in enumerate(ss)], dim=1)
    gsel = gh.gather(1, first_active.reshape(-1, 1, 1).expand(-1, 1, 4)).squeeze(1)
    r_hat = (2.0 * gsel[:, 1:]).exp().sum(-1).sqrt()
    half_pred = 2.5 * r_hat + max(s.region_sigma for s in model.band_specs)

    C = cums[-1]
    dLc = torch.diagonal(C.prec_chol, dim1=-2, dim2=-1).prod(-1)
    mK = ((C.weights * C.keep_mask.unsqueeze(-1).to(pc.dtype))
          * (2.0 * torch.pi) ** 1.5 / dLc.clamp_min(1e-30))
    x_casc = torch.stack([sample_anchors_init(
        C.means[g, :, 0], C.prec_chol[g, :, 0], mK[g, :, 0], N)
        for g in range(V)])
    x_blob = model.structure.make_init(V, N, dev, pc.dtype) * (2.0 * r_g)

    g = torch.Generator(device="cpu").manual_seed(0x51)
    perm = torch.randperm(V, generator=g).to(dev)
    T = steps or getattr(cfg, "struct_steps", 5)
    arms = [("cascade", "gt", codes_c, x_casc, half_gt, T),
            ("cascade", "none", codes_c, x_casc, None, T),
            ("cascade", "pred", codes_c, x_casc, half_pred, T),
            ("blob", "gt", codes_c, x_blob, half_gt, T),
            ("blob", "none", codes_c, x_blob, None, T),
            ("shufcode", "none", codes_c[perm], x_casc, None, T),
            ("shufcode", "gt", codes_c[perm], x_casc, half_gt, T),
            ("initonly", "none", codes_c, x_casc, None, 0)]   # trunk's marginal value
    rows = []
    for init, bound, cc, x0, hb, steps in arms:
        if steps == 0:
            x = x0
        else:
            out = model.structure(cc, anch_c, keep_c, band_tag, nmask,
                                  x_init=x0, n_steps=steps, x_bound=hb)
            x = out["x"]
        ch = float(chamfer_canonical(x, gt_pos, nmask).mean())
        mf, rms = [], []
        for v in range(V):
            _, f, r = match_points(gt_pos[v], x[v])
            mf.append(f)
            rms.append(r)
        esc = float((x.norm(dim=-1) > half_gt.reshape(-1, 1)).float().mean())
        maxr = float((x.norm(dim=-1) / half_gt.reshape(-1, 1)).max())
        rows.append(dict(init=init, bound=bound,
                         chamfer=round(ch, 4),
                         match_frac=round(sum(mf) / V, 4),
                         rmsd=round(sum(rms) / V, 4),
                         escape_frac=round(esc, 4),
                         max_r_over_half=round(maxr, 3)))
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--bank", default="data/bank_galaxy10k.pt")
    ap.add_argument("--n", type=int, nargs="+", default=[8, 64, 128, 512])
    ap.add_argument("--views", type=int, default=8)
    ap.add_argument("--steps", type=int, default=0)   # 0 = the ckpt's struct_steps
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args(argv)
    dev = torch.device(a.device)
    model, cfg, _ = load_model(a.ckpt, dev)
    assert model.structure is not None, "checkpoint has no structure trunk"
    bank = _bank_tensors(a.bank)
    for n in a.n:
        P = bank[n][: a.views].to(dev)
        for r in run_arms(model, cfg, P, steps=a.steps):
            print(json.dumps({"n": n, **r, "steps": a.steps or None}))


if __name__ == "__main__":
    main()
