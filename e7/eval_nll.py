"""Held-out Poisson NLL evaluator (it9 prong 2, evaluator role — sigma/README §5).

Per N: mean held-out NLL/source = mass/N − mean log ρ̂(xᵢ) on unseen views —
the principled, σ-free model-selection number (likelihood cross-validation:
lower = better placement AND calibrated mass). Also reports the per-galaxy
explanation-score distribution ρ̂(xᵢ) (p5/p50: which galaxies the model misses)
and the mass ratio ∫ρ̂/N.

  python -m e7.eval_nll --ckpt <ckpt> [--n 8 64 512] [--views 64]
"""
from __future__ import annotations
import argparse
import json

import torch

from .anchor import compute_anchor
from .canonical_frame import canonical_frame, to_canonical
from .density_decoder import eval_density_ragged, mixture_mass
from .eval_checkpoint import load_model
from .ragged import RaggedBatch, ragged_anchor, ragged_frame, ragged_to_canonical
from .train_e7 import _bank_tensors


@torch.no_grad()
def nll_of_views(model, cfg, P: torch.Tensor, eps: float | None = None,
                 calibrator: dict | None = None, detail: bool = False):
    """calibrator: optional it13.1 count-calibrator sidecar dict
    (e7/calibrate_count.py) — scales the deployed cumulative's weights by the
    per-view factor f (N̂' = f·N̂) before scoring. None = exact legacy behavior.
    detail: additionally return per-view arrays (mass_v, nll_v, first_active_v)."""
    if eps is None:
        eps = getattr(cfg, "nll_eps", 1e-4)      # ckpt-trained background, not a CLI constant
    rb = RaggedBatch.from_list([P[v] for v in range(P.shape[0])])
    anchor = ragged_anchor(rb)
    frame = ragged_frame(rb, anchor)
    denom = cfg.frame_scale if getattr(cfg, "physical_frame", False) else 1.0
    pc = ragged_to_canonical(rb, frame, anchor) / denom
    er = model.encoder.forward_ragged(rb.x, rb.batch, rb.counts,
                                      anchor.anchor, anchor.scale)
    from .train_e7 import _band_contents_ragged
    contents = _band_contents_ragged(model, cfg, er, rb, anchor)   # it12 ckpt parity
    content = (torch.cat([er["node_inv"], er["node_pseudo"]], dim=-1)
               if contents is None else None)
    ss = [band.forward_ragged(contents[j] if contents is not None else content,
                              pc, rb.batch, rb.counts, spec)
          for j, (band, spec) in enumerate(zip(model.bands, model.band_specs))]
    from dataclasses import replace
    # content-gate parity with the train paths (audit: scoring bands the model
    # semantics turned OFF makes train and eval see different view sets)
    if getattr(cfg, "band_gate_gamma", 0.0) > 0:
        nb_ = len(model.band_specs)
        _tp = getattr(cfg, "compose", "views") == "transport"
        ss = [s if (_tp and j == nb_ - 1) else   # it10 parity: finest ALWAYS live
              replace(s, keep_mask=s.keep_mask
                      & (2.0 * anchor.scale
                         >= cfg.band_gate_gamma * spec.target_sigma * cfg.frame_scale
                         ).unsqueeze(1))
              for j, (s, spec) in enumerate(zip(ss, model.band_specs))]
    if model.geometry is not None:
        ss = [replace(s, centers=p) for s, p in zip(ss, model.geometry(ss))]
    mixes = [model.decoder(s, base_sigma=(sp.region_sigma or cfg.sigma_ceil))
             for s, sp in zip(ss, model.band_specs)]
    B = rb.num_graphs
    if getattr(cfg, "compose", "views") == "transport":
        # it10: score the finest CUMULATIVE (∫C_last ≡ base mass structurally);
        # no mean-of-views — that machinery existed for the views mass semantics
        from .density_decoder import compose_cumulative
        act_any = torch.stack([s.keep_mask.any(dim=1) for s in ss], dim=1)
        first_active = act_any.to(torch.uint8).argmax(dim=1)
        cums = compose_cumulative(model.decoder, ss, mixes, model.band_specs,
                                  first_active)
        C = cums[-1]
        if calibrator is not None:
            from .calibrate_count import calibration_factor
            f = calibration_factor(calibrator, mixture_mass(C),
                                   rb.counts.to(pc.dtype))
            C = replace(C, weights=C.weights * f.reshape(-1, 1, 1))
        rho = eval_density_ragged(C, pc, rb.batch) + eps
        mass = mixture_mass(C)
    elif getattr(cfg, "objective", "multi_sigma") == "pyramid":
        if calibrator is not None:
            raise ValueError("count calibration is defined only for "
                             "transport/fraction checkpoints")
        # views semantics: mean over per-sample LIVE views (each carries mass N)
        live = torch.stack([s.keep_mask.any(dim=1) for s in ss], dim=1) \
            .sum(dim=1).to(pc.dtype).clamp_min(1.0)
        rho = sum(eval_density_ragged(m, pc, rb.batch) for m in mixes) / live[rb.batch] + eps
        mass = sum(mixture_mass(m) for m in mixes) / live
    else:
        # multi_sigma-era checkpoints were trained under sum-of-bands semantics —
        # scoring them as a mean would bias cross-iteration selection by ~log(nb)
        if calibrator is not None:
            raise ValueError("count calibration is defined only for "
                             "transport/fraction checkpoints")
        rho = sum(eval_density_ragged(m, pc, rb.batch) for m in mixes) + eps
        mass = sum(mixture_mass(m) for m in mixes)
    logp = rho.log()
    lp_g = pc.new_zeros(B).index_add_(0, rb.batch, logp)
    n = rb.counts.to(pc.dtype)
    nll = (mass - lp_g) / n
    out = dict(nll=float(nll.mean()),
               mass_ratio=float((mass / n).mean()),
               rho_p5=float(rho.quantile(0.05)),
               rho_p50=float(rho.quantile(0.50)))
    if detail:
        fa = (first_active if getattr(cfg, "compose", "views") == "transport"
              else torch.full_like(rb.counts, -1))
        out.update(mass_v=mass.cpu().numpy(), nll_v=nll.cpu().numpy(),
                   first_active_v=fa.cpu().numpy())
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--bank", default="data/bank_eval_views.pt")
    ap.add_argument("--n", type=int, nargs="+", default=[8, 64, 512])
    ap.add_argument("--views", type=int, default=64)
    ap.add_argument("--eps", type=float, default=None)   # default: the ckpt's cfg.nll_eps
    ap.add_argument("--calibrator", default=None,
                    help="it13.1 count-calibrator sidecar json (default: off — "
                         "identical to pre-calibrator behavior)")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args(argv)
    dev = torch.device(a.device)
    model, cfg, _ = load_model(a.ckpt, dev)
    cal = None
    if a.calibrator:
        from .calibrate_count import load_calibrator
        cal = load_calibrator(a.calibrator)
        print(f"# calibrator: {a.calibrator} kind={cal['kind']}")
    bank = _bank_tensors(a.bank)                # laminate OR galaxy volume-view format
    for n in a.n:
        P = bank[n][: a.views].to(dev)
        r = nll_of_views(model, cfg, P, a.eps, calibrator=cal)
        print(json.dumps({"n": n, **{k: round(v, 4) for k, v in r.items()}}))


if __name__ == "__main__":
    main()
