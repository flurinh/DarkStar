"""Information matrix I(band-subset, σ | N) — how much of the σ-resolution field
each latent band (and band-prefix) explains, per N-regime.

The mixture is additive over bands and smoothable analytically, so any subset S
renders exactly at any σ: pred_S,σ = Σ_{j∈S} smooth(mix_j, σ), compared against
the mass-KDE target GT⊛G_σ. Score = SHAPE-R² (optimal per-sample scalar gain
fitted first — convention-free across mean/mass checkpoints):
  R² = 1 − min_a Σ(a·p − t)² / Σ(t − t̄)²
Readings: single bands = transfer functions (peak near σ_b, decay below);
prefix deltas = marginal information per band; support pattern vs N = the
measured counterpart of the content/capacity gates.

  python -m e7.eval_info_matrix --ckpt <ckpt> [--n 8 64 512] [--views 32]
"""
from __future__ import annotations
import argparse
import json

import torch

from .anchor import compute_anchor
from .canonical_frame import canonical_frame, to_canonical
from .density_decoder import eval_density_smoothed
from .eval_checkpoint import load_model
from .losses import smoothed_target_density
from .train_e7 import _resolve, sample_query


@torch.no_grad()
def info_matrix(model, cfg, P: torch.Tensor, sigmas_can, n_query: int = 2048):
    """P [V,N,3] raw Mpc → rows {subset, sigma_can, r2_shape}."""
    dev = P.device
    V, N, _ = P.shape
    nm = torch.ones(V, N, dtype=torch.bool, device=dev)
    anchor = compute_anchor(P, nm)
    frame = canonical_frame(P, anchor)
    denom = (cfg.frame_scale if getattr(cfg, "physical_frame", False)
             else anchor.scale.reshape(-1, 1, 1).clamp_min(1e-8))
    pc = to_canonical(P, frame, anchor) / denom
    out = model(P, nm, anchor=anchor, frame=frame, query=pc[:, :1])   # mixtures only
    mixes = out.dec.mixtures
    nb = len(mixes)
    if getattr(cfg, "compose", "views") == "transport":
        # it12 audit fix (codex #8): under transport, mixtures[j] IS the
        # cumulative C_j (model.py decode_bands) — the old "<=j" rows re-summed
        # cumulatives, double-counting every prefix. Single rows are the
        # refinement curve; marginal info per band = R²(C_j) − R²(C_{j-1}).
        subsets = [("C%d" % j, [j]) for j in range(nb)]
    else:
        subsets = ([("b%d" % j, [j]) for j in range(nb)]
                   + [("<=%d" % j, list(range(j + 1))) for j in range(1, nb)])
    rows = []
    for sig in sigmas_can:
        jit = max(float(sig) * 0.5, 0.02)
        torch.manual_seed(0xA11CE)
        q = sample_query(pc, n_query, jit, 0.5)
        t = smoothed_target_density(pc, q, nm, float(sig), mode="mass").target
        tc = t - t.mean(dim=1, keepdim=True)
        denom_t = (tc ** 2).sum(dim=1).clamp_min(1e-12)
        cache = [eval_density_smoothed(m, q, float(sig)) for m in mixes]
        for name, js in subsets:
            p = sum(cache[j] for j in js)
            pcn = p - p.mean(dim=1, keepdim=True)
            a = (pcn * tc).sum(dim=1) / (pcn ** 2).sum(dim=1).clamp_min(1e-12)
            res = ((a.unsqueeze(1) * pcn - tc) ** 2).sum(dim=1)
            r2 = float((1.0 - res / denom_t).mean())
            rows.append(dict(subset=name, sigma_can=round(float(sig), 4),
                             r2_shape=round(r2, 4)))
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--bank", default="data/bank_eval_views.pt")
    ap.add_argument("--n", type=int, nargs="+", default=[8, 64, 512])
    ap.add_argument("--views", type=int, default=32)
    ap.add_argument("--sigmas-mpc", type=float, nargs="+",
                    default=[8.0, 4.0, 2.0, 1.3, 0.8, 0.5, 0.3, 0.15])
    ap.add_argument("--out", default=None)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args(argv)
    dev = torch.device(a.device)
    model, cfg, _ = load_model(a.ckpt, dev)
    scale = cfg.frame_scale if getattr(cfg, "physical_frame", False) else 10.0
    sigmas_can = [s / scale for s in a.sigmas_mpc]
    from .train_e7 import _bank_tensors
    bank = _bank_tensors(a.bank)                 # laminate OR galaxy volume-view format
    all_rows = []
    for n in a.n:
        P = bank[n][: a.views].to(dev)
        rows = info_matrix(model, cfg, P, sigmas_can)
        for r in rows:
            r["n"] = n
            r["sigma_mpc"] = round(r["sigma_can"] * scale, 3)
        all_rows += rows
        names = list(dict.fromkeys(r["subset"] for r in rows))
        print(f"\nN={n}  (shape-R², rows=subset, cols=σ Mpc {a.sigmas_mpc})")
        for s in names:
            vals = [r["r2_shape"] for r in rows if r["subset"] == s]
            print(f"  {s:5s} " + " ".join(f"{v:6.2f}" for v in vals))
        if names and names[0].startswith("C"):
            for j in range(1, len(names)):                  # marginal info per band
                va = [r["r2_shape"] for r in rows if r["subset"] == names[j]]
                vb = [r["r2_shape"] for r in rows if r["subset"] == names[j - 1]]
                print(f"  Δ{j}{j-1:d}  " + " ".join(f"{x - y:6.2f}" for x, y in zip(va, vb)))
    if a.out:
        with open(a.out, "w") as f:
            json.dump(all_rows, f, indent=1)
        print(f"\n[info_matrix] wrote {a.out}")


if __name__ == "__main__":
    main()
