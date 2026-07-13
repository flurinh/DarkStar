"""it12 audit: T-E10 trained-leakage matrix + T-E11 slot-conditional probes.

T-E10 (spec §7, standing bar): ridge R² (band-j pooled TRAINED codes → log
octave-k innovation energy) — the (band × octave) leakage matrix on trained
codes. Registered decision bars: the 'sliced' purity flip is judged on trained
band-0 fine-octave leakage (band0→oct2 R² > 0.3 ⇒ the v1 augment read is
leaking; see encoder_decomposition_spec §6/§8). Adjacent-octave overlap is
structural (~0.5 R²) — judge non-adjacent cells only.

T-E11 (it13 plan, codex round-2): slot-conditional content — predict each LIVE
slot's own written-node summary (log count share, log RMS radius about the slot
center, log mean node distance) from that slot's code alone, vs a within-view
code-permutation control. Codes that only carry 'shared style + anchors' (the
F7 suspicion: code_zero ≈ 1, code_shuffle ≈ 0.002-0.07) show real ≈ shuffled.

  python -m e7.eval_leakage --ckpt <ckpt> [--n 64 512] [--views 192]
"""
from __future__ import annotations
import argparse
import json

import torch

from .anchor import compute_anchor
from .canonical_frame import canonical_frame, to_canonical
from .eval_checkpoint import load_model
from .losses import octave_excess
from .train_e7 import _bank_tensors


def _ridge_r2(X: torch.Tensor, Y: torch.Tensor) -> float:
    """Standardized ridge with λ chosen by inner-train CV — probe.py's raw
    version (λ=1e-3, unstandardized) interpolates 320-dim codes and returns
    noise (audit: shuffled controls at 10k rows scored −5..−14k)."""
    n = X.shape[0]
    if n < 64:
        return float("nan")
    X = (X - X.mean(0)) / X.std(0).clamp_min(1e-6)
    Y = (Y - Y.mean(0)) / Y.std(0).clamp_min(1e-6)
    g = torch.Generator().manual_seed(0)
    idx = torch.randperm(n, generator=g)
    tr, te = idx[: int(n * 0.8)], idx[int(n * 0.8):]
    itr, iva = tr[: int(len(tr) * 0.75)], tr[int(len(tr) * 0.75):]
    Xb = torch.cat([X, torch.ones(n, 1)], dim=1).double()
    Yd = Y.double()
    eye = torch.eye(Xb.shape[1], dtype=torch.float64)

    def _fit(rows, lam):
        A = Xb[rows].T @ Xb[rows] + lam * len(rows) * eye
        return torch.linalg.solve(A, Xb[rows].T @ Yd[rows])

    def _r2(W, rows):
        res = ((Xb[rows] @ W - Yd[rows]) ** 2).sum(0)
        tot = ((Yd[rows] - Yd[rows].mean(0)) ** 2).sum(0).clamp_min(1e-12)
        return float((1 - res / tot).mean())

    lam = max((1e-4, 1e-3, 1e-2, 1e-1, 1.0),
              key=lambda l: _r2(_fit(itr, l), iva))
    return _r2(_fit(tr, lam), te)


@torch.no_grad()
def collect(model, cfg, P: torch.Tensor):
    dev = P.device
    V, N, _ = P.shape
    nm = torch.ones(V, N, dtype=torch.bool, device=dev)
    anchor = compute_anchor(P, nm)
    frame = canonical_frame(P, anchor)
    pc = to_canonical(P, frame, anchor) / cfg.frame_scale
    out = model(P, nm, decode=False)
    levels = list(out.slots.levels)
    # extent-gate parity with the eval/train paths
    if getattr(cfg, "band_gate_gamma", 0.0) > 0:
        from dataclasses import replace
        nb = len(model.band_specs)
        _tp = getattr(cfg, "compose", "views") == "transport"
        levels = [s if (_tp and j == nb - 1) else
                  replace(s, keep_mask=s.keep_mask
                          & (2.0 * anchor.scale
                             >= cfg.band_gate_gamma * sp.target_sigma
                             * cfg.frame_scale).unsqueeze(1))
                  for j, (s, sp) in enumerate(zip(levels, model.band_specs))]
    return levels, pc, anchor


def te10(model, cfg, P: torch.Tensor):
    levels, _, _ = collect(model, cfg, P)
    sig_phys = [s.target_sigma * cfg.frame_scale for s in model.band_specs]
    E = torch.stack([octave_excess(P[v], sig_phys)[1] for v in range(P.shape[0])])
    y = (E.clamp_min(1e-12)).log().cpu()                     # [V, L] log innovation energy
    rows = {}
    for j, ss in enumerate(levels):
        keep = ss.keep_mask.to(ss.codes.dtype).unsqueeze(-1)
        X = ((ss.codes * keep).sum(1) / keep.sum(1).clamp_min(1.0)).float().cpu()
        rows[f"band{j}"] = [round(_ridge_r2(X, y[:, k:k + 1]), 3)
                            for k in range(y.shape[1])]
    return rows


def te11(model, cfg, P: torch.Tensor, seed: int = 0xE11):
    levels, pc, _ = collect(model, cfg, P)
    V, N, _ = P.shape
    res = {}
    g = torch.Generator().manual_seed(seed)
    for j, ss in enumerate(levels):
        attn = ss.attn                                        # [B,S,N] over-slots plan
        if attn is None:
            continue
        assign = attn.argmax(dim=1)                           # [B,N] slot per node
        Xs, Ys = [], []
        S = ss.codes.shape[1]
        for b in range(V):
            for s in range(S):
                if not bool(ss.keep_mask[b, s]):
                    continue
                sel = assign[b] == s
                cnt = int(sel.sum())
                if cnt < 2:
                    continue
                nodes = pc[b][sel]
                c = ss.centers[b, s]
                r = (nodes - c).norm(dim=-1)
                d = torch.cdist(nodes, nodes)
                d = d + torch.eye(cnt, device=d.device) * 1e9
                Xs.append(ss.codes[b, s].float().cpu())
                Ys.append(torch.tensor([float(torch.log(torch.tensor(cnt / N))),
                                        float(r.pow(2).mean().sqrt().clamp_min(1e-8).log()),
                                        float(d.min(1).values.mean().clamp_min(1e-8).log())]))
        if len(Xs) < 64:
            continue
        X = torch.stack(Xs)
        Y = torch.stack(Ys)
        perm = torch.randperm(X.shape[0], generator=g)
        res[f"band{j}"] = dict(
            rows=X.shape[0],
            r2_real=[round(_ridge_r2(X, Y[:, k:k + 1]), 3) for k in range(3)],
            r2_shuffled=[round(_ridge_r2(X[perm], Y[:, k:k + 1]), 3)
                         for k in range(3)])
    return res


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--bank", default="data/bank_galaxy10k.pt")
    ap.add_argument("--n", type=int, nargs="+", default=[64, 512])
    ap.add_argument("--views", type=int, default=192)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args(argv)
    dev = torch.device(a.device)
    model, cfg, _ = load_model(a.ckpt, dev)
    bank = _bank_tensors(a.bank)
    for n in a.n:
        P = bank[n][: a.views].to(dev)
        print(json.dumps({"n": n, "te10_band_x_octave_r2": te10(model, cfg, P)}))
        print(json.dumps({"n": n, "te11_slot_conditional": te11(model, cfg, P)}))


if __name__ == "__main__":
    main()
