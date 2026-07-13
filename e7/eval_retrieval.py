"""Same-laminate retrieval probe — the documented Phase-1 success criterion
(ARCHETYPES.md: "Success = reconstruction + same-laminate retrieval").

Encodes every view of bank[N] (decode=False), pools slot codes into one permutation-
invariant vector per sample (keep-mask-weighted mean over slots, bands concatenated,
L2-normalized), and asks: is a view's cosine nearest neighbor another view of the SAME
laminate (universe)? Views share ~no galaxies, so this only succeeds through
laminate-level structure in the latents — exactly what Phase 1 wants.

PASS bar (per N, 'mean' pool): top-1 >= max(10x chance, 0.02) with binomial p < 1e-6.

  python -m e7.eval_retrieval --ckpt <ckpt> --bank data/bank_eval_views.pt --n 64 512
"""
from __future__ import annotations
import argparse
import json
import math

import torch
import torch.nn.functional as F

from .eval_checkpoint import load_model
from .train_e7 import _resolve


@torch.no_grad()
def encode_bank(model, P: torch.Tensor, batch: int, pool: str) -> torch.Tensor:
    zs = []
    for i in range(0, P.shape[0], batch):
        pos = P[i:i + batch]
        nm = torch.ones(pos.shape[0], pos.shape[1], dtype=torch.bool, device=pos.device)
        out = model(pos, nm, decode=False)
        bands = []
        for ss in out.slots.levels:
            keep = ss.keep_mask.to(ss.codes.dtype).unsqueeze(-1)        # [B,S,1]
            denom = keep.sum(1).clamp_min(1.0)
            mu = (ss.codes * keep).sum(1) / denom                        # [B,D] masked mean
            z = mu
            if pool == "meanstd":
                var = ((ss.codes - mu.unsqueeze(1)) ** 2 * keep).sum(1) / denom
                z = torch.cat([mu, var.clamp_min(1e-12).sqrt()], dim=-1)
            bands.append(F.normalize(z, dim=-1))
        zs.append(F.normalize(torch.cat(bands, dim=-1), dim=-1))
    return torch.cat(zs)


def binom_p(k: int, n: int, p0: float) -> float:
    """One-sided P(X >= k), normal approx with continuity correction."""
    mu, sd = n * p0, math.sqrt(n * p0 * (1 - p0))
    if sd == 0:
        return 1.0
    return 0.5 * math.erfc((k - 0.5 - mu) / (sd * math.sqrt(2.0)))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--bank", default="data/bank_eval_views.pt")
    ap.add_argument("--n", type=int, nargs="+", default=[64])
    ap.add_argument("--batch", type=int, default=256)           # encode micro-batch CAP
    ap.add_argument("--ppb", type=int, default=16384)           # points budget per encode batch
    ap.add_argument("--pool", default="both", choices=["mean", "meanstd", "both"])
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args(argv)
    dev = torch.device(a.device)

    model, cfg, ck = load_model(a.ckpt, dev)
    d = torch.load(_resolve(a.bank), weights_only=False)
    pools = ["mean", "meanstd"] if a.pool == "both" else [a.pool]

    overall_ok = True
    for n in a.n:
        P = d["bank"][n].to(dev)                                # [V,N,3]
        lab = d["laminate"][n].to(dev)                          # [V]
        V = P.shape[0]
        eb = max(4, min(a.batch, a.ppb // n))
        # chance: for each query, P(random other view shares its laminate)
        counts = torch.bincount(lab)
        chance = float(((counts[lab] - 1).float() / (V - 1)).mean())
        for pool in pools:
            Z = encode_bank(model, P, eb, pool)                 # [V,D] unit-norm
            S = Z @ Z.T
            S.fill_diagonal_(-2.0)
            k5 = S.topk(5, dim=1).indices                       # [V,5]
            same = lab[k5] == lab.unsqueeze(1)
            top1 = float(same[:, 0].float().mean())
            top5 = float(same.any(dim=1).float().mean())
            same_mask = (lab.unsqueeze(0) == lab.unsqueeze(1)) & ~torch.eye(V, dtype=torch.bool, device=dev)
            margin = float(S[same_mask].mean() - S[~same_mask & ~torch.eye(V, dtype=torch.bool, device=dev)].mean())
            k = int(round(top1 * V))
            p = binom_p(k, V, chance)
            bar = min(max(10 * chance, 0.02), 1.0)              # cap: tiny banks make 10x chance > 1
            if chance > 0.02:
                print(f"[retrieval] WARNING: chance={chance:.3f} — bank too small for a "
                      f"meaningful bar; use the 1000-laminate eval bank")
            ok = top1 >= bar and p < 1e-6
            if pool == "mean":                                  # headline pool gates the verdict
                overall_ok &= ok
            print(json.dumps({"n": n, "pool": pool, "views": V, "chance": round(chance, 5),
                              "top1": round(top1, 4), "top5": round(top5, 4),
                              "margin": round(margin, 4), "bar": round(bar, 4),
                              "p_value": p, "pass": ok}))
    print(f"[retrieval] VERDICT ('mean' pool, all N): {'PASS' if overall_ok else 'FAIL'}")
    raise SystemExit(0 if overall_ok else 1)


if __name__ == "__main__":
    main()
