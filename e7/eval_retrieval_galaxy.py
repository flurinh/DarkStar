"""it12 audit: same-galaxy cross-view retrieval on the galaxy volume-view bank.

Bank v2 semantics make identity literal: the two views at each N are volume
thinnings of the SAME fixed star realization. Query = view 0, gallery = view 1,
top-1 over G galaxies. This is a GLOBAL identity check, not a decomposition
gate (pooled slot-means reward exactly the shared-style code F7 suspects — see
it13_contract_repair_plan.md).

  python -m e7.eval_retrieval_galaxy --ckpt <ckpt> [--n 8 64 128 512] [--galaxies 512]
"""
from __future__ import annotations
import argparse
import json
import math

import torch

from .eval_checkpoint import load_model
from .eval_retrieval import binom_p, encode_bank
from .train_e7 import _resolve


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--bank", default="data/bank_galaxy10k.pt")
    ap.add_argument("--n", type=int, nargs="+", default=[8, 64, 128, 512])
    ap.add_argument("--galaxies", type=int, default=512)
    ap.add_argument("--ppb", type=int, default=16384)
    ap.add_argument("--pool", default="both", choices=["mean", "meanstd", "both"])
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args(argv)
    dev = torch.device(a.device)
    model, cfg, _ = load_model(a.ckpt, dev)
    d = torch.load(_resolve(a.bank), weights_only=False)
    assert "views" in d, "grouped retrieval needs the galaxy volume-view bank"
    pools = ["mean", "meanstd"] if a.pool == "both" else [a.pool]
    for n in a.n:
        pairs = [(g[0]["pos"], g[1]["pos"]) for g in d["views"][n]
                 if len(g) >= 2 and g[0]["pos"].shape[0] == n
                 and g[1]["pos"].shape[0] == n][: a.galaxies]
        G = len(pairs)
        P0 = torch.stack([p[0] for p in pairs]).to(dev)
        P1 = torch.stack([p[1] for p in pairs]).to(dev)
        bs = max(1, min(256, a.ppb // n))
        for pool in pools:
            z0 = encode_bank(model, P0, bs, pool)
            z1 = encode_bank(model, P1, bs, pool)
            sim = z0 @ z1.T                                   # cosine (normalized)
            gi = torch.arange(G, device=dev)
            top1 = float((sim.argmax(1) == gi).float().mean())
            top1r = float((sim.argmax(0) == gi).float().mean())
            k = int(round(top1 * G))
            print(json.dumps(dict(
                n=n, pool=pool, galaxies=G,
                top1=round(top1, 4), top1_rev=round(top1r, 4),
                chance=round(1.0 / G, 5),
                x_chance=round(top1 * G, 1),
                p=float(f"{binom_p(k, G, 1.0 / G):.2e}"))))


if __name__ == "__main__":
    main()
