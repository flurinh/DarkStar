"""Preflight (ARCHITECTURE.md T3): NN spacing + encoder neighbor degree vs cutoff, per bank N.

The encoder's radius graph is `dist < cfg.cutoff` in RAW bank units (equivariant_encoder._edges);
a cutoff below the NN spacing kills every local feature (deg=0), one far above it saturates
(deg≈N). Run this on a freshly exported bank BEFORE training and pass the recommended value
as `--cutoff` to train_e7.

  python -m e7.preflight_degree --bank data/bank_e7big.pt
"""
from __future__ import annotations
import argparse

import torch

from .train_e7 import _resolve


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--bank", default="data/bank_e7big.pt")
    ap.add_argument("--views", type=int, default=512)           # subsample per N (cost bound)
    ap.add_argument("--cutoffs", default="1.0,2.0,3.23,4.3,5.0,6.5")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args(argv)

    d = torch.load(_resolve(a.bank), weights_only=False)
    cands = [float(c) for c in a.cutoffs.split(",")]
    meds = []
    rows = []
    for n in sorted(int(k) for k in d["bank"]):
        P = d["bank"][n][: a.views].to(a.device).float()        # [V,N,3]
        D = torch.cdist(P, P) + torch.eye(n, device=a.device) * 1e9
        nn_d = D.min(-1).values                                  # [V,N]
        med = float(nn_d.median())
        meds.append(med)
        print(f"N={n:4d}  NN dist [Mpc]: median={med:5.2f}  mean={float(nn_d.mean()):5.2f}  "
              f"p90={float(nn_d.quantile(0.9)):5.2f}")
        for c in cands:
            deg = (D < c).float().sum(-1)                        # [V,N]
            rows.append((n, c, float(deg.median()), float((deg == 0).float().mean())))
            print(f"         cutoff={c:5.2f}: deg median={rows[-1][2]:6.1f} "
                  f"mean={float(deg.mean()):6.1f}  isolated={100 * rows[-1][3]:5.1f}%  "
                  f"saturated(deg>N/2)={100 * float((deg > n / 2).float().mean()):5.1f}%")

    # selection: smallest candidate that leaves <2% isolated at EVERY N and keeps the
    # median degree below N/2 for N>=32 (small-N subgraphs are allowed to be dense).
    ok = []
    for c in sorted(cands):
        good = all(iso < 0.02 for (n, cc, md, iso) in rows if cc == c) and \
               all(md <= n / 2 for (n, cc, md, iso) in rows if cc == c and n >= 32) and \
               all(md >= 2 for (n, cc, md, iso) in rows if cc == c)
        if good:
            ok.append(c)
    pooled = sum(meds) / len(meds)
    print(f"\npooled median NN = {pooled:.2f} Mpc  ->  2x rule = {2 * pooled:.2f}")
    if ok:
        print(f"RECOMMENDED cutoff = {ok[0]}  (candidates passing at all N: {ok})")
    else:
        print(f"NO candidate passed at all N - inspect the table; 2x pooled NN = {2 * pooled:.2f}")


if __name__ == "__main__":
    main()
