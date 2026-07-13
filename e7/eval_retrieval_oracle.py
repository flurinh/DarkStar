"""Model-free retrieval oracle: how much same-laminate identity does raw view geometry
carry, independent of any learned model?

Descriptor per view: L2-normalized histogram of all pairwise distances (translation/
rotation/permutation invariant — the same invariance class the encoder must respect),
optionally ⊕ a radial mass profile about the view centroid. Same cosine top-1 protocol
as e7.eval_retrieval. If the oracle is far below the learned model's bar at some N, the
bar exceeds the information the views carry at that N; if far above the model, the model
has headroom.

  python -m e7.eval_retrieval_oracle --bank data/bank_eval_views.pt --n 64 512
"""
from __future__ import annotations
import argparse
import json

import torch

from .eval_retrieval import binom_p
from .train_e7 import _resolve


@torch.no_grad()
def descriptor(P: torch.Tensor, bins: int, rmax: float) -> torch.Tensor:
    """[V,N,3] centered views → [V, bins+bins//2] pairdist-hist ⊕ radial profile."""
    V, N, _ = P.shape
    D = torch.cdist(P, P)                                        # [V,N,N]
    iu = torch.triu_indices(N, N, offset=1, device=P.device)
    d = D[:, iu[0], iu[1]]                                       # [V, N(N-1)/2]
    edges = torch.linspace(0, rmax, bins + 1, device=P.device)
    h = torch.stack([((d >= edges[i]) & (d < edges[i + 1])).float().mean(-1)
                     for i in range(bins)], dim=-1)              # [V,bins]
    r = P.norm(dim=-1)                                           # [V,N] radius about centroid
    redges = torch.linspace(0, rmax / 2, bins // 2 + 1, device=P.device)
    hr = torch.stack([((r >= redges[i]) & (r < redges[i + 1])).float().mean(-1)
                      for i in range(bins // 2)], dim=-1)        # [V,bins/2]
    z = torch.cat([h, hr], dim=-1)
    return torch.nn.functional.normalize(z, dim=-1)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--bank", default="data/bank_eval_views.pt")
    ap.add_argument("--n", type=int, nargs="+", default=[64, 512])
    ap.add_argument("--bins", type=int, default=48)
    ap.add_argument("--rmax", type=float, default=40.0)          # Mpc; views span ~tens of Mpc
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args(argv)
    dev = torch.device(a.device)
    d = torch.load(_resolve(a.bank), weights_only=False)

    for n in a.n:
        P = d["bank"][n].to(dev)
        lab = d["laminate"][n].to(dev)
        V = P.shape[0]
        Z = descriptor(P, a.bins, a.rmax)
        S = Z @ Z.T
        S.fill_diagonal_(-2.0)
        k5 = S.topk(5, dim=1).indices
        same = lab[k5] == lab.unsqueeze(1)
        top1 = float(same[:, 0].float().mean())
        top5 = float(same.any(dim=1).float().mean())
        counts = torch.bincount(lab)
        chance = float(((counts[lab] - 1).float() / (V - 1)).mean())
        p = binom_p(int(round(top1 * V)), V, chance)
        print(json.dumps({"n": n, "oracle": "pairdist+radial", "views": V,
                          "chance": round(chance, 5), "top1": round(top1, 4),
                          "top5": round(top5, 4), "p_value": p}))


if __name__ == "__main__":
    main()
