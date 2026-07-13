"""
export_e7_bank.py
=================

Export DarkStar laminate subgraphs as an E7 BANK — the exact format the
fractal_autoencoder E7 loader consumes (train_e7.E7Sampler):

    d = torch.load(path)
    d["bank"] : {N (int) -> float32 tensor [num_views, N, 3]}   # positions

E7 reads ONLY d["bank"]; everything else in the dict is ignored by the
sampler, so this exporter ships the physics ground truth alongside, keyed
per N, for the later dark-energy probe / vel-aware phases:

    d["vel"][N]      : [num_views, N, 3]  velocities (km/s)
    d["cls"][N]      : [num_views, N]     hidden coupling class (labels —
                                          supervision/eval only)
    d["props"][N]    : [num_views, N, 6]  observables (PROPS order)
    d["laminate"][N] : [num_views]        which universe each view is from
    d["G"]           : [n_laminates, 5, 5] coupling table per laminate
    d["meta"]        : provenance (law_mode, N grid, seeds, PROPS names)

Views are GRAPH-TRAVERSAL extractions (randomized BFS over FoF + anchor
bridges, laminates.py) — connected subgraphs at exactly N, centered on
their centroid, positions in Mpc (float32 is safe: centered, |x| < 40).

NOTE for training E7 on this bank: E7 normalizes each sample by its own
anchor.scale (per-sample radial scale).  DarkStar's design keeps absolute
extent as a feature — when the physics phase starts, either freeze
anchor.scale to a global constant or feed the scale back as a feature;
flagged in ARCHETYPES.md.

Usage:
    python export_e7_bank.py                        # 6 laminates, fixed law
    python export_e7_bank.py --laminates 64 --views 12 --law-mode random
"""
from __future__ import annotations

import argparse
import os

import numpy as np

from laminates import LaminateBank
from pair_forge import PROPS

DEFAULT_NS = (32, 48, 64, 96, 128, 192, 256)


def export_bank(n_laminates: int = 6, views_per: int = 8,
                ns=DEFAULT_NS, law_mode: str = "fixed",
                out: str = "data_e7/bank_darkstar.pt", seed: int = 0,
                n_laws: int = 8):
    import torch                      # I/O only (torch.save) — no model runs

    bank = LaminateBank(n_laminates=n_laminates, law_mode=law_mode,
                        n_laws=n_laws)
    rng = np.random.default_rng(seed)
    d = {"bank": {}, "vel": {}, "cls": {}, "props": {}, "laminate": {}, "edges": {}}
    for n in ns:
        P, V, C, PR, L, E = [], [], [], [], [], []
        for li in range(n_laminates):
            for _ in range(views_per):
                s = bank.extract(n, laminate=li, rng=rng)
                assert s["n"] == n, f"laminate {li} smaller than N={n}"
                P.append(s["pos"].astype(np.float32))
                V.append(s["vel"].astype(np.float32))
                C.append(s["cls"].astype(np.int64))
                PR.append(s["props"].astype(np.float32))
                L.append(li)
                E.append(torch.from_numpy(s["edges"].astype(np.int64)))
        d["bank"][n] = torch.from_numpy(np.stack(P))
        d["vel"][n] = torch.from_numpy(np.stack(V))
        d["cls"][n] = torch.from_numpy(np.stack(C))
        d["props"][n] = torch.from_numpy(np.stack(PR))
        d["laminate"][n] = torch.from_numpy(np.array(L, dtype=np.int64))
        d["edges"][n] = E                 # induced GT edges per view (variable length; the
                                          # view graph is CONNECTED by construction — BFS tree)
        print(f"  N = {n:>4}: {len(P)} views "
              f"({n_laminates} laminates x {views_per})")
    d["G"] = torch.from_numpy(np.stack(
        [bank.laminate(i)["G"] for i in range(n_laminates)]).astype(
        np.float32))
    d["law_id"] = torch.tensor(
        [bank.laminate(i)["meta"].get("law_id", -1)
         for i in range(n_laminates)], dtype=torch.long)
    d["web_seed"] = torch.tensor(
        [bank.laminate(i)["meta"].get("web_seed",
                                      bank.laminate(i)["meta"]["seed"])
         for i in range(n_laminates)], dtype=torch.long)
    d["meta"] = dict(source="DarkStar laminates", law_mode=law_mode,
                     n_laminates=n_laminates, views_per=views_per,
                     n_laws=n_laws,
                     ns=list(ns), seed=seed, units="Mpc, km/s",
                     props=list(PROPS),
                     extraction="randomized-BFS connected subgraph "
                                "(FoF r_link + anchor bridges)")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    torch.save(d, out)
    mb = os.path.getsize(out) / 1e6
    print(f"wrote {out} ({mb:.1f} MB)")
    return out


def verify(path: str, n_range=(32, 64)):
    """Mimic E7Sampler's exact access pattern (dict reads only)."""
    import torch
    d = torch.load(path, weights_only=False)
    bank = {int(n): P for n, P in d["bank"].items()}
    ns = [n for n in bank if n_range[0] <= n <= n_range[1]]
    assert ns, f"no N in E7 default n_range {n_range}"
    rng = np.random.default_rng(0)
    n = int(ns[rng.integers(len(ns))])
    P = bank[n]
    idx = rng.integers(0, P.shape[0], size=4)
    batch = P[torch.as_tensor(idx, dtype=torch.long)]
    print(f"E7Sampler-style draw ok: pos_pad {tuple(batch.shape)} "
          f"(B=4, N={n}), dtype {batch.dtype}")
    print(f"available N: {sorted(bank)}")
    print(f"ground truth alongside: G {tuple(d['G'].shape)}, "
          f"vel/cls/props/laminate keyed per N")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--laminates", type=int, default=6)
    ap.add_argument("--views", type=int, default=8)
    ap.add_argument("--ns", default=",".join(map(str, DEFAULT_NS)))
    ap.add_argument("--law-mode", default="fixed",
                    choices=["fixed", "random", "grid"])
    ap.add_argument("--n-laws", type=int, default=8)
    ap.add_argument("--out", default="data_e7/bank_darkstar.pt")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    ns = tuple(int(x) for x in args.ns.split(","))
    path = export_bank(args.laminates, args.views, ns, args.law_mode,
                       args.out, args.seed, n_laws=args.n_laws)
    verify(path)
