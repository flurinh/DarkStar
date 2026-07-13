"""
laminates.py
============

A BANK of laminates (universes) + on-the-fly connected-subgraph extraction
at any N — the data layer for the slot autoencoder.

  * Each laminate = one seed: LCDM web -> fixed galaxy catalog (properties,
    hidden classes, pair-law kick) -> pruned FoF graph at r_link plus
    anchor bridges (knn_analysis rules) -> ONE connected web.
    Cached to data_laminates/lam_XXXX.npz; build 1000 with
    `python laminates.py --build 1000` (they build lazily on first use
    too).
  * law_mode "fixed"  : every laminate carries the same example law
    (spin classes, 1/2(z1-z2)^2 table) — geometry-only AE pretraining.
    law_mode "random" : a fresh DiscretePairLaw table per laminate — the
    population for the later physics probe (predict G from latents).
    The law's table + hidden description are stored per laminate.
  * extract(n): GRAPH TRAVERSAL, not a ball — randomized BFS over the
    (FoF + bridge) edges from a random start node until exactly n nodes
    are collected, then the induced subgraph.  Because the bridged web is
    connected, any n in [1, n_kept] is reachable; small n hugs one
    structure, large n spans bridges.  Positions are re-centered on the
    subgraph centroid (absolute scale in Mpc is kept — extent is a
    feature).

Sample dict: pos (n,3) Mpc, vel (n,3) km/s, props (n,P), cls (n,) hidden
coupling class (supervision only — do not feed to the encoder), edges
(E,2) local indices, edge_type (E,) 0=FoF 1=bridge, plus law/laminate ids.
"""
from __future__ import annotations

import argparse
import json
import os
from typing import Dict, List, Optional

import numpy as np

from pair_forge import DiscretePairLaw, PairCoupledWeb, PROPS
from knn_analysis import prune_outliers, graph_components, bridge_components

BANK_DIR = "data_laminates"


# ----------------------------------------------------------------------------
# building one laminate
# ----------------------------------------------------------------------------

def edges_within(pos: np.ndarray, r_link: float, chunk: int = 1024
                 ) -> np.ndarray:
    """Undirected unique edges (i<j) with r_ij < r_link."""
    n = len(pos)
    out = []
    for s in range(0, n, chunk):
        e = min(n, s + chunk)
        d = np.linalg.norm(pos[s:e, None, :] - pos[None, :, :], axis=-1)
        ii, jj = np.where(d < r_link)
        ii = ii + s
        m = ii < jj
        out.append(np.stack([ii[m], jj[m]], axis=1))
    return np.concatenate(out, axis=0)


def build_laminate(seed: int, law_mode: str = "fixed", grid: int = 48,
                   n_gal: int = 3200, factor: float = 1.5,
                   law_seed: Optional[int] = None) -> dict:
    if law_mode == "fixed":
        law = DiscretePairLaw.example_diff_sq_classes("log_spin", K=5)
    else:
        rng = np.random.default_rng(np.random.SeedSequence(
            entropy=seed if law_seed is None else law_seed,
            spawn_key=(31337,)))
        law = DiscretePairLaw.random_discrete(rng, K=5)
    web = PairCoupledWeb(law, seed=seed, grid=grid, kick_frac=0.5)
    cat = web.catalog(n_gal=n_gal)
    pos = cat["pos"] - web.base.box / 2

    keep, r_link, _ = prune_outliers(pos, factor=factor)
    kpos = pos[keep]
    labels, _ = graph_components(kpos, r_link)
    bridges, merged, bstats = bridge_components(kpos, labels, r_link)
    fof = edges_within(kpos, r_link)
    edges = np.concatenate([fof, bridges], axis=0)
    etype = np.concatenate([np.zeros(len(fof), np.int64),
                            np.ones(len(bridges), np.int64)])

    props = np.stack([cat["props"][p][keep] for p in PROPS], axis=1)
    meta = dict(seed=seed, law_mode=law_mode,
                law_seed=(seed if law_seed is None else law_seed),
                r_link=float(r_link),
                n_kept=int(keep.sum()), law=law.meta())
    return dict(pos=kpos, vel=cat["vel"][keep],
                props=props.astype(np.float32),
                cls=law.classes_of(cat["H"][keep]),
                edges=edges, edge_type=etype,
                G=np.asarray(law.G), meta=meta)


# ----------------------------------------------------------------------------
# the bank (disk-cached, lazy)
# ----------------------------------------------------------------------------

class LaminateBank:
    """law_mode:
      "fixed"  — every laminate carries the example law (geometry pretraining)
      "random" — one fresh law per laminate (CONFOUNDS law with realization —
                 fine for variety, useless for disentanglement)
      "grid"   — seeds x laws factorial: laminate i = (web_seed i // n_laws,
                 law i % n_laws).  Same law across seeds isolates the law
                 from cosmic variance; same seed across laws = matched ICs.
                 THE structure for disentangling function distributions
                 from the latents."""

    def __init__(self, n_laminates: int = 64, law_mode: str = "fixed",
                 root: str = BANK_DIR, grid: int = 48, n_laws: int = 8):
        self.n = n_laminates
        self.law_mode = law_mode
        self.n_laws = n_laws
        self.grid = grid
        sub = f"grid_L{n_laws}" if law_mode == "grid" else law_mode
        self.root = os.path.join(root, sub)
        os.makedirs(self.root, exist_ok=True)
        self._mem: Dict[int, dict] = {}

    def _path(self, i: int) -> str:
        return os.path.join(self.root, f"lam_{i:04d}.npz")

    def laminate(self, i: int) -> dict:
        i = i % self.n
        if i in self._mem:
            return self._mem[i]
        p = self._path(i)
        if os.path.exists(p):
            z = np.load(p, allow_pickle=False)
            lam = {k: z[k] for k in
                   ("pos", "vel", "props", "cls", "edges", "edge_type", "G")}
            lam["meta"] = json.loads(str(z["meta_json"]))
        elif self.law_mode == "grid":
            lam = build_laminate(seed=1000 + i // self.n_laws,
                                 law_mode="random", grid=self.grid,
                                 law_seed=5000 + i % self.n_laws)
            lam["meta"]["law_id"] = i % self.n_laws
            lam["meta"]["web_seed"] = 1000 + i // self.n_laws
            np.savez_compressed(
                p, **{k: lam[k] for k in
                      ("pos", "vel", "props", "cls", "edges", "edge_type",
                       "G")},
                meta_json=json.dumps(lam["meta"]))
        else:
            lam = build_laminate(seed=1000 + i, law_mode=self.law_mode,
                                 grid=self.grid)
            np.savez_compressed(
                p, **{k: lam[k] for k in
                      ("pos", "vel", "props", "cls", "edges", "edge_type",
                       "G")},
                meta_json=json.dumps(lam["meta"]))
        # adjacency list once per laminate (for BFS extraction)
        n = len(lam["pos"])
        adj: List[List[int]] = [[] for _ in range(n)]
        for (a, b) in lam["edges"]:
            adj[a].append(int(b))
            adj[b].append(int(a))
        lam["adj"] = adj
        self._mem[i] = lam
        return lam

    # ------------------------------------------------------------------
    def extract(self, n: int, laminate: Optional[int] = None,
                rng: Optional[np.random.Generator] = None) -> dict:
        """Randomized-BFS connected subgraph of exactly n nodes, with its
        induced edges, from a random (or given) laminate."""
        rng = rng or np.random.default_rng()
        li = int(rng.integers(self.n)) if laminate is None else laminate
        lam = self.laminate(li)
        N = len(lam["pos"])
        n = int(min(n, N))

        # retry fresh starts: a random seed node can land in a tiny orphan component
        # (bridging misses exist — e.g. laminate 847: sizes [2488, 3]) and stall the BFS
        order = []
        for _attempt in range(32):
            start = int(rng.integers(N))
            visited = np.zeros(N, dtype=bool)
            visited[start] = True
            order = [start]
            frontier = list(lam["adj"][start])
            while len(order) < n and frontier:
                k = int(rng.integers(len(frontier)))        # randomized BFS
                frontier[k], frontier[-1] = frontier[-1], frontier[k]
                v = frontier.pop()
                if visited[v]:
                    continue
                visited[v] = True
                order.append(v)
                frontier.extend(u for u in lam["adj"][v] if not visited[u])
            if len(order) >= n:
                break
        sel = np.array(order[:n])

        local = np.full(N, -1, np.int64)
        local[sel] = np.arange(len(sel))
        e = lam["edges"]
        m = (local[e[:, 0]] >= 0) & (local[e[:, 1]] >= 0)
        edges = local[e[m]]
        pos = lam["pos"][sel]
        return dict(pos=pos - pos.mean(0), vel=lam["vel"][sel],
                    props=lam["props"][sel], cls=lam["cls"][sel],
                    edges=edges, edge_type=lam["edge_type"][m],
                    laminate=li, G=lam["G"], n=len(sel))


# ----------------------------------------------------------------------------
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--build", type=int, default=6,
                    help="number of laminates to (lazily) build")
    ap.add_argument("--law-mode", default="fixed",
                    choices=["fixed", "random"])
    args = ap.parse_args()

    bank = LaminateBank(n_laminates=args.build, law_mode=args.law_mode)
    for i in range(args.build):
        lam = bank.laminate(i)
        print(f"laminate {i:04d}: n = {len(lam['pos'])}, "
              f"edges = {len(lam['edges'])} "
              f"(bridges = {int((lam['edge_type'] == 1).sum())}), "
              f"r_link = {lam['meta']['r_link']:.2f} Mpc")

    rng = np.random.default_rng(0)
    print("\nextraction check (connected subgraphs at any N):")
    for n in (1, 16, 60, 240, 1000, 3200):
        s = bank.extract(n, laminate=0, rng=rng)
        span = np.linalg.norm(s["pos"], axis=1).max() if s["n"] > 1 else 0
        print(f"  N = {n:>5} -> got {s['n']:>5} nodes, "
              f"{len(s['edges']):>6} edges, extent = {span:6.1f} Mpc")
