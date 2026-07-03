"""
knn_analysis.py
===============

Nearest-neighbor / distance analysis of the galaxy catalog, outlier
pruning, and the connectivity radius for the galaxy graph.

Procedure (user-specified):
  1. distribution of distances to the nearest neighbor — expected shape:
     ~0 at d=0, peak at a short distance, falling tail of outliers;
  2. DELETE galaxies whose NN distance exceeds  factor * mean(d_NN)
     (default 1.5x).  Deletion can cascade (removing a galaxy may orphan
     its neighbor), so pruning iterates until stable;
  3. the threshold r_link then defines GRAPH CONNECTIVITY: edge iff
     r_ij < r_link.  This is exactly a friends-of-friends linking length —
     the standard way cosmology defines structures — so the resulting
     graph inherits a physical meaning: connected components are the
     laminate's pieces.

Outputs kept-indices + r_link for downstream graph building.
"""
from __future__ import annotations

from typing import Optional, Tuple

import numpy as np

from pair_forge import DiscretePairLaw, PairCoupledWeb


# ----------------------------------------------------------------------------

def knn_distances(pos: np.ndarray, k: int = 8, chunk: int = 1024
                  ) -> np.ndarray:
    """Distances to the k nearest neighbors (n, k), sorted ascending."""
    n = len(pos)
    k = min(k, n - 1)
    out = np.empty((n, k))
    for s in range(0, n, chunk):
        e = min(n, s + chunk)
        d = np.linalg.norm(pos[s:e, None, :] - pos[None, :, :], axis=-1)
        d[np.arange(e - s), np.arange(s, e)] = np.inf
        part = np.partition(d, k - 1, axis=1)[:, :k]
        out[s:e] = np.sort(part, axis=1)
    return out


def prune_outliers(pos: np.ndarray, factor: float = 1.5,
                   max_iter: int = 20) -> Tuple[np.ndarray, float, list]:
    """Iteratively delete galaxies with d_NN > factor * mean(d_NN).
    The threshold is FROZEN from the first (full-catalog) pass so the
    definition of 'outlier' does not drift as the catalog shrinks.
    Returns (keep mask, r_link, per-iteration removal counts)."""
    keep = np.ones(len(pos), dtype=bool)
    d1 = knn_distances(pos, k=1)[:, 0]
    r_link = factor * float(d1.mean())
    history = []
    for _ in range(max_iter):
        d1 = knn_distances(pos[keep], k=1)[:, 0]
        bad = d1 > r_link
        history.append(int(bad.sum()))
        if not bad.any():
            break
        idx = np.where(keep)[0]
        keep[idx[bad]] = False
    return keep, r_link, history


def graph_components(pos: np.ndarray, r_link: float
                     ) -> Tuple[np.ndarray, np.ndarray]:
    """Union-find over the r_link graph.  Returns (component label per
    galaxy, degree per galaxy)."""
    n = len(pos)
    parent = np.arange(n)

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    deg = np.zeros(n, dtype=int)
    chunk = 1024
    for s in range(0, n, chunk):
        e = min(n, s + chunk)
        d = np.linalg.norm(pos[s:e, None, :] - pos[None, :, :], axis=-1)
        d[np.arange(e - s), np.arange(s, e)] = np.inf
        ii, jj = np.where(d < r_link)
        deg[s:e] = (d < r_link).sum(axis=1)
        for a, b in zip(ii + s, jj):
            ra, rb = find(a), find(b)
            if ra != rb:
                parent[ra] = rb
    labels = np.array([find(a) for a in range(n)])
    _, labels = np.unique(labels, return_inverse=True)
    return labels, deg


def bridge_components(pos: np.ndarray, labels: np.ndarray, r_link: float,
                      block_radius: Optional[float] = None
                      ) -> Tuple[np.ndarray, np.ndarray, dict]:
    """Anchor bridges between disjoint components.

    For every pair of components, the candidate bridge is the edge between
    their mutually nearest galaxies.  The bridge is kept unless its segment
    PASSES THROUGH a third component — i.e. any galaxy of another component
    lies within `block_radius` (default r_link) of the segment; in that
    case connectivity should route through that component instead.

    Returns (bridges (E,2) indices into pos, merged component labels,
    stats dict).  Bridge endpoints are the ANCHOR galaxies."""
    block_radius = block_radius or r_link
    n = len(pos)
    nc = labels.max() + 1
    comps = [np.where(labels == c)[0] for c in range(nc)]

    # candidate bridge per component pair: nearest galaxy pair
    candidates = []
    Dc = np.full((nc, nc), np.inf)
    for a in range(nc):
        for b in range(a + 1, nc):
            ia, ib = comps[a], comps[b]
            d = np.linalg.norm(pos[ia][:, None, :] - pos[ib][None, :, :],
                               axis=-1)
            k = int(d.argmin())
            i, j = ia[k // len(ib)], ib[k % len(ib)]
            candidates.append((d.min(), i, j, a, b))
            Dc[a, b] = Dc[b, a] = d.min()
    candidates.sort()

    # relative-neighborhood criterion on component distances: drop the
    # bridge A-B if some component C offers a shorter two-hop detour
    # (max(d_AC, d_CB) < d_AB).  Long bridges across empty voids die here;
    # connectivity survives (the RNG contains the minimum spanning tree).
    detoured = 0
    kept_candidates = []
    for dist, i, j, a, b in candidates:
        if (np.maximum(Dc[a], Dc[b]) < dist).any():
            detoured += 1
        else:
            kept_candidates.append((dist, i, j, a, b))

    bridges, blocked = [], 0
    for dist, i, j, a, b in kept_candidates:
        p, q = pos[i], pos[j]
        seg = q - p
        L2 = seg @ seg
        others = (labels != a) & (labels != b)
        x = pos[others]
        t = np.clip(((x - p) @ seg) / max(L2, 1e-30), 0.0, 1.0)
        dseg = np.linalg.norm(x - (p + t[:, None] * seg), axis=1)
        if (dseg < block_radius).any():
            blocked += 1
        else:
            bridges.append((i, j))
    bridges = np.asarray(bridges, dtype=int).reshape(-1, 2)

    # merge components across bridges (union-find)
    parent = np.arange(labels.max() + 1)

    def find(c):
        while parent[c] != c:
            parent[c] = parent[parent[c]]
            c = parent[c]
        return c

    for i, j in bridges:
        ra, rb = find(labels[i]), find(labels[j])
        if ra != rb:
            parent[ra] = rb
    merged = np.array([find(c) for c in labels])
    _, merged = np.unique(merged, return_inverse=True)
    stats = dict(n_candidates=len(candidates), n_bridges=len(bridges),
                 n_blocked=blocked, n_detoured=detoured,
                 n_components_after=int(merged.max()) + 1,
                 bridge_lengths=(np.linalg.norm(
                     pos[bridges[:, 0]] - pos[bridges[:, 1]], axis=1)
                     if len(bridges) else np.array([])),
                 anchors=np.unique(bridges.ravel()))
    return bridges, merged, stats


def run_analysis(seed: int = 7, factor: float = 1.5, grid: int = 64
                 ) -> dict:
    law = DiscretePairLaw.example_diff_sq_classes("log_spin", K=5)
    web = PairCoupledWeb(law, seed=seed, grid=grid, kick_frac=0.5)
    cat = web.catalog()
    pos = cat["pos"] - web.base.box / 2

    dk = knn_distances(pos, k=8)
    d1 = dk[:, 0]
    keep, r_link, history = prune_outliers(pos, factor=factor)
    labels, deg = graph_components(pos[keep], r_link)
    sizes = np.bincount(labels)
    bridges, merged, bstats = bridge_components(pos[keep], labels, r_link)
    return dict(web=web, cat=cat, pos=pos, dk=dk, d1=d1, keep=keep,
                r_link=r_link, history=history, labels=labels, deg=deg,
                comp_sizes=np.sort(sizes)[::-1], factor=factor,
                bridges=bridges, merged=merged, bstats=bstats)


def fig_knn(A: dict, out_dir: str = "figs_de") -> str:
    import os
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    d1, dk, keep, r_link = A["d1"], A["dk"], A["keep"], A["r_link"]
    pos, labels, deg = A["pos"], A["labels"], A["deg"]
    fig = make_subplots(
        rows=2, cols=2,
        specs=[[{"type": "xy"}, {"type": "xy"}],
               [{"type": "scene"}, {"type": "xy"}]],
        subplot_titles=(
            "nearest-neighbor distance distribution",
            "mean distance to k-th neighbor",
            "components (colored) + anchor bridges (black) + pruned "
            "(grey x)",
            f"node degree at r_link = {r_link:.2f} Mpc"))

    fig.add_trace(go.Histogram(x=d1, nbinsx=70, showlegend=False,
                               marker_color="#3b4cc0"), 1, 1)
    for x, txt, col in ((d1.mean(), f"mean = {d1.mean():.2f}", "#111"),
                        (r_link, f"cutoff {A['factor']}x = {r_link:.2f}",
                         "#c0392b")):
        fig.add_vline(x=x, line=dict(color=col, dash="dash"), row=1, col=1,
                      annotation_text=txt, annotation_font_size=10)

    ks = np.arange(1, dk.shape[1] + 1)
    fig.add_trace(go.Scatter(x=ks, y=dk.mean(0), mode="lines+markers",
                             showlegend=False,
                             line=dict(color="#1f9e89", width=2)), 1, 2)

    # 3D: top components in discrete colors, rest of kept in light blue,
    # pruned as grey x
    pal = ["#c0392b", "#e67e22", "#f1c40f", "#1f9e89", "#3b4cc0",
           "#af7ac5", "#21618c", "#9a7d0a"]
    kept_pos = pos[keep]
    order = np.argsort(-np.bincount(labels))
    top = order[:8]
    rest = ~np.isin(labels, top)
    fig.add_trace(go.Scatter3d(
        x=pos[~keep, 0], y=pos[~keep, 1], z=pos[~keep, 2],
        mode="markers", name="pruned (isolated)",
        marker=dict(size=2, color="#bbbbbb", symbol="x", opacity=0.5)),
        2, 1)
    fig.add_trace(go.Scatter3d(
        x=kept_pos[rest, 0], y=kept_pos[rest, 1], z=kept_pos[rest, 2],
        mode="markers", name="small components",
        marker=dict(size=1.8, color="#9db8d2", opacity=0.5)), 2, 1)
    for ci, lab in enumerate(top):
        m = labels == lab
        fig.add_trace(go.Scatter3d(
            x=kept_pos[m, 0], y=kept_pos[m, 1], z=kept_pos[m, 2],
            mode="markers", name=f"component {ci + 1} (n={m.sum()})",
            marker=dict(size=2.2, color=pal[ci], opacity=0.9)), 2, 1)

    # anchor bridges: one line trace (None-separated), anchors highlighted
    bridges = A["bridges"]
    if len(bridges):
        bx, by, bz = [], [], []
        for i, j in bridges:
            bx += [kept_pos[i, 0], kept_pos[j, 0], None]
            by += [kept_pos[i, 1], kept_pos[j, 1], None]
            bz += [kept_pos[i, 2], kept_pos[j, 2], None]
        fig.add_trace(go.Scatter3d(
            x=bx, y=by, z=bz, mode="lines",
            name=f"anchor bridges ({len(bridges)})",
            line=dict(color="#111111", width=2), opacity=0.55), 2, 1)
        anc = A["bstats"]["anchors"]
        fig.add_trace(go.Scatter3d(
            x=kept_pos[anc, 0], y=kept_pos[anc, 1], z=kept_pos[anc, 2],
            mode="markers", name=f"anchor galaxies ({len(anc)})",
            marker=dict(size=3.5, color="#111111", symbol="diamond")),
            2, 1)

    fig.add_trace(go.Histogram(x=deg, nbinsx=40, showlegend=False,
                               marker_color="#e67e22"), 2, 2)

    fig.update_xaxes(title="d_NN [Mpc]", row=1, col=1)
    fig.update_xaxes(title="k", row=1, col=2)
    fig.update_yaxes(title="mean d_k [Mpc]", row=1, col=2)
    fig.update_xaxes(title="degree", row=2, col=2)
    fig.update_layout(
        template="plotly_white", height=950, width=1250,
        title=f"kNN analysis -> outlier pruning -> graph connectivity. "
              f"r_link = {A['factor']} x mean(d_NN) = {r_link:.2f} Mpc; "
              f"kept {int(keep.sum())}/{len(keep)}; the r_link graph is a "
              f"friends-of-friends clustering: components = pieces of the "
              f"laminate.",
        legend=dict(font=dict(size=9)))
    path = os.path.join(out_dir, "knn_analysis.html")
    fig.write_html(path, include_plotlyjs="cdn")
    print(f"wrote {path}")
    return path


if __name__ == "__main__":
    A = run_analysis()
    d1, keep, r_link = A["d1"], A["keep"], A["r_link"]
    print(f"catalog: {len(d1)} galaxies")
    print(f"NN distance: mean = {d1.mean():.2f} Mpc, "
          f"median = {np.median(d1):.2f}, mode(hist peak) = "
          f"{(lambda h, e: 0.5 * (e[h.argmax()] + e[h.argmax() + 1]))(*np.histogram(d1, bins=60)):.2f}, "
          f"max = {d1.max():.2f}")
    for k in (2, 4, 8):
        print(f"  mean distance to neighbor #{k} = "
              f"{A['dk'][:, k - 1].mean():.2f} Mpc")
    print(f"threshold r_link = {A['factor']} x mean = {r_link:.2f} Mpc")
    print(f"pruning iterations (removed per pass): {A['history']} "
          f"-> kept {keep.sum()} / {len(keep)} "
          f"({100 * keep.mean():.1f}%)")
    deg, sizes = A["deg"], A["comp_sizes"]
    print(f"graph at r_link: mean degree = {deg.mean():.1f}, "
          f"isolated nodes = {(deg == 0).sum()}")
    print(f"components: {len(sizes)}; largest = {sizes[0]} "
          f"({100 * sizes[0] / keep.sum():.1f}% of kept galaxies); "
          f"next: {[int(s) for s in sizes[1:6]]}")
    b = A["bstats"]
    bl = b["bridge_lengths"]
    print(f"anchor bridges: {b['n_bridges']} kept of "
          f"{b['n_candidates']} candidate component pairs "
          f"({b['n_detoured']} dropped for a shorter 2-hop detour, "
          f"{b['n_blocked']} blocked by a 3rd component)")
    print(f"  bridge length: median = {np.median(bl):.2f} Mpc, "
          f"max = {bl.max():.2f}; anchor galaxies = {len(b['anchors'])}")
    print(f"  components after bridging: {b['n_components_after']}")
    fig_knn(A)
