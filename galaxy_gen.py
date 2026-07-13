"""Synthetic galaxy generator — the decomposition-GT dataset (2026-07-08 design).

Purpose: galaxies have a richer *typed* structure vocabulary than laminates
(bulge 0D, arms 1D curves, disk 2D, halo 3D), so every star carries its
COMPONENT LABEL — the ground-truth decomposition that the per-level N_j/PCA_j
heads and the standalone fitter are validated against (mock-catalog ladder:
"for a KNOWN decomposition, the model recovered it").

Contract (user spec):
  * >= 10k galaxies, heavy morphological variation. Each galaxy is a FIXED
    realization of 1k-10k stars (params + star_seed); views at any N are
    VOLUME samples of it (user spec v2): pick a random star as center, take
    the M(N) nearest stars (the volume), thin to N. M(N) = max(N,
    S*(N/512)^2) -> N=8 is a small local stellar neighborhood (no thinning),
    N>=512 is the FULL galaxy (thinned S->N). N is a scale dial; all views of
    a galaxy are windows onto the SAME stars (literal cross-view identity).
  * every stellar object has a mass; one central black hole per galaxy, the
    clearly-heaviest node (bh_frac of total mass — set to dominate tracers
    without becoming a graph hub; tracer stars carry M_gal/N each, so a
    literal M_BH/M_gal ~ 1e-3 would make the BH *lighter* than one tracer).
  * edges are DISTANCE-based (user decision 2026-07-08, superseding the
    force-graph draft): gravitational interactions are the LEARNING TARGET —
    baking F = m_i m_j/d^2 into the topology leaks the physics and turns heavy
    nodes into hubs; force relationships must emerge via multi-hop message
    passing on the geometric graph. Union-symmetrized kNN by distance, sparse.
  * 1 galaxy = 1 connected graph: keep the giant component, drop isolated
    nodes and satellite subgraphs.
  * any region is sampled from anywhere: volume views (primary) or the BFS
    walk sampler on the edges (kept as a graph-native alternative).

Units: positions kpc (galaxy frame: disk in xy; each view applies a random
SO(3) rotation). Masses: absolute, Sigma m = M_scale with M_scale log-uniform
over 3 dex — galaxies genuinely differ in total mass (absolute-mass doctrine).
"""
from __future__ import annotations

import numpy as np
import torch

# component labels (int8); sub (int16) = arm/cluster/clump index, -1 otherwise
COMP_BH, COMP_BULGE, COMP_DISK, COMP_ARM, COMP_BAR, COMP_HALO, COMP_GC, COMP_CLUMP = range(8)
COMP_NAMES = ("bh", "bulge", "disk", "arm", "bar", "halo", "gc", "clump")
TYPES = ("E", "S0", "S", "SB", "Irr")
TYPE_P = (0.20, 0.10, 0.35, 0.25, 0.10)


# ── parameter sampling (the 10k-galaxy variation lives here) ──────────────────
def sample_params(rng: np.random.Generator) -> dict:
    gtype = str(rng.choice(TYPES, p=TYPE_P))
    p = {
        "type": gtype,
        "mass_scale": float(10.0 ** rng.uniform(0.0, 3.0)),        # 3-dex absolute spread
        # 3.2-10% of total in the BH. Floor raised from 2% (audit): BH-heaviest
        # + exact mass conservation is only jointly feasible for
        # n > 1 + 1.05(1-bh)/bh — bh >= 0.0316 covers every n >= 34
        "bh_frac": float(10.0 ** rng.uniform(-1.5, -1.0)),
        "n_stars": int(rng.integers(1000, 10001)),                 # FULL population size
        "star_seed": int(rng.integers(2**62)),                     # fixes the realization
        "r_d": float(10.0 ** rng.uniform(0.3, 0.9)),               # disk scale 2-8 kpc
        "r_bulge": 0.0, "q_bulge_y": 1.0, "q_bulge_z": 1.0,
        "halo_a": 0.0, "n_arms": 0, "pitch": 0.0, "arm_width": 0.0,
        "arm_frac": 0.0, "bar_len": 0.0, "bar_axis": 0.0,
        "n_gc": int(rng.integers(3, 16)), "gc_sigma": float(rng.uniform(0.05, 0.18)),
        "n_clumps": 0,
    }
    p["z0"] = float(rng.uniform(0.10, 0.25)) * p["r_d"]
    p["halo_a"] = float(rng.uniform(2.0, 4.0)) * p["r_d"]
    if gtype == "E":
        p["r_bulge"] = float(10.0 ** rng.uniform(0.0, 0.7))        # 1-5 kpc
        p["q_bulge_y"] = float(rng.uniform(0.6, 1.0))              # triaxial
        p["q_bulge_z"] = float(rng.uniform(0.5, 0.9))
        fr = {"bulge": 0.80, "halo": 0.17, "gc": 0.03}
    elif gtype == "S0":
        p["r_bulge"] = float(rng.uniform(0.20, 0.45)) * p["r_d"]
        fr = {"bulge": 0.45, "disk": 0.45, "halo": 0.07, "gc": 0.03}
    elif gtype in ("S", "SB"):
        p["r_bulge"] = float(rng.uniform(0.12, 0.35)) * p["r_d"]
        p["n_arms"] = int(rng.choice([1, 2, 2, 2, 3, 4, 5],
                                     p=[.08, .30, .22, .15, .13, .07, .05]))
        p["pitch"] = float(np.deg2rad(rng.uniform(6.0, 38.0)))     # log-spiral pitch angle
        p["arm_width"] = float(rng.uniform(0.10, 0.30))            # azimuthal σ (rad)
        p["arm_frac"] = float(rng.uniform(0.25, 0.55))             # of the disk mass
        bulge = float(rng.uniform(0.08, 0.30))
        bar = 0.0
        if gtype == "SB":
            bar = float(rng.uniform(0.10, 0.20))
            p["bar_len"] = float(rng.uniform(0.8, 1.8)) * p["r_d"]
            p["bar_axis"] = float(rng.uniform(0.25, 0.45))         # b/a of the bar
        disk = 1.0 - bulge - bar - 0.07 - 0.03
        fr = {"bulge": bulge, "disk": disk, "bar": bar, "halo": 0.07, "gc": 0.03}
    else:  # Irr
        p["n_clumps"] = int(rng.integers(2, 6))
        fr = {"clump": 0.70, "disk": 0.27, "gc": 0.03}
    p["fractions"] = {k: v for k, v in fr.items() if v > 0}
    # per-galaxy substructure geometry drawn ONCE (stable across views/N):
    sub_rng = np.random.default_rng(rng.integers(2**63))
    p["arm_phases"] = [float(sub_rng.uniform(0, 2 * np.pi)) for _ in range(p["n_arms"])]
    p["gc_centers"] = _halo_positions(sub_rng, p, p["n_gc"]).tolist()
    p["clump_centers"] = (sub_rng.normal(0, 1.5 * p["r_d"], (p["n_clumps"], 3))
                          * np.array([1.0, 1.0, 0.4])).tolist()
    p["clump_sigmas"] = [float(sub_rng.uniform(0.3, 0.8) * p["r_d"])
                         for _ in range(p["n_clumps"])]
    return p


# ── component samplers (positions in the galaxy frame) ────────────────────────
def _hernquist_r(rng, n, a, r_cap_mult=8.0):
    """Hernquist inverse CDF: M(<r)/M = r^2/(r+a)^2 -> r = a*sqrt(u)/(1-sqrt(u))."""
    u_max = (r_cap_mult / (r_cap_mult + 1.0)) ** 2
    u = np.sqrt(rng.uniform(0.0, u_max, n))
    return a * u / (1.0 - u)


def _iso_dirs(rng, n):
    v = rng.normal(size=(n, 3))
    return v / np.linalg.norm(v, axis=1, keepdims=True).clip(1e-12)


def _halo_positions(rng, p, n):
    r = _hernquist_r(rng, n, p["halo_a"])
    x = _iso_dirs(rng, n) * r[:, None]
    x[:, 2] *= 0.8
    return x


def _disk_rz(rng, p, n):
    r = -p["r_d"] * np.log(rng.uniform(1e-12, 1, n) * rng.uniform(1e-12, 1, n))  # Gamma(2)
    z = p["z0"] * np.arctanh(rng.uniform(-1 + 1e-9, 1 - 1e-9, n))                # sech^2
    return r, z


def sample_stars(p: dict, n: int, seed: int):
    """n stellar objects (index 0 = the BH at the origin) in the galaxy frame.
    Returns pos [n,3] kpc, mass [n], comp [n] int8, sub [n] int16."""
    rng = np.random.default_rng(seed)
    names = list(p["fractions"].keys())
    w = np.array([p["fractions"][k] for k in names], dtype=np.float64)
    counts = rng.multinomial(n - 1, w / w.sum())
    pos, comp, sub = [np.zeros((1, 3))], [np.array([COMP_BH], np.int8)], [np.array([-1], np.int16)]
    for name, c in zip(names, counts):
        if c == 0:
            continue
        s = np.full(c, -1, np.int16)
        if name == "bulge":
            r = _hernquist_r(rng, c, max(p["r_bulge"], 1e-3))
            x = _iso_dirs(rng, c) * r[:, None]
            x[:, 1] *= p["q_bulge_y"]; x[:, 2] *= p["q_bulge_z"]
            k = COMP_BULGE
        elif name == "disk":
            n_arm = int(round(c * p["arm_frac"])) if p["n_arms"] > 0 else 0
            r, z = _disk_rz(rng, p, c)
            phi = rng.uniform(0, 2 * np.pi, c)
            if n_arm > 0:   # arm stars: azimuth locked to a log-spiral ridge.
                # radius drawn TRUNCATED to r >= r_in (audit fix: clipping the
                # ridge radius while keeping the true position put ~5% of arm
                # stars on a straight radial spoke instead of the spiral)
                ai = rng.integers(0, p["n_arms"], n_arm)
                r_in = 0.35 * p["r_d"]
                ra = r[:n_arm]
                for _ in range(8):
                    bad = ra < r_in
                    if not bad.any():
                        break
                    nb = int(bad.sum())
                    ra[bad] = -p["r_d"] * np.log(rng.uniform(1e-12, 1, nb)
                                                 * rng.uniform(1e-12, 1, nb))
                ra = np.clip(ra, r_in, None)
                r[:n_arm] = ra
                ridge = (np.array(p["arm_phases"])[ai]
                         + np.log(ra / r_in) / np.tan(p["pitch"]))
                phi[:n_arm] = ridge + rng.normal(0, p["arm_width"], n_arm)
            x = np.stack([r * np.cos(phi), r * np.sin(phi), z], 1)
            k = np.full(c, COMP_DISK, np.int8)
            k[:n_arm] = COMP_ARM
            s[:n_arm] = ai.astype(np.int16) if n_arm > 0 else s[:n_arm]
            pos.append(x); comp.append(k); sub.append(s)
            continue
        elif name == "bar":
            L = p["bar_len"]
            x = rng.normal(0, 1, (c, 3)) * np.array([L, p["bar_axis"] * L, p["z0"]])
            x = np.clip(x, -2.2 * L, 2.2 * L)
            k = COMP_BAR
        elif name == "halo":
            x = _halo_positions(rng, p, c)
            k = COMP_HALO
        elif name == "gc":
            # realized cluster count adapts to the star budget (audit fix: at
            # bank n the 3% gc share is ~4-15 stars — spreading them over up to
            # 15 declared clusters made most GT 'clusters' empty or singletons;
            # consumers derive the realized set from labels, so populate the
            # first m_real declared centers with >=~3 members each instead)
            m_real = int(min(p["n_gc"], max(1, c // 3)))
            gi = rng.integers(0, m_real, c)
            x = np.asarray(p["gc_centers"])[gi] + rng.normal(0, p["gc_sigma"], (c, 3))
            k = COMP_GC
            s = gi.astype(np.int16)
        else:  # clump (Irr)
            ci = rng.integers(0, p["n_clumps"], c)
            sig = np.asarray(p["clump_sigmas"])[ci][:, None]
            x = np.asarray(p["clump_centers"])[ci] + rng.normal(0, 1, (c, 3)) * sig
            k = COMP_CLUMP
            s = ci.astype(np.int16)
        pos.append(x); comp.append(np.full(c, k, np.int8)); sub.append(s)
    pos = np.concatenate(pos); comp = np.concatenate(comp); sub = np.concatenate(sub)
    # masses: Pareto tracers + BH at bh_frac*M. TWO exact contracts (audit fix —
    # the old clip-renormalize loop lost up to 22% of mass one-sidedly at small
    # n, biasing total mass by sample size):
    #   (1) Sigma m == mass_scale EXACTLY (absolute-mass doctrine);
    #   (2) the BH is the single heaviest object.
    # Water-filling projection: clipped tracers sit AT the cap, the un-clipped
    # rescale to the remaining budget — total is exact by construction. The cap
    # max(0.6 m_bh, 1.05 budget/(n-1)) stays < m_bh for all n > 1+1.05(1-bh)/bh
    # (n >= 34 at the bh_frac floor), so both contracts hold jointly.
    w = (1.0 - rng.uniform(0, 1, n - 1)) ** (-1.0 / 1.6)
    w = np.clip(w, None, 50.0)
    m_bh = p["bh_frac"] * p["mass_scale"]
    budget = p["mass_scale"] - m_bh
    cap = max(0.6 * m_bh, 1.05 * budget / max(n - 1, 1))
    free = np.ones(n - 1, dtype=bool)
    tr = np.full(n - 1, cap)
    for _ in range(n):
        scale = (budget - cap * (~free).sum()) / w[free].sum()
        newly = free & (w * scale >= cap)
        if not newly.any():
            tr[free] = w[free] * scale
            break
        free &= ~newly
        if not free.any():                       # cap binds everywhere: uniform
            tr[:] = budget / max(n - 1, 1)
            break
    m = np.concatenate([[m_bh], tr])
    return pos, m, comp, sub


# ── physics edges + connectivity ───────────────────────────────────────────────
def distance_edges(pos: torch.Tensor, k: int = 8):
    """Sparse geometric graph: union-symmetrized kNN by DISTANCE (exact-euclid
    cdist). Deliberately NOT force-weighted — forces are what the model must
    LEARN; the graph only encodes geometric adjacency, and large-scale
    interactions are captured through the multi-hop network. Returns edges
    [2,E] (i<j, unique) + the pair distance per edge."""
    n = pos.shape[0]
    d = torch.cdist(pos, pos, compute_mode="donot_use_mm_for_euclid_dist")
    d.fill_diagonal_(torch.inf)
    idx = d.topk(min(k, n - 1), dim=1, largest=False).indices        # [n,k] NNs
    src = torch.arange(n).unsqueeze(1).expand_as(idx).reshape(-1)
    dst = idx.reshape(-1)
    a, b = torch.minimum(src, dst), torch.maximum(src, dst)
    key = torch.unique(a * n + b)
    e = torch.stack([key // n, key % n])                              # [2,E] i<j
    return e, d[e[0], e[1]]


def giant_component(n: int, edges: torch.Tensor):
    """Union-find; keep-mask of the largest connected component."""
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for i, j in edges.t().tolist():
        ri, rj = find(i), find(j)
        if ri != rj:
            parent[ri] = rj
    roots = [find(i) for i in range(n)]
    vals, counts = np.unique(np.array(roots), return_counts=True)
    big = vals[counts.argmax()]
    return torch.tensor([r == big for r in roots], dtype=torch.bool)


def _random_rotation(rng: np.random.Generator) -> np.ndarray:
    A = rng.normal(size=(3, 3))
    Q, R = np.linalg.qr(A)
    Q = Q * np.sign(np.diag(R))
    if np.linalg.det(Q) < 0:
        Q[:, 0] = -Q[:, 0]
    return Q


def galaxy_population(p: dict):
    """The galaxy's FIXED full realization (p['n_stars'] objects, deterministic
    via p['star_seed']). All views are windows onto these same stars."""
    return sample_stars(p, p["n_stars"], p["star_seed"])


def sample_view(p: dict, n: int, seed: int, k: int = 8, connect: str = "drop",
                beta: float = 2.0, n_full: int = 512, population=None):
    """Volume view (user spec v2): center on a random star of the fixed
    population, take the M nearest stars with M = max(n, S*(n/n_full)^beta)
    (M = S when n >= n_full), thin to n. Small n = local stellar neighborhood
    at full sampling density; n >= n_full = the whole galaxy, thinned. The BH
    is force-kept whenever it lies inside the volume. Then: random SO(3)
    rotation, distance-kNN edges, giant component (connect='drop'|'bridge').
    Returns dict(pos, mass, comp, sub, edges, dist, kept_frac, bh_kept,
    extent_frac = view RMS radius / galaxy RMS radius)."""
    pos_f, m_f, comp_f, sub_f = population if population is not None \
        else galaxy_population(p)
    S = pos_f.shape[0]
    rng = np.random.default_rng(seed)
    if n >= min(n_full, S):
        M = S
    else:
        M = int(min(S, max(n, round(S * (n / n_full) ** beta))))
    center = int(rng.integers(0, S))
    d2c = ((pos_f - pos_f[center]) ** 2).sum(1)
    region = np.argsort(d2c)[:M]                                   # M nearest = the volume
    if n < M:
        pool = region.copy()
        pick = []
        if 0 in pool:                                              # BH inside the volume:
            pick = [0]                                             # always kept
            pool = pool[pool != 0]
        pick = np.concatenate([np.array(pick, dtype=pool.dtype),
                               rng.choice(pool, n - len(pick), replace=False)])
    else:
        pick = region
    pick = np.sort(pick)
    pos_v, m_v, comp_v, sub_v = pos_f[pick], m_f[pick], comp_f[pick], sub_f[pick]
    r_gal = float(np.sqrt(((pos_f - pos_f.mean(0)) ** 2).sum(1).mean()))
    r_view = float(np.sqrt(((pos_v - pos_v.mean(0)) ** 2).sum(1).mean()))
    R = _random_rotation(np.random.default_rng(seed ^ 0x9E3779B97F4A7C15))
    pos = torch.tensor(pos_v @ R.T, dtype=torch.float32)
    m = torch.tensor(m_v, dtype=torch.float32)
    comp = torch.tensor(comp_v); sub = torch.tensor(sub_v)
    nv = pos.shape[0]
    edges, dist = distance_edges(pos, k=k)
    if connect == "bridge":
        D = torch.cdist(pos, pos,
                        compute_mode="donot_use_mm_for_euclid_dist")
        for _ in range(nv):
            keep = giant_component(nv, edges)
            if bool(keep.all()):
                break
            Dc = torch.where(keep.unsqueeze(0) ^ keep.unsqueeze(1), D,
                             torch.tensor(torch.inf))
            ij = int(Dc.argmin())
            i, j = ij // nv, ij % nv
            a, b = min(i, j), max(i, j)
            edges = torch.cat([edges, torch.tensor([[a], [b]])], dim=1)
            dist = torch.cat([dist, D[a, b].reshape(1)])
        keep = torch.ones(nv, dtype=torch.bool)
    else:
        keep = giant_component(nv, edges)
    old2new = torch.full((nv,), -1, dtype=torch.long)
    old2new[keep] = torch.arange(int(keep.sum()))
    emask = keep[edges[0]] & keep[edges[1]]
    bh_local = int(np.searchsorted(pick, 0)) if 0 in pick else -1
    return dict(pos=pos[keep], mass=m[keep], comp=comp[keep], sub=sub[keep],
                edges=old2new[edges[:, emask]], dist=dist[emask],
                kept_frac=float(keep.float().mean()),
                bh_kept=bool(bh_local >= 0 and keep[bh_local]),
                extent_frac=r_view / max(r_gal, 1e-9))


def sample_region_bfs(edges: torch.Tensor, n_nodes: int, seed_node: int,
                      size: int, rng: np.random.Generator):
    """Region = BFS ball on the interaction graph, truncated to exactly `size`
    nodes (last layer subsampled). Returns node ids + induced relabeled edges."""
    adj = [[] for _ in range(n_nodes)]
    for i, j in edges.t().tolist():
        adj[i].append(j); adj[j].append(i)
    seen = {seed_node}
    frontier = [seed_node]
    order = [seed_node]
    while frontier and len(order) < size:
        nxt = sorted({j for i in frontier for j in adj[i]} - seen)
        if not nxt:
            break
        if len(order) + len(nxt) > size:
            nxt = list(rng.choice(np.array(nxt), size - len(order), replace=False))
        seen.update(nxt); order.extend(nxt); frontier = nxt
    if len(order) < size:                        # audit fix: never return fewer
        raise ValueError(f"BFS reachable component ({len(order)}) < requested "
                         f"region size ({size})")
    ids = torch.tensor(sorted(order))
    old2new = torch.full((n_nodes,), -1, dtype=torch.long)
    old2new[ids] = torch.arange(ids.numel())
    em = (old2new[edges[0]] >= 0) & (old2new[edges[1]] >= 0)
    return ids, old2new[edges[:, em]]


# ── bank builder ───────────────────────────────────────────────────────────────
def build_bank(n_gal: int = 10_000, ns=(8, 64, 128, 512), views_per_n: int = 2,
               seed: int = 0xDA1A):
    """params for every galaxy (any-N resampling via sample_view) plus
    views_per_n materialized views per (galaxy, n) — distinct centers, so
    small-n views are DIFFERENT neighborhoods of the same fixed population.
    Edges regenerate deterministically from (pos, k); not stored."""
    master = np.random.default_rng(seed)
    galaxies, views = [], {n: [] for n in ns}
    stats = {"types": [], **{f"{key}_{n}": [] for n in ns
                             for key in ("kept", "deg", "extent")}}
    for g in range(n_gal):
        p = sample_params(np.random.default_rng(master.integers(2**63)))
        p["view_seed"] = int(master.integers(2**62))
        galaxies.append(p)
        stats["types"].append(p["type"])
        pop = galaxy_population(p)
        for n in ns:
            vs = []
            for vi in range(views_per_n):
                v = sample_view(p, n, p["view_seed"] + 1000 * vi + n,
                                population=pop)
                vs.append({k: v[k] for k in ("pos", "mass", "comp", "sub")})
                if g % 50 == 0 and vi == 0:
                    deg = torch.zeros(v["pos"].shape[0])
                    deg.index_add_(0, v["edges"].reshape(-1),
                                   torch.ones(v["edges"].numel()))
                    stats[f"kept_{n}"].append(v["kept_frac"])
                    stats[f"deg_{n}"].append(float(deg.mean()))
                    stats[f"extent_{n}"].append(v["extent_frac"])
            views[n].append(vs)
    return dict(galaxies=galaxies, views=views, ns=tuple(ns),
                views_per_n=views_per_n, seed=seed,
                comp_names=COMP_NAMES, stats=stats)
