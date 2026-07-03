"""
hierarchy.py — scale ladder, slot budgets, typed edges, masks, and
chirality-aware metrics for the astro_synth data.

This module operationalises the scaling story:

  * `octree_budget` measures how many latents a sample *needs*: a cell at
    scale s earns a slot only if its point count is a statistically
    significant overdensity relative to the smooth expectation from its
    parent cell ("surprise-driven allocation").  Smooth, exchangeable regions
    earn nothing regardless of N; genuine structure earns a slot once
    resolved and then SATURATES.  This is the empirical S(N) law.

  * `build_edges` returns physically-typed edges: parent (planet->host,
    binary pairs), local (scale-aware mutual kNN with a log-distance gap cut
    so edges never jump across scale), filament (MST skeleton over
    filament/node-classified web points).

  * masks return (visible Sample, hidden record).  Because the generator now
    conserves momentum and derives kinematics from enclosed mass, hiding an
    object leaves its dynamical imprint in the visible points — the "find
    missing objects" task is well-posed, not guesswork.

  * `icp_align_proper` + `chamfer` give the reconstruction metric you asked
    for: invariant to proper rotations, NOT to mirroring.
"""
from __future__ import annotations

import dataclasses
import math
from typing import Dict, List, Optional, Tuple

import numpy as np

from astro_synth import Sample, LABELS, ENV, TIERS


# ============================================================================
# 1. Surprise-driven multi-scale slot budget
# ============================================================================

def octree_budget(pos: np.ndarray, m_min: int = 6, z: float = 3.0,
                  rel_tol: float = 0.3, max_levels: int = 12) -> List[dict]:
    """Per-level slot counts for a point cloud.

    Level L partitions the bounding cube into (2^L)^3 cells.  Each PARENT
    cell carries an ANISOTROPIC GAUSSIAN summary of its points (count, mean,
    covariance) — exactly what a latent slot would parameterise — and
    predicts how its mass splits across its 8 children by evaluating that
    Gaussian at the octant centers (row-normalised: mass is conserved).
    A child earns a slot iff

        count >= m_min                        (resolved at all)
        count >  expected + z*sqrt(expected)  (statistically significant)
        count >  expected * (1 + rel_tol)     (RELATIVELY large deviation)

    Consequences: smooth gradients AND flat/elongated components (disks,
    walls, straight filament segments) are captured by the parent Gaussian
    and stop firing once their orientation/thickness is measured; only
    genuinely non-Gaussian residuals — arm ridges/curvature, knots, clumps,
    edges, crossings — earn children, then saturate.  The rel_tol floor
    keeps growing N from converting shrinking Poisson noise into fake
    'structure': sub-tolerance deviations are draw noise and belong in
    per-point residual codes, not new slots.
    """
    pos = np.asarray(pos, dtype=float)
    n = pos.shape[0]
    ext = float(np.abs(pos).max()) * (1.0 + 1e-9) + 1e-12
    levels = [dict(size=2 * ext, n_slots=1, anchors=np.zeros((1, 3)),
                   n_occupied=1)]

    def cell_stats(inv, n_cells, cnt):
        """Per-cell mean and (ridged) covariance via scatter-add."""
        s1 = np.zeros((n_cells, 3))
        np.add.at(s1, inv, pos)
        mu = s1 / cnt[:, None]
        d = pos - mu[inv]
        s2 = np.zeros((n_cells, 3, 3))
        np.add.at(s2, inv, d[:, :, None] * d[:, None, :])
        cov = s2 / cnt[:, None, None]
        return mu, cov

    # root = level-0 parent: one Gaussian over everything
    prev_keys = np.array([0], dtype=np.int64)
    prev_cnts = np.array([n], dtype=np.int64)
    mu0, cov0 = cell_stats(np.zeros(n, np.int64), 1, prev_cnts.astype(float))
    prev_mu, prev_cov, prev_size = mu0, cov0, 2 * ext

    OCT = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1)
                    for sz in (-1, 1)], dtype=float)          # octant signs

    for L in range(1, max_levels + 1):
        M = 2 ** L
        size = 2 * ext / M
        ijk = np.floor((pos + ext) / size).astype(np.int64)
        np.clip(ijk, 0, M - 1, out=ijk)
        key = (ijk[:, 0] * M + ijk[:, 1]) * M + ijk[:, 2]
        uk, inv, cnt = np.unique(key, return_inverse=True, return_counts=True)

        k2 = uk % M
        j2 = (uk // M) % M
        i2 = uk // (M * M)
        Mp = M // 2
        pkey = ((i2 // 2) * Mp + (j2 // 2)) * Mp + (k2 // 2)
        octant = ((i2 & 1) << 2) | ((j2 & 1) << 1) | (k2 & 1)

        # per-parent octant weights from the parent Gaussians
        # (2x2x2 sub-quadrature per octant: one-point evaluation is a biased
        #  integral estimate wherever density varies across a child cell)
        P = len(prev_keys)
        ridge = (0.08 * prev_size) ** 2
        C = prev_cov + ridge * np.eye(3)[None]
        Cinv = np.linalg.inv(C)
        pc_i = prev_keys // (Mp * Mp)
        pc_j = (prev_keys // Mp) % Mp
        pc_k = prev_keys % Mp
        pcen = (np.stack([pc_i, pc_j, pc_k], 1) + 0.5) * prev_size - ext
        oc = pcen[:, None, :] + OCT[None, :, :] * (prev_size / 4.0)  # (P,8,3)
        sub = oc[:, :, None, :] + OCT[None, None, :, :] * (prev_size / 8.0)
        dvec = sub - prev_mu[:, None, None, :]                # (P,8,8,3)
        q = np.einsum('posi,pij,posj->pos', dvec, Cinv, dvec)
        q -= q.min(axis=(1, 2), keepdims=True)
        w = np.exp(-0.5 * q).mean(axis=2)                     # (P,8)
        w /= w.sum(axis=1, keepdims=True)
        wexp = prev_cnts[:, None] * w                          # (P,8) masses

        loc = np.searchsorted(prev_keys, pkey)
        loc = np.clip(loc, 0, P - 1)
        ok = prev_keys[loc] == pkey
        exp = np.where(ok, wexp[loc, octant], 0.0)

        surprise = ((cnt >= m_min) &
                    (cnt > exp + z * np.sqrt(np.maximum(exp, 1e-9))) &
                    (cnt > exp * (1.0 + rel_tol)))
        centers = (np.stack([i2, j2, k2], axis=1) + 0.5) * size - ext
        levels.append(dict(size=size, n_slots=int(surprise.sum()),
                           anchors=centers[surprise],
                           n_occupied=int(len(uk))))
        if cnt.max() < m_min:          # nothing left to resolve
            prev_keys, prev_cnts = uk, cnt
            break
        prev_mu, prev_cov = cell_stats(inv, len(uk), cnt.astype(float))
        prev_keys, prev_cnts, prev_size = uk, cnt, size
    return levels


def slot_budget(sample_or_pos, label: Optional[np.ndarray] = None,
                tier: Optional[int] = None, **kw) -> dict:
    """Total budget = field slots (octree surprise) + object slots.

    Object slots are IDENTITY-bearing points only — members of the fixed
    entity catalog that persist across draws.  Tier matters: in planetary /
    cluster / neighborhood samples, planets and compact objects are fixed
    catalog members (identities).  In galaxy samples the BH/NS tracers are
    exchangeable population members redrawn every draw (field-described by a
    rate); only the SMBH is an identity.  Web points are all field."""
    if isinstance(sample_or_pos, Sample):
        pos, label, tier = (sample_or_pos.pos, sample_or_pos.label,
                            sample_or_pos.tier)
    else:
        pos = sample_or_pos
    levels = octree_budget(pos, **kw)
    field = int(sum(l["n_slots"] for l in levels))
    obj = 0
    if label is not None:
        if tier == TIERS["galaxy"]:
            obj = int((label == LABELS["SMBH"]).sum())
        elif tier == TIERS["web"]:
            obj = 0
        else:
            special = np.isin(label, [LABELS["PLANET"], LABELS["BLACK_HOLE"],
                                      LABELS["NEUTRON_STAR"],
                                      LABELS["SMBH"]])
            obj = int(special.sum())
    return dict(levels=levels, field_slots=field, object_slots=obj,
                total=field + obj, n_points=len(pos))


# ============================================================================
# 2. Typed edges
# ============================================================================

def _knn(pos: np.ndarray, k: int, chunk: int = 2048):
    """Brute-force kNN (chunked).  Returns (idx, dist) excluding self."""
    n = pos.shape[0]
    k = min(k, n - 1)
    idx = np.empty((n, k), dtype=np.int64)
    dst = np.empty((n, k), dtype=float)
    for s in range(0, n, chunk):
        e = min(n, s + chunk)
        d = np.linalg.norm(pos[s:e, None, :] - pos[None, :, :], axis=-1)
        d[np.arange(e - s), np.arange(s, e)] = np.inf
        part = np.argpartition(d, k - 1, axis=1)[:, :k]
        dsub = np.take_along_axis(d, part, axis=1)
        order = np.argsort(dsub, axis=1)
        idx[s:e] = np.take_along_axis(part, order, axis=1)
        dst[s:e] = np.take_along_axis(dsub, order, axis=1)
    return idx, dst


def local_edges(pos: np.ndarray, k: int = 8, gap_ln: float = 0.9
                ) -> Tuple[np.ndarray, np.ndarray]:
    """Scale-aware mutual-ish kNN.

    For each point, neighbors are sorted by distance and CUT at the first
    gap > gap_ln in log-distance: a planet keeps its siblings + host but
    never links across 3 decades to the next star; a binary keeps only its
    companion.  Returns (edges (E,2) undirected unique, cut_radius (n,))."""
    idx, dst = _knn(pos, k)
    logd = np.log(np.maximum(dst, 1e-30))
    gaps = np.diff(logd, axis=1)                      # (n, k-1)
    if gaps.shape[1] == 0:                            # n <= 2: keep the lone NN
        first = np.zeros(len(pos), dtype=np.int64)
    else:
        big = gaps > gap_ln
        first = np.where(big.any(axis=1), big.argmax(axis=1),
                         idx.shape[1] - 1)
    cut_r = dst[np.arange(len(pos)), first]
    src, dsti = [], []
    for i in range(len(pos)):
        for j in idx[i, :first[i] + 1]:
            a, b = (i, j) if i < j else (j, i)
            src.append(a); dsti.append(b)
    edges = np.unique(np.stack([src, dsti], axis=1), axis=0)
    return edges, cut_r


def parent_edges(sample: Sample) -> np.ndarray:
    """Physically-typed parent edges (child, parent). Tier-dependent."""
    lab, pos = sample.label, sample.pos
    n = len(lab)
    if sample.tier == TIERS["planetary"]:
        hosts = np.where(np.isin(lab, [LABELS["STAR"], LABELS["BLACK_HOLE"],
                                       LABELS["NEUTRON_STAR"]]))[0]
        others = np.setdiff1d(np.arange(n), hosts)
        d = np.linalg.norm(pos[others][:, None, :] - pos[hosts][None, :, :],
                           axis=-1)
        e = np.stack([others, hosts[d.argmin(axis=1)]], axis=1)
        if hosts.size == 2:                            # binary pair
            e = np.vstack([e, hosts[None, :]])
        return e
    if sample.tier in (TIERS["cluster"], TIERS["neighborhood"]):
        idx, dst = _knn(pos, 1)
        nn = idx[:, 0]
        mutual = nn[nn] == np.arange(n)
        tight = dst[:, 0] < 0.05                       # pc
        i = np.where(mutual & tight & (np.arange(n) < nn))[0]
        return np.stack([i, nn[i]], axis=1) if i.size else np.empty((0, 2),
                                                                    np.int64)
    if sample.tier == TIERS["galaxy"]:
        smbh = np.where(lab == LABELS["SMBH"])[0]
        if smbh.size:                                  # compact objs -> SMBH root
            co = np.where(np.isin(lab, [LABELS["BLACK_HOLE"],
                                        LABELS["NEUTRON_STAR"]]))[0]
            return np.stack([co, np.full(co.size, smbh[0])], axis=1)
    return np.empty((0, 2), np.int64)


def filament_mst(pos: np.ndarray, env: Optional[np.ndarray] = None,
                 keep_env=(ENV["FILAMENT"], ENV["NODE"]),
                 prune_q: float = 0.98, max_n: int = 4000
                 ) -> Tuple[np.ndarray, np.ndarray]:
    """Minimum-spanning-tree skeleton over filament/node points ('threads').
    Long edges above the prune quantile are cut (removes void bridges).
    Returns (edges (E,2) global indices, kept point indices)."""
    if env is not None:
        sel = np.where(np.isin(env, keep_env))[0]
    else:
        sel = np.arange(len(pos))
    if sel.size > max_n:
        sel = np.random.default_rng(0).choice(sel, max_n, replace=False)
    P = pos[sel]
    m = len(P)
    if m < 2:
        return np.empty((0, 2), np.int64), sel
    D = np.linalg.norm(P[:, None, :] - P[None, :, :], axis=-1)
    intree = np.zeros(m, bool)
    intree[0] = True
    mind = D[0].copy()
    par = np.zeros(m, np.int64)
    edges = []
    for _ in range(m - 1):
        mind_masked = np.where(intree, np.inf, mind)
        j = int(mind_masked.argmin())
        edges.append((par[j], j))
        intree[j] = True
        upd = D[j] < mind
        par[upd & ~intree] = j
        mind = np.minimum(mind, D[j])
    edges = np.asarray(edges, np.int64)
    elen = np.linalg.norm(P[edges[:, 0]] - P[edges[:, 1]], axis=1)
    edges = edges[elen <= np.quantile(elen, prune_q)]
    return sel[edges], sel


def build_edges(sample: Sample, k: int = 8) -> Dict[str, np.ndarray]:
    out = dict(parent=parent_edges(sample))
    if sample.tier == TIERS["web"]:
        fil, _ = filament_mst(sample.pos, sample.env)
        out["filament"] = fil
        out["local"], _ = local_edges(sample.pos, k=k)
    else:
        out["local"], _ = local_edges(sample.pos, k=k)
        out["filament"] = np.empty((0, 2), np.int64)
    return out


# ============================================================================
# 3. Masks (visible sample + hidden ground truth)
# ============================================================================

@dataclasses.dataclass
class MaskedSample:
    visible: Sample
    hidden: dict          # pos, vel, log_mass, label, env, index
    kind: str


def _split(sample: Sample, keep: np.ndarray, kind: str,
           n_min: int = 8) -> MaskedSample:
    if keep.sum() < n_min:                     # never destroy the sample
        order = np.argsort(-sample.log_mass)
        keep = keep.copy()
        keep[order[:n_min]] = True
    hid = ~keep
    vis = Sample(sample.pos[keep].copy(), sample.vel[keep].copy(),
                 sample.log_mass[keep].copy(), sample.label[keep].copy(),
                 sample.env[keep].copy(), sample.point_parent[keep].copy(),
                 sample.tier, sample.entity_uid, sample.draw,
                 meta={**sample.meta, "mask": kind,
                       "n_hidden": int(hid.sum())})
    hidden = dict(pos=sample.pos[hid].copy(), vel=sample.vel[hid].copy(),
                  log_mass=sample.log_mass[hid].copy(),
                  label=sample.label[hid].copy(), env=sample.env[hid].copy(),
                  index=np.where(hid)[0])
    return MaskedSample(vis, hidden, kind)


def mask_completeness(sample: Sample, rng: np.random.Generator,
                      q: float = 0.45, softness: float = 0.30
                      ) -> MaskedSample:
    """Magnitude-limit analogue: faint (low log-mass) points drop out with a
    soft sigmoid around the q-quantile.  This is the dominant gap mode of
    real surveys."""
    lm = sample.log_mass
    lim = float(np.quantile(lm, q))
    p_keep = 1.0 / (1.0 + np.exp(-(lm - lim) / softness))
    return _split(sample, rng.random(len(lm)) < p_keep, "completeness")


def mask_cone(sample: Sample, rng: np.random.Generator,
              half_angle_deg: float = 30.0, n_cones: int = 1) -> MaskedSample:
    """Footprint hole(s): drop everything inside random cone(s) from center."""
    keep = np.ones(sample.n, bool)
    r = np.linalg.norm(sample.pos, axis=1) + 1e-30
    for _ in range(n_cones):
        axis = rng.normal(size=3)
        axis /= np.linalg.norm(axis)
        cosang = (sample.pos @ axis) / r
        keep &= cosang < math.cos(math.radians(half_angle_deg))
    return _split(sample, keep, "cone")


def mask_wedge_extinction(sample: Sample, rng: np.random.Generator,
                          frac_thick: float = 0.12,
                          p_absorb: float = 0.85) -> MaskedSample:
    """Dust-lane analogue: a slab through the center absorbs most points."""
    nrm = rng.normal(size=3)
    nrm /= np.linalg.norm(nrm)
    ext = float(np.abs(sample.pos).max())
    inslab = np.abs(sample.pos @ nrm) < frac_thick * ext
    keep = ~(inslab & (rng.random(sample.n) < p_absorb))
    return _split(sample, keep, "extinction_wedge")


def mask_dark_objects(sample: Sample,
                      hide_labels=(LABELS["BLACK_HOLE"],
                                   LABELS["NEUTRON_STAR"],
                                   LABELS["PLANET"])) -> MaskedSample:
    """Hide intrinsically dark / sub-detection objects.  Their dynamical
    imprint (host reflex, rotation curve, dispersion) stays in the visible
    points — the recovery task is physical inference, not hallucination."""
    keep = ~np.isin(sample.label, list(hide_labels))
    return _split(sample, keep, "dark_objects")


def mask_binary_companion(sample: Sample) -> Optional[MaskedSample]:
    """Planetary tier: hide the secondary host of a binary — the primary's
    barycentric offset + velocity betray it (astrometric dark companion)."""
    if sample.tier != TIERS["planetary"] or not sample.meta.get("binary"):
        return None
    hosts = np.where(np.isin(sample.label,
                             [LABELS["STAR"], LABELS["BLACK_HOLE"],
                              LABELS["NEUTRON_STAR"]]))[0]
    if hosts.size < 2:
        return None
    sec = hosts[np.argmin(sample.log_mass[hosts])]
    keep = np.ones(sample.n, bool)
    keep[sec] = False
    return _split(sample, keep, "binary_companion")


MASK_MENU = {
    "completeness": mask_completeness,
    "cone": mask_cone,
    "extinction_wedge": mask_wedge_extinction,
}


def random_mask(sample: Sample, rng: np.random.Generator) -> MaskedSample:
    """Training-time mask sampler: one of the geometric/photometric masks,
    optionally composed with dark-object hiding."""
    kind = rng.choice(list(MASK_MENU))
    ms = MASK_MENU[kind](sample, rng)
    if rng.random() < 0.5:
        ms2 = mask_dark_objects(ms.visible)
        hidden = {k: np.concatenate([ms.hidden[k], ms2.hidden[k]])
                  for k in ms.hidden}
        return MaskedSample(ms2.visible, hidden, f"{kind}+dark")
    return ms


# ============================================================================
# 4. Rotation-invariant, chirality-sensitive metrics
# ============================================================================

def chamfer(P: np.ndarray, Q: np.ndarray, chunk: int = 4096) -> float:
    P = np.asarray(P, float)
    Q = np.asarray(Q, float)

    def one_way(A, B):
        b2 = (B ** 2).sum(1)
        tot = 0.0
        for s in range(0, len(A), chunk):
            a = A[s:s + chunk]
            d2 = (a ** 2).sum(1)[:, None] + b2[None, :] - 2.0 * (a @ B.T)
            tot += np.sqrt(np.maximum(d2.min(axis=1), 0.0)).sum()
        return tot / len(A)

    return 0.5 * (one_way(P, Q) + one_way(Q, P))


def kabsch_proper(P: np.ndarray, Q: np.ndarray) -> np.ndarray:
    """Best PROPER rotation (det=+1) mapping P onto Q (centered internally).
    Reflections are explicitly disallowed — this is the 'rotation yes,
    mirror no' constraint."""
    Pc = P - P.mean(0)
    Qc = Q - Q.mean(0)
    H = Pc.T @ Qc
    U, _, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    R = Vt.T @ np.diag([1.0, 1.0, d]) @ U.T
    return R


def icp_align_proper(P: np.ndarray, Q: np.ndarray, iters: int = 25,
                     n_sub: int = 1200, seed: int = 0
                     ) -> Tuple[np.ndarray, float]:
    """Align P to Q with proper rotations only (PCA inits, all 4 proper sign
    assignments, ICP refinement).  Returns (R, chamfer after alignment)."""
    rng = np.random.default_rng(seed)
    Pc = P - P.mean(0)
    Qc = Q - Q.mean(0)
    Ps = Pc[rng.choice(len(Pc), min(n_sub, len(Pc)), replace=False)]
    Qs = Qc[rng.choice(len(Qc), min(n_sub, len(Qc)), replace=False)]

    def paxes(X):
        _, V = np.linalg.eigh(np.cov(X.T))
        return V[:, ::-1]

    Up, Uq = paxes(Ps), paxes(Qs)
    inits = []
    for s1 in (1, -1):
        for s2 in (1, -1):
            for s3 in (1, -1):
                R0 = Uq @ np.diag([s1, s2, s3]) @ Up.T
                if np.linalg.det(R0) > 0:
                    inits.append(R0)
    best = (np.eye(3), np.inf)
    for R in inits:
        R = R.copy()
        for _ in range(iters):
            A = Ps @ R.T
            d = np.linalg.norm(A[:, None, :] - Qs[None, :, :], axis=-1)
            nn = d.argmin(axis=1)
            R_new = kabsch_proper(Ps, Qs[nn])
            if np.allclose(R_new, R, atol=1e-7):
                R = R_new
                break
            R = R_new
        score = chamfer(Ps @ R.T, Qs)
        if score < best[1]:
            best = (R, score)
    R = best[0]
    return R, chamfer(Pc @ R.T, Qc)


def nn_spacing(P: np.ndarray, k: int = 1) -> float:
    _, d = _knn(P, k)
    return float(np.median(d[:, 0]))
