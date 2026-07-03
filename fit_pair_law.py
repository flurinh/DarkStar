"""
fit_pair_law.py
===============

INVERSE mode: no raw injected truth — take the laminate we OBSERVE
(positions + velocities of the galaxy catalog) and fit

    v_i  =  gamma * g_grav_i  +  sum_b  G[c_i, b] * F_i[b]  +  noise

where
    g_grav_i = sum_j m_j r_hat_ij / r_ij^2      (gravity: KNOWN law,
                                                 fitted amplitude gamma)
    F_i[b]   = sum_{j in class b} h(r_ij) r_hat_ij
                                                (dark energy: class-table
                                                 force, fitted table G)
    c_i      = quantile class of a CANDIDATE property partition.

Because the model is LINEAR in (gamma, G) once the classes are fixed, G
has a closed-form least-squares solution.  "Fitting the classes" is then
an outer enumeration: try each candidate classification (each property,
each pair of properties, the environment, ...), solve for its best table,
and rank by explained variance.  The partition that wins IS the inferred
proxy; its fitted G IS the inferred dark-energy equation.

Two evaluation modes:
    designer : fit the kick directly (v_obs - v_base known) — validates the
               machinery: the true partition must win and G must match.
    observer : fit raw velocities, gravity term included as a regressor —
               what a real analysis (or the GAE) faces.

This file is the classical baseline the graph autoencoder must beat.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np

from astro_synth import MPC
from pair_forge import (DiscretePairLaw, PairCoupledWeb, PROPS,
                        make_properties)


# ----------------------------------------------------------------------------
# feature construction (chunked O(n^2), same conventions as the generator)
# ----------------------------------------------------------------------------

def class_features(pos_mpc: np.ndarray, cls: np.ndarray, K: int,
                   r_cut: float = 20.0, r_soft: float = 0.3,
                   chunk: int = 512) -> np.ndarray:
    """F[i, b, :] = sum over neighbors j of class b of h(r) * r_hat_ij,
    with the generator's gravity-like profile h(r) = 1/max(r, r_soft)^2.

    r_soft: match the generator (0.3) when positions are exact (designer
    mode); use ~2 Mpc for observer mode — the kick has already displaced
    galaxies by ~1 Mpc, so close-pair features computed at OBSERVED
    positions are noise unless softened (the usual small-scale cut)."""
    n = len(pos_mpc)
    F = np.zeros((n, K, 3))
    onehot = np.eye(K)[cls]                                   # (n, K)
    for s0 in range(0, n, chunk):
        e0 = min(n, s0 + chunk)
        d = pos_mpc[None, :, :] - pos_mpc[s0:e0, None, :]
        r = np.linalg.norm(d, axis=-1)
        np.clip(r, 1e-6, None, out=r)
        m = r < r_cut
        m[np.arange(e0 - s0), np.arange(s0, e0)] = False
        w = np.where(m, 1.0 / (np.maximum(r, r_soft) ** 2 * r), 0.0)
        # (chunk, n) x (n, K) -> per-class vector sums
        for ax in range(3):
            F[s0:e0, :, ax] = (w * d[..., ax]) @ onehot
    return F


def gravity_feature(pos_mpc: np.ndarray, log_mass: np.ndarray,
                    r_cut: float = 20.0, r_soft: float = 2.0,
                    chunk: int = 512) -> np.ndarray:
    """Newtonian sum from the OBSERVED galaxies: g_i = sum m_j r_hat/r^2."""
    n = len(pos_mpc)
    mass = 10.0 ** (log_mass - log_mass.mean())               # scale-free
    g = np.zeros((n, 3))
    for s0 in range(0, n, chunk):
        e0 = min(n, s0 + chunk)
        d = pos_mpc[None, :, :] - pos_mpc[s0:e0, None, :]
        r = np.linalg.norm(d, axis=-1)
        np.clip(r, 1e-6, None, out=r)
        m = r < r_cut
        m[np.arange(e0 - s0), np.arange(s0, e0)] = False
        w = np.where(m, mass[None, :]
                     / (np.maximum(r, r_soft) ** 2 * r), 0.0)
        g[s0:e0] = (w[..., None] * d).sum(axis=1)
    return g


# ----------------------------------------------------------------------------
# closed-form table fit given a class partition
# ----------------------------------------------------------------------------

def fit_table(v_target: np.ndarray, cls: np.ndarray, F: np.ndarray,
              flow: Optional[List[np.ndarray]] = None
              ) -> Tuple[np.ndarray, np.ndarray, float]:
    """Least squares for the symmetric table G plus amplitudes for any
    number of flow regressors (multi-scale gravity basis).
    Returns (G, flow amplitudes, R^2)."""
    n, K, _ = F.shape
    flow = flow or []
    pairs = [(a, b) for a in range(K) for b in range(a, K)]
    P = len(pairs)
    A = np.zeros((n, 3, P + len(flow)))
    for p, (a, b) in enumerate(pairs):
        coef = np.zeros((n, 3))
        ia = cls == a
        coef[ia] += F[ia, b]
        if a != b:
            ib = cls == b
            coef[ib] += F[ib, a]
        A[:, :, p] = coef
    for k, g in enumerate(flow):
        A[:, :, P + k] = g
    A2 = A.reshape(3 * n, -1)
    y = v_target.reshape(3 * n)
    theta, *_ = np.linalg.lstsq(A2, y, rcond=None)
    resid = y - A2 @ theta
    ss = ((y - y.mean()) ** 2).sum()
    r2 = 1.0 - (resid ** 2).sum() / ss
    G = np.zeros((K, K))
    for p, (a, b) in enumerate(pairs):
        G[a, b] = G[b, a] = theta[p]
    return G, theta[P:], r2


# ----------------------------------------------------------------------------
# fit the classes: enumerate candidate partitions, rank by explained variance
# ----------------------------------------------------------------------------

def candidate_partitions(props: Dict[str, np.ndarray], env: np.ndarray,
                         K: int = 5) -> Dict[str, np.ndarray]:
    """Every single property as a K-quantile classification, plus the web
    environment itself (its own 4 classes) as a physically-motivated rival."""
    out = {}
    for p in PROPS:
        x = props[p]
        edges = np.quantile(x, np.linspace(0, 1, K + 1))[1:-1]
        out[p] = np.clip(np.digitize(x, edges), 0, K - 1)
    out["environment"] = np.clip(env, 0, 3)
    return out


def fit_all(pos_mpc: np.ndarray, v_target: np.ndarray,
            props: Dict[str, np.ndarray], env: np.ndarray,
            log_mass: np.ndarray, K: int = 5,
            use_gravity: bool = True, r_soft: float = 0.3) -> List[dict]:
    # multi-scale gravity/flow basis: softenings from halo to bulk-flow
    # scale, plus long-range cutoffs — models the LCDM flow so the dark
    # table does not have to soak up unexplained large-scale velocity
    flow = []
    if use_gravity:
        for rs, rc in ((2.0, 20.0), (5.0, 20.0), (10.0, 40.0)):
            flow.append(gravity_feature(pos_mpc, log_mass, r_cut=rc,
                                        r_soft=rs))
    results = []
    for name, cls in candidate_partitions(props, env, K).items():
        Kc = int(cls.max()) + 1
        F = class_features(pos_mpc, cls, Kc, r_soft=r_soft)
        G, gam, r2 = fit_table(v_target, cls, F, flow)
        results.append(dict(partition=name, K=Kc, G=G, gamma=gam, r2=r2))
    if use_gravity:                      # baseline: flow alone, no table
        n = len(pos_mpc)
        A2 = np.stack(flow, axis=-1).reshape(3 * n, -1)
        y = v_target.reshape(-1)
        th, *_ = np.linalg.lstsq(A2, y, rcond=None)
        r2g = 1.0 - ((y - A2 @ th) ** 2).sum() / ((y - y.mean()) ** 2).sum()
        results.append(dict(partition="(flow only)", K=0, G=None,
                            gamma=th, r2=r2g))
    return sorted(results, key=lambda r: -r["r2"])


# ----------------------------------------------------------------------------
if __name__ == "__main__":
    # the secret universe: spin classes, the user's (H1-H2)^2 table
    truth = DiscretePairLaw.example_diff_sq_classes("log_spin", K=5)
    web = PairCoupledWeb(truth, seed=7, grid=64, kick_frac=0.5)
    cat = web.catalog()
    pos_obs = cat["pos"] - web.base.box / 2      # what an observer sees
    pos_ini = cat["pos_init"] - web.base.box / 2  # designer only
    props, env = cat["props"], cat["env"]

    def show(results, title):
        print(title)
        for r in results:
            mark = " <-- truth" if r["partition"] == "log_spin" else ""
            corr = ""
            if r["G"] is not None and r["partition"] == "log_spin":
                c = np.corrcoef(r["G"].ravel(), truth.G.ravel())[0, 1]
                corr = f"  corr(G_fit, G_true) = {c:+.3f}"
            print(f"  {r['partition']:<15} R^2 = {r['r2']:+.4f}"
                  f"{corr}{mark}")

    print(f"secret law: {truth.describe()}\n")
    show(fit_all(pos_ini, cat["dv"], props, env, props["log_mass"],
                 use_gravity=False, r_soft=0.3),
         "== designer mode: true positions, fit the kick directly ==")
    print()
    show(fit_all(pos_obs, cat["vel"], props, env, props["log_mass"],
                 use_gravity=True, r_soft=2.0),
         "== observer mode: observed positions & raw velocities "
         "(gravity as regressor, softened features) ==")
