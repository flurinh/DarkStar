"""
pair_forge.py
=============

Dark energy as an INVENTED PAIRWISE INTERACTION between galaxies, coupled
through HIDDEN VARIABLES derived from observable properties.

The user's framing: we have no idea which observable property of a galaxy
is a proxy for dark energy — so (1) classification is not fixed morphology
but ANY partition over ANY property set (spin, mass, BH mass, size, ...),
and (2) dark energy is a pair force through hidden variables H_i:

    F_ij = kappa * g(H_i, H_j) * h(r_ij) * r_hat_ij

with g invented freely:  g = 1/2 (H1 - H2)^2  (force from DISSIMILARITY),
g = 1/|H1 - H2|  (force from similarity), g = H1*H2 (dark Coulomb),
thresholds, or a random symmetric kernel.  Anything goes — these are data
design rules, not physics claims.

Design decisions that keep the SCIENCE in "anything goes":

  * Properties are cross-correlated through realistic scaling relations
    (Tully-Fisher, M-sigma, mass-size, morphology-density).  If they were
    independent, identifying WHICH property carries the force would be
    trivial; correlated confounders make it a real inference problem.
  * H = phi(chosen property subset) is itself part of the hidden law:
    the model must identify the property AND the pair function.
  * g is symmetric under 1<->2 and the force lies along r_hat: Newton's
    third law holds, total momentum is conserved.  (An asymmetric g would
    show up as momentum non-conservation — a diagnostic, offered as an
    explicit exotic option `allow_asym`.)
  * The kick is one linear-response step on top of the LCDM snapshot
    (Zel'dovich-consistent: dx = dv / (H0 f)), so the whole thing stays
    cheap: O(n^2) chunked pair sums on the SAMPLED galaxies (n ~ 10^3-10^4),
    never on the full grid.
  * The interaction lives on EDGES.  This is the deep synergy with the
    graph autoencoder: message-passing learns edge functions, and the
    hidden law IS an edge function g(H_i, H_j, r_ij).

Recovery ground truth: `recover_pair_kernel` bins close pairs by
(H1, H2) and measures the mean radial relative velocity — attractive
kernels make pairs approach.  That binned map is what the latents must
reproduce (and beat, using less data).
"""
from __future__ import annotations

import dataclasses
from typing import Dict, List, Optional, Tuple

import numpy as np

from astro_synth import Sample, LABELS, TIERS, MPC
from dark_energy import DarkWeb, ARCHETYPES, H0
from law_forge import RandomCurve

F_LCDM = 0.522                       # LCDM growth rate today (measured)

# ----------------------------------------------------------------------------
# observable galaxy properties with realistic scaling relations
# ----------------------------------------------------------------------------

PROPS = ["log_mass", "log_spin", "log_mbh", "log_size", "btr", "ttype"]


def make_properties(rng: np.random.Generator, rho_rank: np.ndarray,
                    env: np.ndarray) -> Dict[str, np.ndarray]:
    """Per-galaxy observables.  rho_rank in [0,1] (local density rank).

    log_mass : denser regions host heavier galaxies (halo bias)
    log_spin : Tully-Fisher  v_rot ~ M^0.25, 0.06 dex scatter
    log_mbh  : M-sigma-like  M_bh ~ M^1.1, 0.30 dex scatter
    log_size : mass-size     R_d ~ M^0.30, 0.10 dex scatter
    btr      : bulge/total, rises with density AND mass (confounded!)
    ttype    : Hubble-stage-like, derived from btr + scatter
    """
    n = len(rho_rank)
    log_mass = 10.4 + 1.3 * rho_rank + rng.normal(0, 0.35, n)
    log_spin = 2.2 + 0.25 * (log_mass - 10.5) + rng.normal(0, 0.06, n)
    log_mbh = 7.8 + 1.1 * (log_mass - 10.5) + rng.normal(0, 0.30, n)
    log_size = 0.5 + 0.30 * (log_mass - 10.5) + rng.normal(0, 0.10, n)
    btr = 1 / (1 + np.exp(-(0.8 * (log_mass - 10.6) + 0.5 * (env - 1.2)
                            + rng.normal(0, 0.8, n))))
    ttype = np.clip(9 - 14 * btr + rng.normal(0, 1.2, n), -5, 9)
    return dict(log_mass=log_mass, log_spin=log_spin, log_mbh=log_mbh,
                log_size=log_size, btr=btr, ttype=ttype)


def classify(props: Dict[str, np.ndarray], scheme: List[str],
             n_bins: int = 3) -> Tuple[np.ndarray, List[str]]:
    """ANY property subset -> a classification (quantile grid).  Returns
    (class ids, class names).  This is the user-facing 'color galaxies by
    any classification' hook."""
    ids = np.zeros(len(props[scheme[0]]), dtype=np.int64)
    names_per = []
    for p in scheme:
        x = props[p]
        qs = np.quantile(x, np.linspace(0, 1, n_bins + 1))
        b = np.clip(np.digitize(x, qs[1:-1]), 0, n_bins - 1)
        ids = ids * n_bins + b
        names_per.append([f"{p}:{lo}" for lo in ["lo", "mid", "hi"][:n_bins]])
    names = [""]
    for np_ in names_per:
        names = [f"{a}|{b}" if a else b for a in names for b in np_]
    return ids, names


# ----------------------------------------------------------------------------
# the hidden variable H = phi(property subset)
# ----------------------------------------------------------------------------

@dataclasses.dataclass
class HiddenVariable:
    weights: Dict[str, float]          # linear combo over standardized props
    warp: Optional[RandomCurve] = None  # optional nonlinear warp of the combo

    @classmethod
    def random(cls, rng, k_props: Optional[int] = None) -> "HiddenVariable":
        k = k_props or int(rng.integers(1, 3))
        chosen = list(rng.choice(PROPS, size=k, replace=False))
        w = {p: float(rng.normal(0, 1)) for p in chosen}
        warp = None
        if rng.random() < 0.5:
            warp = RandomCurve(rng, -2.5, 2.5,
                               ell=float(rng.uniform(1.0, 2.5)),
                               sigma=0.6, positive=False)
        return cls(w, warp)

    def __call__(self, props: Dict[str, np.ndarray]) -> np.ndarray:
        h = np.zeros(len(props[PROPS[0]]))
        for p, w in self.weights.items():
            x = props[p]
            h = h + w * (x - x.mean()) / (x.std() + 1e-12)
        h = h / (h.std() + 1e-12)
        if self.warp is not None:
            h = self.warp(h)
            h = (h - h.mean()) / (h.std() + 1e-12)
        return h

    def describe(self) -> str:
        base = " + ".join(f"{w:+.2f}*{p}" for p, w in self.weights.items())
        return f"warp({base})" if self.warp is not None else base


# ----------------------------------------------------------------------------
# the invented pair function g(H1, H2)
# ----------------------------------------------------------------------------

PAIR_FORMS = ("diff_sq", "inv_diff", "product", "sum_thresh", "random_sym")


@dataclasses.dataclass
class PairLaw:
    form: str
    sign: float                        # +1 attractive, -1 repulsive
    hidden: HiddenVariable
    radial: RandomCurve                # h(r) over log10 r [Mpc]
    eps: float = 0.25                  # softening for singular forms
    theta: float = 0.0                 # threshold location (sum_thresh)
    curves: Optional[Tuple[RandomCurve, RandomCurve]] = None  # random_sym

    @classmethod
    def random(cls, rng, form: Optional[str] = None) -> "PairLaw":
        form = form or str(rng.choice(PAIR_FORMS))
        radial = RandomCurve(rng, -0.5, 1.5,
                             ell=float(rng.uniform(0.8, 2.0)),
                             sigma=float(rng.uniform(0.3, 0.8)), x_ref=0.5)
        curves = None
        if form == "random_sym":
            curves = (RandomCurve(rng, -3, 3, ell=1.5, sigma=0.7,
                                  positive=False),
                      RandomCurve(rng, 0, 4, ell=1.5, sigma=0.7,
                                  positive=False))
        return cls(form=form, sign=float(rng.choice([-1.0, 1.0])),
                   hidden=HiddenVariable.random(rng), radial=radial,
                   eps=float(rng.uniform(0.15, 0.4)),
                   theta=float(rng.uniform(-0.5, 0.5)), curves=curves)

    @classmethod
    def example_diff_sq(cls, prop: str = "log_spin") -> "PairLaw":
        """The user's example: F = q * 1/2 (H1 - H2)^2 with gravity-like
        1/r^2 falloff; H = standardized spin."""
        return cls(form="diff_sq", sign=+1.0,
                   hidden=HiddenVariable({prop: 1.0}),
                   radial=RandomCurve.constant(1.0))

    # -- the symmetric kernel ------------------------------------------------
    def g(self, H1: np.ndarray, H2: np.ndarray) -> np.ndarray:
        if self.form == "diff_sq":
            return 0.5 * (H1 - H2) ** 2
        if self.form == "inv_diff":
            return 1.0 / (np.abs(H1 - H2) + self.eps)
        if self.form == "product":
            return H1 * H2                        # signed: attract/repel mix
        if self.form == "sum_thresh":
            return 1.0 / (1.0 + np.exp(-(H1 + H2 - self.theta) / 0.3))
        c, s = self.curves                        # general symmetric kernel
        return c(H1) * c(H2) + s(np.abs(H1 - H2))

    def h_r(self, r_mpc: np.ndarray) -> np.ndarray:
        """Radial profile: gravity-like 1/r^2 times a free reshaping curve
        (softened below 0.3 Mpc)."""
        r = np.maximum(r_mpc, 0.3)
        return self.radial(np.log10(r)) / r ** 2

    def describe(self) -> str:
        base = {"diff_sq": "1/2 (H1-H2)^2",
                "inv_diff": f"1/(|H1-H2|+{self.eps:.2f})",
                "product": "H1*H2",
                "sum_thresh": f"sig(H1+H2-{self.theta:.2f})",
                "random_sym": "c(H1)c(H2)+s(|H1-H2|)"}[self.form]
        return (f"F = {self.sign:+.0f} * {base} * h(r),   "
                f"H = {self.hidden.describe()}")

    def meta(self) -> dict:
        Hg = np.linspace(-2.5, 2.5, 21)
        G = self.g(Hg[:, None], Hg[None, :])
        return dict(pair_form=self.form, sign=self.sign,
                    hidden_desc=self.hidden.describe(),
                    law_desc=self.describe(),
                    g_grid=dict(H=Hg.tolist(), g=G.tolist()),
                    h_curve=self.radial.grid())

    def fit(self, H: np.ndarray) -> None:
        """Hook for population-dependent laws (no-op for smooth kernels)."""


@dataclasses.dataclass
class DiscretePairLaw(PairLaw):
    """The simplified law: the force acts on QUANTILE CLASSES, not on the
    continuous hidden variable.  g(H1, H2) = G[class(H1), class(H2)] — a
    symmetric K x K coupling TABLE (K=5: 15 free numbers).  The
    classification you display IS the structure the force uses; recovering
    the law = estimating a small matrix, and the class partition of the
    catalog is exact ground truth."""
    n_classes: int = 5
    G: Optional[np.ndarray] = None       # symmetric (K, K) coupling table
    edges: Optional[np.ndarray] = None   # fitted quantile edges over H

    @classmethod
    def example_diff_sq_classes(cls, prop: str = "log_spin", K: int = 5
                                ) -> "DiscretePairLaw":
        """F = q * 1/2 (z_a - z_b)^2 on class indices — the user's example,
        discretized: same-class pairs feel nothing, opposite extremes the
        most."""
        z = (np.arange(K) - (K - 1) / 2) / max((K - 1) / 2, 1)
        G = 0.5 * (z[:, None] - z[None, :]) ** 2
        return cls(form="table", sign=+1.0,
                   hidden=HiddenVariable({prop: 1.0}),
                   radial=RandomCurve.constant(1.0), n_classes=K, G=G)

    @classmethod
    def random_discrete(cls, rng, K: int = 5) -> "DiscretePairLaw":
        A = rng.normal(0, 1, (K, K))
        G = 0.5 * (A + A.T)                      # symmetric: third law
        radial = RandomCurve(rng, -0.5, 1.5,
                             ell=float(rng.uniform(0.8, 2.0)),
                             sigma=float(rng.uniform(0.3, 0.8)), x_ref=0.5)
        return cls(form="table", sign=float(rng.choice([-1.0, 1.0])),
                   hidden=HiddenVariable.random(rng), radial=radial,
                   n_classes=K, G=G)

    def fit(self, H: np.ndarray) -> None:
        self.edges = np.quantile(H, np.linspace(0, 1,
                                                self.n_classes + 1))[1:-1]

    def classes_of(self, H: np.ndarray) -> np.ndarray:
        assert self.edges is not None, "call fit(H) on the catalog first"
        return np.clip(np.digitize(H, self.edges), 0, self.n_classes - 1)

    def g(self, H1: np.ndarray, H2: np.ndarray) -> np.ndarray:
        return self.G[self.classes_of(H1), self.classes_of(H2)]

    def describe(self) -> str:
        return (f"F = {self.sign:+.0f} * G[c1,c2] ({self.n_classes}x"
                f"{self.n_classes} table) * h(r),   class(H), "
                f"H = {self.hidden.describe()}")

    def meta(self) -> dict:
        return dict(pair_form="table", sign=self.sign,
                    n_classes=self.n_classes,
                    hidden_desc=self.hidden.describe(),
                    law_desc=self.describe(),
                    G_table=self.G.tolist(),
                    class_edges=(self.edges.tolist()
                                 if self.edges is not None else None),
                    h_curve=self.radial.grid())


# ----------------------------------------------------------------------------
# apply the pair force to a sampled galaxy population (chunked O(n^2))
# ----------------------------------------------------------------------------

def pair_kick(pos_mpc: np.ndarray, H: np.ndarray, law: PairLaw,
              r_cut: float = 20.0, chunk: int = 512) -> np.ndarray:
    """Net specific force on each galaxy from all others (within r_cut).
    Returns raw (unnormalised) 3-vectors; symmetric g + central direction
    => Newton's third law => sum over the population ~ 0."""
    n = len(pos_mpc)
    acc = np.zeros((n, 3))
    for s0 in range(0, n, chunk):
        e0 = min(n, s0 + chunk)
        d = pos_mpc[None, :, :] - pos_mpc[s0:e0, None, :]     # i -> j
        r = np.linalg.norm(d, axis=-1)
        np.clip(r, 1e-6, None, out=r)
        m = (r < r_cut)
        m[np.arange(e0 - s0), np.arange(s0, e0)] = False
        w = np.where(m, law.sign * law.g(H[s0:e0, None], H[None, :])
                     * law.h_r(r) / r, 0.0)
        acc[s0:e0] = (w[..., None] * d).sum(axis=1)
    return acc


class PairCoupledWeb:
    """LCDM web + invented pairwise dark interaction on the galaxy sample.

    kick_frac: rms velocity kick as a fraction of the base sigma_v — the
    'strength of dark energy' dial.  dx = dv / (H0 f): one Zel'dovich-
    consistent response step."""

    def __init__(self, law: PairLaw, seed: int = 7, grid: int = 64,
                 box_mpc: float = 75.0, kick_frac: float = 0.4):
        self.law = law
        self.base = DarkWeb(ARCHETYPES["LCDM"], seed=seed, grid=grid,
                            box_mpc=box_mpc)
        self.seed = seed
        self.kick_frac = kick_frac
        self._cat: Optional[dict] = None

    # ------------------------------------------------------------------
    # the universe as a FIXED, FINITE galaxy catalog (built once):
    # the pair interaction acts among the ACTUAL galaxies of the universe,
    # and a training sample is a complete contiguous VOLUME of it —
    # never a scatter of points subsampled from everywhere.  Sparsity is
    # added later, as masks (that is an observation effect, not a property
    # of the universe).
    # ------------------------------------------------------------------
    def catalog(self, n_gal: int = 3200) -> dict:
        if self._cat is not None:
            return self._cat
        R = self.base.realize()
        rng = np.random.default_rng(np.random.SeedSequence(
            entropy=self.seed, spawn_key=(555001,)))
        p = R["rho"] ** 1.5
        p = p / p.sum()
        idx = rng.choice(R["x"].shape[0], size=n_gal, replace=False, p=p)
        pos = R["x"][idx]                          # absolute box coords, Mpc
        vel_base = R["v"][idx].copy()
        env = R["env"][idx].copy()
        rho_rank = R["rho"][idx].argsort().argsort() / max(n_gal - 1, 1)
        props = make_properties(rng, rho_rank, env.astype(float))
        H = self.law.hidden(props)
        self.law.fit(H)                     # quantile edges for class laws
        acc = pair_kick(pos, H, self.law)
        rms = np.sqrt((acc ** 2).sum(1).mean()) + 1e-30
        sig_v = np.sqrt((vel_base ** 2).sum(1).mean())
        dv = acc * (self.kick_frac * sig_v / rms)
        # NOTE: pos_init is the pre-kick configuration the force acted on —
        # available to the designer for validation, NOT to an observer.
        # No box-wrap: fitting code treats positions as non-periodic.
        self._cat = dict(pos=pos + dv / (H0 * F_LCDM),
                         pos_init=pos.copy(),
                         vel=vel_base + dv, vel_base=vel_base, env=env,
                         props=props, H=H, dv=dv)
        return self._cat

    def sample_volume(self, draw: int = 0, n: int = 60
                      ) -> Tuple[Sample, np.ndarray]:
        """A volume snapshot: the n galaxies nearest to a seeded center —
        i.e. EVERY galaxy inside a ball whose radius adapts to the local
        density (N=60 in a node is a small ball; in a void, a huge one —
        extent itself is a feature, as everywhere in this project).
        Returns (Sample, catalog indices).  Complete by construction;
        apply hierarchy.py masks afterwards for the sparse/inpainting task."""
        cat = self.catalog()
        L = self.base.box
        rng = np.random.default_rng(np.random.SeedSequence(
            entropy=self.seed, spawn_key=(666001, draw)))
        center = cat["pos"][rng.integers(len(cat["pos"]))]
        rel = (cat["pos"] - center + L / 2) % L - L / 2
        d = np.linalg.norm(rel, axis=1)
        take = np.argsort(d)[:n]
        r_n = float(d[take[-1]])
        pr = cat["props"]
        s = Sample(rel[take] * MPC, cat["vel"][take].copy(),
                   pr["log_mass"][take].copy(),
                   np.full(len(take), LABELS["GALAXY"], np.int64),
                   cat["env"][take].copy(),
                   np.full(len(take), -1, np.int64),
                   TIERS["web"], -1, draw,
                   meta=dict(mode="pair_volume", n=int(n),
                             radius_mpc=r_n, center_mpc=center.tolist(),
                             complete=True, kick_frac=self.kick_frac,
                             **self.law.meta(),
                             props={k: v[take].tolist()
                                    for k, v in pr.items()}))
        return s, take

    def sample(self, draw: int = 0, n: int = 4000, bias: float = 1.5,
               return_hidden: bool = False):
        R = self.base.realize()
        rng = np.random.default_rng(np.random.SeedSequence(
            entropy=self.seed, spawn_key=(777000, draw)))
        p = R["rho"] ** bias
        p = p / p.sum()
        idx = rng.choice(R["x"].shape[0], size=min(n, R["x"].shape[0]),
                         replace=False, p=p)
        L = self.base.box
        pos = R["x"][idx] - L / 2
        vel = R["v"][idx].copy()
        env = R["env"][idx].copy()
        rho_rank = R["rho"][idx].argsort().argsort() / max(idx.size - 1, 1)
        props = make_properties(rng, rho_rank, env.astype(float))
        H = self.law.hidden(props)
        self.law.fit(H)

        acc = pair_kick(pos, H, self.law)
        rms = np.sqrt((acc ** 2).sum(1).mean()) + 1e-30
        sig_v = np.sqrt((vel ** 2).sum(1).mean())
        dv = acc * (self.kick_frac * sig_v / rms)
        vel_base = vel.copy()
        vel = vel + dv
        pos = pos + dv / (H0 * F_LCDM)

        s = Sample(pos * MPC, vel, props["log_mass"],
                   np.full(idx.size, LABELS["GALAXY"], np.int64),
                   env, np.full(idx.size, -1, np.int64),
                   TIERS["web"], -1, draw,
                   meta=dict(mode="pair", box_mpc=L,
                             kick_frac=self.kick_frac, **self.law.meta(),
                             props={k: v.tolist() for k, v in props.items()}))
        if return_hidden:
            return s, props, H, dv, vel_base
        return s, props


# ----------------------------------------------------------------------------
# ground-truth recovery: read g(H1, H2) back out of pair kinematics
# ----------------------------------------------------------------------------

def recover_pair_kernel(pos_pc: np.ndarray, vel: np.ndarray, H: np.ndarray,
                        r_max_mpc: float = 8.0, n_bins: int = 8,
                        vel_base: Optional[np.ndarray] = None
                        ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Mean radial relative velocity of close pairs, binned on (H1, H2):
    attractive kernel -> pairs approach -> negative v_rad.  Returns
    (H bin centers, matrix, pair counts).

    With vel_base (the matched no-dark-energy velocities) the LCDM flow is
    subtracted — the DESIGNER's ground truth.  Without it, the statistic is
    what an OBSERVER (or the encoder) gets: same signal, diluted by gravity
    — the gap between the two is the room the latents have to win."""
    pos = pos_pc / MPC
    n = len(pos)
    vv = vel if vel_base is None else vel - vel_base
    d = pos[None, :, :] - pos[:, None, :]
    r = np.linalg.norm(d, axis=-1)
    iu = np.triu_indices(n, k=1)
    close = r[iu] < r_max_mpc
    i, j = iu[0][close], iu[1][close]
    rhat = d[i, j] / r[i, j][:, None]
    v_rad = ((vv[j] - vv[i]) * rhat).sum(1)        # <0: approaching
    qs = np.quantile(H, np.linspace(0, 1, n_bins + 1))
    b1 = np.clip(np.digitize(H[i], qs[1:-1]), 0, n_bins - 1)
    b2 = np.clip(np.digitize(H[j], qs[1:-1]), 0, n_bins - 1)
    M = np.zeros((n_bins, n_bins))
    C = np.zeros((n_bins, n_bins))
    np.add.at(M, (b1, b2), v_rad); np.add.at(M, (b2, b1), v_rad)
    np.add.at(C, (b1, b2), 1.0); np.add.at(C, (b2, b1), 1.0)
    M = M / np.maximum(C, 1)
    ctr = 0.5 * (qs[:-1] + qs[1:])
    return ctr, M, C


def recover_pair_table(pos_pc: np.ndarray, vel: np.ndarray,
                       cls: np.ndarray, K: int, r_max_mpc: float = 8.0,
                       vel_base: Optional[np.ndarray] = None
                       ) -> Tuple[np.ndarray, np.ndarray]:
    """Class-exact version of recover_pair_kernel: mean radial relative
    velocity of close pairs binned directly on (class_i, class_j).
    Returns (K x K approach matrix, pair counts) — directly comparable to
    the injected coupling table G."""
    pos = pos_pc / MPC
    n = len(pos)
    vv = vel if vel_base is None else vel - vel_base
    d = pos[None, :, :] - pos[:, None, :]
    r = np.linalg.norm(d, axis=-1)
    iu = np.triu_indices(n, k=1)
    close = r[iu] < r_max_mpc
    i, j = iu[0][close], iu[1][close]
    rhat = d[i, j] / r[i, j][:, None]
    v_rad = ((vv[j] - vv[i]) * rhat).sum(1)
    M = np.zeros((K, K))
    C = np.zeros((K, K))
    np.add.at(M, (cls[i], cls[j]), v_rad)
    np.add.at(M, (cls[j], cls[i]), v_rad)
    np.add.at(C, (cls[i], cls[j]), 1.0)
    np.add.at(C, (cls[j], cls[i]), 1.0)
    return M / np.maximum(C, 1), C


def table_recovery_corr(law: "DiscretePairLaw", M: np.ndarray,
                        C: np.ndarray, min_count: int = 25) -> float:
    ok = C >= min_count
    if ok.sum() < 4:
        return float("nan")
    return float(np.corrcoef(law.G[ok].ravel(),
                             (-law.sign * M[ok]).ravel())[0, 1])


def kernel_recovery_corr(law: PairLaw, ctr, M, C, min_count: int = 25
                         ) -> float:
    """Correlation between injected g and the recovered approach-rate map
    (well-sampled bins only).  Attractive (+): approach ~ +g."""
    G = law.g(ctr[:, None], ctr[None, :])
    ok = (C >= min_count) & np.isfinite(G) & np.isfinite(M)
    if ok.sum() < 4:
        return float("nan")
    return float(np.corrcoef(G[ok].ravel(),
                             (-law.sign * M[ok]).ravel())[0, 1])


if __name__ == "__main__":
    print("== example: F = +1/2 (H1-H2)^2 / r^2,  H = spin ==")
    law = PairLaw.example_diff_sq("log_spin")
    web = PairCoupledWeb(law, seed=7, grid=48, kick_frac=0.5)
    s, props, H, dv, vb = web.sample(n=2500, return_hidden=True)
    print(f"  law: {law.describe()}")
    print(f"  momentum |sum dv| / sum |dv| = "
          f"{np.linalg.norm(dv.sum(0)) / np.abs(dv).sum():.2e}  "
          f"(third law: ~0)")
    c_obs = kernel_recovery_corr(law, *recover_pair_kernel(s.pos, s.vel, H))
    c_tru = kernel_recovery_corr(law, *recover_pair_kernel(s.pos, s.vel, H,
                                                           vel_base=vb))
    print(f"  kernel recovery: matched-baseline = {c_tru:+.3f}   "
          f"observer (LCDM flow not subtracted) = {c_obs:+.3f}")

    print("== random pair laws ==")
    for i in range(3):
        rng = np.random.default_rng(np.random.SeedSequence(
            entropy=7, spawn_key=(888, i)))
        law = PairLaw.random(rng)
        web = PairCoupledWeb(law, seed=7, grid=48, kick_frac=0.5)
        s, props, H, dv, vb = web.sample(n=2200, return_hidden=True)
        c_obs = kernel_recovery_corr(law, *recover_pair_kernel(s.pos, s.vel,
                                                               H))
        c_tru = kernel_recovery_corr(law, *recover_pair_kernel(
            s.pos, s.vel, H, vel_base=vb))
        print(f"  law {i}: {law.describe()}")
        print(f"          recovery: matched = {c_tru:+.3f}   "
              f"observer = {c_obs:+.3f}")

    print("== DISCRETE class-table laws (the simplified default) ==")
    law = DiscretePairLaw.example_diff_sq_classes("log_spin", K=5)
    web = PairCoupledWeb(law, seed=7, grid=48, kick_frac=0.5)
    s, props, H, dv, vb = web.sample(n=2500, return_hidden=True)
    cls = law.classes_of(H)
    Mm, Cm = recover_pair_table(s.pos, s.vel, cls, 5, vel_base=vb)
    Mo, Co = recover_pair_table(s.pos, s.vel, cls, 5)
    print(f"  law: {law.describe()}")
    print(f"  momentum |sum dv|/sum|dv| = "
          f"{np.linalg.norm(dv.sum(0)) / np.abs(dv).sum():.2e}")
    print(f"  table recovery: matched = "
          f"{table_recovery_corr(law, Mm, Cm):+.3f}   observer = "
          f"{table_recovery_corr(law, Mo, Co):+.3f}")
    print("  injected G:            recovered (matched, -approach):")
    R5 = -law.sign * Mm
    for a in range(5):
        print("   " + " ".join(f"{law.G[a, b]:6.2f}" for b in range(5))
              + "     " + " ".join(f"{R5[a, b]:6.1f}" for b in range(5)))
    for i in range(2):
        rng = np.random.default_rng(np.random.SeedSequence(
            entropy=7, spawn_key=(999, i)))
        law = DiscretePairLaw.random_discrete(rng, K=5)
        web = PairCoupledWeb(law, seed=7, grid=48, kick_frac=0.5)
        s, props, H, dv, vb = web.sample(n=2200, return_hidden=True)
        cls = law.classes_of(H)
        Mm, Cm = recover_pair_table(s.pos, s.vel, cls, 5, vel_base=vb)
        Mo, Co = recover_pair_table(s.pos, s.vel, cls, 5)
        print(f"  random table {i}: H = {law.hidden.describe():<40} "
              f"matched = {table_recovery_corr(law, Mm, Cm):+.3f}   "
              f"observer = {table_recovery_corr(law, Mo, Co):+.3f}")

    print("== volume snapshots (complete contiguous volumes, not scattered "
          "subsamples) ==")
    law = PairLaw.example_diff_sq("log_spin")
    web = PairCoupledWeb(law, seed=7, grid=48, kick_frac=0.5)
    for n in (60, 240, 1000):
        radii = [web.sample_volume(draw=d, n=n)[0].meta["radius_mpc"]
                 for d in range(8)]
        print(f"  N = {n:>5}: ball radius across 8 draws = "
              f"{min(radii):5.1f} .. {max(radii):5.1f} Mpc  "
              f"(adapts to local density)")

    print("== property confounding (why identification is non-trivial) ==")
    import itertools
    Pm = np.array([props[p] for p in PROPS])
    C = np.corrcoef(Pm)
    print("  corr matrix (upper): " + ", ".join(
        f"{a}-{b}={C[i, j]:+.2f}"
        for (i, a), (j, b) in itertools.combinations(enumerate(PROPS), 2)
        if abs(C[i, j]) > 0.4))
