"""
galaxy_classes.py
=================

Galactic scale and up, only: gravity + dark energy, with GALAXY
CLASSIFICATION as the handle on the unknown coupling.

The idea being tested (user's hypothesis): dark energy is not a universal
fixed force — it may couple to some property of galaxies we cannot observe
directly.  Galaxy CLASSIFICATION is an observable correlate of that
property, so we use the classification as a PROXY: prescribe a known force
that couples through the class, train latents on the data, then ask the
latents for the hidden equation.

Two causal directions are implemented, because the hypothesis contains
both and telling them apart IS the science:

  mode="proxy"  (class -> force):  each galaxy carries a hidden coupling
      q = g(class) + scatter; its displacement/velocity gets q times the
      fifth-force field.  Class CAUSES kinematics.
  mode="fossil" (force -> class):  the force is class-blind (environment /
      screening physics), but classes are assigned from the local force
      history — galaxies are SHAPED by dark energy and the classification
      is its fossil record.  Class only CORRELATES with kinematics.

The two produce near-identical bulk statistics (classes correlate with
environment either way — the morphology–density relation) and are only
separable by a conditional test: control for environment + local density
and check whether the class–kinematics correlation SURVIVES (proxy) or
DIES (fossil).  That partial correlation is the falsification test the
latents must internalise.

Classification: 9 Hubble classes with (approximate) observed local-universe
fractions and a Dressler-like morphology–density relation per web
environment.  Every class maps to generator parameters (bulge/disk/arm
weights, pitch angle, bar), so the class is READABLE FROM THE POINT CLOUD
GEOMETRY — an encoder can classify without labels, which is exactly what
"classification as proxy" needs.
"""
from __future__ import annotations

import dataclasses
from typing import Dict, Optional, Tuple

import numpy as np

from astro_synth import (Sample, Galaxy, Config, LABELS, ENV, MORPH, TIERS,
                         KPC, MPC, _rng, unit_vectors, powerlaw_radii)
from dark_energy import DarkWeb, Cosmology, ARCHETYPES, growth, H0

# ----------------------------------------------------------------------------
# the classification: classes, T-types, colors, observed distributions
# ----------------------------------------------------------------------------

CLASSES = ["E", "S0", "Sa", "Sb", "Sc", "SBa", "SBb", "SBc", "Irr"]
CLASS_ID = {c: i for i, c in enumerate(CLASSES)}

# numerical Hubble stage (de Vaucouleurs T): the 1-D coordinate along the
# sequence.  Early (E) -> late (Irr).  Barred = same stage as unbarred.
T_TYPE = {"E": -5.0, "S0": -2.0, "Sa": 1.0, "Sb": 3.0, "Sc": 6.0,
          "SBa": 1.0, "SBb": 3.0, "SBc": 6.0, "Irr": 9.0}

# real galaxies redden toward early types: use that as the palette
CLASS_COLORS = {
    "E": "#c0392b", "S0": "#e67e22",
    "Sa": "#d4ac0d", "SBa": "#9a7d0a",
    "Sb": "#58d68d", "SBb": "#1e8449",
    "Sc": "#5dade2", "SBc": "#21618c",
    "Irr": "#af7ac5",
}

# approximate local-universe field fractions (RC3-like, rounded)
FIELD_FRACTIONS = np.array([0.12, 0.20, 0.09, 0.14, 0.22,
                            0.05, 0.08, 0.06, 0.04])

# Dressler-like morphology–density relation: P(class | environment).
# Rows: VOID, WALL, FILAMENT, NODE (astro_synth env codes 0..3); rows sum 1.
DRESSLER = np.array([
    #  E     S0    Sa    Sb    Sc    SBa   SBb   SBc   Irr
    [0.03, 0.07, 0.05, 0.13, 0.30, 0.03, 0.08, 0.12, 0.19],   # void
    [0.07, 0.15, 0.08, 0.15, 0.25, 0.04, 0.09, 0.09, 0.08],   # wall
    [0.12, 0.22, 0.10, 0.15, 0.18, 0.05, 0.08, 0.06, 0.04],   # filament
    [0.35, 0.38, 0.07, 0.06, 0.04, 0.04, 0.03, 0.01, 0.02],   # node
])

T_ARR = np.array([T_TYPE[c] for c in CLASSES])


# ----------------------------------------------------------------------------
# class-conditioned galaxy entities (the class is visible as GEOMETRY)
# ----------------------------------------------------------------------------

# per class: (pitch range deg, bulge weight range, arm weight, barred)
CLASS_GEOMETRY = {
    "Sa": ((5, 12), (0.30, 0.42), 0.22, False),
    "Sb": ((12, 20), (0.15, 0.28), 0.26, False),
    "Sc": ((20, 30), (0.05, 0.13), 0.30, False),
    "SBa": ((5, 12), (0.28, 0.40), 0.20, True),
    "SBb": ((12, 20), (0.14, 0.26), 0.24, True),
    "SBc": ((20, 30), (0.05, 0.12), 0.28, True),
}


def build_classed_galaxy(master: int, idx: int, cfg: Config,
                         hubble: str) -> Galaxy:
    """A Galaxy entity whose parameters realise a given Hubble class, so an
    encoder can recover the class from the point cloud alone."""
    rng = _rng(master, TIERS["galaxy"], 50000 + idx)
    uid = TIERS["galaxy"] * 100000 + 50000 + idx
    p: Dict = dict()
    chi, spin, trailing = 0, 0, True

    if hubble == "E":
        morph = MORPH["ELLIPTICAL"]
        p["a"] = rng.uniform(1.0, 4.0) * KPC
        p["Rmax"] = rng.uniform(6, 10) * p["a"]
        ell = rng.uniform(0.0, 0.6)                    # E0..E6
        p["axes"] = [1.0, 1.0 - 0.6 * ell, 1.0 - ell]
        p["sigma_v"] = rng.uniform(120, 260)
        p["halo_gamma"] = rng.uniform(2.3, 2.9)
        p["halo_rmax"] = p["Rmax"] * rng.uniform(1.2, 2.0)
        w = dict(bulge=0.85, halo=0.15)
    elif hubble == "Irr":
        morph = MORPH["IRREGULAR"]
        n_cl = int(rng.integers(2, 6))
        p["clumps"] = [dict(c=(rng.uniform(-1, 1, 3) * 2.5 * KPC).tolist(),
                            a=rng.uniform(0.3, 1.2) * KPC,
                            wgt=rng.uniform(0.5, 1.5)) for _ in range(n_cl)]
        p["env_a"] = rng.uniform(2.5, 5.0) * KPC
        p["sigma_v"] = rng.uniform(30, 80)
        w = dict(clumps=0.7, env=0.3)
    else:
        barred = hubble.startswith("SB")
        morph = MORPH["BARRED"] if barred else MORPH["SPIRAL"]
        p["Rd"] = rng.uniform(2.0, 5.0) * KPC
        p["zd"] = rng.uniform(0.15, 0.45) * KPC
        p["Rmax"] = rng.uniform(2.5, 3.5) * p["Rd"]
        p["bulge_a"] = rng.uniform(0.3, 1.2) * KPC
        p["n_arms"] = int(rng.choice([2, 2, 2, 3, 4]))
        chi = int(rng.choice([-1, 1]))
        trailing = rng.random() > 0.10
        spin = -chi if trailing else chi
        p["arm_sigma"] = rng.uniform(0.25, 0.6) * KPC
        p["phi0"] = rng.uniform(0, 2 * np.pi)
        p["halo_gamma"] = rng.uniform(2.2, 2.8)
        p["halo_rmax"] = rng.uniform(5, 9) * p["Rd"]
        p["n_gc"] = int(rng.integers(3, 9))
        gc_r = powerlaw_radii(rng, p["n_gc"], p["halo_gamma"], 2 * KPC,
                              p["halo_rmax"])
        p["gc_centers"] = (gc_r[:, None] * unit_vectors(rng, p["n_gc"])
                           ).tolist()
        if hubble == "S0":
            p["pitch"] = np.deg2rad(10.0)              # unused (no arms)
            p["r0_arm"] = p["Rd"]
            b = rng.uniform(0.32, 0.42)
            w = dict(bulge=b, disk=0.90 - b, halo=0.10)
        else:
            (p_lo, p_hi), (b_lo, b_hi), arm_w, barred = CLASS_GEOMETRY[hubble]
            p["pitch"] = np.deg2rad(rng.uniform(p_lo, p_hi))
            b = rng.uniform(b_lo, b_hi)
            if barred:
                p["bar_a"] = rng.uniform(1.5, 3.5) * KPC
                p["bar_b"] = p["bar_a"] * rng.uniform(0.25, 0.45)
                p["bar_c"] = p["bar_a"] * rng.uniform(0.15, 0.30)
                p["bar_phi"] = rng.uniform(0, np.pi)
                p["r0_arm"] = p["bar_a"]
                w = dict(bulge=b, bar=0.16, arms=arm_w,
                         disk=max(0.84 - b - arm_w - 0.16, 0.15), halo=0.10)
            else:
                p["r0_arm"] = rng.uniform(0.6, 1.2) * KPC
                w = dict(bulge=b, arms=arm_w,
                         disk=max(0.90 - b - arm_w, 0.20), halo=0.10)
        p["theta_max"] = (np.log(p["Rmax"] / p["r0_arm"])
                          / np.tan(p["pitch"]))
    tot = sum(w.values())
    w = {k: v / tot for k, v in w.items()}
    p["M_star"] = 10 ** rng.uniform(10.0, 11.05)
    p["f_dm"] = rng.uniform(0.8, 2.5)
    p["m_smbh"] = 2e-3 * w.get("bulge", 0.10) * p["M_star"] \
        * 10 ** rng.normal(0.0, 0.25)
    p["hubble"] = hubble
    return Galaxy(uid, morph, chi, spin, trailing, p, w)


# ----------------------------------------------------------------------------
# class assignment on the web
# ----------------------------------------------------------------------------

def assign_classes(env: np.ndarray, rng: np.random.Generator,
                   tilt: Optional[np.ndarray] = None, gamma: float = 1.2
                   ) -> np.ndarray:
    """Vectorised P(class | env), optionally tilted by a per-point force
    fossil `tilt` (>=0, rms ~1): stronger historical force -> earlier types
    (earlier collapse), implemented as logit shift exp(-gamma*tilt*T/9)."""
    probs = DRESSLER[np.clip(env, 0, 3)]                     # (n, 9)
    if tilt is not None:
        probs = probs * np.exp(-gamma * np.clip(tilt, 0, 5)[:, None]
                               * T_ARR[None, :] / 9.0)
    probs = probs / probs.sum(1, keepdims=True)
    u = rng.random(len(env))
    return (probs.cumsum(1) < u[:, None]).sum(1).astype(np.int64)


# default hidden coupling: monotone in Hubble stage — late types (loosely
# bound, gas-rich) couple fully, ellipticals are immune.  Replaceable by any
# function of T (e.g. a law_forge RandomCurve) — that IS the hidden dark
# energy equation to reconstruct.
def default_coupling(T: np.ndarray) -> np.ndarray:
    return (np.asarray(T, dtype=float) + 5.0) / 14.0


# ----------------------------------------------------------------------------
# the class-coupled web
# ----------------------------------------------------------------------------

class ClassCoupledWeb(DarkWeb):
    """Matched-ICs web where dark energy acts through galaxy classes.

    mode="proxy":  X_i = q + psi_L + q_i * (psi_A - psi_L),  q_i = g(T_i)+eps
    mode="fossil": X_i = screened-archetype physics (class-blind);
                   classes tilted by the local force history.
    mode="null":   LCDM physics, pure Dressler classes (control).

    The fifth-force field psi_A comes from `cosmo` (default: a strong
    f(R)-like archetype).  `coupling` is any function T -> q; its
    reconstruction from data is task (b).
    """

    def __init__(self, mode: str = "proxy", seed: int = 7, grid: int = 64,
                 box_mpc: float = 75.0, amp: float = 2.2,
                 cosmo: Optional[Cosmology] = None,
                 coupling=default_coupling, q_scatter: float = 0.18,
                 gamma_fossil: float = 1.2):
        base = cosmo or Cosmology("FIFTH", "class-coupled fifth force",
                                  mu_amp=0.9, k_c=0.35, mu_shape="highk")
        super().__init__(base, seed=seed, grid=grid, box_mpc=box_mpc,
                         amp=amp, norm="primordial")
        self.mode = mode
        self.coupling = coupling
        self.q_scatter = q_scatter
        self.gamma_fossil = gamma_fossil

    def realize(self) -> dict:
        if self._cache is not None:
            return self._cache
        rng, white, Ks, k2, kmag, Pk, cell = self._white_and_kgrid()
        Ng, L = self.grid, self.box
        dk = np.fft.fftn(white) * np.sqrt(Pk)

        k_tab = np.geomspace(2 * np.pi / L * 0.5, np.pi / cell * 2.0, 48)
        gL = growth(ARCHETYPES["LCDM"], k_tab)
        gA = growth(self.cosmo, k_tab)
        Rg = np.interp(kmag.ravel(), k_tab, gA["D"] / gL["D"]
                       ).reshape(kmag.shape)
        fg = np.interp(kmag.ravel(), k_tab, gA["f"]).reshape(kmag.shape)
        f_L = float(gL["f"][0])

        psi_L = self._psi_from(dk, Ks, k2)
        scale = self.amp * cell / np.sqrt((psi_L ** 2).sum(-1).mean())
        dk = dk * scale
        psi_L = psi_L * scale
        psi_A = self._psi_from(dk, Ks, k2, kernel=Rg)
        vel_L = psi_L * H0 * f_L
        vel_A = self._psi_from(dk, Ks, k2, kernel=Rg * fg) * H0

        # env from the LCDM field (Lagrangian environment; matched anchor)
        def eigenvalues(field):
            Tij = np.empty((Ng, Ng, Ng, 3, 3))
            fk = [np.fft.fftn(field[..., i]) for i in range(3)]
            for i in range(3):
                for j in range(i, 3):
                    d = np.fft.ifftn(1j * Ks[j] * fk[i]).real
                    Tij[..., i, j] = -d
                    Tij[..., j, i] = -d
            return np.linalg.eigvalsh(Tij.reshape(-1, 3, 3)) \
                     .reshape(Ng, Ng, Ng, 3)
        lam = eigenvalues(psi_L)
        lam_th = 0.35 * lam[..., 2].std()
        env = (lam > lam_th).sum(-1).reshape(-1).astype(np.int64)

        dpsi = (psi_A - psi_L).reshape(-1, 3)
        dvel = (vel_A - vel_L).reshape(-1, 3)
        boost = np.linalg.norm(dpsi, axis=1)
        boost = boost / (boost.std() + 1e-30)
        # smoothed linear density: a LOCATION observable (all modes)
        delta = np.fft.ifftn(dk).real
        W = np.exp(-k2 * (2.0 * cell) ** 2)
        d_s = np.fft.ifftn(np.fft.fftn(delta) * W).real
        d_s = (d_s / d_s.std()).reshape(-1)

        if self.mode == "proxy":
            cls = assign_classes(env, rng)                    # pure Dressler
            q = self.coupling(T_ARR[cls]) \
                + rng.normal(0, self.q_scatter, len(cls))
            q = np.clip(q, 0.0, 1.5)
            psi = psi_L.reshape(-1, 3) + q[:, None] * dpsi
            vel = vel_L.reshape(-1, 3) + q[:, None] * dvel
        elif self.mode == "fossil":
            S = 1.0 / (1.0 + np.exp((d_s - 0.4) / 0.35))      # screened force
            psi = psi_L.reshape(-1, 3) + S[:, None] * dpsi
            vel = vel_L.reshape(-1, 3) + S[:, None] * dvel
            cls = assign_classes(env, rng, tilt=S * boost,
                                 gamma=self.gamma_fossil)
            q = S * boost                                     # hidden history
        else:                                                 # null control
            cls = assign_classes(env, rng)
            q = np.zeros(env.shape)
            psi = psi_L.reshape(-1, 3)
            vel = vel_L.reshape(-1, 3)

        ax = (np.arange(Ng) + 0.5) * cell
        QX, QY, QZ = np.meshgrid(ax, ax, ax, indexing="ij")
        Q = (np.stack([QX, QY, QZ], -1)
             + rng.uniform(-0.5, 0.5, size=(Ng, Ng, Ng, 3)) * cell)
        Qf = Q.reshape(-1, 3)
        Xf = (Qf + psi) % L
        ijk = np.floor(Xf / cell).astype(int) % Ng
        dens = np.zeros((Ng, Ng, Ng))
        np.add.at(dens, (ijk[:, 0], ijk[:, 1], ijk[:, 2]), 1.0)
        rho = dens[ijk[:, 0], ijk[:, 1], ijk[:, 2]]
        dv = np.linalg.norm(vel - vel_L.reshape(-1, 3), axis=1)

        self._cache = dict(x=Xf, v=vel, env=env, rho=rho, dens=dens,
                           cell=cell, q_lagr=Qf, cls=cls, q_hidden=q,
                           dv=dv, boost=boost, delta_lin=d_s,
                           delta_local=(dens[ijk[:, 0], ijk[:, 1],
                                             ijk[:, 2]] / dens.mean() - 1.0))
        return self._cache

    def sample(self, draw: int = 0, n: int = 6000, bias: float = 1.5,
               jitter_mpc: float = 0.25) -> Tuple[Sample, np.ndarray]:
        """Returns (Sample, classes).  Classes also land in meta['hubble'].
        The hidden coupling q is deliberately NOT exported: it is the thing
        to infer."""
        R = self.realize()
        rng = np.random.default_rng(np.random.SeedSequence(
            entropy=self.seed, spawn_key=(4242, {"proxy": 0, "fossil": 1,
                                                 "null": 2}[self.mode],
                                          draw)))
        p = R["rho"] ** bias
        p = p / p.sum()
        idx = rng.choice(R["x"].shape[0], size=min(n, R["x"].shape[0]),
                         replace=False, p=p)
        pos = R["x"][idx] - self.box / 2 \
            + rng.normal(0, jitter_mpc, (idx.size, 3))
        cls = R["cls"][idx]
        rho_rank = R["rho"][idx].argsort().argsort() / max(idx.size - 1, 1)
        log_m = 10.4 + 1.3 * rho_rank + rng.normal(0, 0.35, idx.size)
        s = Sample(pos * MPC, R["v"][idx].copy(), log_m,
                   np.full(idx.size, LABELS["GALAXY"], np.int64),
                   R["env"][idx].copy(), np.full(idx.size, -1, np.int64),
                   TIERS["web"], -1, draw,
                   meta=dict(mode=self.mode, box_mpc=self.box,
                             hubble=cls.tolist()))
        return s, cls


# ----------------------------------------------------------------------------
# the falsification test: does class predict kinematics BEYOND environment?
# ----------------------------------------------------------------------------

def partial_class_kinematics(R: dict, n_bins: int = 6) -> dict:
    """Correlate Hubble stage T with the velocity residual |v - v_LCDM|,
    raw and then conditioned on LOCATION observables — environment, smoothed
    linear density, and fifth-force field strength (all properties of the
    place, not of the galaxy).

    proxy  : class CAUSES the force  -> correlation SURVIVES conditioning
    fossil : force shaped the class  -> location screens it off; partial ~ 0
    That surviving partial correlation is the falsifiable signature the
    latents must learn to compute."""
    T = T_ARR[R["cls"]]
    dv = R["dv"]
    raw = float(np.corrcoef(T, dv)[0, 1]) if dv.std() > 0 else 0.0
    db = np.quantile(R["delta_lin"], np.linspace(0, 1, n_bins + 1))
    bb = np.quantile(R["boost"], np.linspace(0, 1, n_bins + 1))
    cell_id = (np.clip(R["env"], 0, 3) * (n_bins + 2) ** 2
               + np.digitize(R["delta_lin"], db[1:-1]) * (n_bins + 2)
               + np.digitize(R["boost"], bb[1:-1]))
    parts, weights = [], []
    for cid in np.unique(cell_id):
        m = cell_id == cid
        if m.sum() > 150 and dv[m].std() > 1e-12 and T[m].std() > 0:
            parts.append(float(np.corrcoef(T[m], dv[m])[0, 1]))
            weights.append(int(m.sum()))
    partial = float(np.average(parts, weights=weights)) if parts else 0.0
    return dict(raw_corr=raw, partial_corr=partial)


if __name__ == "__main__":
    print("class fractions vs environment (Dressler-like targets):")
    hdr = "".join(f"{c:>6}" for c in CLASSES)
    print(f"  {'env':<10}{hdr}")
    for e, name in enumerate(["void", "wall", "filament", "node"]):
        print(f"  {name:<10}" + "".join(f"{p:6.2f}" for p in DRESSLER[e]))

    print("\ncausal direction test (raw vs environment-controlled "
          "class-kinematics correlation):")
    for mode in ("proxy", "fossil", "null"):
        w = ClassCoupledWeb(mode=mode, seed=7, grid=48)
        R = w.realize()
        c = partial_class_kinematics(R)
        print(f"  {mode:<7} raw corr(T, |dv|) = {c['raw_corr']:+.3f}   "
              f"partial (env+density controlled) = {c['partial_corr']:+.3f}")
    print("  -> proxy keeps the partial correlation (class CAUSES the "
          "force);\n     fossil loses most of it (class only REMEMBERS the "
          "force).")
