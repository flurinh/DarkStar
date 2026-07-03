"""
hidden_laws.py
==============

Prescribed "hidden laws" per tier — the (b) axis of DarkStar.

The visible law is real gravity (Kepler / virial / enclosed-mass rotation
curves / linear growth — validated in scaling_report.txt [A]).  A HIDDEN law
is a controlled deviation we inject and later try to reconstruct from the
latents.  For SNAPSHOT data every force law lives in the speed-radius
relation, so hidden laws are injected as exact velocity transforms on top of
the untouched astro_synth geometry:

    tier 0 planetary : force exponent  F ~ r^-(2+eps)
                       -> v_circ ~ r^-(1+eps)/2.  eps != 0 bends the Kepler
                       decline; recoverable from (v, r) of planets + debris.
    tier 1 cluster   : effective gravitational constant G_eff = geff * G
                       -> v scales by sqrt(geff).  Recoverable from the
                       virial ratio 2T/|W| measured on the visible points.
    tier 2 nbhd      : NO hidden law (deliberate negative control — a pure
                       memorization tier; the physics head must stay silent).
    tier 3 galaxy    : what holds the rotation curve up?
                         DARK_HALO    - the default generator (f_dm halo)
                         MOND         - v from BARYONS ONLY via the simple
                                        interpolating function, a0 knob
                         BARYONS_ONLY - nothing: declining curve
                       Recoverable from v(R) vs the visible mass.
    tier 4 web       : dark-energy archetypes (dark_energy.py) — growth
                       history D(a), growth rate f(k), force law mu(k, a).

Positions are never touched (tiers 0-3), so a position-only encoder is
BLIND to every hidden law by construction: the physics channel of the
latent must be fed by velocities.  (Same lesson as chirality.)

Cost: pure numpy transforms, zero extra generation cost.

Usage:
    from hidden_laws import LAW_REGISTRY, sample_with_law
    s = sample_with_law(universe, "galaxy", i=3, draw=0, law="MOND")
    s.meta["hidden_law"], s.meta["law_params"]   # the regression targets
"""
from __future__ import annotations

import dataclasses
from typing import Dict, Optional

import numpy as np

from astro_synth import (Universe, Sample, Galaxy, galaxy_vc, random_rotation,
                         LABELS, TIERS, G_PC, KPC, _rng)

# MOND acceleration scale a0 = 1.2e-10 m/s^2 in (km/s)^2 / pc
A0_MOND = 3.7

LAW_REGISTRY: Dict[str, Dict[str, dict]] = {
    "planetary": {
        "NEWTON":        dict(eps=0.0),
        "SOFT_GRAVITY":  dict(eps=-0.20),   # force falls slower -> flat-ish v
        "STEEP_GRAVITY": dict(eps=+0.20),   # force falls faster -> steep v
    },
    "cluster": {
        "NEWTON":   dict(geff=1.00),
        "STRONG_G": dict(geff=1.35),
        "WEAK_G":   dict(geff=0.70),
    },
    "neighborhood": {
        "NONE": dict(),                     # negative control
    },
    "galaxy": {
        "DARK_HALO":    dict(),             # generator default (f_dm, SMBH)
        "MOND":         dict(a0=A0_MOND),
        "BARYONS_ONLY": dict(),
    },
    # tier 4 lives in dark_energy.ARCHETYPES (growth-level injection,
    # applied at field generation, not post-hoc)
}


# ----------------------------------------------------------------------------
# per-tier velocity transforms (exact for the circular/virial components)
# ----------------------------------------------------------------------------

def _recentre_momentum(vel: np.ndarray, log_mass: np.ndarray) -> np.ndarray:
    m = 10.0 ** log_mass
    return vel - (m[:, None] * vel).sum(0) / m.sum()


def _law_planetary(s: Sample, params: dict) -> Sample:
    """F ~ r^-(2+eps): scale speeds by (r/r_ref)^(-eps/2) around the median
    orbit radius, then restore momentum conservation."""
    eps = params["eps"]
    if eps == 0.0:
        return s
    r = np.linalg.norm(s.pos, axis=1)
    r_ref = np.median(r[r > 0])
    fac = np.where(r > 0, (np.maximum(r, 1e-12) / r_ref) ** (-eps / 2.0), 1.0)
    s.vel = _recentre_momentum(s.vel * fac[:, None], s.log_mass)
    return s


def _law_cluster(s: Sample, params: dict) -> Sample:
    """G_eff = geff * G: virial equilibrium demands v -> v * sqrt(geff)."""
    s.vel = s.vel * np.sqrt(params["geff"])
    return s


def _law_galaxy(s: Sample, ent: Galaxy, params: dict, law: str) -> Sample:
    """Rescale speeds by v_target(r) / v_current(r).  v_current is the
    generator's enclosed-mass curve (stars + f_dm halo + SMBH); the target
    replaces the invisible mass with the prescribed law."""
    if law == "DARK_HALO":
        return s
    r = np.maximum(np.linalg.norm(s.pos, axis=1), 1.0)
    v_cur = galaxy_vc(ent, r)
    bare = dataclasses.replace(
        ent, params={**ent.params, "f_dm": 0.0, "m_smbh": 0.0})
    v_b = np.maximum(galaxy_vc(bare, r), 1e-3)
    if law == "MOND":
        g_b = v_b ** 2 / r
        g = 0.5 * g_b * (1.0 + np.sqrt(1.0 + 4.0 * params["a0"] / g_b))
        v_tgt = np.sqrt(g * r)
    elif law == "BARYONS_ONLY":
        v_tgt = v_b
    else:
        raise KeyError(law)
    fac = v_tgt / np.maximum(v_cur, 1e-3)
    fac[s.label == LABELS["SMBH"]] = 1.0          # the SMBH itself sits still
    s.vel = s.vel * fac[:, None]
    return s


# ----------------------------------------------------------------------------
# public API
# ----------------------------------------------------------------------------

def sample_with_law(u: Universe, tier: str, i: int, draw: int = 0,
                    law: Optional[str] = None, rotate: bool = True,
                    reflect: bool = False,
                    n_override: Optional[int] = None) -> Sample:
    """astro_synth sample with a hidden law injected.

    The sample is generated UNROTATED (the law transforms need the intrinsic
    radius/plane), transformed, then rotated — so the observed data remains
    randomly oriented and the law is only recoverable from rotation-invariant
    relations, exactly like real physics.
    """
    laws = LAW_REGISTRY.get(tier, {"NONE": dict()})
    if law is None:
        law = list(laws)[0]
    params = laws[law]

    s = u.sample(tier, i, draw, rotate=False, reflect=reflect,
                 n_override=n_override)
    if tier == "planetary":
        s = _law_planetary(s, params)
    elif tier == "cluster":
        s = _law_cluster(s, params)
    elif tier == "galaxy":
        s = _law_galaxy(s, u.galaxies[i], params, law)
    # neighborhood: no-op (negative control)

    if rotate:
        rng = _rng(u.seed, TIERS[tier], i, 5000 + draw)
        Q = random_rotation(rng)
        s.pos = s.pos @ Q.T
        s.vel = s.vel @ Q.T
    s.meta = {**s.meta, "hidden_law": law, "law_params": params}
    return s


def virial_ratio(s: Sample) -> float:
    """Diagnostic: 2T/|W| from the visible points — the recovery observable
    for the cluster G_eff law (returns geff estimate if virialised)."""
    m = 10.0 ** s.log_mass
    T = 0.5 * (m * (s.vel ** 2).sum(1)).sum()
    d = np.linalg.norm(s.pos[:, None, :] - s.pos[None, :, :], axis=-1)
    iu = np.triu_indices(s.n, k=1)
    W = (G_PC * (m[:, None] * m[None, :])[iu] / np.maximum(d[iu], 1e-4)).sum()
    return float(2.0 * T / W)


if __name__ == "__main__":
    u = Universe(master_seed=7, counts=dict(planetary=4, cluster=4,
                                            neighborhood=4, galaxy=8, web=2))
    print("planetary — median speed-radius slope dlnv/dlnr (Kepler = -0.5):")
    for law in LAW_REGISTRY["planetary"]:
        s = sample_with_law(u, "planetary", 0, 0, law)
        r = np.linalg.norm(s.pos, axis=1)
        v = np.linalg.norm(s.vel, axis=1)
        ok = (s.label != LABELS["STAR"]) & (r > 0) & (v > 0)
        slope = np.polyfit(np.log(r[ok]), np.log(v[ok]), 1)[0]
        print(f"  {law:<14} slope = {slope:+.3f}   (theory "
              f"{-0.5 * (1 + LAW_REGISTRY['planetary'][law]['eps']):+.3f})")
    print("cluster — virial ratio 2T/|W| on the VISIBLE draw.  Subsampling"
          " and velocity jitter\n  bias the absolute value (pairs drop"
          " faster than points; jitter inflates T) — the\n  injected geff"
          " is exact in the RATIO to Newton.  De-biasing this is part of"
          " the task:")
    base = virial_ratio(sample_with_law(u, "cluster", 0, 0, "NEWTON"))
    for law in LAW_REGISTRY["cluster"]:
        s = sample_with_law(u, "cluster", 0, 0, law)
        vr = virial_ratio(s)
        print(f"  {law:<14} 2T/|W| = {vr:7.3f}   vs NEWTON = {vr / base:.3f} "
              f"  (injected geff = {LAW_REGISTRY['cluster'][law]['geff']})")
    print("galaxy — v at R = 2 and 12 kpc (disk stars, spiral entity):")
    gi = next(i for i, g in enumerate(u.galaxies) if g.morph in (0, 1))
    for law in LAW_REGISTRY["galaxy"]:
        s = sample_with_law(u, "galaxy", gi, 0, law, n_override=4000)
        r = np.linalg.norm(s.pos, axis=1)
        v = np.linalg.norm(s.vel, axis=1)
        near = (np.abs(r - 2 * KPC) < KPC)
        far = (np.abs(r - 12 * KPC) < 2 * KPC)
        print(f"  {law:<14} v(2kpc) = {np.median(v[near]):6.1f}   "
              f"v(12kpc) = {np.median(v[far]):6.1f} km/s")
