"""
astro_synth.py
==============

Synthetic multi-scale astronomical point-cloud data for the E7 equivariant
autoencoder project.

Five tiers, one absolute coordinate system (parsecs):

    tier 0  planetary   star(+planets+debris)        ~1e-5 .. 5e-4 pc
    tier 1  cluster     bound star cluster           ~0.5  .. 50   pc
    tier 2  neighborhood local stellar volume        ~5    .. 30   pc
    tier 3  galaxy      bulge/disk/arms/bar/halo     ~1e2  .. 1e5  pc
    tier 4  web         cosmic web (Zel'dovich)      ~1e6  .. 1e8  pc

Design contract ("noisy recall"):
    * A *catalog entity* is a fixed, deterministic ground truth (built once
      from the master seed).  This is the thing the model must MEMORIZE.
    * A *draw* is a noisy partial observation of an entity: random orbital
      phases, random subsampling / completeness, positional jitter, random
      proper rotation.  Point count is always in [n_min, n_max] (8..500).
    * Point identity labels (planet / star / BH / NS / SMBH / galaxy /
      debris) + masses + env classes give the latent codes categorical and
      quantitative content that slot POSITIONS alone cannot carry.

Chirality (important):
    A perfectly planar spiral with mid-plane symmetry is ACHIRAL as a 3D
    point set: its mirror image equals a 180-degree flip about an in-plane
    axis.  The true pseudoscalar of a "spiral + climb" object is
    P = (winding sign) * (climb sign).  We therefore make spirals genuinely
    chiral in two independent ways:
      (a) geometric: arms carry a helical climb whose sign is FIXED (+),
          while the winding sign equals chi -> P_geo = chi;
      (b) kinematic: per-point velocities with disk spin s; trailing arms
          (s = -chi) for ~90% of spirals, leading for the rest.
    `reflect=True` in sample() mirrors the draw and flips the reported
    chirality/spin, giving you correctly-labelled parity augmentation.

Everything is deterministic given (master_seed, tier, entity index, draw).
Pure numpy; no torch dependency.
"""

from __future__ import annotations

import dataclasses
import json
import math
from typing import Dict, List, Optional, Tuple

import numpy as np

# ----------------------------------------------------------------------------
# Units and enums
# ----------------------------------------------------------------------------

PC_PER_AU = 4.84813681e-6          # 1 AU in parsec
PC = 1.0
KPC = 1.0e3
MPC = 1.0e6
AU = PC_PER_AU
KMS_PER_AUYR = 4.740470            # 1 AU/yr in km/s
V_CIRC_1AU_1MSUN = 29.784692       # circular speed at 1 AU around 1 Msun [km/s]
G_PC = 4.30091e-3                  # G in pc (km/s)^2 / Msun

LABELS = {
    "PLANET": 0, "STAR": 1, "BLACK_HOLE": 2, "NEUTRON_STAR": 3,
    "SMBH": 4, "GALAXY": 5, "DEBRIS": 6,
}
LABEL_NAMES = {v: k for k, v in LABELS.items()}

ENV = {"VOID": 0, "WALL": 1, "FILAMENT": 2, "NODE": 3, "NA": -1}
ENV_NAMES = {v: k for k, v in ENV.items()}

MORPH = {"SPIRAL": 0, "BARRED": 1, "ELLIPTICAL": 2, "IRREGULAR": 3, "NA": -1}
MORPH_NAMES = {v: k for k, v in MORPH.items()}

TIERS = {"planetary": 0, "cluster": 1, "neighborhood": 2, "galaxy": 3, "web": 4}
TIER_NAMES = {v: k for k, v in TIERS.items()}


# ----------------------------------------------------------------------------
# Small utilities
# ----------------------------------------------------------------------------

def _rng(master: int, *key: int) -> np.random.Generator:
    """Deterministic child generator for (tier, entity, draw, ...)."""
    return np.random.default_rng(np.random.SeedSequence(entropy=master,
                                                        spawn_key=tuple(key)))


def unit_vectors(rng: np.random.Generator, n: int) -> np.ndarray:
    v = rng.normal(size=(n, 3))
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def random_rotation(rng: np.random.Generator) -> np.ndarray:
    """Haar-uniform proper rotation (det = +1)."""
    q, r = np.linalg.qr(rng.normal(size=(3, 3)))
    q = q @ np.diag(np.sign(np.diag(r)))
    if np.linalg.det(q) < 0:
        q[:, 0] *= -1.0
    return q


def kroupa_masses(rng: np.random.Generator, n: int,
                  m_lo: float = 0.08, m_break: float = 0.5,
                  m_hi: float = 100.0) -> np.ndarray:
    """Kroupa IMF: dN/dm ~ m^-1.3 (m<0.5), m^-2.3 (m>0.5). Returns Msun."""
    a1, a2 = 1.3, 2.3

    def seg_int(a, lo, hi):
        return (hi ** (1 - a) - lo ** (1 - a)) / (1 - a)

    w1 = seg_int(a1, m_lo, m_break)
    w2 = m_break ** (a2 - a1) * seg_int(a2, m_break, m_hi)  # continuity
    p1 = w1 / (w1 + w2)
    u = rng.random(n)
    pick1 = rng.random(n) < p1

    def inv(a, lo, hi, uu):
        return (lo ** (1 - a) + uu * (hi ** (1 - a) - lo ** (1 - a))) ** (1.0 / (1 - a))

    m = np.empty(n)
    m[pick1] = inv(a1, m_lo, m_break, u[pick1])
    m[~pick1] = inv(a2, m_break, m_hi, u[~pick1])
    return m


def plummer_radii(rng: np.random.Generator, n: int, a: float,
                  r_max: Optional[float] = None) -> np.ndarray:
    """Radii from a Plummer sphere of scale a (optionally truncated)."""
    out = np.empty(n)
    filled = 0
    while filled < n:
        u = rng.random(n - filled)
        r = a / np.sqrt(np.maximum(u ** (-2.0 / 3.0) - 1.0, 1e-12))
        if r_max is not None:
            r = r[r <= r_max]
        out[filled:filled + r.size] = r
        filled += r.size
    return out


def hernquist_radii(rng: np.random.Generator, n: int, a: float,
                    r_max: float) -> np.ndarray:
    """Radii from a Hernquist profile: M(<r)/M = r^2/(r+a)^2."""
    u_max = (r_max / (r_max + a)) ** 2
    u = rng.random(n) * u_max
    s = np.sqrt(u)
    return a * s / (1.0 - s)


def powerlaw_radii(rng: np.random.Generator, n: int, gamma: float,
                   r1: float, r2: float) -> np.ndarray:
    """rho ~ r^-gamma  =>  p(r) ~ r^(2-gamma) on [r1, r2]."""
    g = 3.0 - gamma
    u = rng.random(n)
    return (r1 ** g + u * (r2 ** g - r1 ** g)) ** (1.0 / g)


def sech2_z(rng: np.random.Generator, n: int, z_d: float) -> np.ndarray:
    """Vertical sech^2 disk profile; CDF inversion: z = z_d * atanh(2u-1)."""
    u = rng.random(n)
    return z_d * np.arctanh(np.clip(2 * u - 1, -1 + 1e-9, 1 - 1e-9))


def exp_disk_R(rng: np.random.Generator, n: int, r_d: float,
               r_lo: float = 0.0, r_hi: float = np.inf) -> np.ndarray:
    """Surface density Sigma ~ exp(-R/Rd) => R ~ Gamma(k=2, theta=Rd)."""
    out = np.empty(n)
    filled = 0
    while filled < n:
        r = rng.gamma(2.0, r_d, size=2 * (n - filled) + 8)
        r = r[(r >= r_lo) & (r <= r_hi)]
        take = min(r.size, n - filled)
        out[filled:filled + take] = r[:take]
        filled += take
    return out


# ----------------------------------------------------------------------------
# Keplerian orbits (positions in AU, velocities in km/s)
# ----------------------------------------------------------------------------

def _kepler_E(M: np.ndarray, e: np.ndarray, iters: int = 12) -> np.ndarray:
    E = M + e * np.sin(M)
    for _ in range(iters):
        E = E - (E - e * np.sin(E) - M) / (1.0 - e * np.cos(E))
    return E


def _euler_rotations(Omega, inc, omega) -> np.ndarray:
    """Per-orbit rotation matrices Rz(Omega) Rx(inc) Rz(omega), shape (n,3,3)."""
    n = len(Omega)
    cO, sO = np.cos(Omega), np.sin(Omega)
    ci, si = np.cos(inc), np.sin(inc)
    co, so = np.cos(omega), np.sin(omega)
    R = np.empty((n, 3, 3))
    R[:, 0, 0] = cO * co - sO * so * ci
    R[:, 0, 1] = -cO * so - sO * co * ci
    R[:, 0, 2] = sO * si
    R[:, 1, 0] = sO * co + cO * so * ci
    R[:, 1, 1] = -sO * so + cO * co * ci
    R[:, 1, 2] = -cO * si
    R[:, 2, 0] = so * si
    R[:, 2, 1] = co * si
    R[:, 2, 2] = ci
    return R


def kepler_state(a_AU, e, inc, Omega, omega, M_anom, m_central_sun):
    """Vectorised orbital state. Returns pos [AU] and vel [km/s], shape (n,3)."""
    a_AU = np.asarray(a_AU, dtype=float)
    e = np.asarray(e, dtype=float)
    inc = np.asarray(inc, dtype=float)
    Omega = np.asarray(Omega, dtype=float)
    omega = np.asarray(omega, dtype=float)
    M_anom = np.asarray(M_anom, dtype=float)
    n = a_AU.size
    E = _kepler_E(M_anom, e)
    ce, se = np.cos(E), np.sin(E)
    b_ov_a = np.sqrt(1.0 - e ** 2)
    xp = a_AU * (ce - e)
    yp = a_AU * b_ov_a * se
    v_circ = V_CIRC_1AU_1MSUN * np.sqrt(m_central_sun / a_AU)
    denom = 1.0 - e * ce
    vxp = -v_circ * se / denom
    vyp = v_circ * b_ov_a * ce / denom
    R = _euler_rotations(np.asarray(Omega, float), np.asarray(inc, float),
                         np.asarray(omega, float))
    pos_pf = np.stack([xp, yp, np.zeros(n)], axis=1)
    vel_pf = np.stack([vxp, vyp, np.zeros(n)], axis=1)
    pos = np.einsum("nij,nj->ni", R, pos_pf)
    vel = np.einsum("nij,nj->ni", R, vel_pf)
    return pos, vel


# ----------------------------------------------------------------------------
# Sample container
# ----------------------------------------------------------------------------

@dataclasses.dataclass
class Sample:
    pos: np.ndarray        # (N,3) float64, parsec, centered on entity anchor
    vel: np.ndarray        # (N,3) float64, km/s
    log_mass: np.ndarray   # (N,)  log10 Msun
    label: np.ndarray      # (N,)  int64, see LABELS
    env: np.ndarray        # (N,)  int64, see ENV (-1 outside web tier)
    point_parent: np.ndarray  # (N,) int64; web: galaxy-entity uid per point
    tier: int
    entity_uid: int
    draw: int
    meta: dict

    @property
    def n(self) -> int:
        return self.pos.shape[0]

    @property
    def extent_pc(self) -> float:
        return float(np.max(np.linalg.norm(self.pos, axis=1)))


def _finish(pos, vel, rng, rotate: bool, reflect: bool):
    if rotate:
        Q = random_rotation(rng)
        pos = pos @ Q.T
        vel = vel @ Q.T
    if reflect:
        M = np.diag([1.0, 1.0, -1.0])
        pos = pos @ M
        vel = vel @ M
    return pos, vel


# ----------------------------------------------------------------------------
# Configuration
# ----------------------------------------------------------------------------

@dataclasses.dataclass
class Config:
    n_max: int = 500
    n_min: int = 8
    # --- planetary ---
    p_binary_host: float = 0.15
    p_bh_host: float = 0.02
    p_ns_host: float = 0.03
    pos_jitter_frac_planetary: float = 0.01
    # --- cluster ---
    cluster_members_logn: Tuple[float, float] = (2.2, 3.2)   # 10^.. members
    cluster_completeness: Tuple[float, float] = (0.35, 1.0)
    cluster_jitter_frac: float = 0.01                        # of scale radius
    # --- neighborhood ---
    nbhd_radius_pc: Tuple[float, float] = (8.0, 25.0)
    nbhd_members: Tuple[int, int] = (200, 900)
    nbhd_completeness: Tuple[float, float] = (0.40, 1.0)
    nbhd_jitter_pc: float = 3e-4
    binary_fraction: float = 0.12
    # --- galaxy ---
    galaxy_points: Tuple[int, int] = (250, 500)
    helical_amp_kpc: float = 0.35      # geometric chirality amplitude
    leading_arm_fraction: float = 0.10 # kinematic oddballs
    frac_bh_tracer: float = 0.015
    frac_ns_tracer: float = 0.010
    # --- web ---
    web_grid: int = 64
    web_box_mpc: float = 75.0
    web_points: Tuple[int, int] = (150, 500)
    web_jitter_mpc: float = 0.30
    web_bias: float = 2.0              # sampling prob ~ rho^bias
    web_subbox: Tuple[float, float] = (0.22, 0.38)  # draw radius, frac of box
    log_mass_obs_sigma: float = 0.04   # per-draw mass "measurement" noise

    def to_json(self) -> str:
        return json.dumps(dataclasses.asdict(self), indent=2)


# ============================================================================
# TIER 0: planetary systems
# ============================================================================

@dataclasses.dataclass
class PlanetarySystem:
    uid: int
    host_labels: List[int]
    host_masses: List[float]
    binary: bool
    a_bin: float; e_bin: float; ibin: float; Obin: float; wbin: float
    pl_a: np.ndarray; pl_e: np.ndarray; pl_i: np.ndarray
    pl_O: np.ndarray; pl_w: np.ndarray; pl_m: np.ndarray
    belts: List[dict]                  # each: r_mid, width, incl_sig, n_lo, n_hi
    parent_neighborhood: int
    parent_member: int


def build_planetary(master: int, idx: int, cfg: Config,
                    host_mass: float, host_label: int,
                    parent_nbhd: int, parent_member: int) -> PlanetarySystem:
    rng = _rng(master, TIERS["planetary"], idx)
    uid = TIERS["planetary"] * 100000 + idx

    host_labels = [host_label]
    host_masses = [host_mass]
    binary = (host_label == LABELS["STAR"]) and (rng.random() < cfg.p_binary_host)
    a_bin = e_bin = ibin = Obin = wbin = 0.0
    if binary:
        q = rng.uniform(0.25, 0.95)
        host_labels.append(LABELS["STAR"])
        host_masses.append(host_mass * q)
        a_bin = 10 ** rng.uniform(-0.6, 1.2)         # 0.25 .. 16 AU
        e_bin = rng.uniform(0.0, 0.4)
        ibin, Obin, wbin = rng.normal(0, 0.05), rng.uniform(0, 2 * np.pi), rng.uniform(0, 2 * np.pi)

    m_c = sum(host_masses)
    n_pl = int(np.clip(1 + rng.poisson(2.2), 1, 11))
    a0 = 10 ** rng.uniform(np.log10(0.05), np.log10(0.5))
    if binary:
        a0 = max(a0, 3.0 * a_bin)                    # circumbinary stability
    ratios = rng.uniform(1.35, 2.1, size=n_pl - 1)
    pl_a = a0 * np.concatenate([[1.0], np.cumprod(ratios)])
    pl_a = pl_a[pl_a < 60.0]
    n_pl = pl_a.size
    pl_e = np.clip(rng.rayleigh(0.08, n_pl), 0, 0.55)
    sig_i = np.deg2rad(rng.uniform(1.0, 4.0))
    pl_i = np.abs(rng.normal(0.0, sig_i, n_pl))
    if n_pl >= 3 and rng.random() < 0.10:            # one memorable misaligned planet
        j = rng.integers(n_pl)
        pl_i[j] = np.deg2rad(rng.uniform(15, 40))
    pl_O = rng.uniform(0, 2 * np.pi, n_pl)
    pl_w = rng.uniform(0, 2 * np.pi, n_pl)
    pl_m = 10 ** rng.uniform(-5.5, -2.3, n_pl)

    belts = []
    r_out = pl_a[-1] * rng.uniform(1.5, 2.5)
    belts.append(dict(r_mid=min(r_out, 80.0),
                      width=rng.uniform(0.15, 0.40) * min(r_out, 80.0),
                      incl_sig=np.deg2rad(rng.uniform(2, 8)),
                      n_lo=8, n_hi=26))
    if rng.random() < 0.4 and pl_a[0] > 1.0:         # optional inner belt
        belts.append(dict(r_mid=rng.uniform(0.5, 0.9) * pl_a[0],
                          width=0.25 * pl_a[0],
                          incl_sig=np.deg2rad(rng.uniform(1, 4)),
                          n_lo=5, n_hi=14))

    return PlanetarySystem(uid, host_labels, host_masses, binary,
                           a_bin, e_bin, ibin, Obin, wbin,
                           pl_a, pl_e, pl_i, pl_O, pl_w, pl_m,
                           belts, parent_nbhd, parent_member)


def sample_planetary(ent: PlanetarySystem, master: int, draw: int, cfg: Config,
                     rotate=True, reflect=False) -> Sample:
    rng = _rng(master, TIERS["planetary"], ent.uid % 100000, 1000 + draw)
    m_c = sum(ent.host_masses)

    pos_list, vel_list, m_list, lab_list = [], [], [], []

    # hosts -------------------------------------------------------------
    if ent.binary:
        M = rng.uniform(0, 2 * np.pi)
        rel_p, rel_v = kepler_state([ent.a_bin], [ent.e_bin], [ent.ibin],
                                    [ent.Obin], [ent.wbin], [M], m_c)
        f1 = ent.host_masses[1] / m_c
        f2 = ent.host_masses[0] / m_c
        pos_list += [rel_p[0] * f1, -rel_p[0] * f2]
        vel_list += [rel_v[0] * f1, -rel_v[0] * f2]
    else:
        pos_list.append(np.zeros(3)); vel_list.append(np.zeros(3))
        if ent.binary:
            pass
    if ent.binary:
        m_list += ent.host_masses; lab_list += ent.host_labels
    else:
        m_list.append(ent.host_masses[0]); lab_list.append(ent.host_labels[0])

    # planets: fixed elements, random phases ------------------------------
    n_pl = ent.pl_a.size
    Mph = rng.uniform(0, 2 * np.pi, n_pl)
    p, v = kepler_state(ent.pl_a, ent.pl_e, ent.pl_i, ent.pl_O, ent.pl_w, Mph, m_c)
    pos_list += list(p); vel_list += list(v)
    m_list += list(ent.pl_m); lab_list += [LABELS["PLANET"]] * n_pl

    # debris belts: fixed annuli, fresh members ----------------------------
    for b in ent.belts:
        nb = int(rng.integers(b["n_lo"], b["n_hi"] + 1))
        r = rng.normal(b["r_mid"], b["width"] / 2.355, nb).clip(0.3 * b["r_mid"], None)
        phi = rng.uniform(0, 2 * np.pi, nb)
        zi = np.abs(rng.normal(0, b["incl_sig"], nb))
        z = r * np.tan(zi) * rng.choice([-1, 1], nb)
        pd = np.stack([r * np.cos(phi), r * np.sin(phi), z], axis=1)
        vc = V_CIRC_1AU_1MSUN * np.sqrt(m_c / r)
        vd = np.stack([-vc * np.sin(phi), vc * np.cos(phi), np.zeros(nb)], axis=1)
        pos_list += list(pd); vel_list += list(vd)
        m_list += list(10 ** rng.uniform(-9, -6, nb))
        lab_list += [LABELS["DEBRIS"]] * nb

    pos = np.asarray(pos_list) * AU                 # -> parsec
    vel = np.asarray(vel_list)
    # physics: momentum & center-of-mass conservation. The host is placed on
    # its barycentric orbit, so a masked (dark) companion still betrays itself
    # through the host's reflex position/velocity.
    mw = np.asarray(m_list)
    pos = pos - (mw[:, None] * pos).sum(0) / mw.sum()
    vel = vel - (mw[:, None] * vel).sum(0) / mw.sum()
    # observational jitter (relative)
    r = np.linalg.norm(pos, axis=1, keepdims=True)
    pos = pos + rng.normal(size=pos.shape) * cfg.pos_jitter_frac_planetary * r

    pos, vel = _finish(pos, vel, rng, rotate, reflect)
    lm = np.log10(np.asarray(m_list)) + rng.normal(0, cfg.log_mass_obs_sigma, len(m_list))
    lab = np.asarray(lab_list, dtype=np.int64)
    n = pos.shape[0]
    return Sample(pos, vel, lm, lab,
                  np.full(n, ENV["NA"], np.int64), np.full(n, -1, np.int64),
                  TIERS["planetary"], ent.uid, draw,
                  meta=dict(n_planets=int(n_pl), binary=bool(ent.binary),
                            host_label=int(ent.host_labels[0]),
                            parent_neighborhood=ent.parent_neighborhood))


# ============================================================================
# TIER 1: star clusters ("stellar" tier)
# ============================================================================

@dataclasses.dataclass
class StarCluster:
    uid: int
    a_pc: float
    r_t: float
    pos: np.ndarray      # fixed member catalog (n,3) pc
    vel: np.ndarray
    mass: np.ndarray
    label: np.ndarray
    kind: str            # "open" | "globular"


def build_cluster(master: int, idx: int, cfg: Config) -> StarCluster:
    rng = _rng(master, TIERS["cluster"], idx)
    uid = TIERS["cluster"] * 100000 + idx
    kind = "globular" if rng.random() < 0.4 else "open"
    if kind == "globular":
        a = rng.uniform(0.4, 1.5); r_t = a * rng.uniform(12, 30)
        n = int(10 ** rng.uniform(2.7, 3.2))
    else:
        a = rng.uniform(1.0, 4.0); r_t = a * rng.uniform(5, 12)
        n = int(10 ** rng.uniform(2.2, 2.9))

    r = plummer_radii(rng, n, a, r_max=r_t)
    m = kroupa_masses(rng, n, m_hi=60.0)
    # mass segregation: heavier stars preferentially at small radii
    seg = rng.uniform(0.3, 0.8)
    order_r = np.argsort(r)
    rank_m = np.argsort(np.argsort(-m))            # 0 = most massive
    noise = np.argsort(rng.permutation(n))
    target = np.argsort(seg * rank_m + (1 - seg) * noise)
    r = r[order_r][np.argsort(target)]             # heavy -> inner (softly)

    # remnant conversion FIRST: dynamics must reflect present-day masses
    label = np.full(n, LABELS["STAR"], np.int64)
    bh = m > 20.0
    ns = (m > 8.0) & ~bh
    label[bh] = LABELS["BLACK_HOLE"]; m[bh] = rng.uniform(5, 15, bh.sum())
    label[ns] = LABELS["NEUTRON_STAR"]; m[ns] = 1.4

    pos = r[:, None] * unit_vectors(rng, n)
    # isotropic Plummer 1D dispersion with mild energy-equipartition tilt
    sig_r = np.sqrt(G_PC * m.sum() / (6.0 * np.sqrt(r ** 2 + a ** 2)))
    sig_r = sig_r * (m / m.mean()) ** -0.25
    vel = rng.normal(size=(n, 3)) * sig_r[:, None]
    # exact virialisation: rescale so 2T = |W| for THIS configuration
    # (segregation + truncation make the analytic ratio only approximate)
    d = np.linalg.norm(pos[:, None, :] - pos[None, :, :], axis=-1)
    iu = np.triu_indices(n, k=1)
    W = (G_PC * (m[:, None] * m[None, :])[iu] / np.maximum(d[iu], 1e-4)).sum()
    T = 0.5 * (m * (vel ** 2).sum(1)).sum()
    vel *= math.sqrt(W / (2.0 * T))
    vel -= (m[:, None] * vel).sum(0) / m.sum()      # zero net momentum
    return StarCluster(uid, a, r_t, pos, vel, m, label, kind)


def sample_cluster(ent: StarCluster, master: int, draw: int, cfg: Config,
                   rotate=True, reflect=False) -> Sample:
    rng = _rng(master, TIERS["cluster"], ent.uid % 100000, 1000 + draw)
    n_tot = ent.pos.shape[0]
    c = rng.uniform(*cfg.cluster_completeness)
    k = int(np.clip(round(c * n_tot), cfg.n_min, cfg.n_max))
    idx = rng.choice(n_tot, size=min(k, n_tot), replace=False)
    pos = ent.pos[idx] + rng.normal(0, cfg.cluster_jitter_frac * ent.a_pc,
                                    size=(idx.size, 3))
    vel = ent.vel[idx] + rng.normal(0, 0.5, size=(idx.size, 3))
    pos, vel = _finish(pos, vel, rng, rotate, reflect)
    lm = np.log10(ent.mass[idx]) + rng.normal(0, cfg.log_mass_obs_sigma, idx.size)
    return Sample(pos, vel, lm, ent.label[idx].copy(),
                  np.full(idx.size, ENV["NA"], np.int64),
                  np.full(idx.size, -1, np.int64),
                  TIERS["cluster"], ent.uid, draw,
                  meta=dict(kind=ent.kind, a_pc=ent.a_pc,
                            n_members=int(n_tot), completeness=float(c)))


# ============================================================================
# TIER 2: stellar neighborhoods
# ============================================================================

@dataclasses.dataclass
class Neighborhood:
    uid: int
    R: float
    pos: np.ndarray
    vel: np.ndarray
    mass: np.ndarray
    label: np.ndarray
    comp_id: np.ndarray          # 0 field, 1..k clumps, 100 stream, 200 landmark
    substructure: dict
    parent_galaxy: int
    anchor_pc: np.ndarray        # absolute position inside parent galaxy


def build_neighborhood(master: int, idx: int, cfg: Config,
                       parent_galaxy_uid: int, anchor_pc: np.ndarray) -> Neighborhood:
    rng = _rng(master, TIERS["neighborhood"], idx)
    uid = TIERS["neighborhood"] * 100000 + idx
    R = rng.uniform(*cfg.nbhd_radius_pc)
    n_target = int(rng.integers(*cfg.nbhd_members))

    sub = dict(clumps=[], stream=None, landmark=None)
    parts = []

    # field: uniform-ish sphere with mild central gradient
    n_field = int(n_target * rng.uniform(0.35, 0.6))
    rf = R * rng.random(n_field) ** (1 / 2.7)
    pf = rf[:, None] * unit_vectors(rng, n_field)
    sig_f = rng.uniform(15, 35)
    vf = rng.normal(0, sig_f / math.sqrt(3), (n_field, 3))
    parts.append((pf, vf, np.zeros(n_field, np.int64)))

    # clumps (moving groups / embedded mini-clusters)
    n_cl = int(rng.integers(1, 4))
    left = n_target - n_field
    for ci in range(n_cl):
        nc = max(20, int(left * rng.uniform(0.15, 0.35)))
        a = rng.uniform(1.0, 4.0)
        c = rng.uniform(-0.55, 0.55, 3) * R
        vbulk = rng.normal(0, 12, 3)
        r = plummer_radii(rng, nc, a, r_max=5 * a)
        p = c + r[:, None] * unit_vectors(rng, nc)
        v = vbulk + rng.normal(0, 2.5, (nc, 3))
        parts.append((p, v, np.full(nc, 1 + ci, np.int64)))
        sub["clumps"].append(dict(center=c.tolist(), a=a, n=nc,
                                  vbulk=vbulk.tolist()))

    # stream / co-moving elongated group
    if rng.random() < 0.65:
        ns = max(30, int(left * rng.uniform(0.2, 0.4)))
        axis = unit_vectors(rng, 1)[0]
        L = rng.uniform(0.8, 1.6) * R
        w = rng.uniform(0.5, 1.5)
        t = rng.uniform(-L / 2, L / 2, ns)
        perp = rng.normal(0, w, (ns, 3))
        perp -= np.outer(perp @ axis, axis)
        c0 = rng.uniform(-0.3, 0.3, 3) * R
        p = c0 + t[:, None] * axis + perp
        vbulk = axis * rng.uniform(15, 35) * rng.choice([-1, 1]) + rng.normal(0, 4, 3)
        v = vbulk + rng.normal(0, 2.0, (ns, 3))
        parts.append((p, v, np.full(ns, 100, np.int64)))
        sub["stream"] = dict(axis=axis.tolist(), length=L, width=w,
                             center=c0.tolist(), n=ns, vbulk=vbulk.tolist())

    pos = np.concatenate([p for p, _, _ in parts])
    vel = np.concatenate([v for _, v, _ in parts])
    comp = np.concatenate([c for _, _, c in parts])
    n = pos.shape[0]
    mass = kroupa_masses(rng, n, m_hi=40.0)
    label = np.full(n, LABELS["STAR"], np.int64)

    # landmark compact object at a FIXED memorable offset
    if rng.random() < 0.6:
        off = rng.uniform(-0.5, 0.5, 3) * R
        is_bh = rng.random() < 0.6
        pos = np.vstack([pos, off])
        vel = np.vstack([vel, rng.normal(0, 25, 3)])
        mass = np.append(mass, rng.uniform(6, 18) if is_bh else 1.4)
        label = np.append(label, LABELS["BLACK_HOLE"] if is_bh
                          else LABELS["NEUTRON_STAR"])
        comp = np.append(comp, 200)
        sub["landmark"] = dict(offset=off.tolist(),
                               kind="BH" if is_bh else "NS")

    # unresolved-ish tight binaries: add companions at 6e-4 .. 3e-2 pc
    n = pos.shape[0]
    is_star = label == LABELS["STAR"]
    cand = np.where(is_star)[0]
    nb = int(cfg.binary_fraction * cand.size)
    prim = rng.choice(cand, nb, replace=False)
    sep = 10 ** rng.uniform(-3.2, -1.5, nb)
    comp_pos = pos[prim] + sep[:, None] * unit_vectors(rng, nb)
    q = rng.uniform(0.2, 1.0, nb)
    comp_mass = mass[prim] * q
    v_orb = np.sqrt(G_PC * (mass[prim] + comp_mass) / sep)
    comp_vel = vel[prim] + v_orb[:, None] * unit_vectors(rng, nb) * 0.5
    pos = np.vstack([pos, comp_pos]); vel = np.vstack([vel, comp_vel])
    mass = np.concatenate([mass, comp_mass])
    label = np.concatenate([label, np.full(nb, LABELS["STAR"], np.int64)])
    comp = np.concatenate([comp, np.full(nb, 300, np.int64)])
    sub["n_binaries"] = int(nb)

    return Neighborhood(uid, R, pos, vel, mass, label, comp, sub,
                        parent_galaxy_uid, anchor_pc)


def sample_neighborhood(ent: Neighborhood, master: int, draw: int, cfg: Config,
                        rotate=True, reflect=False) -> Sample:
    rng = _rng(master, TIERS["neighborhood"], ent.uid % 100000, 1000 + draw)
    n_tot = ent.pos.shape[0]
    c = rng.uniform(*cfg.nbhd_completeness)
    k = int(np.clip(round(c * n_tot), cfg.n_min, cfg.n_max))
    idx = rng.choice(n_tot, size=min(k, n_tot), replace=False)
    pos = ent.pos[idx] + rng.normal(0, cfg.nbhd_jitter_pc, (idx.size, 3))
    vel = ent.vel[idx] + rng.normal(0, 0.8, (idx.size, 3))
    pos, vel = _finish(pos, vel, rng, rotate, reflect)
    lm = np.log10(ent.mass[idx]) + rng.normal(0, cfg.log_mass_obs_sigma, idx.size)
    return Sample(pos, vel, lm, ent.label[idx].copy(),
                  np.full(idx.size, ENV["NA"], np.int64),
                  np.full(idx.size, -1, np.int64),
                  TIERS["neighborhood"], ent.uid, draw,
                  meta=dict(R_pc=ent.R, completeness=float(c),
                            n_members=int(n_tot),
                            parent_galaxy=ent.parent_galaxy,
                            anchor_pc=ent.anchor_pc.tolist()))


# ============================================================================
# TIER 3: galaxies
# ============================================================================

@dataclasses.dataclass
class Galaxy:
    uid: int
    morph: int
    chi: int                 # winding sign; geometric pseudoscalar P_geo = chi
    spin: int                # disk spin sign; kinematic P_kin = spin * chi
    trailing: bool
    params: dict
    weights: dict            # component -> fraction


def build_galaxy(master: int, idx: int, cfg: Config) -> Galaxy:
    rng = _rng(master, TIERS["galaxy"], idx)
    uid = TIERS["galaxy"] * 100000 + idx
    u = rng.random()
    morph = (MORPH["SPIRAL"] if u < 0.50 else
             MORPH["BARRED"] if u < 0.80 else
             MORPH["ELLIPTICAL"] if u < 0.92 else MORPH["IRREGULAR"])

    p: Dict = dict()
    w: Dict[str, float] = dict()
    chi, spin, trailing = 0, 0, True

    if morph in (MORPH["SPIRAL"], MORPH["BARRED"]):
        p["Rd"] = rng.uniform(2.0, 5.0) * KPC
        p["zd"] = rng.uniform(0.15, 0.45) * KPC
        p["Rmax"] = rng.uniform(2.5, 3.5) * p["Rd"]
        p["bulge_a"] = rng.uniform(0.3, 1.2) * KPC
        p["n_arms"] = int(rng.choice([2, 2, 2, 3, 4]))
        p["pitch"] = np.deg2rad(rng.uniform(8, 28))
        chi = int(rng.choice([-1, 1]))
        trailing = rng.random() > cfg.leading_arm_fraction
        spin = -chi if trailing else chi
        p["arm_sigma"] = rng.uniform(0.25, 0.6) * KPC
        p["phi0"] = rng.uniform(0, 2 * np.pi)
        p["halo_gamma"] = rng.uniform(2.2, 2.8)
        p["halo_rmax"] = rng.uniform(5, 9) * p["Rd"]
        p["n_gc"] = int(rng.integers(3, 9))
        gc_r = powerlaw_radii(rng, p["n_gc"], p["halo_gamma"],
                              2 * KPC, p["halo_rmax"])
        p["gc_centers"] = (gc_r[:, None] * unit_vectors(rng, p["n_gc"])).tolist()
        if morph == MORPH["BARRED"]:
            p["bar_a"] = rng.uniform(1.5, 3.5) * KPC
            p["bar_b"] = p["bar_a"] * rng.uniform(0.25, 0.45)
            p["bar_c"] = p["bar_a"] * rng.uniform(0.15, 0.30)
            p["bar_phi"] = rng.uniform(0, np.pi)
            p["r0_arm"] = p["bar_a"]
            w = dict(bulge=0.14, bar=0.16, disk=0.34, arms=0.26, halo=0.10)
        else:
            p["r0_arm"] = rng.uniform(0.6, 1.2) * KPC
            w = dict(bulge=rng.uniform(0.10, 0.28), disk=0.42,
                     arms=rng.uniform(0.18, 0.32), halo=0.10)
        p["theta_max"] = math.log(p["Rmax"] / p["r0_arm"]) / math.tan(p["pitch"])
    elif morph == MORPH["ELLIPTICAL"]:
        p["a"] = rng.uniform(1.0, 4.0) * KPC
        p["Rmax"] = rng.uniform(6, 10) * p["a"]
        q2 = rng.uniform(0.55, 0.95)
        p["axes"] = [1.0, q2, rng.uniform(0.45, q2)]
        p["sigma_v"] = rng.uniform(120, 260)
        p["halo_gamma"] = rng.uniform(2.3, 2.9)
        p["halo_rmax"] = p["Rmax"] * rng.uniform(1.2, 2.0)
        w = dict(bulge=0.85, halo=0.15)
    else:  # IRREGULAR
        n_cl = int(rng.integers(2, 6))
        p["clumps"] = [dict(c=(rng.uniform(-1, 1, 3) * 2.5 * KPC).tolist(),
                            a=rng.uniform(0.3, 1.2) * KPC,
                            wgt=rng.uniform(0.5, 1.5))
                       for _ in range(n_cl)]
        p["env_a"] = rng.uniform(2.5, 5.0) * KPC
        p["sigma_v"] = rng.uniform(30, 80)
        w = dict(clumps=0.7, env=0.3)

    tot = sum(w.values())
    w = {k: v / tot for k, v in w.items()}
    # explicit mass budget: kinematics below are computed from enclosed mass,
    # so the (invisible) dark fraction and SMBH are inferable from velocities
    p["M_star"] = 10 ** rng.uniform(10.0, 11.05)         # Msun, luminous
    p["f_dm"] = rng.uniform(0.8, 2.5)                    # dark/stellar (<Rmax)
    M_bulge = w.get("bulge", 0.10) * p["M_star"]
    p["m_smbh"] = 2.0e-3 * M_bulge * 10 ** rng.normal(0.0, 0.25)  # M–sigma-like
    return Galaxy(uid, morph, chi, spin, trailing, p, w)


def galaxy_vc(ent: "Galaxy", r_pc) -> np.ndarray:
    """Circular speed [km/s] at radius r from the ENCLOSED mass (stellar
    components + dark halo + SMBH).  This is the physics hook for the
    'find hidden mass' task: the dark fraction f_dm and the SMBH never
    appear as points, but they shape every velocity."""
    p, w = ent.params, ent.weights
    r = np.maximum(np.asarray(r_pc, dtype=float), 1.0)
    Ms = p["M_star"]
    if ent.morph in (MORPH["SPIRAL"], MORPH["BARRED"]):
        Mb = w.get("bulge", 0.0) * Ms
        Md = (w.get("disk", 0.0) + w.get("arms", 0.0) + w.get("bar", 0.0)) * Ms
        Mh = w.get("halo", 0.0) * Ms
        ab, Rd = p["bulge_a"], p["Rd"]
        Menc = Mb * r ** 2 / (r + ab) ** 2                       # Hernquist
        x = r / Rd
        Menc += Md * (1.0 - (1.0 + x) * np.exp(-x))              # exp disk
        g = 3.0 - p["halo_gamma"]
        r1, r2 = 1.0 * KPC, p["halo_rmax"]
        frac = np.clip((np.maximum(r, r1) ** g - r1 ** g) /
                       (r2 ** g - r1 ** g), 0.0, 1.0)
        Menc += (Mh + p["f_dm"] * Ms) * frac                     # stellar+dark halo
    else:
        a = p.get("a", p.get("env_a", 2 * KPC))
        Menc = Ms * r ** 2 / (r + a) ** 2
        Menc += p["f_dm"] * Ms * r ** 2 / (r + 3 * a) ** 2       # extended DM
    Menc = Menc + p["m_smbh"]
    return np.sqrt(G_PC * Menc / r)


def _galaxy_points(ent: Galaxy, n: int, rng: np.random.Generator,
                   cfg: Config):
    """Fresh draw of n tracer points from the galaxy's fixed density."""
    p, w = ent.params, ent.weights
    comps = list(w.keys())
    counts = rng.multinomial(n, [w[c] for c in comps])
    pos, vel, comp_tag = [], [], []

    def disk_vel(x, y, spin, sig=25.0):
        R = np.hypot(x, y) + 1e-9
        vc = galaxy_vc(ent, R)
        vx = -spin * vc * y / R + rng.normal(0, sig, x.size)
        vy = spin * vc * x / R + rng.normal(0, sig, x.size)
        vz = rng.normal(0, sig * 0.6, x.size)
        return np.stack([vx, vy, vz], 1)

    def iso_vel(r, factor=math.sqrt(2.0)):
        sig = galaxy_vc(ent, r) / factor
        return rng.normal(size=(r.size, 3)) * (sig / math.sqrt(3))[:, None]

    for c, k in zip(comps, counts):
        if k == 0:
            continue
        if c == "bulge" and ent.morph != MORPH["ELLIPTICAL"]:
            r = hernquist_radii(rng, k, p["bulge_a"], 6 * p["bulge_a"])
            xyz = r[:, None] * unit_vectors(rng, k)
            v = iso_vel(r)
        elif c == "bulge":  # elliptical body
            r = hernquist_radii(rng, k, p["a"], p["Rmax"])
            xyz = r[:, None] * unit_vectors(rng, k) * np.asarray(p["axes"])
            v = iso_vel(r)
        elif c == "disk":
            R = exp_disk_R(rng, k, p["Rd"], r_hi=p["Rmax"] * 1.2)
            phi = rng.uniform(0, 2 * np.pi, k)
            z = sech2_z(rng, k, p["zd"])
            xyz = np.stack([R * np.cos(phi), R * np.sin(phi), z], 1)
            v = disk_vel(xyz[:, 0], xyz[:, 1], ent.spin)
        elif c == "arms":
            R = exp_disk_R(rng, k, p["Rd"], r_lo=p["r0_arm"], r_hi=p["Rmax"])
            theta = np.log(R / p["r0_arm"]) / math.tan(p["pitch"])
            arm = rng.integers(0, p["n_arms"], k)
            phi = (p["phi0"] + 2 * np.pi * arm / p["n_arms"]
                   + ent.chi * theta
                   + rng.normal(0, p["arm_sigma"] / R))
            Rj = R + rng.normal(0, p["arm_sigma"], k)
            z = sech2_z(rng, k, 0.7 * p["zd"])
            # geometric chirality: climb sign FIXED (+); P_geo = chi * (+1) ... 
            # winding carries chi  =>  mirror image == opposite chi entity.
            z = z + cfg.helical_amp_kpc * KPC * (theta / p["theta_max"] - 0.5) * 2.0
            xyz = np.stack([Rj * np.cos(phi), Rj * np.sin(phi), z], 1)
            v = disk_vel(xyz[:, 0], xyz[:, 1], ent.spin, sig=18.0)
        elif c == "bar":
            xyz = rng.normal(0, 1, (k, 3)) * np.array([p["bar_a"], p["bar_b"],
                                                       p["bar_c"]]) / 2.0
            cb, sb = math.cos(p["bar_phi"]), math.sin(p["bar_phi"])
            Rb = np.array([[cb, -sb, 0], [sb, cb, 0], [0, 0, 1]])
            xyz = xyz @ Rb.T
            v = iso_vel(np.linalg.norm(xyz, axis=1), factor=2.0)
        elif c == "halo":
            n_knot = min(p.get("n_gc", 0), k // 6) if "n_gc" in p else 0
            k_smooth = k - n_knot * 4
            r = powerlaw_radii(rng, k_smooth, p["halo_gamma"], 1.0 * KPC,
                               p["halo_rmax"])
            xyz = r[:, None] * unit_vectors(rng, k_smooth)
            v = iso_vel(r, factor=1.6)
            if n_knot > 0:
                gcs = np.asarray(p["gc_centers"])[:n_knot]
                kn = np.repeat(gcs, 4, axis=0) + rng.normal(0, 0.05 * KPC,
                                                            (n_knot * 4, 3))
                xyz = np.vstack([xyz, kn])
                v = np.vstack([v, rng.normal(0, 8, (n_knot * 4, 3))])
        elif c == "clumps":
            cl = p["clumps"]
            wts = np.array([q["wgt"] for q in cl]); wts /= wts.sum()
            pick = rng.choice(len(cl), k, p=wts)
            xyz = np.empty((k, 3))
            for i, q in enumerate(cl):
                m = pick == i
                r = plummer_radii(rng, m.sum(), q["a"], 5 * q["a"])
                xyz[m] = np.asarray(q["c"]) + r[:, None] * unit_vectors(rng, m.sum())
            v = rng.normal(0, p["sigma_v"] / math.sqrt(3), (k, 3))
        elif c == "env":
            r = plummer_radii(rng, k, p["env_a"], 4 * p["env_a"])
            xyz = r[:, None] * unit_vectors(rng, k)
            v = rng.normal(0, p["sigma_v"] / math.sqrt(3), (k, 3))
        else:
            continue
        pos.append(xyz); vel.append(v)
        comp_tag += [c] * xyz.shape[0]

    pos = np.concatenate(pos); vel = np.concatenate(vel)
    return pos, vel, comp_tag


def sample_galaxy(ent: Galaxy, master: int, draw: int, cfg: Config,
                  rotate=True, reflect=False, n_override: Optional[int] = None
                  ) -> Sample:
    rng = _rng(master, TIERS["galaxy"], ent.uid % 100000, 1000 + draw)
    n = n_override or int(rng.integers(*cfg.galaxy_points))
    pos, vel, comp = _galaxy_points(ent, n - 1, rng, cfg)

    # SMBH at the center
    pos = np.vstack([np.zeros(3), pos])
    vel = np.vstack([np.zeros(3), vel])
    ntot = pos.shape[0]
    label = np.full(ntot, LABELS["STAR"], np.int64)
    label[0] = LABELS["SMBH"]
    mass = kroupa_masses(rng, ntot, m_hi=8.0).clip(0.3, None)
    mass[0] = ent.params["m_smbh"]
    u = rng.random(ntot); u[0] = 1.0
    label[u < cfg.frac_bh_tracer] = LABELS["BLACK_HOLE"]
    mass[u < cfg.frac_bh_tracer] = rng.uniform(5, 15, (u < cfg.frac_bh_tracer).sum())
    ns_m = (u >= cfg.frac_bh_tracer) & (u < cfg.frac_bh_tracer + cfg.frac_ns_tracer)
    label[ns_m] = LABELS["NEUTRON_STAR"]; mass[ns_m] = 1.4

    pos, vel = _finish(pos, vel, rng, rotate, reflect)
    chi_obs = -ent.chi if reflect else ent.chi
    spin_obs = -ent.spin if reflect else ent.spin
    lm = np.log10(mass) + rng.normal(0, cfg.log_mass_obs_sigma, ntot)
    return Sample(pos, vel, lm, label,
                  np.full(ntot, ENV["NA"], np.int64),
                  np.full(ntot, -1, np.int64),
                  TIERS["galaxy"], ent.uid, draw,
                  meta=dict(morph=int(ent.morph), chirality=int(chi_obs),
                            spin=int(spin_obs), trailing=bool(ent.trailing),
                            reflected=bool(reflect),
                            M_star=float(ent.params["M_star"]),
                            f_dm=float(ent.params["f_dm"]),
                            m_smbh=float(ent.params["m_smbh"])))


# ============================================================================
# TIER 4: cosmic web (Zel'dovich approximation)
# ============================================================================

@dataclasses.dataclass
class CosmicWeb:
    uid: int
    seed_key: Tuple[int, int]
    box: float               # Mpc
    grid: int
    f_nl: float
    _cache: Optional[dict] = dataclasses.field(default=None, repr=False)

    def realize(self, cfg: Config) -> dict:
        if self._cache is not None:
            return self._cache
        rng = _rng(*self.seed_key)
        Ng, L = self.grid, self.box
        cell = L / Ng
        white = rng.normal(size=(Ng, Ng, Ng))
        wk = np.fft.fftn(white)
        kf = 2 * np.pi * np.fft.fftfreq(Ng, d=cell)
        KX, KY, KZ = np.meshgrid(kf, kf, kf, indexing="ij")
        k2 = KX ** 2 + KY ** 2 + KZ ** 2
        k = np.sqrt(k2); k[0, 0, 0] = 1.0
        k2[0, 0, 0] = 1.0  # avoid 0/0 at the DC mode (its amplitude is zeroed)
        # BBKS-ish transfer, shape parameter Gamma ~ 0.21
        q = k / 0.21
        T = (np.log(1 + 2.34 * q) / (2.34 * q)) * \
            (1 + 3.89 * q + (16.1 * q) ** 2 + (5.46 * q) ** 3 +
             (6.71 * q) ** 4) ** -0.25
        Pk = k * T ** 2
        Pk *= np.exp(-k2 * (1.6 * cell) ** 2)       # small-scale cutoff
        Pk[0, 0, 0] = 0.0
        dk = wk * np.sqrt(Pk)
        psi = np.stack([np.fft.ifftn(1j * K / k2 * dk).real
                        for K in (KX, KY, KZ)], axis=-1)
        psi[0, 0, 0] = 0
        rms = np.sqrt((psi ** 2).sum(-1).mean())
        psi *= self.f_nl * cell / rms
        # env classification from the deformation tensor d_ij = -d psi_i/d q_j
        lam = np.empty((Ng, Ng, Ng, 3))
        Tij = np.empty((Ng, Ng, Ng, 3, 3))
        Ks = (KX, KY, KZ)
        psik = [np.fft.fftn(psi[..., i]) for i in range(3)]
        for i in range(3):
            for j in range(i, 3):
                d = np.fft.ifftn(1j * Ks[j] * psik[i]).real
                Tij[..., i, j] = -d
                Tij[..., j, i] = -d
        lam = np.linalg.eigvalsh(Tij.reshape(-1, 3, 3)).reshape(Ng, Ng, Ng, 3)
        lam_th = 0.35 * lam[..., 2].std()
        n_collapsed = (lam > lam_th).sum(-1)        # 0 void,1 wall,2 fil,3 node
        # evolve (sub-cell jitter on q kills the lattice imprint)
        ax = (np.arange(Ng) + 0.5) * cell
        QX, QY, QZ = np.meshgrid(ax, ax, ax, indexing="ij")
        Q = np.stack([QX, QY, QZ], -1)
        Q += rng.uniform(-0.5, 0.5, size=Q.shape) * cell
        X = Q + psi
        X %= L
        Xf = X.reshape(-1, 3)
        env = n_collapsed.reshape(-1).astype(np.int64)
        vel = (psi.reshape(-1, 3) * 55.0)           # ~linear-theory km/s
        # density at evolved positions (NGP)
        ijk = np.floor(Xf / cell).astype(int) % Ng
        dens = np.zeros((Ng, Ng, Ng))
        np.add.at(dens, (ijk[:, 0], ijk[:, 1], ijk[:, 2]), 1.0)
        rho = dens[ijk[:, 0], ijk[:, 1], ijk[:, 2]]
        self._cache = dict(x=Xf, v=vel, env=env, rho=rho, cell=cell)
        return self._cache


def build_web(master: int, idx: int, cfg: Config) -> CosmicWeb:
    rng = _rng(master, TIERS["web"], idx)
    uid = TIERS["web"] * 100000 + idx
    f_nl = rng.uniform(1.8, 2.6)
    return CosmicWeb(uid, (master, TIERS["web"], idx, 77), cfg.web_box_mpc,
                     cfg.web_grid, f_nl)


def sample_web(ent: CosmicWeb, master: int, draw: int, cfg: Config,
               galaxy_uids_by_morph: Dict[int, List[int]],
               rotate=True, reflect=False,
               n_override: Optional[int] = None) -> Sample:
    rng = _rng(master, TIERS["web"], ent.uid % 100000, 1000 + draw)
    R = ent.realize(cfg)
    n = n_override or int(rng.integers(*cfg.web_points))
    L = ent.box
    # observation window: a sub-region around a random dense particle
    seed_p = rng.choice(R["x"].shape[0], p=R["rho"] / R["rho"].sum())
    c = R["x"][seed_p]
    rel = (R["x"] - c + L / 2) % L - L / 2
    if n_override is not None and n_override > 5000:
        r_sub = L / 2.0                      # big draws observe the whole box
    else:
        r_sub = rng.uniform(*cfg.web_subbox) * L
    cand = np.where(np.abs(rel).max(axis=1) < r_sub)[0]
    p = R["rho"][cand] ** cfg.web_bias
    p = p / p.sum()
    idx = cand[rng.choice(cand.size, size=min(n, cand.size), replace=False,
                          p=p)]
    n = idx.size
    pos = rel[idx] + rng.normal(0, cfg.web_jitter_mpc, (n, 3))
    vel = R["v"][idx].copy()
    env = R["env"][idx].copy()

    # morphology-density relation -> link each point to a tier-3 galaxy entity
    morphs = np.empty(n, np.int64)
    for i, e in enumerate(env):
        r = rng.random()
        if e == ENV["NODE"]:
            morphs[i] = MORPH["ELLIPTICAL"] if r < 0.70 else MORPH["BARRED"]
        elif e == ENV["FILAMENT"]:
            morphs[i] = MORPH["SPIRAL"] if r < 0.55 else \
                (MORPH["BARRED"] if r < 0.90 else MORPH["ELLIPTICAL"])
        elif e == ENV["WALL"]:
            morphs[i] = MORPH["SPIRAL"] if r < 0.75 else MORPH["BARRED"]
        else:
            morphs[i] = MORPH["IRREGULAR"] if r < 0.45 else MORPH["SPIRAL"]
    parent = np.array([int(rng.choice(galaxy_uids_by_morph.get(int(m), [-1])))
                       for m in morphs], dtype=np.int64)

    rho_rank = R["rho"][idx].argsort().argsort() / max(n - 1, 1)
    log_m = 10.4 + 1.3 * rho_rank + rng.normal(0, 0.35, n)

    pos = pos * MPC                                  # -> parsec
    pos, vel = _finish(pos, vel, rng, rotate, reflect)
    label = np.full(n, LABELS["GALAXY"], np.int64)
    return Sample(pos, vel, log_m, label, env, parent,
                  TIERS["web"], ent.uid, draw,
                  meta=dict(box_mpc=ent.box, f_nl=ent.f_nl,
                            window_mpc=float(2 * r_sub),
                            frac_node=float((env == 3).mean()),
                            frac_fil=float((env == 2).mean()),
                            frac_wall=float((env == 1).mean())))


# ============================================================================
# Universe orchestrator
# ============================================================================

DEFAULT_COUNTS = dict(planetary=128, cluster=64, neighborhood=64,
                      galaxy=96, web=12)


class Universe:
    """Builds all catalogs deterministically and serves noisy draws."""

    def __init__(self, master_seed: int = 7,
                 counts: Optional[Dict[str, int]] = None,
                 config: Optional[Config] = None):
        self.seed = master_seed
        self.counts = dict(DEFAULT_COUNTS, **(counts or {}))
        self.cfg = config or Config()

        # tier 3 first (neighborhoods anchor into galaxies)
        self.galaxies = [build_galaxy(master_seed, i, self.cfg)
                         for i in range(self.counts["galaxy"])]
        self.galaxy_uids_by_morph: Dict[int, List[int]] = {}
        for g in self.galaxies:
            self.galaxy_uids_by_morph.setdefault(g.morph, []).append(g.uid)

        # tier 2: anchored inside a random disk galaxy
        self.neighborhoods = []
        rng = _rng(master_seed, 999)
        disk_gals = [g for g in self.galaxies
                     if g.morph in (MORPH["SPIRAL"], MORPH["BARRED"])] \
            or self.galaxies
        for i in range(self.counts["neighborhood"]):
            g = disk_gals[int(rng.integers(len(disk_gals)))]
            if "Rd" in g.params:
                Ranc = rng.gamma(2.0, g.params["Rd"])
                phi = rng.uniform(0, 2 * np.pi)
                z = sech2_z(rng, 1, g.params["zd"])[0]
                anchor = np.array([Ranc * np.cos(phi), Ranc * np.sin(phi), z])
            else:
                anchor = rng.normal(0, g.params.get("a", 2 * KPC), 3)
            self.neighborhoods.append(
                build_neighborhood(master_seed, i, self.cfg, g.uid, anchor))

        # tier 0: hosts are actual neighborhood member stars
        self.planetary = []
        for i in range(self.counts["planetary"]):
            nb = self.neighborhoods[int(rng.integers(len(self.neighborhoods)))]
            stars = np.where(nb.label == LABELS["STAR"])[0]
            j = int(rng.choice(stars))
            m_host = float(np.clip(nb.mass[j], 0.15, 3.0))
            r = rng.random()
            if r < self.cfg.p_bh_host:
                lab, m_host = LABELS["BLACK_HOLE"], rng.uniform(5, 15)
            elif r < self.cfg.p_bh_host + self.cfg.p_ns_host:
                lab, m_host = LABELS["NEUTRON_STAR"], 1.4
            else:
                lab = LABELS["STAR"]
            self.planetary.append(
                build_planetary(master_seed, i, self.cfg, m_host, lab,
                                nb.uid, j))

        self.clusters = [build_cluster(master_seed, i, self.cfg)
                         for i in range(self.counts["cluster"])]
        self.webs = [build_web(master_seed, i, self.cfg)
                     for i in range(self.counts["web"])]

    # ------------------------------------------------------------------
    def entities(self, tier: str):
        return {"planetary": self.planetary, "cluster": self.clusters,
                "neighborhood": self.neighborhoods, "galaxy": self.galaxies,
                "web": self.webs}[tier]

    def sample(self, tier: str, index: int, draw: int = 0,
               rotate: bool = True, reflect: bool = False,
               n_override: Optional[int] = None) -> Sample:
        ent = self.entities(tier)[index]
        if tier == "planetary":
            return sample_planetary(ent, self.seed, draw, self.cfg,
                                    rotate, reflect)
        if tier == "cluster":
            return sample_cluster(ent, self.seed, draw, self.cfg,
                                  rotate, reflect)
        if tier == "neighborhood":
            return sample_neighborhood(ent, self.seed, draw, self.cfg,
                                       rotate, reflect)
        if tier == "galaxy":
            return sample_galaxy(ent, self.seed, draw, self.cfg,
                                 rotate, reflect, n_override)
        if tier == "web":
            return sample_web(ent, self.seed, draw, self.cfg,
                              self.galaxy_uids_by_morph, rotate, reflect,
                              n_override)
        raise KeyError(tier)

    def dataset(self, tier: str, draws_per_entity: int,
                reflect_augment: bool = False) -> List[Sample]:
        out = []
        for i in range(len(self.entities(tier))):
            for d in range(draws_per_entity):
                refl = reflect_augment and (d % 2 == 1)
                out.append(self.sample(tier, i, d, reflect=refl))
        return out


# ----------------------------------------------------------------------------
# Serialisation: flat NPZ with ptr (PyG-style ragged batching)
# ----------------------------------------------------------------------------

def save_npz(samples: List[Sample], path: str):
    ptr = np.zeros(len(samples) + 1, np.int64)
    for i, s in enumerate(samples):
        ptr[i + 1] = ptr[i] + s.n
    np.savez_compressed(
        path,
        pos=np.concatenate([s.pos for s in samples]).astype(np.float64),
        vel=np.concatenate([s.vel for s in samples]).astype(np.float32),
        log_mass=np.concatenate([s.log_mass for s in samples]).astype(np.float32),
        label=np.concatenate([s.label for s in samples]),
        env=np.concatenate([s.env for s in samples]),
        point_parent=np.concatenate([s.point_parent for s in samples]),
        ptr=ptr,
        tier=np.array([s.tier for s in samples], np.int64),
        entity_uid=np.array([s.entity_uid for s in samples], np.int64),
        draw=np.array([s.draw for s in samples], np.int64),
        chirality=np.array([s.meta.get("chirality", 0) for s in samples],
                           np.int64),
        spin=np.array([s.meta.get("spin", 0) for s in samples], np.int64),
        morph=np.array([s.meta.get("morph", -1) for s in samples], np.int64),
        meta_json=np.array([json.dumps(s.meta) for s in samples]),
    )


def load_npz(path: str) -> List[Sample]:
    z = np.load(path, allow_pickle=False)
    ptr = z["ptr"]
    out = []
    for i in range(len(ptr) - 1):
        s, e = ptr[i], ptr[i + 1]
        out.append(Sample(z["pos"][s:e], z["vel"][s:e].astype(np.float64),
                          z["log_mass"][s:e].astype(np.float64),
                          z["label"][s:e], z["env"][s:e],
                          z["point_parent"][s:e],
                          int(z["tier"][i]), int(z["entity_uid"][i]),
                          int(z["draw"][i]),
                          json.loads(str(z["meta_json"][i]))))
    return out
