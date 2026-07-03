"""
dark_energy.py
==============

Dark-energy / modified-force ARCHETYPES injected into the tier-4 cosmic web.

The astro_synth web tier is a Zel'dovich generator: white noise -> BBKS P(k)
-> displacement field psi -> positions q + psi, velocities ~ psi.  Dark
energy enters structure formation in exactly three places, and all three
live inside that pipeline:

    1. the GROWTH HISTORY D(a)      -> overall displacement amplitude
    2. the GROWTH RATE f = dlnD/dlna -> the velocity/displacement ratio
       (v = a H f D psi_hat: this is where "f sigma_8" lives)
    3. the FORCE LAW mu(k, a) = G_eff/G -> scale- or environment-dependent
       growth: D and f become functions of k, and (for screening) of the
       local density.

An archetype is a `Cosmology` that modifies (1)-(3).  Every archetype is
realized from the SAME white-noise field for a given seed, so archetype
pairs are matched: identical initial conditions, different physics.  The
difference between two matched samples IS the force law -- that is the
supervision signal for the latent-physics task:

    encoder latent  z = [ z_geometry | z_physics ]
    matched pairs: same seed  -> z_geometry close, z_physics apart
    meta carries (w0, wa, mu_amp, k_c, beta, ...) as regression targets.

Degeneracy design (deliberate):
    * `norm="today"`  rescales every archetype to the SAME final rms
      displacement: position statistics become (nearly) uninformative for
      scale-INdependent models, and the signal survives only in velocities
      and in the SHAPE of P(k).  A position-only encoder must fail on
      wCDM under this normalization -- that is a feature, not a bug
      (same lesson as chirality: half the physics is in `vel`).
    * `norm="primordial"` keeps the early-universe amplitude fixed, so
      growth differences also show up as morphology (void sizes, filament
      thickness, env fractions).

Growth ODE (x = ln a):
    D'' + [2 + dlnE/dlna] D' - (3/2) Om(a) mu(k,a) D = 0,   D(a_i) = a_i
with CPL background  w(a) = w0 + wa (1 - a),
    E^2 = Om a^-3 + (1-Om) a^{-3(1+w0+wa)} e^{-3 wa (1-a)}.

Pure numpy + a fixed-step RK4 (vectorised over k); no scipy dependency.
Deterministic given (archetype, seed, draw).
"""

from __future__ import annotations

import dataclasses
import json
import zlib
from typing import Dict, List, Optional, Tuple

import numpy as np

from astro_synth import Sample, LABELS, ENV, TIERS, MPC

H0 = 70.0          # km/s/Mpc
A_INIT = 1.0e-3    # matter-dominated start for the growth integration


# ----------------------------------------------------------------------------
# Cosmology = one dark-energy archetype
# ----------------------------------------------------------------------------

@dataclasses.dataclass
class Cosmology:
    name: str
    desc: str = ""
    Om: float = 0.31          # matter density today
    w0: float = -1.0          # CPL equation of state
    wa: float = 0.0
    # -- modified gravity mu(k, a) = G_eff / G ------------------------------
    mu_amp: float = 0.0       # amplitude of the k-dependent term
    k_c: float = 0.0          # transition scale [1/Mpc]; 0 = no k-dependence
    mu_shape: str = "none"    # "highk" (f(R)-like) | "lowk" (clustering DE)
    beta: float = 0.0         # coupled-DE fifth force: mu += 2 beta^2
    # -- chameleon screening (real-space, density-dependent) ---------------
    screened: bool = False
    screen_delta: float = 0.5  # linear-density threshold (units of sigma)
    screen_width: float = 0.3
    # -- early dark energy: growth suppression bump around a_c -------------
    f_ede: float = 0.0
    a_c: float = 3.0e-3

    # ---------------- background ------------------------------------------
    def w(self, a):
        return self.w0 + self.wa * (1.0 - a)

    def Ode(self, a):
        a = np.asarray(a, dtype=float)
        return (1.0 - self.Om) * a ** (-3.0 * (1.0 + self.w0 + self.wa)) \
            * np.exp(-3.0 * self.wa * (1.0 - a))

    def E2(self, a):
        a = np.asarray(a, dtype=float)
        return self.Om * a ** -3.0 + self.Ode(a)

    def Om_a(self, a):
        return self.Om * np.asarray(a, float) ** -3.0 / self.E2(a)

    def dlnE_dlna(self, a):
        dE2 = -3.0 * self.Om * a ** -3.0 \
            - 3.0 * (1.0 + self.w(a)) * self.Ode(a)
        return 0.5 * dE2 / self.E2(a)

    def de_switch(self, a):
        """Ode(a)/E^2 normalised to 1 today: turns MG on at late times."""
        return (self.Ode(a) / self.E2(a)) / (1.0 - self.Om)

    # ---------------- force law -------------------------------------------
    def mu(self, k, a):
        """G_eff/G as a function of comoving k [1/Mpc] and scale factor."""
        k = np.asarray(k, dtype=float)
        out = np.ones_like(k)
        if self.beta != 0.0:
            out = out + 2.0 * self.beta ** 2
        if self.mu_amp != 0.0 and self.k_c > 0.0:
            s = self.de_switch(a)
            if self.mu_shape == "highk":     # fifth force below Compton scale
                out = out + self.mu_amp * k ** 2 / (k ** 2 + self.k_c ** 2) * s
            elif self.mu_shape == "lowk":    # DE clusters on large scales
                out = out + self.mu_amp * self.k_c ** 2 / (k ** 2 + self.k_c ** 2) * s
        return out

    def source_suppression(self, a):
        """EDE: fractional reduction of the growth source around a_c."""
        if self.f_ede == 0.0:
            return 1.0
        x = np.log(a / self.a_c)
        return 1.0 - self.f_ede * np.exp(-0.5 * x ** 2)

    def params_dict(self) -> dict:
        d = dataclasses.asdict(self)
        d.pop("desc")
        return d


# ----------------------------------------------------------------------------
# Archetype registry
# ----------------------------------------------------------------------------

ARCHETYPES: Dict[str, Cosmology] = {
    "LCDM": Cosmology(
        "LCDM", "baseline: w = -1, GR"),
    "WCDM_QUINT": Cosmology(
        "WCDM_QUINT", "quintessence w = -0.80: DE weaker & earlier, less "
        "growth; at matched amplitude the signature is a LOWER growth rate "
        "f -> colder velocities", w0=-0.80),
    "WCDM_PHANTOM": Cosmology(
        "WCDM_PHANTOM", "phantom w = -1.25: late accelerated expansion, "
        "growth continues longer; hotter velocities", w0=-1.25),
    "FR_GRAV": Cosmology(
        "FR_GRAV", "f(R)-like: fifth force ONLY below the Compton scale "
        "(mu = 1 + 1/3 * k^2/(k^2+k_c^2)); small scales collapse harder -> "
        "thicker filaments, sharper nodes, tilted P(k)",
        mu_amp=1.0 / 3.0, k_c=0.25, mu_shape="highk"),
    "SCREENED": Cosmology(
        "SCREENED", "chameleon: same fifth force as FR_GRAV but suppressed "
        "in overdense regions -- the force lives only in voids/walls; "
        "environment-dependent physics",
        mu_amp=1.0 / 3.0, k_c=0.25, mu_shape="highk",
        screened=True, screen_delta=0.4, screen_width=0.35),
    "COUPLED_DE": Cosmology(
        "COUPLED_DE", "dark-sector coupling beta = 0.15: scale-INdependent "
        "force boost mu = 1 + 2 beta^2 at all times; pure amplitude/rate "
        "shift -- degenerate with sigma_8 from positions alone",
        beta=0.15),
    "CLUSTER_DE": Cosmology(
        "CLUSTER_DE", "clustering DE (c_s ~ 0): DE perturbations add power "
        "on LARGE scales (mu = 1 + amp * k_c^2/(k^2+k_c^2)); mirror image "
        "of FR_GRAV in k",
        mu_amp=0.35, k_c=0.30, mu_shape="lowk"),
    "EDE": Cosmology(
        "EDE", "early dark energy: growth suppressed around a_c -> lower "
        "final amplitude with (nearly) standard shape and rate; the "
        "designed HARD NEGATIVE -- degenerate with amplitude at one "
        "snapshot under primordial norm, nearly invisible under today-norm",
        f_ede=0.35, a_c=3.0e-3),
}

ARCH_COLORS = {                      # shared palette for all visualisations
    "LCDM": "#444444", "WCDM_QUINT": "#1f77b4", "WCDM_PHANTOM": "#17becf",
    "FR_GRAV": "#d62728", "SCREENED": "#e377c2", "COUPLED_DE": "#ff7f0e",
    "CLUSTER_DE": "#2ca02c", "EDE": "#9467bd",
}


# ----------------------------------------------------------------------------
# Linear growth: D(k, a), f(k, a)  (RK4, vectorised over k)
# ----------------------------------------------------------------------------

def growth(cosmo: Cosmology, k: np.ndarray, a_out: Optional[np.ndarray] = None,
           n_steps: int = 400) -> dict:
    """Integrate the growth ODE for every k.  Returns D, f at a=1 (and,
    optionally, D(a)/a histories on `a_out` for plotting)."""
    k = np.atleast_1d(np.asarray(k, dtype=float))
    x0, x1 = np.log(A_INIT), 0.0
    h = (x1 - x0) / n_steps
    D = np.full(k.shape, A_INIT)          # matter-dom growing mode: D = a
    Dp = np.full(k.shape, A_INIT)         # dD/dlna = a

    want_hist = a_out is not None
    if want_hist:
        x_out = np.log(np.asarray(a_out, float))
        hist = np.empty((len(x_out), len(k)))
        j = 0

    def rhs(x, D, Dp):
        a = np.exp(x)
        damp = 2.0 + cosmo.dlnE_dlna(a)
        src = 1.5 * cosmo.Om_a(a) * cosmo.mu(k, a) * cosmo.source_suppression(a)
        return Dp, src * D - damp * Dp

    x = x0
    for _ in range(n_steps):
        if want_hist:
            while j < len(x_out) and x_out[j] <= x + 0.5 * h:
                hist[j] = D
                j += 1
        k1D, k1P = rhs(x, D, Dp)
        k2D, k2P = rhs(x + h / 2, D + h / 2 * k1D, Dp + h / 2 * k1P)
        k3D, k3P = rhs(x + h / 2, D + h / 2 * k2D, Dp + h / 2 * k2P)
        k4D, k4P = rhs(x + h, D + h * k3D, Dp + h * k3P)
        D = D + h / 6 * (k1D + 2 * k2D + 2 * k3D + k4D)
        Dp = Dp + h / 6 * (k1P + 2 * k2P + 2 * k3P + k4P)
        x += h
    out = dict(D=D, f=Dp / D)
    if want_hist:
        while j < len(x_out):
            hist[j] = D
            j += 1
        out["D_hist"] = hist
    return out


# ----------------------------------------------------------------------------
# The archetype web: matched-ICs Zel'dovich with injected force law
# ----------------------------------------------------------------------------

class DarkWeb:
    """Zel'dovich web whose displacement AND velocity fields carry an
    archetype's growth.  Same (seed) => same white noise across archetypes.

    norm="primordial": fixed early amplitude -- growth differences appear in
                       the morphology as well as the kinematics.
    norm="today":      final rms displacement rescaled to match LCDM -- the
                       amplitude channel is deliberately destroyed; only
                       P(k)-shape and velocities carry the physics.
    """

    def __init__(self, cosmo: Cosmology, seed: int = 7, grid: int = 64,
                 box_mpc: float = 75.0, amp: float = 2.2,
                 norm: str = "primordial"):
        self.cosmo = cosmo
        self.seed = seed
        self.grid = grid
        self.box = box_mpc
        self.amp = amp                # LCDM rms displacement, units of cell
        self.norm = norm
        self._cache: Optional[dict] = None

    # -- shared initial conditions (depends on seed only, not archetype) ----
    def _white_and_kgrid(self):
        rng = np.random.default_rng(np.random.SeedSequence(
            entropy=self.seed, spawn_key=(TIERS["web"], 777)))
        Ng, L = self.grid, self.box
        cell = L / Ng
        white = rng.normal(size=(Ng, Ng, Ng))
        kf = 2 * np.pi * np.fft.fftfreq(Ng, d=cell)
        KX, KY, KZ = np.meshgrid(kf, kf, kf, indexing="ij")
        k2 = KX ** 2 + KY ** 2 + KZ ** 2
        kmag = np.sqrt(k2)
        kmag[0, 0, 0] = 1.0
        k2[0, 0, 0] = 1.0
        q = kmag / 0.21                                   # BBKS, Gamma = 0.21
        T = (np.log(1 + 2.34 * q) / (2.34 * q)) * \
            (1 + 3.89 * q + (16.1 * q) ** 2 + (5.46 * q) ** 3 +
             (6.71 * q) ** 4) ** -0.25
        Pk = kmag * T ** 2
        Pk *= np.exp(-k2 * (1.6 * cell) ** 2)
        Pk[0, 0, 0] = 0.0
        return rng, white, (KX, KY, KZ), k2, kmag, Pk, cell

    @staticmethod
    def _psi_from(dk, Ks, k2, kernel=None):
        """Displacement field psi_i = ifft( i K_i / k^2 * kernel * dk )."""
        w = dk if kernel is None else dk * kernel
        return np.stack([np.fft.ifftn(1j * K / k2 * w).real for K in Ks],
                        axis=-1)

    def realize(self) -> dict:
        if self._cache is not None:
            return self._cache
        cosmo = self.cosmo
        rng, white, Ks, k2, kmag, Pk, cell = self._white_and_kgrid()
        Ng, L = self.grid, self.box
        dk = np.fft.fftn(white) * np.sqrt(Pk)

        # ---- growth kernels on a log-k table, interpolated onto the grid --
        k_tab = np.geomspace(2 * np.pi / L * 0.5, np.pi / cell * 2.0, 48)
        gL = growth(ARCHETYPES["LCDM"], k_tab)            # reference
        gA = growth(cosmo, k_tab)
        R_tab = gA["D"] / gL["D"]                         # amplitude ratio(k)
        f_tab = gA["f"]
        Rg = np.interp(kmag.ravel(), k_tab, R_tab).reshape(kmag.shape)
        fg = np.interp(kmag.ravel(), k_tab, f_tab).reshape(kmag.shape)

        # ---- LCDM-normalised base field: rms displacement = amp * cell ----
        psi_L = self._psi_from(dk, Ks, k2)
        scale = self.amp * cell / np.sqrt((psi_L ** 2).sum(-1).mean())
        dk = dk * scale
        psi_L = psi_L * scale

        # ---- archetype displacement & velocity fields ----------------------
        psi_A = self._psi_from(dk, Ks, k2, kernel=Rg)
        vel_A = self._psi_from(dk, Ks, k2, kernel=Rg * fg) * H0
        f_L = float(gL["f"][0])
        vel_L = psi_L * H0 * f_L                          # f is k-indep in LCDM

        if cosmo.screened:
            # chameleon: fifth force suppressed where the (smoothed) linear
            # density is high.  Blend GR <-> MG fields in real space.
            delta = np.fft.ifftn(dk).real
            W = np.exp(-k2 * (2.0 * cell) ** 2)           # smoothing kernel
            delta_s = np.fft.ifftn(np.fft.fftn(delta) * W).real
            delta_s = delta_s / delta_s.std()
            S = 1.0 / (1.0 + np.exp((delta_s - cosmo.screen_delta)
                                    / cosmo.screen_width))
            psi = psi_L + (psi_A - psi_L) * S[..., None]
            vel = vel_L + (vel_A - vel_L) * S[..., None]
        else:
            psi, vel = psi_A, vel_A

        if self.norm == "today":                          # kill amplitude info
            s = np.sqrt((psi_L ** 2).sum(-1).mean()
                        / (psi ** 2).sum(-1).mean())
            psi = psi * s
            vel = vel * s

        # ---- env classification from the deformation tensor ---------------
        # threshold anchored to the MATCHED LCDM field (not per-realization):
        # a relative threshold cancels amplitude differences and would hide
        # the physics from the env classes.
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

        lam = eigenvalues(psi)
        lam_th = 0.35 * eigenvalues(psi_L)[..., 2].std()
        env = (lam > lam_th).sum(-1).reshape(-1).astype(np.int64)

        # ---- evolve --------------------------------------------------------
        ax = (np.arange(Ng) + 0.5) * cell
        QX, QY, QZ = np.meshgrid(ax, ax, ax, indexing="ij")
        Q = np.stack([QX, QY, QZ], -1)
        Q = Q + rng.uniform(-0.5, 0.5, size=Q.shape) * cell   # kill lattice
        X = (Q + psi) % L
        Xf = X.reshape(-1, 3)
        Vf = vel.reshape(-1, 3)

        ijk = np.floor(Xf / cell).astype(int) % Ng
        dens = np.zeros((Ng, Ng, Ng))
        np.add.at(dens, (ijk[:, 0], ijk[:, 1], ijk[:, 2]), 1.0)
        rho = dens[ijk[:, 0], ijk[:, 1], ijk[:, 2]]

        self._cache = dict(x=Xf, v=Vf, env=env, rho=rho, dens=dens,
                           cell=cell, q=Q.reshape(-1, 3),
                           psi=psi.reshape(-1, 3),
                           growth_ratio_tab=(k_tab, R_tab, f_tab, f_L))
        return self._cache

    # ------------------------------------------------------------------
    def sample(self, draw: int = 0, n: int = 4000, bias: float = 2.0,
               jitter_mpc: float = 0.30, rotate: bool = False) -> Sample:
        """Point-cloud draw in the astro_synth Sample schema (tier=web).
        meta carries the archetype parameters = the regression targets."""
        R = self.realize()
        rng = np.random.default_rng(np.random.SeedSequence(
            entropy=self.seed,
            spawn_key=(TIERS["web"],
                       zlib.crc32(self.cosmo.name.encode()) % 2 ** 31,
                       1000 + draw)))
        L = self.box
        p = R["rho"] ** bias
        p = p / p.sum()
        idx = rng.choice(R["x"].shape[0], size=min(n, R["x"].shape[0]),
                         replace=False, p=p)
        pos = R["x"][idx] - L / 2 + rng.normal(0, jitter_mpc, (idx.size, 3))
        vel = R["v"][idx].copy()
        env = R["env"][idx].copy()
        rho_rank = R["rho"][idx].argsort().argsort() / max(idx.size - 1, 1)
        log_m = 10.4 + 1.3 * rho_rank + rng.normal(0, 0.35, idx.size)
        if rotate:
            from astro_synth import random_rotation
            Qr = random_rotation(rng)
            pos = pos @ Qr.T
            vel = vel @ Qr.T
        meta = dict(archetype=self.cosmo.name, norm=self.norm,
                    box_mpc=L, **{k: v for k, v in
                                  self.cosmo.params_dict().items()
                                  if not isinstance(v, str)})
        return Sample(pos * MPC, vel, log_m,
                      np.full(idx.size, LABELS["GALAXY"], np.int64),
                      env, np.full(idx.size, -1, np.int64),
                      TIERS["web"], -1, draw, meta=meta)


# ----------------------------------------------------------------------------
# Diagnostics
# ----------------------------------------------------------------------------

def measure_pk(pos: np.ndarray, box: float, grid: int = 64,
               n_bins: int = 24) -> Tuple[np.ndarray, np.ndarray]:
    """Binned density power spectrum of a point set (NGP assignment).
    Absolute normalisation is arbitrary; use for RATIOS between archetypes."""
    cell = box / grid
    ijk = np.floor((pos % box) / cell).astype(int) % grid
    dens = np.zeros((grid, grid, grid))
    np.add.at(dens, (ijk[:, 0], ijk[:, 1], ijk[:, 2]), 1.0)
    delta = dens / dens.mean() - 1.0
    dk2 = np.abs(np.fft.fftn(delta)) ** 2
    kf = 2 * np.pi * np.fft.fftfreq(grid, d=cell)
    KX, KY, KZ = np.meshgrid(kf, kf, kf, indexing="ij")
    kmag = np.sqrt(KX ** 2 + KY ** 2 + KZ ** 2).ravel()
    bins = np.geomspace(2 * np.pi / box, np.pi / cell, n_bins + 1)
    which = np.digitize(kmag, bins) - 1
    pk = np.zeros(n_bins)
    kc = np.zeros(n_bins)
    for b in range(n_bins):
        m = which == b
        if m.sum() > 0:
            pk[b] = dk2.ravel()[m].mean()
            kc[b] = kmag[m].mean()
    ok = kc > 0
    return kc[ok], pk[ok]


def env_fractions(env: np.ndarray) -> dict:
    n = len(env)
    return {name: float((env == v).mean())
            for name, v in ENV.items() if v >= 0} | {"n": n}


def summary_table(seed: int = 7, grid: int = 64,
                  norm: str = "primordial") -> List[dict]:
    """One-line-per-archetype numeric summary (also used by the viz)."""
    rows = []
    for name, cosmo in ARCHETYPES.items():
        web = DarkWeb(cosmo, seed=seed, grid=grid, norm=norm)
        R = web.realize()
        k_tab, R_tab, f_tab, f_L = R["growth_ratio_tab"]
        disp = np.sqrt((R["psi"] ** 2).sum(1).mean())
        vrms = np.sqrt((R["v"] ** 2).sum(1).mean())
        fr = env_fractions(R["env"])
        rows.append(dict(
            archetype=name, w0=cosmo.w0, wa=cosmo.wa,
            D_ratio_lowk=float(R_tab[0]), D_ratio_highk=float(R_tab[-1]),
            f_lowk=float(f_tab[0]), f_highk=float(f_tab[-1]),
            rms_disp_mpc=float(disp), rms_vel_kms=float(vrms),
            f_void=fr["VOID"], f_wall=fr["WALL"],
            f_fil=fr["FILAMENT"], f_node=fr["NODE"]))
    return rows


if __name__ == "__main__":
    print(f"{'archetype':<14}{'D_lo':>7}{'D_hi':>7}{'f_lo':>7}{'f_hi':>7}"
          f"{'disp':>8}{'v_rms':>8}{'void':>7}{'wall':>7}{'fil':>7}{'node':>7}")
    for r in summary_table():
        print(f"{r['archetype']:<14}"
              f"{r['D_ratio_lowk']:>7.3f}{r['D_ratio_highk']:>7.3f}"
              f"{r['f_lowk']:>7.3f}{r['f_highk']:>7.3f}"
              f"{r['rms_disp_mpc']:>8.2f}{r['rms_vel_kms']:>8.1f}"
              f"{r['f_void']:>7.3f}{r['f_wall']:>7.3f}"
              f"{r['f_fil']:>7.3f}{r['f_node']:>7.3f}")
