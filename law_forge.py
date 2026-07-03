"""
law_forge.py
============

Hidden laws with NO functional-form presumptions.

hidden_laws.py / dark_energy.py inject laws from small NAMED families
(force exponent, G_eff, w0/wa, mu-amplitudes).  That is presumptuous twice:
the model can learn the family instead of the physics, and real dark energy
owes us no such family.  This module removes both presumptions:

  * the LAW IS A FUNCTION DRAW, not a parameter: radial profiles h(r),
    spectral kernels K(k), velocity kernels F(k), and screening responses
    S(delta) are sampled from a Gaussian-process-like prior (random Fourier
    features in log-space) — wiggles, plateaus, bumps, thresholds included;
  * forces may couple to a HIDDEN PER-POINT PROPERTY q ("charge") that is
    NEVER in the observed features, and to mass through random nonlinear
    expressions.  The user's example  F = q * (1/2) m^2  is a one-liner
    here (`TierLaw.example_qm2()`): acceleration a = F/m = q*m/2 depends on
    the object -> the equivalence principle breaks, and v(r) fans out by
    (m, q) instead of collapsing onto one curve.

Supervision changes accordingly: meta carries the law CURVES ON A GRID
(plus the coupling expression and charge model), not family parameters.
The physics head of the autoencoder must output functions; evaluation is
function-space error.  Systems sharing a law share `law_uid` — inferring a
law requires a population, so contrast/regress across same-law samples.

What is honestly NOT recoverable from snapshots (and therefore normalised
away on purpose):
  * one global amplitude per system (median speed is preserved) — like
    marginalising H0;
  * the SIGN of the coupling for orbit-supported systems (speeds see |a|);
  * anything that only affects time evolution, not the equal-time state.

Everything is deterministic given (law_seed, entity, draw).  Pure numpy.
"""
from __future__ import annotations

import dataclasses
from typing import Dict, List, Optional, Tuple

import numpy as np

from astro_synth import (Universe, Sample, galaxy_vc, random_rotation,
                         LABELS, TIERS, G_PC, _rng)
from dark_energy import DarkWeb, ARCHETYPES, H0, growth

TWO_PI = 2.0 * np.pi


# ----------------------------------------------------------------------------
# function prior: GP-like random curves (random Fourier features)
# ----------------------------------------------------------------------------

class RandomCurve:
    """A smooth random function y(x) = RFF-GP; optionally exp() for
    positivity and normalised to 1 at a reference x.  x is usually
    log10(radius / k / whatever), so 'wiggliness' is per decade."""

    def __init__(self, rng: np.random.Generator, x_lo: float, x_hi: float,
                 ell: float = 1.0, sigma: float = 0.8, J: int = 24,
                 positive: bool = True, x_ref: Optional[float] = None):
        self.x_lo, self.x_hi = x_lo, x_hi
        self.positive = positive
        self.omega = rng.normal(0.0, 1.0 / ell, J)
        self.phase = rng.uniform(0.0, TWO_PI, J)
        self.w = rng.normal(0.0, sigma * np.sqrt(2.0 / J), J)
        self.offset = 0.0
        if x_ref is not None:
            self.offset = -self._raw(np.array([x_ref]))[0]

    def _raw(self, x):
        return np.cos(np.outer(x, self.omega) + self.phase) @ self.w

    def __call__(self, x):
        x = np.asarray(x, dtype=float)
        y = (self._raw(np.clip(x, self.x_lo, self.x_hi).ravel())
             .reshape(x.shape) + self.offset)
        return np.exp(np.clip(y, -6.0, 6.0)) if self.positive else y

    @classmethod
    def constant(cls, value: float = 1.0):
        c = cls.__new__(cls)
        c.x_lo, c.x_hi, c.positive = -10.0, 10.0, True
        c.omega = np.zeros(1); c.phase = np.zeros(1); c.w = np.zeros(1)
        c.offset = np.log(value)
        return c

    def grid(self, n: int = 33) -> dict:
        x = np.linspace(self.x_lo, self.x_hi, n)
        return dict(x=x.tolist(), y=self(x).tolist())


# ----------------------------------------------------------------------------
# hidden per-point property ("charge") + random mass/charge coupling
# ----------------------------------------------------------------------------

CHARGE_KINDS = ("lognormal", "signed", "rademacher", "bimodal")


@dataclasses.dataclass
class ChargeModel:
    kind: str
    rho_mass: float          # correlation with standardized log-mass

    @classmethod
    def random(cls, rng) -> "ChargeModel":
        return cls(kind=str(rng.choice(CHARGE_KINDS)),
                   rho_mass=float(rng.uniform(-0.9, 0.9)))

    def sample(self, rng: np.random.Generator, log_mass: np.ndarray
               ) -> np.ndarray:
        z = (log_mass - log_mass.mean()) / (log_mass.std() + 1e-9)
        u = self.rho_mass * z + np.sqrt(1 - self.rho_mass ** 2) \
            * rng.normal(size=len(log_mass))
        if self.kind == "lognormal":
            return np.exp(0.6 * u)
        if self.kind == "signed":
            return u
        if self.kind == "rademacher":
            return np.sign(u) + (u == 0)
        return np.sign(u) * (1.0 + 0.3 * np.abs(rng.normal(size=len(u))))

    def describe(self) -> str:
        return f"q~{self.kind}, corr(log m)={self.rho_mass:+.2f}"


COUPLING_MENU = ("m_pow", "q_lin", "q_pow", "log_m", "sigmoid_m", "const")


@dataclasses.dataclass
class MassCoupling:
    """A random product expression over (m, q): e.g. 0.5 * q * m^2."""
    factors: List[Tuple]

    @classmethod
    def random(cls, rng) -> "MassCoupling":
        n_f = int(rng.integers(1, 4))
        factors = []
        for _ in range(n_f):
            kind = str(rng.choice(COUPLING_MENU))
            if kind == "m_pow":
                factors.append(("m_pow", float(rng.uniform(-1.0, 2.0))))
            elif kind == "q_pow":
                factors.append(("q_pow", float(rng.uniform(0.5, 2.0))))
            elif kind == "sigmoid_m":
                factors.append(("sigmoid_m",
                                float(rng.uniform(-0.5, 0.5)),   # log10 m0
                                float(rng.uniform(0.1, 0.5))))
            elif kind == "const":
                factors.append(("const", float(rng.uniform(0.2, 2.0))))
            else:
                factors.append((kind,))
        return cls(factors)

    def __call__(self, m: np.ndarray, q: np.ndarray) -> np.ndarray:
        out = np.ones_like(np.asarray(m, dtype=float))
        for f in self.factors:
            if f[0] == "m_pow":
                out = out * np.maximum(m, 1e-9) ** f[1]
            elif f[0] == "q_lin":
                out = out * q
            elif f[0] == "q_pow":
                out = out * np.abs(q) ** f[1]
            elif f[0] == "log_m":
                out = out * np.log10(1.0 + np.maximum(m, 0.0))
            elif f[0] == "sigmoid_m":
                out = out / (1.0 + np.exp(-(np.log10(np.maximum(m, 1e-9))
                                            - f[1]) / f[2]))
            elif f[0] == "const":
                out = out * f[1]
        return out

    def describe(self) -> str:
        parts = []
        for f in self.factors:
            parts.append({"m_pow": f"m^{f[1]:.2f}" if len(f) > 1 else "",
                          "q_lin": "q", "q_pow": f"|q|^{f[1]:.2f}"
                          if len(f) > 1 else "", "log_m": "log(1+m)",
                          "sigmoid_m": f"sig(logm;{f[1]:.2f},{f[2]:.2f})"
                          if len(f) > 2 else "",
                          "const": f"{f[1]:.2f}" if len(f) > 1 else ""}[f[0]])
        return " * ".join(p for p in parts if p) or "1"


# ----------------------------------------------------------------------------
# one tier-level law = radial profile x coupling x charge model
# ----------------------------------------------------------------------------

@dataclasses.dataclass
class TierLaw:
    law_uid: int
    h: RandomCurve            # |acceleration| profile over log10 r
    coupling: MassCoupling
    charge: ChargeModel

    @classmethod
    def random(cls, rng, law_uid: int, log_r_lo: float, log_r_hi: float
               ) -> "TierLaw":
        ell = float(rng.uniform(0.6, 2.5))       # wiggliness, per decade
        sigma = float(rng.uniform(0.4, 1.2))
        h = RandomCurve(rng, log_r_lo, log_r_hi, ell=ell, sigma=sigma,
                        x_ref=0.5 * (log_r_lo + log_r_hi))
        return cls(law_uid, h, MassCoupling.random(rng),
                   ChargeModel.random(rng))

    @classmethod
    def example_qm2(cls, law_uid: int = -1) -> "TierLaw":
        """The user's example: F = q * (1/2) m^2, NO r-dependence at all.
        a = F/m = q*m/2  ->  v = sqrt(r |a|) rises like sqrt(r) and fans
        out by charge and mass (equivalence principle broken)."""
        return cls(law_uid, RandomCurve.constant(1.0),
                   MassCoupling([("const", 0.5), ("q_lin",),
                                 ("m_pow", 2.0)]),
                   ChargeModel(kind="lognormal", rho_mass=0.0))

    def accel(self, r_pc: np.ndarray, m: np.ndarray, q: np.ndarray
              ) -> np.ndarray:
        """|a|(r, m, q).  F = coupling(m, q) * h(r);  a = F / m.
        Speeds see |a| only: the coupling sign is honestly unrecoverable
        from a snapshot of orbit-supported systems."""
        a = np.abs(self.coupling(m, q)) * self.h(np.log10(
            np.maximum(r_pc, 1e-12))) / np.maximum(m, 1e-9)
        return a

    def meta(self) -> dict:
        return dict(law_uid=self.law_uid, h_curve=self.h.grid(),
                    coupling=self.coupling.describe(),
                    charge=self.charge.describe())


# ----------------------------------------------------------------------------
# applying a TierLaw to astro_synth samples (snapshot-exact kinematics)
# ----------------------------------------------------------------------------

def _norm_median(fac: np.ndarray, sel: Optional[np.ndarray] = None
                 ) -> np.ndarray:
    """Amplitude is one unrecoverable global number: normalise it away
    (median over `sel` if given), THEN clip relative outliers."""
    med = np.median(fac[sel] if sel is not None else fac)
    return np.clip(fac / max(med, 1e-30), 1e-3, 1e3)


# one calibration constant PER LAW (not per system!): pin the law to a
# Kepler-like speed at a fixed fiducial (r*, m*, q = 1).  Normalising per
# sample instead would re-anchor every system and erase the cross-system
# radial trend — the law's amplitude is one global number, like G.
FIDUCIAL = {"planetary": (10.0 ** -4.25, 1.0e-4),   # (r* pc, m* Msun)
            "galaxy": (10.0 ** 3.2, 0.5)}


def _law_speed_ratio(law: TierLaw, tier: str, r, m, q, v_ref) -> np.ndarray:
    r_s, m_s = FIDUCIAL[tier]
    v_tgt = np.sqrt(np.maximum(r, 1e-12) * law.accel(r, m, q))
    v_tgt_s = np.sqrt(r_s * law.accel(np.array([r_s]), np.array([m_s]),
                                      np.array([1.0]))[0])
    return v_tgt / np.maximum(v_tgt_s, 1e-30) * v_ref(r_s)


def forge_sample(u: Universe, tier: str, i: int, law: TierLaw,
                 draw: int = 0, rotate: bool = True,
                 n_override: Optional[int] = None) -> Sample:
    """Sample entity i with the forged law written into its kinematics.

    planetary/galaxy: per-point speeds rescaled to v = sqrt(r |a(r,m,q)|)
      relative to the generator's Newtonian expectation (directions — and
      hence orbit geometry, spin, chirality — preserved).
    cluster: speeds fully redrawn Maxwellian with sigma_i^2 ~ r |a_i|
      (local support against the forged field), directions isotropic.
    """
    s = u.sample(tier, i, draw, rotate=False, n_override=n_override)
    rng = np.random.default_rng(np.random.SeedSequence(
        entropy=u.seed, spawn_key=(90000 + law.law_uid % 10000,
                                   TIERS[tier], i, draw)))
    m = 10.0 ** s.log_mass
    q = law.charge.sample(rng, s.log_mass)
    r = np.linalg.norm(s.pos, axis=1)

    if tier == "planetary":
        hosts = np.isin(s.label, [LABELS["STAR"], LABELS["BLACK_HOLE"],
                                  LABELS["NEUTRON_STAR"]])
        m_host = m[hosts].sum()
        v_kep = lambda rr: np.sqrt(G_PC * m_host / np.maximum(rr, 1e-12))
        v_new = _law_speed_ratio(law, "planetary", r, m, q, v_kep)
        fac = np.clip(v_new / np.maximum(v_kep(r), 1e-12), 1e-3, 1e3)
        fac[hosts] = 1.0
        s.vel = s.vel * fac[:, None]
        mw = m[:, None]
        s.vel = s.vel - (mw * s.vel).sum(0) / mw.sum()
    elif tier == "cluster":
        sig = np.sqrt(np.maximum(r, 1e-6) * law.accel(r, m, q))
        sig = _norm_median(sig) * np.median(np.linalg.norm(s.vel, axis=1))
        s.vel = rng.normal(size=s.vel.shape) * (sig / np.sqrt(3.0))[:, None]
        mw = m[:, None]
        s.vel = s.vel - (mw * s.vel).sum(0) / mw.sum()
    elif tier == "galaxy":
        ent = u.galaxies[i]
        rr = np.maximum(r, 1.0)
        v_new = _law_speed_ratio(law, "galaxy", rr, m, q,
                                 lambda x: galaxy_vc(ent, x))
        fac = np.clip(v_new / np.maximum(galaxy_vc(ent, rr), 1e-3),
                      1e-3, 1e3)
        fac[s.label == LABELS["SMBH"]] = 1.0
        s.vel = s.vel * fac[:, None]
    else:
        raise KeyError(f"forge_sample handles tiers 0/1/3; web -> ForgedWeb")

    if rotate:
        Q = random_rotation(rng)
        s.pos = s.pos @ Q.T
        s.vel = s.vel @ Q.T
    s.meta = {**s.meta, "hidden_law": "FORGED", **law.meta()}
    return s


# ----------------------------------------------------------------------------
# forged cosmic web: free kernels + free screening + parity-violating curl
# ----------------------------------------------------------------------------

@dataclasses.dataclass
class WebLaw:
    law_uid: int
    K: RandomCurve            # displacement kernel over log10 k
    F: RandomCurve            # velocity kernel over log10 k (units of f_LCDM)
    S: RandomCurve            # screening response over delta/sigma (raw GP)
    use_screening: bool
    curl_frac: float          # 0 = potential flow (standard); >0 = new physics
    helicity: float           # -1..1: PARITY-VIOLATING dark component

    @classmethod
    def random(cls, rng, law_uid: int, box: float = 75.0, grid: int = 64
               ) -> "WebLaw":
        lk_lo = np.log10(TWO_PI / box * 0.5)
        lk_hi = np.log10(np.pi / (box / grid) * 2.0)
        pivot = np.log10(TWO_PI / box * 4.0)
        return cls(
            law_uid,
            K=RandomCurve(rng, lk_lo, lk_hi, ell=float(rng.uniform(0.8, 2.0)),
                          sigma=float(rng.uniform(0.3, 0.9)), x_ref=pivot),
            F=RandomCurve(rng, lk_lo, lk_hi, ell=float(rng.uniform(0.8, 2.0)),
                          sigma=float(rng.uniform(0.2, 0.7)), x_ref=None),
            S=RandomCurve(rng, -3.0, 4.0, ell=float(rng.uniform(1.0, 3.0)),
                          sigma=1.0, positive=False),
            use_screening=bool(rng.random() < 0.6),
            curl_frac=float(rng.uniform(0.0, 0.35) * (rng.random() < 0.5)),
            helicity=float(rng.uniform(-1.0, 1.0)))

    def meta(self) -> dict:
        return dict(law_uid=self.law_uid, K_curve=self.K.grid(),
                    F_curve=self.F.grid(), S_curve=self.S.grid(),
                    use_screening=self.use_screening,
                    curl_frac=self.curl_frac, helicity=self.helicity)


class ForgedWeb(DarkWeb):
    """Same matched white-noise ICs as DarkWeb, but displacement/velocity
    built from FREE kernels instead of a cosmology:

        psi_k   = psi_LCDM_k * K(k)          (any spectral reshaping)
        vel_k   = H0 * f_LCDM * F(k) * psi_k (any growth-rate function)
        blend by S(delta) if screening       (any environmental response)
        + optional solenoidal component with helicity: a PARITY-VIOLATING
          flow no scalar dark energy can produce — probes the encoder's
          pseudoscalar channel at cosmic scale.

    Amplitude is normalised to the LCDM rms (norm='today' philosophy):
    forged laws are shape/velocity/parity signals by construction.
    """

    def __init__(self, law: WebLaw, seed: int = 7, grid: int = 64,
                 box_mpc: float = 75.0, amp: float = 2.2):
        super().__init__(ARCHETYPES["LCDM"], seed=seed, grid=grid,
                         box_mpc=box_mpc, amp=amp, norm="today")
        self.law = law

    def realize(self) -> dict:
        if self._cache is not None:
            return self._cache
        law = self.law
        rng, white, Ks, k2, kmag, Pk, cell = self._white_and_kgrid()
        Ng, L = self.grid, self.box
        dk = np.fft.fftn(white) * np.sqrt(Pk)

        psi_L = self._psi_from(dk, Ks, k2)
        scale = self.amp * cell / np.sqrt((psi_L ** 2).sum(-1).mean())
        dk = dk * scale
        psi_L = psi_L * scale
        f_L = float(growth(ARCHETYPES["LCDM"], np.array([0.1]))["f"][0])

        lk = np.log10(np.maximum(kmag, 1e-12))
        Kk = law.K(lk.ravel()).reshape(kmag.shape)
        Fk = law.F(lk.ravel()).reshape(kmag.shape)
        psi_A = self._psi_from(dk, Ks, k2, kernel=Kk)
        vel_A = self._psi_from(dk, Ks, k2, kernel=Kk * Fk) * H0 * f_L
        vel_L = psi_L * H0 * f_L

        if law.use_screening:
            delta = np.fft.ifftn(dk).real
            W = np.exp(-k2 * (2.0 * cell) ** 2)
            d_s = np.fft.ifftn(np.fft.fftn(delta) * W).real
            d_s = d_s / d_s.std()
            S = 1.0 / (1.0 + np.exp(-law.S(d_s.ravel()))).reshape(d_s.shape)
            psi = psi_L + (psi_A - psi_L) * S[..., None]
            vel = vel_L + (vel_A - vel_L) * S[..., None]
        else:
            psi, vel = psi_A, vel_A

        if law.curl_frac > 0.0:
            # solenoidal + helical component from an independent random field
            wk = np.stack([np.fft.fftn(rng.normal(size=(Ng, Ng, Ng)))
                           for _ in range(3)], axis=-1) * np.sqrt(Pk)[..., None]
            khat = np.stack([K / np.maximum(kmag, 1e-12) for K in Ks], -1)
            wk = wk - khat * (wk * khat).sum(-1, keepdims=True)  # div-free
            cross = np.cross(khat, wk)                            # i k x w
            wk = wk + 1j * law.helicity * cross
            psi_c = np.stack([np.fft.ifftn(wk[..., i]).real
                              for i in range(3)], axis=-1)
            rms_g = np.sqrt((psi ** 2).sum(-1).mean())
            rms_c = np.sqrt((psi_c ** 2).sum(-1).mean())
            psi_c = psi_c * (law.curl_frac * rms_g / rms_c)
            psi = psi + psi_c
            vel = vel + psi_c * H0 * f_L

        s = np.sqrt((psi_L ** 2).sum(-1).mean() / (psi ** 2).sum(-1).mean())
        psi = psi * s
        vel = vel * s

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

        ax = (np.arange(Ng) + 0.5) * cell
        QX, QY, QZ = np.meshgrid(ax, ax, ax, indexing="ij")
        Q = np.stack([QX, QY, QZ], -1)
        Q = Q + rng.uniform(-0.5, 0.5, size=Q.shape) * cell
        X = (Q + psi) % L
        Xf = X.reshape(-1, 3)
        ijk = np.floor(Xf / cell).astype(int) % Ng
        dens = np.zeros((Ng, Ng, Ng))
        np.add.at(dens, (ijk[:, 0], ijk[:, 1], ijk[:, 2]), 1.0)
        rho = dens[ijk[:, 0], ijk[:, 1], ijk[:, 2]]
        self._cache = dict(x=Xf, v=vel.reshape(-1, 3), env=env, rho=rho,
                           dens=dens, cell=cell, q=Q.reshape(-1, 3),
                           psi=psi.reshape(-1, 3),
                           growth_ratio_tab=(np.array([0.1]),
                                             np.array([1.0]),
                                             np.array([f_L]), f_L))
        return self._cache

    def sample(self, draw: int = 0, n: int = 4000, **kw) -> Sample:
        s = super().sample(draw=draw, n=n, **kw)
        s.meta = dict(archetype="FORGED", box_mpc=self.box,
                      **self.law.meta())
        return s


# ----------------------------------------------------------------------------
# the forge: one master seed -> a whole population of universes-with-laws
# ----------------------------------------------------------------------------

class LawForge:
    """draw(i) -> a consistent hidden-law set for 'universe i': one law per
    tier (0, 1, 3) + one web law.  Systems generated under draw(i) share
    law_uid = i: the population the model must pool to infer the law."""

    RANGES = {"planetary": (-6.0, -2.5),    # log10 r in pc
              "cluster": (-1.5, 1.8),
              "galaxy": (1.5, 4.9)}

    def __init__(self, seed: int = 7, box: float = 75.0, grid: int = 64):
        self.seed = seed
        self.box, self.grid = box, grid

    def draw(self, i: int) -> Dict[str, object]:
        rng = np.random.default_rng(np.random.SeedSequence(
            entropy=self.seed, spawn_key=(424242, i)))
        out = {t: TierLaw.random(rng, i, *self.RANGES[t])
               for t in self.RANGES}
        out["web"] = WebLaw.random(rng, i, box=self.box, grid=self.grid)
        return out


# ----------------------------------------------------------------------------
if __name__ == "__main__":
    u = Universe(master_seed=7, counts=dict(planetary=4, cluster=2,
                                            neighborhood=2, galaxy=6, web=1))

    print("== the user's example: F = q * (1/2) m^2  (no r-dependence) ==")
    law = TierLaw.example_qm2()
    rr, vv = [], []
    for i in range(4):                      # pool systems+draws: the (q, m)
        for d in range(12):                 # fan is large per point
            s = forge_sample(u, "planetary", i, law, draw=d)
            pl = s.label == LABELS["PLANET"]
            rr.append(np.linalg.norm(s.pos[pl], axis=1))
            vv.append(np.linalg.norm(s.vel[pl], axis=1))
    rr, vv = np.concatenate(rr), np.concatenate(vv)
    slope = np.polyfit(np.log(rr), np.log(vv), 1)[0]
    print(f"  v-r slope = {slope:+.3f}  (Newton: -0.5; this law: +0.5 "
          f"up to the q,m fan)")

    print("== random forged laws: is the injected h(r) recoverable? ==")
    forge = LawForge(seed=7)
    for li in range(3):
        laws = forge.draw(li)
        tl: TierLaw = laws["galaxy"]
        s = forge_sample(u, "galaxy", 0, tl, draw=0, n_override=8000,
                         rotate=True)
        r = np.linalg.norm(s.pos, axis=1)
        v = np.linalg.norm(s.vel, axis=1)
        # naive nonparametric recovery: bin a_hat = v^2/r vs log r
        lr = np.log10(np.maximum(r, 1.0))
        bins = np.linspace(tl.h.x_lo + 0.6, tl.h.x_hi - 0.3, 14)
        w = np.digitize(lr, bins)
        xs, ys = [], []
        for b in range(1, len(bins)):
            msk = w == b
            if msk.sum() > 30:
                xs.append(0.5 * (bins[b - 1] + bins[b]))
                ys.append(np.median(v[msk] ** 2 / r[msk]))
        xs, ys = np.array(xs), np.array(ys)
        truth = tl.h(xs)
        ys = ys / np.exp(np.mean(np.log(ys)) - np.mean(np.log(truth)))
        err = float(np.sqrt(np.mean((np.log(ys) - np.log(truth)) ** 2)))
        print(f"  law {li}: coupling = {tl.coupling.describe():<38} "
              f"charge: {tl.charge.describe():<28} "
              f"log-L2(h_recovered, h_true) = {err:.3f}")

    print("== forged web: free kernels + parity ==")
    wl = LawForge(seed=7).draw(0)["web"]
    fw = ForgedWeb(wl, seed=7, grid=48)
    R = fw.realize()
    print(f"  screening={wl.use_screening}  curl_frac={wl.curl_frac:.2f}  "
          f"helicity={wl.helicity:+.2f}")
    print(f"  rms displacement = "
          f"{np.sqrt((R['psi'] ** 2).sum(1).mean()):.2f} Mpc (normalised), "
          f"env fractions: void={float((R['env']==0).mean()):.3f} "
          f"fil={float((R['env']==2).mean()):.3f}")
