"""
trajectories.py
===============

Cheap time-resolved galaxy trajectories: a particle-mesh (PM) leapfrog
integrator — the computational core of the FastPM / COLA family — in pure
numpy, on top of the existing DarkStar initial conditions.

Why not an off-the-shelf tool: existing fast codes (FastPM, pmwd, COLA
implementations) integrate GRAVITY; DarkStar needs a MODIFIABLE force law
— the discrete pair interaction injected DURING the integration, acting
between tagged galaxy tracers at every step.  A ~200-line PM loop we own
is the cheapest correct answer.

Scheme (kick-drift-kick in the scale factor a, momentum p = a*v so the
Hubble drag is implicit):
    x : comoving positions [Mpc];  p = a * v_peculiar [km/s]
    drift:  dx/da = p / (a^3 E(a) H0)
    kick :  dp/da = g / (a E(a) H0) ,   g = -grad(phi) [comoving]
    Poisson: lap(phi) = (3/2) Om H0^2 delta / a       (CIC deposit + FFT)
    + optional pair force on the n_gal tagged tracers:
        g_pair,i = beta * <|g_PM|>_gal * ghat_i,
        ghat from DiscretePairLaw g(class_i, class_j) h(r) — normalized so
        the dark force is a fixed fraction beta of gravity on galaxies.

ICs: the SAME white-noise field as DarkWeb (matched seeds!), Zel'dovich-
scaled to a_init with the growth module: psi(a_i) = D(a_i)/D(1) psi,
v(a_i) = a_i H(a_i) f(a_i) psi(a_i).

Validation (in __main__): evolving with the pair force OFF and comparing
the rms displacement growth against the growth ODE D(a) — the integrator
must reproduce linear theory on large scales.

Cost: grid 64^3 (262k particles), 30 steps ~ 25 s on CPU; grid 48^3 ~ 8 s.
1000 universes at 48^3 => ~2.5 h single-core, embarrassingly parallel.

Output: dict with
    a_grid    [T]          scale factors (a_init .. 1)
    traj      [T, n_gal, 3]  comoving galaxy positions (Mpc)
    vel       [T, n_gal, 3]  peculiar velocities (km/s)
    cls       [n_gal]        hidden coupling classes (if law given)
    snap      [T, m, 3]      thinned full-DM positions (for the web movie)
"""
from __future__ import annotations

from typing import Optional, Tuple

import numpy as np

from dark_energy import ARCHETYPES, Cosmology, growth, H0
from pair_forge import DiscretePairLaw, make_properties, pair_kick


# ----------------------------------------------------------------------------
# CIC (cloud-in-cell) deposit and interpolation
# ----------------------------------------------------------------------------

def cic_deposit(x: np.ndarray, Ng: int, box: float) -> np.ndarray:
    cell = box / Ng
    u = (x / cell) - 0.5
    i0 = np.floor(u).astype(int)
    f = u - i0
    rho = np.zeros((Ng, Ng, Ng))
    for dx in (0, 1):
        for dy in (0, 1):
            for dz in (0, 1):
                w = (np.abs(1 - dx - f[:, 0]) * np.abs(1 - dy - f[:, 1])
                     * np.abs(1 - dz - f[:, 2]))
                np.add.at(rho, ((i0[:, 0] + dx) % Ng, (i0[:, 1] + dy) % Ng,
                                (i0[:, 2] + dz) % Ng), w)
    return rho


def cic_readout(field3: np.ndarray, x: np.ndarray, Ng: int, box: float
                ) -> np.ndarray:
    """Trilinear read of a vector field (Ng,Ng,Ng,3) at positions x."""
    cell = box / Ng
    u = (x / cell) - 0.5
    i0 = np.floor(u).astype(int)
    f = u - i0
    out = np.zeros((len(x), 3))
    for dx in (0, 1):
        for dy in (0, 1):
            for dz in (0, 1):
                w = (np.abs(1 - dx - f[:, 0]) * np.abs(1 - dy - f[:, 1])
                     * np.abs(1 - dz - f[:, 2]))
                out += w[:, None] * field3[(i0[:, 0] + dx) % Ng,
                                           (i0[:, 1] + dy) % Ng,
                                           (i0[:, 2] + dz) % Ng]
    return out


# ----------------------------------------------------------------------------
# the PM box
# ----------------------------------------------------------------------------

class PMBox:
    """Matched-ICs PM integrator.  Same seed => same white noise as
    DarkWeb, so PM trajectories are the time-resolved upgrade of the
    existing snapshots."""

    def __init__(self, seed: int = 7, grid: int = 64, box_mpc: float = 75.0,
                 amp: float = 2.2, cosmo: Optional[Cosmology] = None):
        from dark_energy import DarkWeb
        self.cosmo = cosmo or ARCHETYPES["LCDM"]
        self.seed, self.grid, self.box, self.amp = seed, grid, box_mpc, amp
        self._web = DarkWeb(self.cosmo, seed=seed, grid=grid,
                            box_mpc=box_mpc, amp=amp)

    # -- gravity: CIC -> FFT Poisson -> gradient -> readout -----------------
    def _pm_accel(self, x: np.ndarray, a: float) -> np.ndarray:
        Ng, L = self.grid, self.box
        cell = L / Ng
        rho = cic_deposit(x % L, Ng, L)
        delta = rho / rho.mean() - 1.0
        dk = np.fft.fftn(delta)
        kf = 2 * np.pi * np.fft.fftfreq(Ng, d=cell)
        KX, KY, KZ = np.meshgrid(kf, kf, kf, indexing="ij")
        k2 = KX ** 2 + KY ** 2 + KZ ** 2
        k2[0, 0, 0] = 1.0
        phik = -(1.5 * self.cosmo.Om * H0 ** 2 / a) * dk / k2
        phik[0, 0, 0] = 0.0
        g = np.stack([np.fft.ifftn(-1j * K * phik).real
                      for K in (KX, KY, KZ)], axis=-1)
        return cic_readout(g, x % L, Ng, L)

    # -- run ------------------------------------------------------------------
    def run(self, n_steps: int = 30, a_init: float = 0.1,
            law: Optional[DiscretePairLaw] = None, n_gal: int = 3200,
            beta_pair: float = 0.3, snap_thin: int = 8,
            record_every: int = 1) -> dict:
        Ng, L = self.grid, self.box
        cell = L / Ng
        rng, white, Ks, k2, kmag, Pk, _ = self._web._white_and_kgrid()
        dk = np.fft.fftn(white) * np.sqrt(Pk)
        psi1 = self._web._psi_from(dk, Ks, k2)
        scale = self.amp * cell / np.sqrt((psi1 ** 2).sum(-1).mean())
        psi1 = (psi1 * scale).reshape(-1, 3)

        # growth-scaled Zel'dovich ICs at a_init
        aa = np.geomspace(a_init, 1.0, 8)
        g_tab = growth(self.cosmo, np.array([0.1]), a_out=aa)
        D_i = float(g_tab["D_hist"][0, 0])          # D(a_init), D(1)~norm
        D_1 = float(g_tab["D_hist"][-1, 0])
        gi = growth(self.cosmo, np.array([0.1]), a_out=np.array([a_init]))
        f_i = float(growth_f_at(self.cosmo, a_init))
        ax = (np.arange(Ng) + 0.5) * cell
        QX, QY, QZ = np.meshgrid(ax, ax, ax, indexing="ij")
        q = np.stack([QX, QY, QZ], -1).reshape(-1, 3)
        q = q + rng.uniform(-0.5, 0.5, size=q.shape) * cell
        psi_i = psi1 * (D_i / D_1)
        x = (q + psi_i) % L
        E_i = float(np.sqrt(self.cosmo.E2(a_init)))
        v = psi_i * (a_init * H0 * E_i * f_i)       # ZA velocities [km/s]
        p = a_init * v                              # momentum p = a*v

        # tag galaxies by initial (linear) density rank — their identity
        # persists for the whole run: TRAJECTORIES, not resampling
        delta_lin = np.fft.ifftn(dk * scale).real.reshape(-1)
        order = np.argsort(-delta_lin)
        gal = np.sort(order[:n_gal])
        cls = None
        if law is not None:
            grng = np.random.default_rng(np.random.SeedSequence(
                entropy=self.seed, spawn_key=(6060,)))
            rho_rank = delta_lin[gal].argsort().argsort() / max(n_gal - 1, 1)
            props = make_properties(grng, rho_rank, np.zeros(n_gal))
            H = law.hidden(props)
            law.fit(H)
            cls = law.classes_of(H)

        a_edges = np.linspace(a_init, 1.0, n_steps + 1)
        traj = [x[gal].copy()]
        vels = [v[gal].copy()]
        snaps = [x[::snap_thin].copy()]
        a_rec = [a_init]
        for s in range(n_steps):
            a0, a1 = a_edges[s], a_edges[s + 1]
            ah = 0.5 * (a0 + a1)
            da = a1 - a0

            def kick_fac(a):
                return 1.0 / (a * np.sqrt(self.cosmo.E2(a)) * H0)

            def drift_fac(a):
                return 1.0 / (a ** 3 * np.sqrt(self.cosmo.E2(a)) * H0)

            def total_g(xx, a):
                g = self._pm_accel(xx, a)
                if law is not None:
                    gp = pair_kick((xx[gal] % L), H, law, r_cut=15.0)
                    g_rms = np.sqrt((g[gal] ** 2).sum(1).mean())
                    gp_rms = np.sqrt((gp ** 2).sum(1).mean()) + 1e-30
                    g[gal] += gp * (beta_pair * g_rms / gp_rms)
                return g

            p = p + total_g(x, a0) * kick_fac(a0) * (da / 2)   # kick
            x = (x + p * drift_fac(ah) * da) % L               # drift
            p = p + total_g(x, a1) * kick_fac(a1) * (da / 2)   # kick

            if (s + 1) % record_every == 0 or s == n_steps - 1:
                traj.append(x[gal].copy())
                vels.append((p[gal] / a1).copy())
                snaps.append(x[::snap_thin].copy())
                a_rec.append(a1)

        return dict(a_grid=np.array(a_rec), traj=np.stack(traj),
                    vel=np.stack(vels), gal=gal, cls=cls,
                    snap=np.stack(snaps), box=L)


def growth_f_at(cosmo: Cosmology, a: float) -> float:
    """f = dlnD/dlna at scale factor a (from the growth ODE)."""
    eps = 0.02
    aa = np.array([a * (1 - eps), a, a * (1 + eps)])
    g = growth(cosmo, np.array([0.1]), a_out=aa)
    D = g["D_hist"][:, 0]
    return float((np.log(D[2]) - np.log(D[0]))
                 / (np.log(aa[2]) - np.log(aa[0])))


# ----------------------------------------------------------------------------
if __name__ == "__main__":
    import time

    print("== growth validation: PM (no pair force) vs linear theory ==")
    t0 = time.time()
    box = PMBox(seed=7, grid=48)
    out = box.run(n_steps=24, a_init=0.1, law=None, n_gal=2000,
                  record_every=6)
    dt = time.time() - t0
    # rms displacement from initial positions vs D(a)/D(a_init)
    x0 = out["traj"][0]
    L = out["box"]
    aa = out["a_grid"]
    g = growth(ARCHETYPES["LCDM"], np.array([0.1]), a_out=aa)
    D = g["D_hist"][:, 0]
    print(f"  grid 48^3, 24 steps: {dt:.1f} s")
    print(f"  {'a':>6} {'rms disp [Mpc]':>15} {'linear D ratio':>15} "
          f"{'measured ratio':>15}")
    d0 = None
    for t in range(len(aa)):
        d = ((out['traj'][t] - x0 + L / 2) % L) - L / 2
        rms = float(np.sqrt((d ** 2).sum(1).mean()))
        if t == 1:
            d0 = rms
        ratio = rms / d0 if (d0 and t >= 1) else float("nan")
        # displacement from ICs grows as D(a) - D(a_init) in linear theory
        lin = ((D[t] - D[0]) / (D[1] - D[0])) if t >= 1 else float("nan")
        print(f"  {aa[t]:6.2f} {rms:15.2f} {lin:15.2f} {ratio:15.2f}")

    print("== with the pair law injected during evolution ==")
    law = DiscretePairLaw.example_diff_sq_classes("log_spin", K=5)
    t0 = time.time()
    out2 = box.run(n_steps=24, a_init=0.1, law=law, n_gal=1500,
                   beta_pair=0.3, record_every=6)
    print(f"  done in {time.time() - t0:.1f} s; "
          f"traj shape {out2['traj'].shape} (T, n_gal, 3), "
          f"classes: {np.bincount(out2['cls'])}")
