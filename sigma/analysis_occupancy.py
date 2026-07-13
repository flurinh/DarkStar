"""σ-study E1: occupancy number, skewness crossover, Gaussianization — real bank.

Measures, per N: n_eff(σ) (galaxies per kernel volume), the skewness γ1(σ) of the
smoothed field y_σ at query points, the crossover σ* (γ1=1 ⇔ n_eff≈1), and the
value-distribution morph of y_σ (spike-law → Gaussian). CPU-only, subsampled.
"""
import sys
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, "/data/fast/projects/DarkStar")

SIGMAS = np.array([0.1, 0.15, 0.25, 0.4, 0.6, 1.0, 1.6, 2.5, 4.0, 6.5])   # Mpc
VIEWS = 48
OUT = "/data/fast/projects/DarkStar/sigma/figs"

d = torch.load("/data/fast/projects/DarkStar/data/bank_e7big.pt", weights_only=False)
fig1, ax1 = plt.subplots(1, 2, figsize=(11, 4))
fig2, ax2 = plt.subplots(1, len(SIGMAS[::3]), figsize=(3.2 * len(SIGMAS[::3]), 3), sharey=False)
report = []
for n in (64, 512):
    stats_neff, stats_g1 = [], []
    for s in SIGMAS:
        neffs, g1s, vals_all = [], [], []
        for v in range(VIEWS):
            P = d["bank"][n][v].double()                       # [n,3] Mpc, centered
            # queries: jittered points + bbox fill (like training)
            q = torch.cat([P + s * 0.5 * torch.randn_like(P),
                           (torch.rand(n, 3).double() * 2 - 1)
                           * P.abs().max() * 1.1])
            d2 = torch.cdist(q, P) ** 2
            y = torch.exp(-d2 / (2 * s * s)).sum(-1) / (2 * np.pi * s * s) ** 1.5
            # occupancy: mean # neighbors within kernel volume around DATA points
            dd = torch.cdist(P, P)
            neffs.append(float((dd < np.sqrt(4 * np.pi) * s / 2).float().sum(-1).mean()) - 1.0)  # minus self
            yv = y.numpy()
            m, sd = yv.mean(), yv.std() + 1e-12
            g1s.append(float(((yv - m) ** 3).mean() / sd ** 3))
            vals_all.append(yv)
        stats_neff.append(np.mean(neffs))
        stats_g1.append(np.mean(g1s))
        if n == 512 and s in SIGMAS[::3]:
            k = list(SIGMAS[::3]).index(s)
            va = np.concatenate(vals_all)
            va = va / va.mean()
            ax2[k].hist(va, bins=80, range=(0, 6), density=True, color="#4477aa")
            ax2[k].set_title(f"σ={s} Mpc  γ1={np.mean(g1s):.1f}")
            ax2[k].set_xlabel("y_σ / mean")
    stats_neff, stats_g1 = np.array(stats_neff), np.array(stats_g1)
    ax1[0].loglog(SIGMAS, stats_neff, "o-", label=f"N={n}")
    ax1[1].loglog(SIGMAS, np.abs(stats_g1), "o-", label=f"N={n}")
    # crossover: γ1 = 1
    i = np.argmin(np.abs(np.log(np.abs(stats_g1) + 1e-9)))
    report.append(f"N={n}: sigma*(gamma1=1) ~ {SIGMAS[i]:.2f} Mpc "
                  f"(n_eff there = {stats_neff[i]:.2f}); "
                  f"n_eff=1 at sigma ~ {np.interp(1.0, stats_neff, SIGMAS):.2f} Mpc")
ax1[0].axhline(1, ls="--", c="gray"); ax1[0].set_xlabel("σ [Mpc]"); ax1[0].set_ylabel("n_eff(σ)")
ax1[1].axhline(1, ls="--", c="gray"); ax1[1].set_xlabel("σ [Mpc]"); ax1[1].set_ylabel("|skewness γ1| of y_σ")
for a in ax1: a.legend(); a.grid(alpha=0.3)
fig1.suptitle("Occupancy & Gaussianization crossover (real bank)")
fig1.tight_layout(); fig1.savefig(f"{OUT}/occupancy_crossover.png", dpi=110)
fig2.suptitle("y_σ value distribution: spike law → Gaussian (N=512)")
fig2.tight_layout(); fig2.savefig(f"{OUT}/occupancy_histograms.png", dpi=110)
print("\n".join(report))
