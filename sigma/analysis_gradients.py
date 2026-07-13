"""σ-study E2: gradient geometry — capture radius (L2_σ) vs unbounded pull (NLL).

Toy: one Gaussian kernel at the origin (width σ_k), one 'missed' galaxy at
distance dgal, background ε. Plot |∂loss/∂μ_kernel| vs d for L2_σ at several σ
and for Poisson NLL. Also: MC gradient-variance of the L2_σ estimator vs σ at
fixed query budget (the Q ∝ σ⁻³ wall).
"""
import sys
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = "/data/fast/projects/DarkStar/sigma/figs"
SIGK = 0.15                                                   # kernel width (≈ fine band, Mpc)
EPS = 1e-4                                                    # background intensity

def rho(q, mu, sigk=SIGK):
    d2 = ((q - mu) ** 2).sum(-1)
    return torch.exp(-d2 / (2 * sigk ** 2)) / (2 * np.pi * sigk ** 2) ** 1.5 + EPS

ds = np.linspace(0.1, 6.0, 40)                                # kernel↔galaxy distance, Mpc
fig, ax = plt.subplots(1, 2, figsize=(11, 4))

# --- L2_σ pull: loss = ∫ (Gσ⊛(ρ̂−δ))², MC over queries near the galaxy+kernel
for s in (0.25, 0.5, 1.0, 2.0):
    pulls = []
    for dg in ds:
        mu = torch.zeros(3, requires_grad=True)
        gal = torch.tensor([dg, 0.0, 0.0])
        q = torch.cat([gal + s * torch.randn(4000, 3), mu.detach() + s * torch.randn(4000, 3)])
        sig_eff = np.sqrt(s ** 2 + SIGK ** 2)
        pred = torch.exp(-((q - mu) ** 2).sum(-1) / (2 * sig_eff ** 2)) \
            / (2 * np.pi * sig_eff ** 2) ** 1.5
        tgt = torch.exp(-((q - gal) ** 2).sum(-1) / (2 * s * s)) / (2 * np.pi * s * s) ** 1.5
        loss = ((pred - tgt) ** 2).mean()
        loss.backward()
        pulls.append(float(mu.grad.norm()))
    p = np.array(pulls)
    ax[0].semilogy(ds, p / p.max(), "-", label=f"L2, σ={s}")

# --- NLL pull: loss = ∫ρ̂ − log ρ̂(x_gal); ∫ρ̂ is constant wrt μ → pull from log term
pulls = []
for dg in ds:
    mu = torch.zeros(3, requires_grad=True)
    gal = torch.tensor([dg, 0.0, 0.0])
    loss = -torch.log(rho(gal, mu))
    loss.backward()
    pulls.append(float(mu.grad.norm()))
p = np.array(pulls)
ax[0].semilogy(ds, p / p.max(), "k--", lw=2, label="Poisson NLL")
ax[0].set_xlabel("kernel ↔ missed-galaxy distance [Mpc]")
ax[0].set_ylabel("normalized |∂loss/∂μ|")
ax[0].set_title("Capture radius (L2) vs unbounded pull (NLL)")
ax[0].legend(); ax[0].grid(alpha=0.3)

# --- MC gradient-variance of L2_σ at fixed Q
Q = 512
sig_list = np.array([0.15, 0.25, 0.4, 0.6, 1.0, 1.6, 2.5])
vars_ = []
for s in sig_list:
    grads = []
    for rep in range(30):
        mu = torch.zeros(3, requires_grad=True)
        gal = torch.tensor([0.6, 0.0, 0.0])
        q = torch.cat([gal + s * torch.randn(Q // 2, 3), s * torch.randn(Q // 2, 3)])
        sig_eff = np.sqrt(s ** 2 + SIGK ** 2)
        pred = torch.exp(-((q - mu) ** 2).sum(-1) / (2 * sig_eff ** 2)) \
            / (2 * np.pi * sig_eff ** 2) ** 1.5
        tgt = torch.exp(-((q - gal) ** 2).sum(-1) / (2 * s * s)) / (2 * np.pi * s * s) ** 1.5
        ((pred - tgt) ** 2).mean().backward()
        grads.append(mu.grad.numpy().copy())
    g = np.array(grads)
    vars_.append(g.var(0).sum() / (np.abs(g.mean(0)).sum() ** 2 + 1e-18))
ax[1].loglog(sig_list, vars_, "o-")
ref = vars_[0] * (sig_list / sig_list[0]) ** -3
ax[1].loglog(sig_list, ref, "--", c="gray", label=r"$\propto \sigma^{-3}$")
ax[1].set_xlabel("σ [Mpc]"); ax[1].set_ylabel("relative grad variance @ fixed Q")
ax[1].set_title("MC estimator noise: Q must scale as σ⁻³")
ax[1].legend(); ax[1].grid(alpha=0.3)
fig.tight_layout(); fig.savefig(f"{OUT}/gradients_geometry.png", dpi=110)
print("wrote gradients_geometry.png")
