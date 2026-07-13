"""σ-study E3: the fitting race — same mixture capacity, four objectives.

One real bank view (N=64), K=64 free isotropic kernels (unit mass each, width
floor 0.08 Mpc): fit positions+widths under
  A  L2 at fixed coarse σ=1.6
  B  L2 σ-annealed 1.6 → 0.15
  C  Poisson NLL (+ε background)
  D  hybrid: L2(σ=1.6) + NLL   (the 4-prong in miniature)
Metrics: placement RMSD (mutual-NN), fraction matched < 0.3 Mpc; coarse-field R².
3D render (plotly, per user): GT vs fitted kernel means per arm.
"""
import sys
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import plotly.graph_objects as go
from plotly.subplots import make_subplots

OUT = "/data/fast/projects/DarkStar/sigma/figs"
torch.manual_seed(0)
d = torch.load("/data/fast/projects/DarkStar/data/bank_e7big.pt", weights_only=False)
P = d["bank"][64][7].double()                                  # [64,3] Mpc
N, K, EPS, FLOOR = 64, 64, 1e-4, 0.08

def render(q, mu, logs):
    sig = FLOOR + torch.nn.functional.softplus(logs)
    d2 = ((q.unsqueeze(1) - mu.unsqueeze(0)) ** 2).sum(-1)     # [Q,K]
    return (torch.exp(-d2 / (2 * sig ** 2)) / (2 * np.pi * sig ** 2) ** 1.5).sum(-1) + EPS

def l2_loss(mu, logs, s):
    q = torch.cat([P + s * 0.5 * torch.randn_like(P),
                   (torch.rand(64, 3).double() * 2 - 1) * P.abs().max() * 1.1])
    sig = FLOOR + torch.nn.functional.softplus(logs)
    se = torch.sqrt(s ** 2 + sig ** 2)
    d2 = ((q.unsqueeze(1) - mu.unsqueeze(0)) ** 2).sum(-1)
    pred = (torch.exp(-d2 / (2 * se ** 2)) / (2 * np.pi * se ** 2) ** 1.5).sum(-1)
    td2 = torch.cdist(q, P) ** 2
    tgt = torch.exp(-td2 / (2 * s * s)).sum(-1) / (2 * np.pi * s * s) ** 1.5
    c = (2 * np.pi * s * s) ** 1.5
    return (((pred - tgt) * c) ** 2).mean()

def nll_loss(mu, logs):
    return -torch.log(render(P, mu, logs)).mean()              # ∫ρ̂ = K const (unit masses)

def fit(mode, iters=3000):
    g = torch.Generator().manual_seed(1)
    mu = (torch.randn(K, 3, generator=g).double() * P.std() * 0.8).requires_grad_(True)
    logs = torch.full((K,), -1.0, dtype=torch.float64, requires_grad=True)
    opt = torch.optim.Adam([mu, logs], lr=0.03)
    for it in range(iters):
        opt.zero_grad()
        if mode == "A":
            loss = l2_loss(mu, logs, 1.6)
        elif mode == "B":
            s = 1.6 * (0.15 / 1.6) ** (it / iters)
            loss = l2_loss(mu, logs, s)
        elif mode == "C":
            loss = nll_loss(mu, logs)
        else:
            loss = l2_loss(mu, logs, 1.6) + nll_loss(mu, logs)
        loss.backward()
        opt.step()
    return mu.detach(), logs.detach()

def metrics(mu):
    D = torch.cdist(P, mu)
    nn_pm = D.argmin(0)
    nn_mp = D.argmin(1)
    mutual = torch.arange(N)[nn_pm[nn_mp] == torch.arange(N)]  # galaxies whose NN kernel NNs back
    dists = D[mutual, nn_mp[mutual]]
    frac = float((dists < 0.3).float().mean() * len(mutual) / N)
    rmsd = float(dists.clamp_max(2.0).pow(2).mean().sqrt())
    return frac, rmsd

fig3d = make_subplots(rows=1, cols=4, specs=[[{"type": "scene"}] * 4],
                      subplot_titles=["A: L2 σ=1.6", "B: L2 annealed", "C: NLL", "D: hybrid"])
rows = []
for i, mode in enumerate("ABCD"):
    mu, logs = fit(mode)
    frac, rmsd = metrics(mu)
    rows.append(f"{mode}: matched<0.3Mpc = {frac:.2f}   RMSD = {rmsd:.3f} Mpc")
    fig3d.add_trace(go.Scatter3d(x=P[:, 0], y=P[:, 1], z=P[:, 2], mode="markers",
                                 marker=dict(size=3.5, color="#334455"), name="GT",
                                 showlegend=(i == 0)), row=1, col=i + 1)
    fig3d.add_trace(go.Scatter3d(x=mu[:, 0], y=mu[:, 1], z=mu[:, 2], mode="markers",
                                 marker=dict(size=3, color="#ee6677", symbol="x"),
                                 name="kernels", showlegend=(i == 0)), row=1, col=i + 1)
fig3d.update_layout(height=420, width=1500, title="Fitting race: GT (dots) vs kernel means (x)")
fig3d.write_html(f"{OUT}/race_3d.html", include_plotlyjs=True)
print("\n".join(rows))
with open("/data/fast/projects/DarkStar/sigma/README.md", "a") as f:
    f.write("\n### E3 race results (N=64 view, K=64 kernels, 3k Adam steps)\n"
            + "\n".join("- " + r for r in rows)
            + "\n- 3D render: figs/race_3d.html (plotly)\n")
