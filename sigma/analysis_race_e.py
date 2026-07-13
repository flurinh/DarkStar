"""Arm E: anneal-then-NLL — continuation for optimization, likelihood for precision."""
import sys, numpy as np, torch
sys.path.insert(0, "/data/fast/projects/DarkStar/sigma")
from analysis_race import fit, metrics, l2_loss, nll_loss, P, K, FLOOR
import torch.nn.functional as F

torch.manual_seed(0)
mu, logs = fit("B", iters=2500)                    # annealed L2 phase
mu = mu.clone().requires_grad_(True)
logs = logs.clone().requires_grad_(True)
opt = torch.optim.Adam([mu, logs], lr=0.01)
for it in range(800):                              # NLL polish phase
    opt.zero_grad()
    loss = nll_loss(mu, logs)
    loss.backward()
    opt.step()
frac, rmsd = metrics(mu.detach())
line = f"E (anneal 2.5k -> NLL 0.8k): matched<0.3Mpc = {frac:.2f}   RMSD = {rmsd:.3f} Mpc"
print(line)
with open("/data/fast/projects/DarkStar/sigma/README.md", "a") as f:
    f.write("- " + line + "\n")
