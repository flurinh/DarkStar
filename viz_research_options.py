#!/usr/bin/env python3
"""figs_de/trajectory_options.html — the deep-research verdict, visually:
method ladder with costs, tool comparison, databases, recommendation."""
import os
import sys

import plotly.graph_objects as go
from plotly.subplots import make_subplots

TEMPLATE = "plotly_white"
out_dir = sys.argv[1] if len(sys.argv) > 1 else "figs_de"
os.makedirs(out_dir, exist_ok=True)

fig = make_subplots(
    rows=3, cols=1, row_heights=[0.33, 0.37, 0.30], vertical_spacing=0.07,
    specs=[[{"type": "xy"}], [{"type": "table"}], [{"type": "table"}]],
    subplot_titles=(
        "cost per DarkStar-sized universe (75 Mpc, 64³, log scale) — "
        "all CPU, measured or scaled from verified benchmarks",
        "tools (adversarially verified claims, 3-0 votes)",
        "public databases — realism references only: ALL are fixed "
        "gravity, none allow custom force laws"))

methods = ["Zel'dovich (current snapshots)", "2LPT",
           "PM leapfrog (built: trajectories.py)",
           "PM + pair law injected (built)",
           "COLA (~3x fewer steps, next rung)",
           "full N-body (reference)"]
secs = [2, 4, 20, 32, 12, 20000]
colors = ["#95a5a6", "#95a5a6", "#1f9e89", "#c0392b", "#3b4cc0", "#444"]
fig.add_trace(go.Bar(
    x=secs, y=methods, orientation="h", marker_color=colors,
    text=[f"{s:g} s" if s < 3600 else f"~{s/3600:.0f} h" for s in secs],
    textposition="outside", showlegend=False), 1, 1)
fig.update_xaxes(type="log", title="seconds per universe (CPU)",
                 range=[0, 4.7], row=1, col=1)

fig.add_trace(go.Table(
    columnwidth=[16, 14, 22, 34, 14],
    header=dict(values=["tool", "install", "what it is",
                        "verdict for DarkStar", "custom forces?"],
                fill_color="#2c3e50", font=dict(color="white", size=11)),
    cells=dict(values=[
        ["trajectories.py (ours)", "JaxPM", "DISCO-DJ (2025)", "pmwd",
         "FML COLASolver", "FlowPM"],
        ["in repo", "pip install jaxpm", "pip from GitHub",
         "pip from source", "C++ source", "pip install flowpm"],
        ["numpy PM leapfrog + pair-law hook, matched ICs",
         "JAX PM, differentiable, vmap over universes; force routine "
         "~150 readable lines",
         "state of the art: nLPT + BullFrog/FastPM, %-level P(k) with "
         "6 steps (GPU seconds)",
         "JAX PM, adjoint method (low memory), active 2026",
         "CPU COLA with modified-gravity families (f(R), nDGP, "
         "symmetron) + screening",
         "TensorFlow PM (2021), still runs on CPU"],
        ["THE RECOMMENDATION — force hook exists, scale is trivial "
         "(32 s/universe measured)",
         "upgrade path: fork pm_forces() for GPU batching + "
         "differentiability",
         "watch; GPU-first, no force hook",
         "watch; no force hook",
         "only if the law fits its MG family (ours does not)",
         "superseded by JAX codes"],
        ["YES (built-in)", "fork (easy)", "no", "no",
         "MG family only", "no"]],
        align="left", font=dict(size=10), height=38)), 2, 1)

fig.add_trace(go.Table(
    columnwidth=[14, 40, 24, 22],
    header=dict(values=["database", "contents", "trajectories?", "access"],
                fill_color="#2c3e50", font=dict(color="white", size=11)),
    cells=dict(values=[
        ["Quijote", "CAMELS", "TNG / EAGLE / Abacus / Uchuu"],
        ["17,100 fiducial + 32,768 BSQ N-body sims, >1 PB",
         "4,233 sims, 25 Mpc/h boxes, 350 TB, 143,922 snapshots — "
         "closest match to our data shape",
         "large hydro / N-body volumes"],
        ["few snapshots/sim",
         "34 snapshots/sim (z=6 to 0) — real time-resolved histories",
         "snapshot-based, heavy"],
        ["Globus CLI / Binder", "Globus / JupyterHub", "web APIs"]],
        align="left", font=dict(size=10), height=34)), 3, 1)

fig.update_layout(
    template=TEMPLATE, height=1150, width=1200,
    title="cheap galaxy-trajectory simulation — deep-research verdict "
          "(2026-07). Bottom line: our scale is computationally trivial; "
          "no external tool has the custom-force hook we need; the "
          "in-repo PM integrator (validated vs linear growth) is the "
          "answer, JaxPM the GPU upgrade path.  Demos: traj_3d.html, "
          "traj_web2d.html, traj_compare.html")
path = os.path.join(out_dir, "trajectory_options.html")
fig.write_html(path, include_plotlyjs="cdn")
print(f"wrote {path}")
