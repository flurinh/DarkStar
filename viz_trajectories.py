#!/usr/bin/env python3
"""
viz_trajectories.py — watch the laminate form, and follow the galaxies.

    figs_de/traj_3d.html      animated 3D galaxy trajectories (a = 0.1 -> 1),
                              colored by coupling class, with trail lines
    figs_de/traj_web2d.html   web-formation movie: a DM slab collapsing from
                              near-uniform ICs into walls/filaments/nodes
    figs_de/traj_compare.html Zel'dovich (one-shot) vs PM (integrated) at
                              a = 1, matched initial conditions — the
                              realism rung the integrator buys

Usage:  python viz_trajectories.py [--seed 7] [--grid 64]
"""
import argparse
import os
import sys

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from trajectories import PMBox
from pair_forge import DiscretePairLaw
from dark_energy import DarkWeb, ARCHETYPES

CLASS_PALETTE = ["#3b4cc0", "#1f9e89", "#f1c40f", "#e67e22", "#c0392b"]
TEMPLATE = "plotly_white"


def _player(fig, a_grid, duration=350):
    steps = [dict(method="animate", label=f"a={a:.2f}",
                  args=[[f"{t}"], dict(mode="immediate",
                                       frame=dict(duration=0, redraw=True),
                                       transition=dict(duration=0))])
             for t, a in enumerate(a_grid)]
    fig.update_layout(
        updatemenus=[dict(type="buttons", x=0.02, y=1.08, xanchor="left",
                          buttons=[dict(
                              label="play", method="animate",
                              args=[None, dict(
                                  frame=dict(duration=duration, redraw=True),
                                  transition=dict(duration=0),
                                  fromcurrent=True)])])],
        sliders=[dict(steps=steps, x=0.15, len=0.8,
                      currentvalue=dict(prefix="scale factor "))])


def fig_traj3d(out, out_dir, n_show=1600, n_trails=40):
    traj, cls, a_grid = out["traj"], out["cls"], out["a_grid"]
    L = out["box"]
    rng = np.random.default_rng(0)
    show = rng.choice(traj.shape[1], min(n_show, traj.shape[1]),
                      replace=False)
    colors = [CLASS_PALETTE[c] for c in cls[show]]

    # trails: min-image-unwrapped trajectories for a few galaxies
    tr = rng.choice(show, n_trails, replace=False)
    lx, ly, lz = [], [], []
    for gi in tr:
        p = traj[:, gi, :].copy()
        for t in range(1, len(p)):        # unwrap across the periodic box
            p[t] = p[t - 1] + ((p[t] - p[t - 1] + L / 2) % L - L / 2)
        lx += list(p[:, 0]) + [None]
        ly += list(p[:, 1]) + [None]
        lz += list(p[:, 2]) + [None]

    marker0 = go.Scatter3d(x=traj[0, show, 0], y=traj[0, show, 1],
                           z=traj[0, show, 2], mode="markers",
                           name="galaxies (coupling-class colors)",
                           marker=dict(size=2.2, color=colors, opacity=0.85))
    trails = go.Scatter3d(x=lx, y=ly, z=lz, mode="lines",
                          name=f"{n_trails} full trajectories",
                          line=dict(color="#888", width=1.5), opacity=0.5)
    fig = go.Figure(data=[marker0, trails])
    fig.update(frames=[go.Frame(
        name=f"{t}",
        data=[go.Scatter3d(x=traj[t, show, 0], y=traj[t, show, 1],
                           z=traj[t, show, 2], mode="markers",
                           marker=dict(size=2.2, color=colors,
                                       opacity=0.85))],
        traces=[0]) for t in range(len(a_grid))])
    _player(fig, a_grid)
    fig.update_layout(
        template=TEMPLATE, height=850, width=1050,
        title="galaxy TRAJECTORIES under gravity + injected pair law "
              "(PM leapfrog, matched ICs).  Grey lines = full paths; "
              "press play.",
        scene=dict(xaxis=dict(range=[0, L], title="Mpc"),
                   yaxis=dict(range=[0, L], title="Mpc"),
                   zaxis=dict(range=[0, L], title="Mpc"),
                   aspectmode="cube"))
    path = os.path.join(out_dir, "traj_3d.html")
    fig.write_html(path, include_plotlyjs="cdn")
    print(f"  wrote {path}")


def fig_web2d(out, out_dir, slab=6.0):
    snap, a_grid, L = out["snap"], out["a_grid"], out["box"]
    mid = L / 2
    fig = go.Figure()
    m0 = np.abs(snap[0][:, 2] - mid) < slab
    fig.add_trace(go.Scattergl(
        x=snap[0][m0, 0], y=snap[0][m0, 1], mode="markers",
        marker=dict(size=2, color="#2c3e50", opacity=0.45),
        showlegend=False))
    frames = []
    for t in range(len(a_grid)):
        m = np.abs(snap[t][:, 2] - mid) < slab
        frames.append(go.Frame(
            name=f"{t}",
            data=[go.Scattergl(x=snap[t][m, 0], y=snap[t][m, 1],
                               mode="markers",
                               marker=dict(size=2, color="#2c3e50",
                                           opacity=0.45))],
            traces=[0]))
    fig.update(frames=frames)
    _player(fig, a_grid)
    fig.update_layout(
        template=TEMPLATE, height=780, width=820,
        title=f"the laminate FORMING — dark-matter slab (|z−{mid:.0f}| < "
              f"{slab:g} Mpc), a = {a_grid[0]:.2f} → 1.  Near-uniform ICs "
              "collapse into walls, filaments, nodes.  Press play.",
        xaxis=dict(range=[0, L], title="Mpc"),
        yaxis=dict(range=[0, L], title="Mpc", scaleanchor="x"))
    path = os.path.join(out_dir, "traj_web2d.html")
    fig.write_html(path, include_plotlyjs="cdn")
    print(f"  wrote {path}")


def fig_compare(out, out_dir, seed, grid, slab=6.0):
    """Matched ICs: Zel'dovich one-shot vs PM-integrated, both at a=1."""
    L = out["box"]
    mid = L / 2
    za = DarkWeb(ARCHETYPES["LCDM"], seed=seed, grid=grid).realize()
    pm = out["snap"][-1]
    fig = make_subplots(rows=1, cols=2, subplot_titles=(
        "Zel'dovich (one FFT — current DarkStar snapshots)",
        "PM leapfrog (integrated — sharper filaments, real nodes)"))
    for c, (x, thin) in enumerate([(za["x"], 4), (pm, 1)]):
        m = np.abs(x[::thin, 2] - mid) < slab
        fig.add_trace(go.Scattergl(
            x=x[::thin][m, 0], y=x[::thin][m, 1], mode="markers",
            showlegend=False,
            marker=dict(size=1.8, color="#2c3e50", opacity=0.4)), 1, c + 1)
        fig.update_xaxes(range=[0, L], row=1, col=c + 1, title="Mpc")
        fig.update_yaxes(range=[0, L], row=1, col=c + 1,
                         scaleanchor=f"x{c + 1}" if c else "x")
    fig.update_layout(
        template=TEMPLATE, height=620, width=1200,
        title="one rung of realism, matched initial conditions — the same "
              "white-noise field at a = 1 under both schemes")
    path = os.path.join(out_dir, "traj_compare.html")
    fig.write_html(path, include_plotlyjs="cdn")
    print(f"  wrote {path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="figs_de")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--grid", type=int, default=64)
    ap.add_argument("--steps", type=int, default=30)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    print("[1/2] running the PM box with the injected pair law ...")
    import time
    t0 = time.time()
    law = DiscretePairLaw.example_diff_sq_classes("log_spin", K=5)
    box = PMBox(seed=args.seed, grid=args.grid)
    out = box.run(n_steps=args.steps, a_init=0.1, law=law, n_gal=2000,
                  beta_pair=0.3, snap_thin=6, record_every=2)
    print(f"      {time.time() - t0:.1f} s "
          f"(grid {args.grid}^3, {args.steps} steps, pair law on)")

    print("[2/2] figures ...")
    fig_traj3d(out, args.out)
    fig_web2d(out, args.out)
    fig_compare(out, args.out, args.seed, args.grid)
    print("done.")


if __name__ == "__main__":
    main()
