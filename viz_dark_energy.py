#!/usr/bin/env python3
"""
viz_dark_energy.py — plotly visualisations of the dark-energy archetypes.

    figs_de/de_growth.html     the injected physics: w(a), D(a), mu(k), f(k)
    figs_de/de_web3d.html      matched-ICs 3D webs, dropdown per archetype
    figs_de/de_diffmap.html    WHERE each force law bites: |X - X_LCDM| slabs
    figs_de/de_stats.html      P(k) ratios, env fractions, density PDF,
                               velocity-vs-displacement (the f sigma_8 plane)

All figures are standalone HTML (open in any browser).  Matched initial
conditions throughout: every archetype is the same white-noise field, so
every difference you see IS the force law.

Usage:  python viz_dark_energy.py [--seed 7] [--grid 64] [--norm primordial]
"""
import argparse
import os
import sys

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dark_energy import (ARCHETYPES, ARCH_COLORS, Cosmology, DarkWeb,
                         growth, measure_pk, env_fractions, H0)
from astro_synth import ENV

ENV_COLORS = {0: "#d5d8dc", 1: "#5b8db8", 2: "#e67e22", 3: "#c0392b"}
ENV_NAMES = {0: "void", 1: "wall", 2: "filament", 3: "node"}
TEMPLATE = "plotly_white"


def _save(fig, out_dir, name):
    path = os.path.join(out_dir, name)
    fig.write_html(path, include_plotlyjs="cdn")
    print(f"  wrote {path}")


# ============================================================ 1. the physics
def fig_growth(out_dir):
    a = np.geomspace(1e-3, 1.0, 200)
    k = np.geomspace(0.02, 3.0, 120)

    fig = make_subplots(
        rows=2, cols=2,
        subplot_titles=("equation of state w(a)",
                        "growth history D(a)/a  (k = 0.05/Mpc)",
                        "force law mu(k) = G_eff/G at a = 1",
                        "growth rate f(k) at a = 1  (the velocity kernel)"))

    for name, c in ARCHETYPES.items():
        col = ARCH_COLORS[name]
        show = dict(name=name, legendgroup=name, line=dict(color=col, width=2))
        fig.add_trace(go.Scatter(x=a, y=c.w(a), **show), 1, 1)
        g = growth(c, np.array([0.05]), a_out=a)
        fig.add_trace(go.Scatter(x=a, y=g["D_hist"][:, 0] / a,
                                 showlegend=False, **{k2: v for k2, v in
                                                      show.items()
                                                      if k2 != "name"},
                                 name=name), 2, 1)
        fig.add_trace(go.Scatter(x=k, y=c.mu(k, 1.0), showlegend=False,
                                 legendgroup=name, name=name,
                                 line=dict(color=col, width=2)), 1, 2)
        gk = growth(c, k)
        fig.add_trace(go.Scatter(x=k, y=gk["f"], showlegend=False,
                                 legendgroup=name, name=name,
                                 line=dict(color=col, width=2)), 2, 2)

    fig.update_xaxes(type="log", title="a", row=1, col=1)
    fig.update_xaxes(type="log", title="a", row=2, col=1)
    fig.update_xaxes(type="log", title="k [1/Mpc]", row=1, col=2)
    fig.update_xaxes(type="log", title="k [1/Mpc]", row=2, col=2)
    fig.update_yaxes(title="w", row=1, col=1)
    fig.update_yaxes(title="D/a (growth vs matter-dom)", row=2, col=1)
    fig.update_yaxes(title="G_eff/G", row=1, col=2)
    fig.update_yaxes(title="f = dlnD/dlna", row=2, col=2)
    fig.update_layout(template=TEMPLATE, height=760, width=1150,
                      title="DarkStar archetypes — the injected physics",
                      legend=dict(orientation="h", y=-0.08))
    _save(fig, out_dir, "de_growth.html")


# ===================================================== 2. matched 3D webs
def fig_web3d(webs, out_dir, n_show=9000):
    names = list(webs)
    fig = go.Figure()
    for wi, name in enumerate(names):
        s = webs[name].sample(draw=0, n=n_show)
        pos = s.pos / 1e6                        # pc -> Mpc
        col = [ENV_COLORS[e] for e in s.env]
        fig.add_trace(go.Scatter3d(
            x=pos[:, 0], y=pos[:, 1], z=pos[:, 2],
            mode="markers", visible=(wi == 0), name=name,
            marker=dict(size=1.6, color=col, opacity=0.75),
            hovertext=[f"{name} | {ENV_NAMES[e]}" for e in s.env],
            hoverinfo="text"))
    buttons = [dict(
        label=f"{n}  ({ARCHETYPES[n].desc.split(':')[0]})",
        method="update",
        args=[{"visible": [i == wi for i in range(len(names))]},
              {"title": f"matched-ICs cosmic web — {n}: {ARCHETYPES[n].desc}"}])
        for wi, n in enumerate(names)]
    fig.update_layout(
        template=TEMPLATE, height=820, width=1000,
        title=f"matched-ICs cosmic web — {names[0]}: "
              f"{ARCHETYPES[names[0]].desc}",
        updatemenus=[dict(buttons=buttons, x=0.0, xanchor="left", y=1.12)],
        scene=dict(xaxis_title="Mpc", yaxis_title="Mpc", zaxis_title="Mpc",
                   aspectmode="cube"),
        annotations=[dict(text="grey void · blue wall · orange filament · "
                               "red node — same initial conditions, "
                               "different force law",
                          x=0.5, y=-0.02, xref="paper", yref="paper",
                          showarrow=False, font=dict(size=11))])
    _save(fig, out_dir, "de_web3d.html")


# ============================================== 3. where the force law bites
def fig_diffmap(webs, out_dir, slab_mpc=8.0):
    """Slab through the box; each panel colours the LCDM particles by how far
    the archetype moved them.  Screening should light up voids ONLY."""
    base = webs["LCDM"].realize()
    others = [n for n in webs if n != "LCDM"]
    L = webs["LCDM"].box
    sl = base["q"][:, 2] < slab_mpc

    cols = 3
    rows = int(np.ceil((len(others) + 1) / cols))
    fig = make_subplots(rows=rows, cols=cols,
                        subplot_titles=["LCDM (env classes)"] + others,
                        horizontal_spacing=0.05, vertical_spacing=0.09)

    x0, y0 = base["x"][sl, 0], base["x"][sl, 1]
    fig.add_trace(go.Scattergl(
        x=x0, y=y0, mode="markers", showlegend=False,
        marker=dict(size=2, color=[ENV_COLORS[e] for e in base["env"][sl]])),
        1, 1)

    dmax = 0.0
    diffs = {}
    for n in others:
        R = webs[n].realize()
        d = np.linalg.norm(((R["x"] - base["x"] + L / 2) % L) - L / 2, axis=1)
        diffs[n] = d
        dmax = max(dmax, np.quantile(d[sl], 0.995))
    for i, n in enumerate(others):
        r, c = divmod(i + 1, cols)
        R = webs[n].realize()
        fig.add_trace(go.Scattergl(
            x=R["x"][sl, 0], y=R["x"][sl, 1], mode="markers",
            showlegend=False,
            marker=dict(size=2, color=diffs[n][sl], cmin=0, cmax=dmax,
                        colorscale="Inferno",
                        colorbar=dict(title="|ΔX| [Mpc]") if i == 0 else None,
                        showscale=(i == 0))), r + 1, c + 1)
    for r in range(rows):
        for c in range(cols):
            fig.update_xaxes(range=[0, L], row=r + 1, col=c + 1,
                             showticklabels=False)
            fig.update_yaxes(range=[0, L], row=r + 1, col=c + 1,
                             showticklabels=False, scaleanchor=f"x{r*cols+c+1}"
                             if r * cols + c else "x")
    fig.update_layout(template=TEMPLATE, height=340 * rows, width=1150,
                      title=f"where each force law bites — particle "
                            f"displacement vs matched LCDM (slab z < "
                            f"{slab_mpc:g} Mpc). SCREENED should glow in "
                            f"voids and stay dark in nodes.")
    _save(fig, out_dir, "de_diffmap.html")


# ================================================== 4. summary statistics
def fig_stats(webs, out_dir, n_pts=20000):
    L = webs["LCDM"].box
    fig = make_subplots(
        rows=2, cols=2,
        subplot_titles=("P(k) ratio vs LCDM — positions "
                        "(shape = scale-dependence)",
                        "environment fractions (matched threshold)",
                        "1+delta PDF (NGP grid)",
                        "velocity vs displacement — the growth-rate plane "
                        "(slope = H0 · f)"))

    # -- P(k) ratios ------------------------------------------------------
    base_R = webs["LCDM"].realize()
    kb, pb = measure_pk(base_R["x"], L)
    for name, web in webs.items():
        if name == "LCDM":
            continue
        R = web.realize()
        k, p = measure_pk(R["x"], L)
        fig.add_trace(go.Scatter(x=k, y=p / pb, name=name, legendgroup=name,
                                 line=dict(color=ARCH_COLORS[name], width=2)),
                      1, 1)
    fig.add_hline(y=1.0, line=dict(color="#999", dash="dot"), row=1, col=1)

    # -- env fractions ------------------------------------------------------
    env_names = ["void", "wall", "filament", "node"]
    for name, web in webs.items():
        fr = env_fractions(web.realize()["env"])
        fig.add_trace(go.Bar(x=env_names,
                             y=[fr["VOID"], fr["WALL"], fr["FILAMENT"],
                                fr["NODE"]],
                             name=name, legendgroup=name, showlegend=False,
                             marker_color=ARCH_COLORS[name]), 1, 2)

    # -- density PDF --------------------------------------------------------
    bins = np.geomspace(0.2, 60, 40)
    ctr = np.sqrt(bins[1:] * bins[:-1])
    for name, web in webs.items():
        R = web.realize()
        h, _ = np.histogram(R["dens"].ravel() + 1e-3, bins=bins, density=True)
        fig.add_trace(go.Scatter(x=ctr, y=np.maximum(h, 1e-7), name=name,
                                 legendgroup=name, showlegend=False,
                                 line=dict(color=ARCH_COLORS[name], width=2)),
                      2, 1)

    # -- velocity vs displacement (f sigma_8 plane) --------------------------
    rng = np.random.default_rng(0)
    for name, web in webs.items():
        R = web.realize()
        i = rng.choice(len(R["psi"]), 1200, replace=False)
        psi_mag = np.linalg.norm(R["psi"][i], axis=1)
        v_mag = np.linalg.norm(R["v"][i], axis=1)
        fig.add_trace(go.Scattergl(
            x=psi_mag, y=v_mag, mode="markers", name=name, legendgroup=name,
            showlegend=False,
            marker=dict(size=2.5, color=ARCH_COLORS[name], opacity=0.45)),
            2, 2)
        k_tab, R_tab, f_tab, f_L = R["growth_ratio_tab"]
        f_eff = float(np.median(f_tab))
        xs = np.array([0, np.quantile(psi_mag, 0.99)])
        fig.add_trace(go.Scatter(x=xs, y=H0 * f_eff * xs, mode="lines",
                                 legendgroup=name, showlegend=False,
                                 line=dict(color=ARCH_COLORS[name], width=1,
                                           dash="dash")), 2, 2)

    fig.update_xaxes(type="log", title="k [1/Mpc]", row=1, col=1)
    fig.update_yaxes(title="P(k) / P_LCDM(k)", row=1, col=1)
    fig.update_yaxes(title="fraction of grid points", row=1, col=2)
    fig.update_xaxes(type="log", title="1 + delta", row=2, col=1)
    fig.update_yaxes(type="log", title="pdf", row=2, col=1)
    fig.update_xaxes(title="|displacement| [Mpc]", row=2, col=2)
    fig.update_yaxes(title="|velocity| [km/s]", row=2, col=2)
    fig.update_layout(template=TEMPLATE, height=850, width=1200,
                      barmode="group",
                      title="archetype statistics — matched initial "
                            "conditions. Bottom-right: identical positions "
                            "can hide different physics; the SLOPE (growth "
                            "rate f) separates them -> the encoder must eat "
                            "velocities.",
                      legend=dict(orientation="h", y=-0.07))
    _save(fig, out_dir, "de_stats.html")


# ============================================================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="figs_de")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--grid", type=int, default=64)
    ap.add_argument("--norm", default="primordial",
                    choices=["primordial", "today"])
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    print("[1/4] growth / force-law curves ...")
    fig_growth(args.out)

    print("[2/4] realizing matched webs ...")
    webs = {name: DarkWeb(c, seed=args.seed, grid=args.grid, norm=args.norm)
            for name, c in ARCHETYPES.items()}
    for name, w in webs.items():
        w.realize()
        print(f"      {name} done")
    fig_web3d(webs, args.out)

    print("[3/4] displacement difference maps ...")
    fig_diffmap(webs, args.out)

    print("[4/4] summary statistics ...")
    fig_stats(webs, args.out)
    print("done.")


if __name__ == "__main__":
    main()
