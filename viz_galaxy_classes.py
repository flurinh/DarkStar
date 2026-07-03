#!/usr/bin/env python3
"""
viz_galaxy_classes.py — classification-colored galaxies, both scales.

    figs_de/gc_gallery.html    the 9 Hubble classes as point-cloud entities
                               (class is readable from geometry alone)
    figs_de/gc_web.html        3D web colored by class; dropdown:
                               proxy / fossil / null physics
    figs_de/gc_causality.html  Dressler relation + the causal-direction
                               test + the hidden coupling q(T) to recover

Usage:  python viz_galaxy_classes.py [--seed 7]
"""
import argparse
import os
import sys

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from astro_synth import Config, sample_galaxy, KPC
from galaxy_classes import (CLASSES, CLASS_COLORS, CLASS_ID, T_TYPE, T_ARR,
                            DRESSLER, FIELD_FRACTIONS, build_classed_galaxy,
                            ClassCoupledWeb, partial_class_kinematics,
                            default_coupling)

TEMPLATE = "plotly_white"
ENV_NAMES = ["void", "wall", "filament", "node"]


def fig_gallery(out_dir, seed):
    cfg = Config()
    fig = make_subplots(rows=3, cols=3, subplot_titles=[
        f"{c}   (T = {T_TYPE[c]:+.0f})" for c in CLASSES],
        horizontal_spacing=0.04, vertical_spacing=0.07)
    for ci, cname in enumerate(CLASSES):
        ent = build_classed_galaxy(seed, ci, cfg, cname)
        s = sample_galaxy(ent, seed, 0, cfg, rotate=False, n_override=2600)
        r, c = divmod(ci, 3)
        fig.add_trace(go.Scattergl(
            x=s.pos[:, 0] / KPC, y=s.pos[:, 1] / KPC, mode="markers",
            marker=dict(size=1.8, color=CLASS_COLORS[cname], opacity=0.55),
            showlegend=False), r + 1, c + 1)
        fig.update_xaxes(range=[-16, 16], row=r + 1, col=c + 1,
                         showticklabels=(r == 2), title="kpc" if r == 2
                         else None)
        fig.update_yaxes(range=[-16, 16], row=r + 1, col=c + 1,
                         showticklabels=(c == 0),
                         scaleanchor=f"x{r * 3 + c + 1}" if r * 3 + c
                         else "x")
    fig.update_layout(
        template=TEMPLATE, height=980, width=1000,
        title="the classification IS geometry — face-on views, class "
              "colors. Early types (red): bulge-dominated, tight arms; "
              "late types (blue): open arms, small bulge; the encoder can "
              "classify without labels.")
    path = os.path.join(out_dir, "gc_gallery.html")
    fig.write_html(path, include_plotlyjs="cdn")
    print(f"  wrote {path}")


def fig_web(webs, out_dir, n_show=9000):
    modes = list(webs)
    fig = go.Figure()
    for wi, mode in enumerate(modes):
        s, cls = webs[mode].sample(draw=0, n=n_show)
        pos = s.pos / 1e6
        for ci, cname in enumerate(CLASSES):
            m = cls == ci
            fig.add_trace(go.Scatter3d(
                x=pos[m, 0], y=pos[m, 1], z=pos[m, 2], mode="markers",
                visible=(wi == 0), name=cname, legendgroup=cname,
                showlegend=(wi == 0),
                marker=dict(size=1.9, color=CLASS_COLORS[cname],
                            opacity=0.8)))
    n_tr = len(CLASSES)
    buttons = [dict(
        label=mode, method="update",
        args=[{"visible": [wi == mi for mi in range(len(modes))
                           for _ in range(n_tr)]},
              {"title": f"web colored by Hubble class — mode = {mode}"}])
        for wi, mode in enumerate(modes)]
    fig.update_layout(
        template=TEMPLATE, height=840, width=1050,
        title=f"web colored by Hubble class — mode = {modes[0]}",
        updatemenus=[dict(buttons=buttons, x=0.0, xanchor="left", y=1.1)],
        scene=dict(xaxis_title="Mpc", yaxis_title="Mpc",
                   zaxis_title="Mpc", aspectmode="cube"),
        legend=dict(itemsizing="constant"),
        annotations=[dict(
            text="red early types crowd the nodes, blue late types fill "
                 "walls & voids (morphology–density). Click legend entries "
                 "to isolate classes.",
            x=0.5, y=-0.02, xref="paper", yref="paper", showarrow=False,
            font=dict(size=11))])
    path = os.path.join(out_dir, "gc_web.html")
    fig.write_html(path, include_plotlyjs="cdn")
    print(f"  wrote {path}")


def fig_causality(webs, out_dir):
    fig = make_subplots(
        rows=2, cols=2,
        subplot_titles=(
            "morphology–density relation (class fractions per environment)",
            "hidden coupling q(T) — the dark-energy equation to recover",
            "class–kinematics correlation: raw vs location-controlled",
            "velocity residual |v − v_LCDM| by class (proxy mode)"))

    # (1,1) measured class fractions per env
    for ci, cname in enumerate(CLASSES):
        R = webs["proxy"].realize()
        fr = [float((R["cls"][R["env"] == e] == ci).mean())
              for e in range(4)]
        fig.add_trace(go.Bar(x=ENV_NAMES, y=fr, name=cname,
                             legendgroup=cname,
                             marker_color=CLASS_COLORS[cname]), 1, 1)

    # (1,2) the coupling
    Tg = np.linspace(-5, 9, 100)
    fig.add_trace(go.Scatter(
        x=Tg, y=default_coupling(Tg), mode="lines", showlegend=False,
        line=dict(color="#111", width=3)), 1, 2)
    for cname in CLASSES:
        fig.add_trace(go.Scatter(
            x=[T_TYPE[cname]], y=[default_coupling(np.array([T_TYPE[cname]]))[0]],
            mode="markers+text", text=[cname], textposition="top center",
            showlegend=False,
            marker=dict(size=10, color=CLASS_COLORS[cname])), 1, 2)

    # (2,1) causal-direction test
    modes = list(webs)
    raws, partials = [], []
    for mode in modes:
        c = partial_class_kinematics(webs[mode].realize())
        raws.append(c["raw_corr"])
        partials.append(c["partial_corr"])
    fig.add_trace(go.Bar(x=modes, y=raws, name="raw corr(T, |dv|)",
                         marker_color="#95a5a6"), 2, 1)
    fig.add_trace(go.Bar(x=modes, y=partials,
                         name="partial (env, density, field controlled)",
                         marker_color="#2c3e50"), 2, 1)

    # (2,2) dv by class, proxy
    R = webs["proxy"].realize()
    rng = np.random.default_rng(0)
    for ci, cname in enumerate(CLASSES):
        idx = np.where(R["cls"] == ci)[0]
        idx = rng.choice(idx, min(400, len(idx)), replace=False)
        fig.add_trace(go.Box(y=R["dv"][idx], name=cname, showlegend=False,
                             marker_color=CLASS_COLORS[cname],
                             boxpoints=False), 2, 2)

    fig.update_yaxes(title="fraction", row=1, col=1)
    fig.update_xaxes(title="Hubble stage T", row=1, col=2)
    fig.update_yaxes(title="coupling q", row=1, col=2)
    fig.update_yaxes(title="corr(T, |dv|)", row=2, col=1)
    fig.update_yaxes(title="|v − v_LCDM|  [km/s]", row=2, col=2)
    fig.update_layout(
        template=TEMPLATE, height=880, width=1250, barmode="group",
        title="classification as the handle on dark energy — the "
              "correlation that SURVIVES conditioning on location is a "
              "class-coupled force; one that dies is a fossil. null = "
              "control.",
        legend=dict(orientation="h", y=-0.06, font=dict(size=9)))
    path = os.path.join(out_dir, "gc_causality.html")
    fig.write_html(path, include_plotlyjs="cdn")
    print(f"  wrote {path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="figs_de")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--grid", type=int, default=64)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    print("[1/3] class gallery ...")
    fig_gallery(args.out, args.seed)

    print("[2/3] class-colored webs (proxy / fossil / null) ...")
    webs = {m: ClassCoupledWeb(mode=m, seed=args.seed, grid=args.grid)
            for m in ("proxy", "fossil", "null")}
    for m, w in webs.items():
        w.realize()
        print(f"      {m} done")
    fig_web(webs, args.out)

    print("[3/3] causality figure ...")
    fig_causality(webs, args.out)
    print("done.")


if __name__ == "__main__":
    main()
