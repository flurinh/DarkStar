#!/usr/bin/env python3
"""
viz_hidden_laws.py — one figure: the hidden-law ladder across 13 decades.

    figs_de/hidden_laws.html
        tier 0  speed vs radius        (force exponent eps)
        tier 1  speed distribution     (G_eff)
        tier 3  rotation curve         (dark halo vs MOND vs baryons only)
        tier 4  velocity-displacement  (dark-energy growth rate)

Every law is injected as physics, never as a label on the points: the
imprint is a RELATION (v-r slope, dispersion, curve shape, growth rate),
which is exactly what the latent z_phys has to carry.

Usage:  python viz_hidden_laws.py [--seed 7]
"""
import argparse
import os
import sys

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from astro_synth import Universe, LABELS, KPC, AU, MORPH
from hidden_laws import LAW_REGISTRY, sample_with_law
from dark_energy import ARCHETYPES, ARCH_COLORS, DarkWeb, H0

LAW_COLORS = {
    "NEWTON": "#444444", "SOFT_GRAVITY": "#1f77b4", "STEEP_GRAVITY": "#d62728",
    "STRONG_G": "#d62728", "WEAK_G": "#1f77b4",
    "DARK_HALO": "#444444", "MOND": "#d62728", "BARYONS_ONLY": "#1f77b4",
}
TEMPLATE = "plotly_white"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="figs_de")
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    u = Universe(master_seed=args.seed,
                 counts=dict(planetary=6, cluster=4, neighborhood=4,
                             galaxy=12, web=2))

    fig = make_subplots(
        rows=2, cols=2,
        subplot_titles=(
            "tier 0 planetary — force exponent F ~ r^-(2+eps)  "
            "[slope = -(1+eps)/2]",
            "tier 1 cluster — effective G  [dispersion scales as sqrt(geff)]",
            "tier 3 galaxy — what holds the rotation curve up?",
            "tier 4 web — dark-energy growth rate  [slope = H0 f]"))

    # ---- tier 0: v(r), several draws pooled --------------------------------
    for law in LAW_REGISTRY["planetary"]:
        rr, vv = [], []
        for d in range(4):
            s = sample_with_law(u, "planetary", 0, d, law)
            m = s.label != LABELS["STAR"]
            rr.append(np.linalg.norm(s.pos[m], axis=1) / AU)
            vv.append(np.linalg.norm(s.vel[m], axis=1))
        rr, vv = np.concatenate(rr), np.concatenate(vv)
        eps = LAW_REGISTRY["planetary"][law]["eps"]
        fig.add_trace(go.Scattergl(
            x=rr, y=vv, mode="markers", name=f"{law} (eps={eps:+.2f})",
            legendgroup=f"p{law}",
            marker=dict(size=4, color=LAW_COLORS[law], opacity=0.6)), 1, 1)

    # ---- tier 1: speed distributions ---------------------------------------
    for law in LAW_REGISTRY["cluster"]:
        sp = []
        for d in range(4):
            s = sample_with_law(u, "cluster", 0, d, law)
            sp.append(np.linalg.norm(s.vel, axis=1))
        sp = np.concatenate(sp)
        geff = LAW_REGISTRY["cluster"][law]["geff"]
        fig.add_trace(go.Histogram(
            x=sp, name=f"{law} (geff={geff})", legendgroup=f"c{law}",
            marker_color=LAW_COLORS[law], opacity=0.55, nbinsx=60), 1, 2)

    # ---- tier 3: rotation curves -------------------------------------------
    gi = next(i for i, g in enumerate(u.galaxies)
              if g.morph in (MORPH["SPIRAL"], MORPH["BARRED"]))
    for law in LAW_REGISTRY["galaxy"]:
        s = sample_with_law(u, "galaxy", gi, 0, law, n_override=6000)
        r = np.linalg.norm(s.pos, axis=1)
        v = np.linalg.norm(s.vel, axis=1)
        bins = np.linspace(0.5 * KPC, r.max(), 26)
        which = np.digitize(r, bins)
        rc = np.array([r[which == b].mean() for b in range(1, len(bins))
                       if (which == b).sum() > 12]) / KPC
        vc = np.array([np.median(v[which == b]) for b in range(1, len(bins))
                       if (which == b).sum() > 12])
        fig.add_trace(go.Scatter(
            x=rc, y=vc, mode="lines+markers", name=law,
            legendgroup=f"g{law}",
            line=dict(color=LAW_COLORS[law], width=2.5)), 2, 1)

    # ---- tier 4: velocity vs displacement per archetype ---------------------
    rng = np.random.default_rng(0)
    for name in ("LCDM", "WCDM_QUINT", "COUPLED_DE", "EDE"):
        web = DarkWeb(ARCHETYPES[name], seed=args.seed, grid=48)
        R = web.realize()
        i = rng.choice(len(R["psi"]), 900, replace=False)
        fig.add_trace(go.Scattergl(
            x=np.linalg.norm(R["psi"][i], axis=1),
            y=np.linalg.norm(R["v"][i], axis=1),
            mode="markers", name=name, legendgroup=f"w{name}",
            marker=dict(size=2.5, color=ARCH_COLORS[name], opacity=0.5)), 2, 2)

    fig.update_xaxes(type="log", title="r [AU]", row=1, col=1)
    fig.update_yaxes(type="log", title="|v| [km/s]", row=1, col=1)
    fig.update_xaxes(title="|v| [km/s]", row=1, col=2)
    fig.update_yaxes(title="count", row=1, col=2)
    fig.update_xaxes(title="R [kpc]", row=2, col=1)
    fig.update_yaxes(title="median |v| [km/s]", row=2, col=1)
    fig.update_xaxes(title="|displacement| [Mpc]", row=2, col=2)
    fig.update_yaxes(title="|velocity| [km/s]", row=2, col=2)
    fig.update_layout(
        template=TEMPLATE, height=850, width=1250, barmode="overlay",
        title="the hidden-law ladder — one prescribed, recoverable law per "
              "scale, always written into the KINEMATICS (positions are "
              "identical across laws within each tier)",
        legend=dict(orientation="h", y=-0.07, font=dict(size=10)))
    path = os.path.join(args.out, "hidden_laws.html")
    fig.write_html(path, include_plotlyjs="cdn")
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
