#!/usr/bin/env python3
"""
viz_pair_forge.py — pairwise dark energy over hidden variables.

    figs_de/pf_web.html      3D web, recolorable by ANY property
                             classification (mass/spin/BH/size/T/H/kick)
    figs_de/pf_kernels.html  injected pair kernels g(H1,H2) vs what pair
                             statistics recover (matched & observer)
    figs_de/pf_props.html    the property confounding matrix

Usage:  python viz_pair_forge.py [--seed 7]
"""
import argparse
import os
import sys

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pair_forge import (PairLaw, DiscretePairLaw, PairCoupledWeb, PROPS,
                        make_properties, recover_pair_kernel,
                        kernel_recovery_corr, recover_pair_table,
                        table_recovery_corr)

TEMPLATE = "plotly_white"


# discrete, high-contrast, ordered palette: one color per class, no gradient
CLASS_PALETTE = ["#3b4cc0", "#1f9e89", "#f1c40f", "#e67e22", "#c0392b"]
CLASS_TAGS = ["q1 (lowest)", "q2", "q3", "q4", "q5 (highest)"]


def fig_web(out_dir, seed, n_classes: int = 5):
    """Every property becomes a CLASSIFICATION: quantile classes with
    discrete colors and a real legend (click a class to isolate it)."""
    law = DiscretePairLaw.example_diff_sq_classes("log_spin", K=n_classes)
    web = PairCoupledWeb(law, seed=seed, grid=64, kick_frac=0.5)
    s, props, H, dv, vb = web.sample(n=8000, return_hidden=True)
    pos = s.pos / 1e6

    schemes = {"mass": props["log_mass"], "spin": props["log_spin"],
               "BH mass": props["log_mbh"], "size": props["log_size"],
               "T-type": props["ttype"],
               "hidden H (designer view)": H,
               "|dark kick| (designer view)": np.linalg.norm(dv, axis=1)}
    keys = list(schemes)

    fig = go.Figure()
    for ki, k in enumerate(keys):
        x = schemes[k]
        edges = np.quantile(x, np.linspace(0, 1, n_classes + 1))
        cls = np.clip(np.digitize(x, edges[1:-1]), 0, n_classes - 1)
        for b in range(n_classes):
            m = cls == b
            fig.add_trace(go.Scatter3d(
                x=pos[m, 0], y=pos[m, 1], z=pos[m, 2], mode="markers",
                visible=(ki == 0),
                name=f"{CLASS_TAGS[b]}  [{edges[b]:.2f} .. "
                     f"{edges[b + 1]:.2f}]",
                marker=dict(size=2.0, color=CLASS_PALETTE[b], opacity=0.8)))
    buttons = [dict(
        label=k, method="update",
        args=[{"visible": [ki == kj for kj in range(len(keys))
                           for _ in range(n_classes)]},
              {"title.text": f"pair-coupled web — classified by {k} "
                             f"({n_classes} classes)<br><sup>"
                             f"{law.describe()} — the classification is a "
                             "CHOICE; only one of these is the true proxy "
                             "(spin). Click legend entries to isolate "
                             "classes.</sup>"}])
        for ki, k in enumerate(keys)]
    fig.update_layout(
        template=TEMPLATE, height=840, width=1100,
        title=f"pair-coupled web — classified by {keys[0]} "
              f"({n_classes} classes)<br><sup>{law.describe()} — the "
              "classification is a CHOICE; only one of these is the true "
              "proxy (spin). Click legend entries to isolate "
              "classes.</sup>",
        updatemenus=[dict(buttons=buttons, x=0.0, xanchor="left", y=1.10)],
        legend=dict(itemsizing="constant"),
        scene=dict(xaxis_title="Mpc", yaxis_title="Mpc", zaxis_title="Mpc",
                   aspectmode="cube"))
    path = os.path.join(out_dir, "pf_web.html")
    fig.write_html(path, include_plotlyjs="cdn")
    print(f"  wrote {path}")


def fig_kernels(out_dir, seed, K: int = 5):
    """Discrete coupling TABLES: inject a K x K class matrix, read it back
    from pair kinematics binned on the same classes."""
    laws = [("example: G = 1/2 (z_a - z_b)^2 on spin classes",
             DiscretePairLaw.example_diff_sq_classes("log_spin", K=K))]
    for i in (1, 3):
        rng = np.random.default_rng(np.random.SeedSequence(
            entropy=seed, spawn_key=(999, i)))
        law = DiscretePairLaw.random_discrete(rng, K=K)
        laws.append((f"random table, H = {law.hidden.describe()}"[:58], law))

    tags = CLASS_TAGS[:K]
    titles = []
    for name, _ in laws:
        titles += [f"injected G — {name}", "recovered (matched baseline)",
                   "recovered (observer)"]
    fig = make_subplots(rows=len(laws), cols=3, subplot_titles=titles,
                        horizontal_spacing=0.06, vertical_spacing=0.10)
    for r, (name, law) in enumerate(laws):
        web = PairCoupledWeb(law, seed=seed, grid=48, kick_frac=0.5)
        s, props, H, dv, vb = web.sample(n=3000, return_hidden=True)
        cls = law.classes_of(H)
        Mm, Cm = recover_pair_table(s.pos, s.vel, cls, K, vel_base=vb)
        Mo, Co = recover_pair_table(s.pos, s.vel, cls, K)
        cm = table_recovery_corr(law, Mm, Cm)
        co = table_recovery_corr(law, Mo, Co)
        for c, (Z, zt) in enumerate([(law.G, None),
                                     (-law.sign * Mm, f"corr={cm:+.2f}"),
                                     (-law.sign * Mo, f"corr={co:+.2f}")]):
            fig.add_trace(go.Heatmap(
                x=tags, y=tags, z=Z, colorscale="RdBu_r",
                zmid=float(np.nanmedian(Z)), showscale=False,
                text=np.round(Z, 2 if c == 0 else 1),
                texttemplate="%{text}", textfont=dict(size=9)),
                r + 1, c + 1)
            if zt:
                fig.add_annotation(x=tags[0], y=tags[-1], text=zt,
                                   showarrow=False, xanchor="left",
                                   yshift=18,
                                   font=dict(size=10, color="#111"),
                                   row=r + 1, col=c + 1)
        fig.update_yaxes(title="class of galaxy 1", row=r + 1, col=1)
    for c in range(3):
        fig.update_xaxes(title="class of galaxy 2", row=len(laws),
                         col=c + 1)
    fig.update_layout(
        template=TEMPLATE, height=340 * len(laws), width=1180,
        title=f"the dark-energy law is a {K}x{K} CLASS TABLE — invent any "
              "symmetric matrix, read it back from pair kinematics. "
              "Matched column = designer ground truth; observer column = "
              "what 2-point statistics see; the gap is the graph "
              "autoencoder's job.")
    path = os.path.join(out_dir, "pf_kernels.html")
    fig.write_html(path, include_plotlyjs="cdn")
    print(f"  wrote {path}")


def fig_props(out_dir, seed):
    rng = np.random.default_rng(seed)
    rho = rng.random(20000)
    env = rng.integers(0, 4, 20000).astype(float)
    props = make_properties(rng, rho, env)
    P = np.array([props[p] for p in PROPS])
    C = np.corrcoef(P)
    fig = go.Figure(go.Heatmap(
        x=PROPS, y=PROPS, z=C, colorscale="RdBu_r", zmin=-1, zmax=1,
        text=np.round(C, 2), texttemplate="%{text}"))
    fig.update_layout(
        template=TEMPLATE, height=560, width=680,
        title="why 'which property is the proxy?' is hard: everything "
              "correlates with everything<br><sup>scaling relations "
              "(Tully-Fisher, M-sigma, mass-size) make every property a "
              "decoy for every other</sup>")
    path = os.path.join(out_dir, "pf_props.html")
    fig.write_html(path, include_plotlyjs="cdn")
    print(f"  wrote {path}")


def fig_volumes(out_dir, seed):
    """N is a VOLUME: same center, growing complete balls of the fixed
    catalog — never scattered subsamples.  Small N = memorise a
    neighborhood; large N = enough statistics for the law to emerge."""
    from plotly.subplots import make_subplots as _ms
    law = DiscretePairLaw.example_diff_sq_classes("log_spin")
    web = PairCoupledWeb(law, seed=seed, grid=64, kick_frac=0.5)
    cat = web.catalog()
    cls_all = law.classes_of(cat["H"])
    Ns = [60, 240, 1000, 3200]
    snaps = [web.sample_volume(draw=0, n=n) for n in Ns]
    fig = _ms(rows=2, cols=2,
              specs=[[{"type": "scene"}] * 2] * 2,
              subplot_titles=[f"N = {n}   (complete ball, r = "
                              f"{s.meta['radius_mpc']:.1f} Mpc)"
                              for n, (s, _) in zip(Ns, snaps)],
              vertical_spacing=0.06)
    for k, (n, (s, take)) in enumerate(zip(Ns, snaps)):
        pos = s.pos / 1e6
        cls = cls_all[take]
        r, c = divmod(k, 2)
        for b in range(law.n_classes):
            m = cls == b
            fig.add_trace(go.Scatter3d(
                x=pos[m, 0], y=pos[m, 1], z=pos[m, 2], mode="markers",
                showlegend=(k == 3), name=f"class {CLASS_TAGS[b]}",
                legendgroup=str(b),
                marker=dict(size=2.6 if n < 500 else 1.8,
                            color=CLASS_PALETTE[b], opacity=0.85)),
                r + 1, c + 1)
    fig.update_layout(
        template=TEMPLATE, height=900, width=1150,
        legend=dict(itemsizing="constant"),
        title="N is a volume, not a sample size — nested complete "
              "snapshots of the SAME fixed catalog, colored by the law's "
              "coupling classes (catalog-global quantiles). Sparsity "
              "comes later, as masks.")
    for sc in ("scene", "scene2", "scene3", "scene4"):
        fig.layout[sc].update(aspectmode="data")
    path = os.path.join(out_dir, "pf_volumes.html")
    fig.write_html(path, include_plotlyjs="cdn")
    print(f"  wrote {path}")


def fig_fit(out_dir, seed):
    """Inverse mode: fit the table AND the classes to the observed
    laminate; rank candidate classifications by explained variance."""
    from fit_pair_law import fit_all
    truth = DiscretePairLaw.example_diff_sq_classes("log_spin", K=5)
    web = PairCoupledWeb(truth, seed=seed, grid=64, kick_frac=0.5)
    cat = web.catalog()
    L2 = web.base.box / 2
    res_d = fit_all(cat["pos_init"] - L2, cat["dv"], cat["props"],
                    cat["env"], cat["props"]["log_mass"],
                    use_gravity=False, r_soft=0.3)
    res_o = fit_all(cat["pos"] - L2, cat["vel"], cat["props"], cat["env"],
                    cat["props"]["log_mass"], use_gravity=True, r_soft=2.0)
    G_fit = next(r["G"] for r in res_d if r["partition"] == "log_spin")
    corr = float(np.corrcoef(G_fit.ravel(), truth.G.ravel())[0, 1])
    tags = CLASS_TAGS[:5]

    fig = make_subplots(
        rows=2, cols=2,
        subplot_titles=("designer mode: which classification explains the "
                        "dark kick?",
                        "observer mode: raw velocities, observed positions",
                        "true coupling table G",
                        f"fitted G (spin classes, designer)  "
                        f"corr = {corr:+.3f}"),
        specs=[[{"type": "bar"}, {"type": "bar"}],
               [{"type": "heatmap"}, {"type": "heatmap"}]])
    for col, res in ((1, res_d), (2, res_o)):
        names = [r["partition"] for r in res]
        fig.add_trace(go.Bar(
            x=names, y=[r["r2"] for r in res], showlegend=False,
            marker_color=["#c0392b" if n == "log_spin" else "#95a5a6"
                          for n in names]), 1, col)
    for col, (Z, ttl) in enumerate([(truth.G, "true"), (G_fit, "fit")]):
        fig.add_trace(go.Heatmap(
            x=tags, y=tags, z=Z, colorscale="RdBu_r", zmid=0,
            showscale=False, text=np.round(Z, 2), texttemplate="%{text}"),
            2, col + 1)
    fig.update_yaxes(title="R^2 (velocity variance explained)", row=1,
                     col=1)
    fig.update_layout(
        template=TEMPLATE, height=880, width=1200,
        title="fit the function + fit the classes to the observed "
              "laminate. Red bar = the true partition (spin). Designer "
              "mode: exact recovery (R^2 = 1, corr = +1) — the information "
              "is there. Observer mode: the linear 2-point fit saturates — "
              "the measured gap the graph autoencoder must close.")
    path = os.path.join(out_dir, "pf_fit.html")
    fig.write_html(path, include_plotlyjs="cdn")
    print(f"  wrote {path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="figs_de")
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    print("[1/5] recolorable web ...")
    fig_web(args.out, args.seed)
    print("[2/5] kernel injection/recovery ...")
    fig_kernels(args.out, args.seed)
    print("[3/5] property confounding ...")
    fig_props(args.out, args.seed)
    print("[4/5] nested volume snapshots ...")
    fig_volumes(args.out, args.seed)
    print("[5/5] inverse fit ...")
    fig_fit(args.out, args.seed)
    print("done.")


if __name__ == "__main__":
    main()
