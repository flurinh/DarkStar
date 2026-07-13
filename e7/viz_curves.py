"""Learning-curve viewer: metrics.jsonl → one self-contained figures/curves.html.

Six stacked panels, shared x = step: (1) raw train loss split by n_scored + probe l2;
(2) probe l2 per band (traces per N, held-out dashed, log-y); (3) probe R² per band;
(4) latent-usage probes; (5) gate monitors (purity/overlap/rankme/activeK); (6) lr+floor.
Reader dedupes repeated steps (append-mode across reruns) keeping the last value.

  python -m e7.viz_curves --run e7/runs/<name>
"""
from __future__ import annotations
import argparse
import json
import pathlib

# dataviz palette (shared convention with viz_alignment)
PAL = ["#2a78d6", "#1baf7a", "#eda100", "#008300", "#4a3aa7", "#e34948", "#e87ba4", "#eb6834"]
N_COLOR = {8: PAL[0], 16: PAL[1], 64: PAL[2], 128: PAL[4], 512: PAL[5]}
INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e1e0d9", "#fcfcfb"


def load_metrics(run_dir) -> dict:
    """{key: [(step, val), ...]} sorted by step, deduped keep-last."""
    rows = {}
    p = pathlib.Path(run_dir) / "metrics.jsonl"
    if not p.exists():
        return {}
    for line in open(p):
        try:
            j = json.loads(line)
        except Exception:
            continue
        s = j.get("step")
        for k, v in j.items():
            if k in ("step", "t") or not isinstance(v, (int, float)):
                continue
            rows.setdefault(k, {})[s] = v                     # dict → keep-last per step
    return {k: sorted(d.items()) for k, d in rows.items()}


def _xy(series):
    return [p[0] for p in series], [p[1] for p in series]


def render(run_dir, out=None) -> str:
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
    m = load_metrics(run_dir)
    if not m:
        raise FileNotFoundError(f"no metrics.jsonl under {run_dir}")
    bands = sorted({int(k.split("_b")[-1]) for k in m if k.startswith("probe/l2_")} |
                   {int(k.split("l2_")[-1]) for k in m if k.startswith("l2_") and k[3:].isdigit()}) or [0, 1]
    ns = sorted({int(k.split("_N")[1].split("_")[0]) for k in m if k.startswith("probe/l2_")})
    rows = 9
    fig = make_subplots(rows=rows, cols=1, shared_xaxes=True, vertical_spacing=0.025,
                        subplot_titles=["train loss (raw, by n_scored) + train l2/KL per band",
                                        "probe density L2 per band (solid=train views, dash=held-out) — log y",
                                        "probe R² per band (1=perfect, 0=mean-only)",
                                        "latent usage (code_shuffle / code_zero / center_jitter)",
                                        "gate monitors", "lr + floor",
                                        "pyramid prongs: NLL + mass anchor/ratios + consistency",
                                        "siamese trunk (chamfer/pairdist METRICS) + global heads",
                                        "LOSS DECOMPOSITION — weighted prong contributions (should sum to the total)"])
    # 1: loss + train l2
    if "loss" in m:
        x, y = _xy(m["loss"])
        fig.add_trace(go.Scattergl(x=x, y=y, mode="markers", name="loss",
                                   marker=dict(size=3, color="#9ec5f4"), legendgroup="loss"), 1, 1)
        ema, e = [], None
        for v in y:
            e = v if e is None else 0.95 * e + 0.05 * v
            ema.append(e)
        fig.add_trace(go.Scatter(x=x, y=ema, name="loss EMA", line=dict(color=PAL[0], width=2),
                                 legendgroup="loss"), 1, 1)
    for l in bands:
        for stem in ("l2", "kl"):                       # pyramid runs log kl_j, legacy l2_j
            if f"{stem}_{l}" in m:
                x, y = _xy(m[f"{stem}_{l}"])
                fig.add_trace(go.Scatter(x=x, y=y, name=f"train {stem} b{l}",
                                         line=dict(color=PAL[(3 + l) % 8], width=1.4)), 1, 1)
    # 2 & 3: probe l2 / R²
    for row, stem in ((2, "l2"), (3, "r2")):
        for src, dash in (("probe", "solid"), ("probeho", "dash")):
            for n in ns:
                for l in bands:
                    k = f"{src}/{stem}_N{n}_b{l}"
                    if k not in m:
                        continue
                    x, y = _xy(m[k])
                    fig.add_trace(go.Scatter(
                        x=x, y=y, name=f"N{n} b{l}" + ("" if src == "probe" else " ho"),
                        legendgroup=f"N{n}", showlegend=(row == 2 and l == bands[0]),
                        line=dict(color=N_COLOR.get(n, PAL[7]), dash=dash,
                                  width=1.2 + 0.8 * l)), row, 1)
    fig.update_yaxes(type="log", row=2, col=1)
    fig.update_yaxes(range=[-0.2, 1.0], row=3, col=1)
    # 4: usage
    for i, probe_kind in enumerate(("code_shuffle", "code_zero", "center_jitter")):
        for n in ns:
            for l in bands:
                k = f"usage/{probe_kind}_N{n}_b{l}"
                if k not in m:
                    continue
                x, y = _xy(m[k])
                fig.add_trace(go.Scatter(x=x, y=y, name=f"{probe_kind} N{n} b{l}",
                                         legendgroup=f"N{n}", showlegend=False,
                                         line=dict(color=N_COLOR.get(n, PAL[7]),
                                                   dash=("solid", "dot", "dash")[i],
                                                   width=1.2 + 0.8 * l)), 4, 1)
    # 5: gate monitors
    for k, c in (("purity0", PAL[0]), ("purity1", PAL[1]), ("overlap0", PAL[2]), ("overlap1", PAL[3]),
                 ("rankme", PAL[4]), ("active_k", PAL[5]), ("so3_p999", PAL[6])):
        if k in m:
            x, y = _xy(m[k])
            fig.add_trace(go.Scatter(x=x, y=y, name=k, line=dict(color=c, width=1.4)), 5, 1)
    # 6: lr + floor
    for k, c in (("lr", PAL[0]), ("floor", PAL[2])):
        if k in m:
            x, y = _xy(m[k])
            fig.add_trace(go.Scatter(x=x, y=y, name=k, line=dict(color=c, width=1.4)), 6, 1)
    # 7: pyramid prongs — the transport bars live here (mass_ratio_* must sit at 1.000)
    for k, c, d in (("nll", PAL[0], "solid"), ("mass_cal", PAL[2], "solid"),
                    ("mass_ratio_base", PAL[5], "solid"), ("mass_ratio_0", PAL[1], "dot"),
                    ("mass_ratio_1", PAL[3], "dot"), ("mass_ratio_2", PAL[4], "dot"),
                    ("cons_0", PAL[6], "dash"), ("cons_1", PAL[7], "dash")):
        if k in m:
            x, y = _xy(m[k])
            fig.add_trace(go.Scatter(x=x, y=y, name=k,
                                     line=dict(color=c, dash=d, width=1.4)), 7, 1)
    # 8: prong 5 (siamese structure trunk) + prong 4 global heads — the user-facing
    # reconstruction-of-STRUCTURE curves (chamfer in canonical units) and the
    # latents-must-know-N/extent heads
    for k, c, d in (("struct_chamfer", PAL[0], "solid"), ("struct_pairdist", PAL[5], "solid"),
                    ("center_distill", PAL[2], "dash"),
                    ("ghead_0", PAL[1], "dot"), ("ghead_1", PAL[3], "dot"),
                    ("ghead_2", PAL[4], "dot")):
        if k in m:
            x, y = _xy(m[k])
            fig.add_trace(go.Scatter(x=x, y=y, name=k,
                                     line=dict(color=c, dash=d, width=1.4)), 8, 1)
    fig.update_yaxes(type="log", row=8, col=1)
    # 9: loss decomposition — WEIGHTED contributions per prong, weights read from the
    # run's config.json (chamfer/pairdist are deliberately absent: metrics, not loss —
    # the σ-anneal race demoted them; struct trains through struct_mmd only)
    try:
        cfgj = json.load(open(pathlib.Path(run_dir) / "config.json"))
    except Exception:
        cfgj = {}
    nb_ = max(len(cfgj.get("band_kmax", ())), len(bands), 1)
    comps = []                                                   # (label, key, weight)
    for l in range(nb_):
        comps.append((f"kl b{l}·w", f"kl_{l}", cfgj.get("pyr_kl", 1.0) / nb_))
    comps += [("nll·w", "nll", cfgj.get("pyr_nll", 0.0)),
              ("mass·w", "mass_cal", cfgj.get("pyr_mass", 0.0)),
              ("center_distill (wtd)", "center_distill", 1.0),
              ("floor (wtd)", "floor", 1.0),
              ("struct_mmd·w", "struct_mmd", cfgj.get("struct_weight", 0.0))]
    for l in range(max(nb_ - 1, 1)):
        comps.append((f"cons {l}·w", f"cons_{l}",
                      cfgj.get("pyr_cons", 0.0) / max(nb_ - 1, 1)))
    for l in range(nb_):
        comps.append((f"ghead {l}·w", f"ghead_{l}", cfgj.get("global_head", 0.0)))
    ci = 0
    for label, key, w in comps:
        if key not in m or w == 0.0:
            continue
        x, y = _xy(m[key])
        fig.add_trace(go.Scatter(x=x, y=[v * w for v in y], name=label,
                                 line=dict(color=PAL[ci % 8], width=1.3,
                                           dash=("solid", "dash", "dot")[ci // 8 % 3])), 9, 1)
        ci += 1
    if "loss" in m:
        x, y = _xy(m["loss"])
        fig.add_trace(go.Scatter(x=x, y=y, name="TOTAL loss",
                                 line=dict(color=INK, width=2.2)), 9, 1)
    # row 6 stays LINEAR: floor is exactly 0.0 during the early ramp and plotly silently
    # drops non-positive points on log axes — the ramp onset would be invisible
    fig.update_layout(height=340 * rows, width=1400, paper_bgcolor=SURF, plot_bgcolor=SURF,
                      font=dict(family='system-ui, -apple-system, "Segoe UI", sans-serif',
                                color=INK2, size=11),
                      title=dict(text=f"e7 learning curves — {pathlib.Path(run_dir).name}",
                                 font=dict(color=INK, size=16)),
                      legend=dict(orientation="v", x=1.01, y=1))
    fig.update_xaxes(gridcolor=GRID)
    fig.update_yaxes(gridcolor=GRID)
    out = out or (pathlib.Path(run_dir) / "figures" / "curves.html")
    fig.write_html(str(out), include_plotlyjs=True)
    return str(out)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    print("wrote", render(a.run, a.out))


if __name__ == "__main__":
    main()
