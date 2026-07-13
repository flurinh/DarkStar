"""Build the galaxy bank: 10k parameterized galaxies, per-star masses + BH,
component labels, physics edges (regenerated on demand — deterministic).

  conda run -n darkstar python export_galaxy_bank.py                  # full 10k
  conda run -n darkstar python export_galaxy_bank.py --n-gal 100      # smoke
"""
import argparse
import collections
import time

import numpy as np
import torch

from galaxy_gen import COMP_NAMES, build_bank, sample_view


def preview(bank, out_html: str, n: int = 512):
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
    # one example per morphological type
    picks, seen = [], set()
    for gi, p in enumerate(bank["galaxies"]):
        if p["type"] not in seen:
            seen.add(p["type"]); picks.append((gi, p))
        if len(seen) == 5:
            break
    fig = make_subplots(rows=1, cols=len(picks),
                        specs=[[{"type": "scene"}] * len(picks)],
                        subplot_titles=[p["type"] for _, p in picks])
    pal = ["#000000", "#ee6677", "#4477aa", "#66ccee", "#228833",
           "#ccbb44", "#aa3377", "#bbbbbb"]
    for col, (gi, p) in enumerate(picks, 1):
        v = sample_view(p, n, p["view_seed"] + n)
        for c in range(8):
            m = v["comp"] == c
            if not bool(m.any()):
                continue
            x = v["pos"][m]
            fig.add_trace(go.Scatter3d(
                x=x[:, 0], y=x[:, 1], z=x[:, 2], mode="markers",
                marker=dict(size=5 if c == 0 else 2, color=pal[c]),
                name=COMP_NAMES[c], showlegend=(col == 1)), row=1, col=col)
    fig.update_layout(height=420, width=340 * len(picks),
                      title="galaxy bank preview (color = GT component; big dot = BH)")
    fig.write_html(out_html, include_plotlyjs=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-gal", type=int, default=10_000)
    ap.add_argument("--ns", type=int, nargs="+", default=[8, 64, 128, 512])
    ap.add_argument("--views-per-n", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0xDA1A)
    ap.add_argument("--out", default="data/bank_galaxy10k.pt")
    a = ap.parse_args()
    t0 = time.time()
    bank = build_bank(a.n_gal, tuple(a.ns), a.views_per_n, a.seed)
    torch.save(bank, a.out)
    dt = time.time() - t0
    st = bank["stats"]
    print(f"galaxies={a.n_gal} ns={a.ns} -> {a.out}  ({dt:.0f}s)")
    print("type mix:", dict(collections.Counter(st["types"])))
    for n in a.ns:   # per-n regimes; extent = view RMS / galaxy RMS (scale dial)
        print(f"  n={n}: kept mean {np.mean(st[f'kept_{n}']):.3f} "
              f"p5 {np.percentile(st[f'kept_{n}'], 5):.3f}   "
              f"deg {np.mean(st[f'deg_{n}']):.1f}   "
              f"extent {np.mean(st[f'extent_{n}']):.2f} "
              f"(p10 {np.percentile(st[f'extent_{n}'], 10):.2f} "
              f"p90 {np.percentile(st[f'extent_{n}'], 90):.2f})")
    # mass sanity on one view
    p = bank["galaxies"][0]
    v = sample_view(p, max(a.ns), p["view_seed"] + max(a.ns))
    print(f"example: N={v['pos'].shape[0]} total mass {float(v['mass'].sum()):.1f} "
          f"BH share {float(v['mass'][0] / v['mass'].sum()):.3f} "
          f"(heaviest tracer share "
          f"{float(v['mass'][1:].max() / v['mass'].sum()):.4f})")
    preview(bank, "data/bank_galaxy_preview.html", max(a.ns))
    print("preview -> data/bank_galaxy_preview.html")


if __name__ == "__main__":
    main()
