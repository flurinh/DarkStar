"""Interactive HTML figures for E7 runs (plotly). E7 reconstructs a DENSITY field (not
coordinates), so the four figures are:
  • slot_partition — INPUT nodes colored by slot (the competition assignment), per band.
  • reconstruction — query points colored by the decoded density ρ̂ (the OUTPUT), input →
                     coarse prefix → full, so you can compare output against input.
  • slot_claims    — query points colored by WHICH slot's density dominates there (what each
                     latent RENDERS). Compare to slot_partition: does a slot render what it
                     was assigned?
  • slot_assoc     — slot×node attention heatmap (which nodes each slot claims).
"""
from __future__ import annotations

import numpy as np
import torch

from .anchor import compute_anchor
from .canonical_frame import canonical_frame, to_canonical


def _per_slot_density(mix, query):
    """[B,S,Q] — each slot's density contribution (before the sum over slots in eval_density)."""
    B, S, K, _ = mix.means.shape
    q = query.reshape(B, 1, 1, query.shape[1], 3)
    d = q - mix.means.unsqueeze(3)                                   # [B,S,K,Q,3]
    if mix.prec_chol is not None:
        m = torch.einsum("bskji,bskqj->bskqi", mix.prec_chol, d)
        quad = (m ** 2).sum(-1)
    else:
        quad = (d ** 2).sum(-1) / (2.0 * mix.log_sigma).exp().unsqueeze(-1).clamp_min(1e-8)
    g = torch.exp(-0.5 * quad)
    w = (mix.weights * mix.keep_mask.unsqueeze(-1).to(mix.weights.dtype)).unsqueeze(-1)
    return (w * g).sum(dim=2)                                        # [B,S,Q]


def _scene(fig, row, col, title):
    fig.layout.annotations  # noqa
    fig.update_scenes(dict(xaxis=dict(visible=False), yaxis=dict(visible=False),
                           zaxis=dict(visible=False)), row=row, col=col)


@torch.no_grad()
def save_figures(model, pos, node_mask, out_dir, step: int, n_query: int = 3000):
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
    model.eval()
    dev = pos.device
    anchor = compute_anchor(pos, node_mask)
    frame = canonical_frame(pos, anchor)
    pc_all = to_canonical(pos, frame, anchor) / anchor.scale.reshape(-1, 1, 1).clamp_min(1e-8)
    B, N, _ = pc_all.shape
    # query = jittered galaxy positions (dense where the cloud is) + a little bbox fill
    idx = torch.randint(0, N, (B, n_query), device=dev)
    q = torch.gather(pc_all, 1, idx.unsqueeze(-1).expand(B, n_query, 3)) + 0.04 * torch.randn(B, n_query, 3, device=dev)
    out = model(pos, node_mask, anchor=anchor, query=q, decode=True)
    levels = out.slots.levels
    nb = len(levels)
    dens = out.dec.density_at_query          # per-band [B,Q]
    mixes = out.dec.mixtures                  # per-band GaussianMixture (or None for field)

    b = 0                                     # visualize sample 0
    pc = pc_all[b].cpu().numpy()
    qn = q[b].cpu().numpy()
    paths = {}

    def _pts(x, color, cs, cbar=False, size=2.4):
        return go.Scatter3d(x=x[:, 0], y=x[:, 1], z=x[:, 2], mode="markers",
                            marker=dict(size=size, color=color, colorscale=cs, showscale=cbar,
                                        colorbar=dict(thickness=8) if cbar else None))

    # ── 1. INPUT partition: nodes colored by slot, per band ──
    fig = make_subplots(rows=1, cols=nb, specs=[[{"type": "scene"}] * nb],
                        subplot_titles=[f"band {l} · {levels[l].codes.shape[1]} slots" for l in range(nb)])
    for l, ss in enumerate(levels):
        asg = ss.attn[b].argmax(0).cpu().numpy()
        fig.add_trace(_pts(pc, asg, "Turbo"), row=1, col=l + 1)
    fig.update_layout(title=f"INPUT partition (nodes by slot) @ {step}", height=460, width=460 * nb, showlegend=False)
    p = str(out_dir / "figures" / f"slot_partition_{step}.html"); fig.write_html(p, include_plotlyjs="cdn")
    paths["slot_partition"] = p

    # ── 2. RECONSTRUCTION: input nodes vs decoded density (coarse prefix → full) ──
    cum = None
    cols = [("input", None)]
    for l in range(nb):
        cum = dens[l][b] if cum is None else cum + dens[l][b]
        cols.append((f"decode ≤band{l}", cum.cpu().numpy()))
    fig = make_subplots(rows=1, cols=len(cols), specs=[[{"type": "scene"}] * len(cols)],
                        subplot_titles=[c[0] for c in cols])
    fig.add_trace(_pts(pc, "gray", None, size=2.0), row=1, col=1)
    for j, (_, d) in enumerate(cols[1:], start=2):
        fig.add_trace(_pts(qn, d, "Hot", cbar=(j == len(cols)), size=2.2), row=1, col=j)
    fig.update_layout(title=f"RECONSTRUCTION — input vs decoded density ρ̂ @ {step}",
                      height=460, width=420 * len(cols), showlegend=False)
    p = str(out_dir / "figures" / f"reconstruction_{step}.html"); fig.write_html(p, include_plotlyjs="cdn")
    paths["reconstruction"] = p

    # ── 3. CLAIMS: query colored by which slot's density dominates (what each latent RENDERS) ──
    if all(m is not None for m in mixes):
        fig = make_subplots(rows=1, cols=nb, specs=[[{"type": "scene"}] * nb],
                            subplot_titles=[f"band {l} claims" for l in range(nb)])
        for l in range(nb):
            psd = _per_slot_density(mixes[l], q)[b]           # [S,Q]
            claim = psd.argmax(0).cpu().numpy()               # dominant slot per query
            ctr = levels[l].centers[b].cpu().numpy() if levels[l].centers is not None else None
            fig.add_trace(_pts(qn, claim, "Turbo"), row=1, col=l + 1)
            if ctr is not None:
                fig.add_trace(go.Scatter3d(x=ctr[:, 0], y=ctr[:, 1], z=ctr[:, 2], mode="markers",
                                           marker=dict(size=5, color="black", symbol="x")), row=1, col=l + 1)
        fig.update_layout(title=f"CLAIMS — density-space slot dominance (compare to partition) @ {step}",
                          height=460, width=460 * nb, showlegend=False)
        p = str(out_dir / "figures" / f"slot_claims_{step}.html"); fig.write_html(p, include_plotlyjs="cdn")
        paths["slot_claims"] = p

    # ── 4. ASSOC: slot×node attention heatmap ──
    fig2 = make_subplots(rows=1, cols=nb, subplot_titles=[f"band {l}" for l in range(nb)])
    for l, ss in enumerate(levels):
        fig2.add_trace(go.Heatmap(z=ss.attn[b].cpu().numpy(), colorscale="Viridis",
                                  showscale=(l == nb - 1)), row=1, col=l + 1)
    fig2.update_layout(title=f"slot↔node assoc @ {step}", height=420, width=460 * nb)
    p2 = str(out_dir / "figures" / f"slot_assoc_{step}.html"); fig2.write_html(p2, include_plotlyjs="cdn")
    paths["slot_assoc"] = p2

    model.train()
    return paths
