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


def _structure_init_radius(model, anchor) -> torch.Tensor:
    """Initial structure-blob radius in the same canonical units as the figure."""
    if getattr(model.cfg, "physical_frame", False):
        return anchor.scale / model.cfg.frame_scale
    return torch.ones_like(anchor.scale)


def _masked_rms_radius(points: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """RMS radius around each sample's own masked centroid."""
    w = mask.to(points.dtype)
    den = w.sum(dim=1).clamp_min(1.0)
    center = (points * w.unsqueeze(-1)).sum(dim=1) / den.unsqueeze(-1)
    sq = ((points - center.unsqueeze(1)).square().sum(dim=-1) * w).sum(dim=1) / den
    return sq.clamp_min(0).sqrt()


@torch.no_grad()
def save_figures(model, pos, node_mask, out_dir, step: int, n_query: int = 3000):
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
    model.eval()
    dev = pos.device
    anchor = compute_anchor(pos, node_mask)
    frame = canonical_frame(pos, anchor)
    denom = (model.cfg.frame_scale if getattr(model.cfg, "physical_frame", False)
             else anchor.scale.reshape(-1, 1, 1).clamp_min(1e-8))
    pc_all = to_canonical(pos, frame, anchor) / denom
    B, N, _ = pc_all.shape
    # query via the TRAINING distribution (jitter ⊕ bbox fill) — bbox points are where the
    # void-overshoot residual lives; a jitter-only query would hide it in the residual panel
    from .train_e7 import sample_query
    q = sample_query(pc_all, n_query, model.cfg.query_jitter, model.cfg.query_bbox_frac)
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
    p = str(out_dir / "figures" / f"slot_partition_{step}.html"); fig.write_html(p, include_plotlyjs="directory")
    paths["slot_partition"] = p

    # ── 2. RECONSTRUCTION with GROUND TRUTH: per band, [input | target | pred≤band | residual].
    # Target = the SAME unit-mean KDE the loss fits; target+pred share one color scale per
    # band (coloraxis), residual is symmetric-diverging — so quality is judgeable at sight.
    from .losses import smoothed_target_density
    cum = None
    rows_dat = []
    is_transport = getattr(model.cfg, "compose", "views") == "transport"
    for l in range(nb):
        sig = model.band_specs[l].target_sigma or model.cfg.target_sigma
        tgt = smoothed_target_density(pc_all, q, node_mask, sig,
                                      mode=getattr(model.cfg, "target_norm", "mean")).target
        cum = dens[l] if is_transport else (dens[l] if cum is None else cum + dens[l])
        mse = ((cum - tgt) ** 2).mean()
        base = (1.0 if getattr(model.cfg, "target_norm", "mean") == "mean"
                else tgt.mean(dim=1, keepdim=True))
        r2 = float(1.0 - ((cum - tgt) ** 2).sum() / ((tgt - base) ** 2).sum().clamp_min(1e-12))
        rows_dat.append((tgt[b].cpu().numpy(), cum[b].cpu().numpy(), float(mse), r2))
    sigs = [model.band_specs[l].target_sigma or model.cfg.target_sigma for l in range(nb)]
    # ── STRUCTURE row (siamese trunk): GT vs PRED constellation — the discrete draw,
    # not density. Runs whenever the trunk is wired (contract v2: reads only
    # {codes, ĉ, keep, band_tag}); mirrors the trainer's prong-5 init (blob × 2·r_g).
    struct_dat = None
    if getattr(model, "structure", None) is not None and out.pred_centers is not None:
        from .structure_decoder import chamfer_canonical, sorted_pairdist_mse
        codes_c = torch.cat([ss.codes[b:b + 1] for ss in levels], dim=1)
        keep_c = torch.cat([ss.keep_mask[b:b + 1] for ss in levels], dim=1)
        anch_c = torch.cat([ph[b:b + 1] for ph in out.pred_centers], dim=1)
        band_tag = torch.cat([torch.full((ss.codes.shape[1],), l, dtype=torch.long, device=dev)
                              for l, ss in enumerate(levels)])
        nm1 = node_mask[b:b + 1]
        r_g = _structure_init_radius(model, anchor)[b:b + 1].reshape(1, 1, 1).to(pc_all.dtype)
        x0 = model.structure.make_init(1, N, dev, pc_all.dtype) * (2.0 * r_g)
        bnd = (2.5 * r_g.reshape(-1)                          # trainer-parity containment
               + max(s.region_sigma for s in model.band_specs))
        sout = model.structure(codes_c, anch_c, keep_c, band_tag, nm1, x_init=x0,
                               x_bound=bnd)
        xp = sout["x"]
        ch = float(chamfer_canonical(xp, pc_all[b:b + 1], nm1).mean())
        spd = float(sorted_pairdist_mse(xp, pc_all[b:b + 1], nm1).mean())
        nn_err = torch.cdist(xp[0].float(), pc_all[b, nm1[0]].float()).min(dim=1).values
        gt_rms = float(_masked_rms_radius(pc_all[b:b + 1], nm1)[0])
        pred_rms = float(_masked_rms_radius(xp, nm1)[0])
        scale_ratio = pred_rms / max(gt_rms, 1e-12)
        struct_dat = (xp[0].cpu().numpy(), ch, spd, nn_err.cpu().numpy(),
                      gt_rms, pred_rms, scale_ratio)
    nrows = nb + (1 if struct_dat is not None else 0)
    titles = sum([[f"b{l} input", f"b{l} TARGET (σ={sigs[l]})",
                   f"b{l} PRED ≤band{l} · R²={rows_dat[l][3]:.3f} l2={rows_dat[l][2]:.4f}",
                   f"b{l} residual pred−target"] for l in range(nb)], [])
    if struct_dat is not None:
        titles += [f"STRUCTURE gt (N={N}) rms={struct_dat[4]:.3f}",
                   f"trunk PRED · chamfer={struct_dat[1]:.3f} rms={struct_dat[5]:.3f}",
                   f"overlay gt+pred · scale={struct_dat[6]:.3f}x",
                   f"pred by NN-error · pairdist={struct_dat[2]:.4f}"]
    fig = make_subplots(rows=nrows, cols=4, specs=[[{"type": "scene"}] * 4] * nrows,
                        subplot_titles=titles)
    lay = {}
    for l, (t, pr, _, _) in enumerate(rows_dat):
        vmax = float(max(t.max(), pr.max()))
        lim = float(max(abs(pr - t).max(), 1e-9))
        ca = "coloraxis" if l == 0 else f"coloraxis{2 * l + 1}"
        cd = f"coloraxis{2 * l + 2}"
        lay[ca] = dict(
            colorscale="Hot", cmin=0, cmax=vmax,
            colorbar=dict(x=1.02, y=1 - (l + 0.35) / nb, len=0.75 / nb, thickness=9, title=f"ρ b{l}"))
        lay[cd] = dict(colorscale="RdBu", cmin=-lim, cmax=lim,
                       colorbar=dict(x=1.07, y=1 - (l + 0.35) / nb, len=0.75 / nb, thickness=9, title=f"Δ b{l}"))
        fig.add_trace(_pts(pc, "gray", None, size=2.0), row=l + 1, col=1)
        for col, (vals, axis) in enumerate(((t, ca), (pr, ca), (pr - t, cd)), start=2):
            tr = go.Scatter3d(x=qn[:, 0], y=qn[:, 1], z=qn[:, 2], mode="markers",
                              marker=dict(size=2.2, color=vals, coloraxis=axis))
            fig.add_trace(tr, row=l + 1, col=col)
    if struct_dat is not None:
        xp, ch, spd, nerr, gt_rms, pred_rms, scale_ratio = struct_dat
        r = nrows
        fig.add_trace(_pts(pc, "#2a78d6", None, size=2.4), row=r, col=1)         # GT
        fig.add_trace(_pts(xp, "#eb6834", None, size=2.4), row=r, col=2)         # trunk pred
        fig.add_trace(_pts(pc, "#2a78d6", None, size=2.2), row=r, col=3)         # overlay
        fig.add_trace(_pts(xp, "#eb6834", None, size=2.2), row=r, col=3)
        fig.add_trace(go.Scatter3d(x=xp[:, 0], y=xp[:, 1], z=xp[:, 2], mode="markers",
                                   marker=dict(size=2.6, color=nerr, colorscale="Hot",
                                               showscale=True,
                                               colorbar=dict(x=1.12, y=0.5 / nrows,
                                                             len=0.7 / nrows, thickness=9,
                                                             title="NN err"))), row=r, col=4)
    cam = dict(eye=dict(x=1.4, y=1.4, z=1.1))
    fig.update_scenes(camera=cam, aspectmode="data",
                      xaxis=dict(visible=False), yaxis=dict(visible=False), zaxis=dict(visible=False))
    fig.update_layout(title=f"RECONSTRUCTION vs GROUND TRUTH @ {step} (R²: 1=perfect, 0=mean-only)"
                            + ("" if struct_dat is None else " — bottom row: SIAMESE TRUNK (points, not density)"),
                      height=430 * nrows, width=1750, showlegend=False, **lay)
    p = str(out_dir / "figures" / f"reconstruction_{step}.html"); fig.write_html(p, include_plotlyjs="directory")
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
        p = str(out_dir / "figures" / f"slot_claims_{step}.html"); fig.write_html(p, include_plotlyjs="directory")
        paths["slot_claims"] = p

    # ── 4. ASSOC: slot×node attention heatmap ──
    fig2 = make_subplots(rows=1, cols=nb, subplot_titles=[f"band {l}" for l in range(nb)])
    for l, ss in enumerate(levels):
        fig2.add_trace(go.Heatmap(z=ss.attn[b].cpu().numpy(), colorscale="Viridis",
                                  showscale=(l == nb - 1)), row=1, col=l + 1)
    fig2.update_layout(title=f"slot↔node assoc @ {step}", height=420, width=460 * nb)
    p2 = str(out_dir / "figures" / f"slot_assoc_{step}.html"); fig2.write_html(p2, include_plotlyjs="directory")
    paths["slot_assoc"] = p2

    model.train()
    return paths


@torch.no_grad()
def save_figures_multi_n(model, batches, out_dir, step: int, n_query: int = 1200):
    """ONE reconstruction html across ALL N with a slider (user request 2026-07-09).

    Per N: per-band [input+GT | TARGET | PRED cumulative] density panels plus the
    GT-vs-trunk structure row [gt | pred | overlay]. The file carries EVERY N's
    traces (the slider only toggles visibility), so size is guarded: 3 columns not
    4 (residual dropped here — it lives in the per-step reconstruction figure),
    n_query per N, all coords/values rounded to 3 decimals (float32), plotly.js
    shared via include_plotlyjs='directory'. Per-N headline numbers (R² per band,
    trunk chamfer) are swapped into the title by each slider step."""
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
    from .losses import smoothed_target_density
    from .train_e7 import sample_query
    from .structure_decoder import chamfer_canonical
    model.eval()
    nb = len(model.band_specs)
    has_struct = getattr(model, "structure", None) is not None
    nrows = nb + (1 if has_struct else 0)
    sigs = [s.target_sigma or model.cfg.target_sigma for s in model.band_specs]
    titles = sum([[f"b{l} input+GT", f"b{l} TARGET (σ={sigs[l]:.3g})",
                   f"b{l} PRED (cumulative)"] for l in range(nb)], [])
    if has_struct:
        titles += ["STRUCTURE gt", "trunk PRED", "overlay"]
    fig = make_subplots(rows=nrows, cols=3, specs=[[{"type": "scene"}] * 3] * nrows,
                        subplot_titles=titles)
    _r = lambda a: np.asarray(a, dtype=np.float32).round(3)     # noqa: E731 — size guard

    def _sc(x, **kw):
        x = _r(x)
        return go.Scatter3d(x=x[:, 0], y=x[:, 1], z=x[:, 2], mode="markers", **kw)

    n_traces, step_titles, ns = [], [], sorted(batches)
    is_transport = getattr(model.cfg, "compose", "views") == "transport"
    for n in ns:
        pos, node_mask = batches[n]
        dev = pos.device
        t0 = len(fig.data)
        anchor = compute_anchor(pos, node_mask)
        frame = canonical_frame(pos, anchor)
        denom = (model.cfg.frame_scale if getattr(model.cfg, "physical_frame", False)
                 else anchor.scale.reshape(-1, 1, 1).clamp_min(1e-8))
        pc_all = to_canonical(pos, frame, anchor) / denom
        q = sample_query(pc_all, n_query, model.cfg.query_jitter, model.cfg.query_bbox_frac)
        out = model(pos, node_mask, anchor=anchor, query=q, frame=frame)
        pc = pc_all[0].cpu().numpy()
        qn = q[0].cpu().numpy()
        r2s = []
        cum = None
        for l in range(nb):
            tgt = smoothed_target_density(pc_all, q, node_mask, sigs[l],
                                          mode=getattr(model.cfg, "target_norm", "mean")).target
            d = out.dec.density_at_query[l]
            cum = d if is_transport else (d if cum is None else cum + d)
            base = (1.0 if getattr(model.cfg, "target_norm", "mean") == "mean"
                    else tgt.mean(dim=1, keepdim=True))
            r2s.append(float(1.0 - ((cum - tgt) ** 2).sum()
                             / ((tgt - base) ** 2).sum().clamp_min(1e-12)))
            vmax = float(max(tgt[0].max(), cum[0].max(), 1e-9))
            fig.add_trace(_sc(pc, marker=dict(size=2.0, color="#52514e")), row=l + 1, col=1)
            for col, vals in ((2, tgt[0]), (3, cum[0])):
                fig.add_trace(_sc(qn, marker=dict(
                    size=2.2, color=_r(vals.cpu().numpy()), colorscale="Hot",
                    cmin=0.0, cmax=round(vmax, 3), showscale=False)), row=l + 1, col=col)
        ch = float("nan")
        if has_struct and out.pred_centers is not None:
            levels = out.slots.levels
            codes_c = torch.cat([ss.codes[:1] for ss in levels], dim=1)
            keep_c = torch.cat([ss.keep_mask[:1] for ss in levels], dim=1)
            anch_c = torch.cat([ph[:1] for ph in out.pred_centers], dim=1)
            band_tag = torch.cat([torch.full((ss.codes.shape[1],), l, dtype=torch.long,
                                             device=dev) for l, ss in enumerate(levels)])
            nm1 = node_mask[:1]
            r_g = _structure_init_radius(model, anchor)[:1].reshape(1, 1, 1).to(pc_all.dtype)
            x0 = model.structure.make_init(1, pos.shape[1], dev, pc_all.dtype) * (2.0 * r_g)
            bnd = 2.5 * r_g.reshape(-1) + max(s.region_sigma for s in model.band_specs)
            xp = model.structure(codes_c, anch_c, keep_c, band_tag, nm1,
                                 x_init=x0, x_bound=bnd)["x"]
            ch = float(chamfer_canonical(xp, pc_all[:1], nm1).mean())
            xpn = xp[0].cpu().numpy()
            fig.add_trace(_sc(pc, marker=dict(size=2.4, color="#2a78d6")), row=nrows, col=1)
            fig.add_trace(_sc(xpn, marker=dict(size=2.4, color="#eb6834")), row=nrows, col=2)
            fig.add_trace(_sc(pc, marker=dict(size=2.0, color="#2a78d6")), row=nrows, col=3)
            fig.add_trace(_sc(xpn, marker=dict(size=2.0, color="#eb6834")), row=nrows, col=3)
        n_traces.append((t0, len(fig.data)))
        step_titles.append(
            f"RECONSTRUCTION @ {step} — N={n} · R²/band [" +
            ", ".join(f"{r:.2f}" for r in r2s) + f"] · trunk chamfer {ch:.3f}")
    total = len(fig.data)
    steps = []
    for i, n in enumerate(ns):
        vis = [n_traces[i][0] <= t < n_traces[i][1] for t in range(total)]
        steps.append(dict(method="update", label=f"N={n}",
                          args=[{"visible": vis}, {"title.text": step_titles[i]}]))
    for t in range(total):                                       # initial view = first N
        fig.data[t].visible = bool(n_traces[0][0] <= t < n_traces[0][1])
    fig.update_scenes(camera=dict(eye=dict(x=1.4, y=1.4, z=1.1)), aspectmode="data",
                      xaxis=dict(visible=False), yaxis=dict(visible=False),
                      zaxis=dict(visible=False))
    fig.update_layout(title=step_titles[0], height=380 * nrows, width=1350,
                      showlegend=False,
                      sliders=[dict(steps=steps, currentvalue=dict(prefix="view: "))])
    p = str(out_dir / "figures" / f"reconstruction_multiN_{step}.html")
    fig.write_html(p, include_plotlyjs="directory")
    model.train()
    return p
