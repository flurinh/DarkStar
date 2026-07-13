"""Alignment & latent-usage diagnostics — canonical-frame association, no iterative matching.

The input cloud and the decoder's Gaussians live in the SAME normalized canonical frame
(one AnchorContext: anchor-centered, PCA-aligned det=+1, scale-normalized; model.py:67-78),
so GT-vs-pred comparison is a direct association — no Kabsch/ICP/Hungarian anywhere here.
Three readouts per band, aggregated over --views samples per N:

  1. RMSD table    node→owned-slot kernel (the slot that won the node in the Sinkhorn
                   write) and node→nearest live kernel (trivial NN association), in
                   normalized canonical units AND de-normalized Mpc; plus per-slot
                   write-centroid vs kernel-mean drift (does the decoder place mass where
                   the encoder aggregated from?).
  2. 3D overlay    GT nodes colored by owning slot, kernel means (X, sized by weight),
                   1σ ellipsoids from the anisotropic precision Cholesky; one scene/band.
  3. write vs read N×S tables — encoder WRITE = Sinkhorn plan attnᵀ [N,S] (rows sum to 1);
                   decoder READ = per-slot density contribution at each node's position,
                   row-normalized [N,S]. Heatmaps (nodes sorted by owning slot) + agreement
                   metrics: argmax agreement, mean row cosine, per-slot mass correlation.

  python -m e7.viz_alignment --ckpt <ckpt> --bank data/bank_e7big.pt --n 64 512 --views 256
Outputs: <out>/alignment_N{n}.html, <out>/write_read_N{n}.html, <out>/rmsd_table.html/.json
"""
from __future__ import annotations
import argparse
import json
import os
from dataclasses import replace as _dc_replace

import torch

from .anchor import compute_anchor
from .canonical_frame import canonical_frame, to_canonical
from .eval_checkpoint import load_model
from .train_e7 import build_loader, unpack

# dataviz reference palette: 8 validated categorical slots (fixed order) + 4 spaced
# extensions for fine bands up to S=12; identity is double-encoded (hover text + heatmap).
PAL = ["#2a78d6", "#1baf7a", "#eda100", "#008300", "#4a3aa7", "#e34948", "#e87ba4",
       "#eb6834", "#104281", "#199e70", "#c98500", "#9085e9"]
SEQ_BLUE = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]
SEQ_AQUA = ["#dcf5ea", "#a9e5cd", "#6fd0a9", "#1baf7a", "#128a60", "#0c6446", "#07452f"]
DIV_BR = ["#104281", "#3987e5", "#9ec5f4", "#f0efec", "#f0a4a4", "#e34948", "#7c1d1d"]
INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e1e0d9", "#fcfcfb"


def _scale01(colors):
    n = len(colors)
    return [[i / (n - 1), c] for i, c in enumerate(colors)]


@torch.no_grad()
def per_slot_density(mix, query: torch.Tensor) -> torch.Tensor:
    """eval_density without the slot sum: [B,S,Q] contribution of each slot (Σ over K only)."""
    B, S, K, _ = mix.means.shape
    q = query.reshape(B, 1, 1, -1, 3)
    d = q - mix.means.unsqueeze(3)                              # [B,S,K,Q,3]
    if mix.prec_chol is not None:
        m = torch.einsum("bskji,bskqj->bskqi", mix.prec_chol, d)
        quad = (m ** 2).sum(-1)
    else:
        quad = (d ** 2).sum(-1) / (2.0 * mix.log_sigma).exp().unsqueeze(-1).clamp_min(1e-8)
    g = torch.exp(-0.5 * quad)                                  # [B,S,K,Q]
    w = (mix.weights * mix.keep_mask.unsqueeze(-1).to(mix.weights.dtype)).unsqueeze(-1)
    return (w * g).sum(dim=2)                                   # [B,S,Q]


@torch.no_grad()
def kernel_mu(mix) -> torch.Tensor:
    """Weight-averaged kernel mean per slot [B,S,3] (K=1 → the kernel itself)."""
    w = mix.weights.clamp_min(1e-12).unsqueeze(-1)              # [B,S,K,1]
    return (mix.means * w).sum(2) / w.sum(2)


@torch.no_grad()
def band_batch_stats(pos_can_n, scale, nmask, ss, mix, acc: dict):
    """Accumulate RMSD / agreement sums for one (batch, band) into acc."""
    B, N, _ = pos_can_n.shape
    S, K = mix.means.shape[1], mix.means.shape[2]
    live = ss.keep_mask                                          # [B,S]
    W = ss.attn                                                  # [B,S,N] node-normalized over S
    own = W.argmax(dim=1)                                        # [B,N]

    # node → kernel distances [B,N,S] (min over K per slot), dead slots → +inf
    d_ns = torch.cdist(pos_can_n, mix.means.reshape(B, S * K, 3)).reshape(B, N, S, K).min(-1).values
    d_ns = d_ns.masked_fill(~live.unsqueeze(1), float("inf"))
    d_own = d_ns.gather(2, own.unsqueeze(-1)).squeeze(-1)        # [B,N]
    d_nn = d_ns.min(-1).values                                   # [B,N]

    # decoder read at node positions, row-normalized over slots. Nodes where every slot's
    # Gaussian underflows to 0 (far-from-all-kernels, fp32) have no defined read — mask them
    # out of the agreement stats instead of letting argmax default to slot 0.
    R = per_slot_density(mix, pos_can_n)                         # [B,S,N]
    read_alive = R.sum(1) > 0                                    # [B,N]
    Rn = R / R.sum(1, keepdim=True).clamp_min(1e-12)
    agree = (Rn.argmax(1) == own).float()                        # [B,N]
    cos = torch.nn.functional.cosine_similarity(W.transpose(1, 2), Rn.transpose(1, 2), dim=-1)
    valid = nmask & read_alive

    # per-slot write centroid vs kernel mean (live slots only)
    wsum = W.sum(-1, keepdim=True).clamp_min(1e-12)              # [B,S,1]
    cent = torch.einsum("bsn,bnc->bsc", W / wsum, pos_can_n)     # [B,S,3]
    drift = (cent - kernel_mu(mix)).norm(dim=-1)                 # [B,S]
    # per-slot mass dispersion (CV over live slots, per sample). NB the pooled write/read
    # Pearson was removed: Sinkhorn pins write fractions at 1/S_live, so that correlation
    # only measured balancing noise (review finding). CVs are well-defined instead:
    # write_cv ≈ 0 says the transport balanced; read_cv says how unevenly the decoder reads.
    def _cv(mass):
        m = mass * live
        mean = m.sum(-1) / live.sum(-1).clamp_min(1).to(m.dtype)             # [B]
        var = ((m - mean.unsqueeze(-1)) ** 2 * live).sum(-1) / live.sum(-1).clamp_min(1).to(m.dtype)
        return (var.sqrt() / mean.clamp_min(1e-12)).mean()
    wm = W.sum(-1); wm = wm / wm.sum(-1, keepdim=True).clamp_min(1e-12)
    rm = Rn.sum(-1); rm = rm / rm.sum(-1, keepdim=True).clamp_min(1e-12)

    sc = scale.reshape(B, 1)
    acc.setdefault("n_nodes", 0.0); acc.setdefault("n_slots", 0.0); acc.setdefault("n_valid", 0.0)
    acc["n_nodes"] += float(nmask.sum())
    acc["n_valid"] += float(valid.sum())
    acc["n_slots"] += float(live.sum())
    for key, val, m in (("sq_own_u", d_own ** 2, nmask), ("sq_nn_u", d_nn ** 2, nmask),
                        ("sq_own_mpc", (d_own * sc) ** 2, nmask),
                        ("sq_nn_mpc", (d_nn * sc) ** 2, nmask),
                        ("agree", agree, valid), ("cos", cos, valid)):
        acc[key] = acc.get(key, 0.0) + float(val[m].sum())
    acc["drift_u"] = acc.get("drift_u", 0.0) + float(drift[live].sum())
    acc["write_cv"] = acc.get("write_cv", 0.0) + float(_cv(wm))
    acc["read_cv"] = acc.get("read_cv", 0.0) + float(_cv(rm))
    acc["activeK"] = acc.get("activeK", 0.0) + float(live.sum(-1).float().mean())
    acc["batches"] = acc.get("batches", 0) + 1


def finish_acc(acc: dict) -> dict:
    nn_, ns = max(acc["n_nodes"], 1.0), max(acc["n_slots"], 1.0)
    nv = max(acc["n_valid"], 1.0)
    nb = acc["batches"]
    out = {"rmsd_own_u": (acc["sq_own_u"] / nn_) ** 0.5,
           "rmsd_nn_u": (acc["sq_nn_u"] / nn_) ** 0.5,
           "rmsd_own_mpc": (acc["sq_own_mpc"] / nn_) ** 0.5,
           "rmsd_nn_mpc": (acc["sq_nn_mpc"] / nn_) ** 0.5,
           "argmax_agree": acc["agree"] / nv,
           "row_cosine": acc["cos"] / nv,
           "read_zero_frac": 1.0 - acc["n_valid"] / nn_,
           "centroid_drift_u": acc["drift_u"] / ns,
           "write_cv": acc["write_cv"] / nb,
           "read_cv": acc["read_cv"] / nb,
           "mean_activeK": acc["activeK"] / nb}
    for k in list(acc):
        if k.startswith("usage_"):
            out[k] = acc[k] / nb
    return out


@torch.no_grad()
def usage_probe(decoder, ss, query, base_sigma, decode_fn=None) -> dict:
    """Leakage/position-collapse probe: relative density-field change when the CODES are
    shuffled across live slots / zeroed (centers fixed) vs when CENTERS are jittered
    (codes fixed). usage_code_* ≈ 0 ⇒ the decoder ignores codes ⇒ position collapse —
    the latents' content would carry nothing beyond their anchor positions.

    Contract v2 callers pass a slotset whose centers are ALREADY the predicted ĉ
    (probe the kernel decoder against fixed anchors) — perturbing codes THROUGH the
    permutation-equivariant head is vacuous: the (code, ĉ) pairs shuffle together and
    the summed density is invariant. decode_fn(ss)->density[B,Q] stays available for
    custom decode paths."""
    from dataclasses import replace as _rp
    if decode_fn is None:
        decode_fn = lambda s: decoder.decode_density(s, query, base_sigma=base_sigma)[0]
    d0 = decode_fn(ss)
    ref = float(d0.abs().mean()) or 1e-12
    S = ss.codes.shape[1]
    # union over the batch: the it6 per-sample content gate makes keep_mask row-varying
    live = torch.nonzero(ss.keep_mask.any(dim=0), as_tuple=False).flatten()
    perm = torch.arange(S, device=ss.codes.device)
    perm[live] = live.roll(1)       # DERANGEMENT, not randperm: randperm(2..3) under a fixed
                                    # seed can be the identity → shuffle probe seed-locked to
                                    # 0.0 and misread as position collapse (review finding)
    variants = {
        "usage_code_shuffle": _rp(ss, codes=ss.codes[:, perm]),
        "usage_code_zero": _rp(ss, codes=torch.zeros_like(ss.codes)),
        "usage_center_jitter": _rp(ss, centers=ss.centers + 0.2 * torch.randn_like(ss.centers)),
    }
    out = {}
    for k, v in variants.items():
        dv = decode_fn(v)
        out[k] = float((dv - d0).abs().mean()) / ref
    return out


def _layout(fig, title):
    fig.update_layout(title=dict(text=title, font=dict(color=INK, size=15)),
                      paper_bgcolor=SURF, plot_bgcolor=SURF,
                      font=dict(family='system-ui, -apple-system, "Segoe UI", sans-serif',
                                color=INK2, size=11),
                      margin=dict(l=40, r=20, t=60, b=30))


def _ellipsoid_rings(mu, Sigma, n=36):
    """Three principal-plane rings of the 1σ ellipsoid → (x,y,z) with None separators."""
    import numpy as np
    evals, evecs = np.linalg.eigh(Sigma)
    A = evecs @ np.diag(np.sqrt(np.maximum(evals, 1e-12)))
    t = np.linspace(0, 2 * np.pi, n)
    xs, ys, zs = [], [], []
    for i, j in ((0, 1), (1, 2), (0, 2)):
        c = np.zeros((3, n))
        c[i], c[j] = np.cos(t), np.sin(t)
        p = mu.reshape(3, 1) + A @ c
        xs += list(p[0]) + [None]; ys += list(p[1]) + [None]; zs += list(p[2]) + [None]
    return xs, ys, zs


@torch.no_grad()
def fig_alignment(pos_can_n0, ss_list, mix_list, n, run_tag):
    import numpy as np
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
    nb = len(ss_list)
    fig = make_subplots(rows=1, cols=nb, specs=[[{"type": "scene"}] * nb],
                        subplot_titles=[f"band {l} ({'coarse' if l == 0 else 'fine'})"
                                        for l in range(nb)])
    P = pos_can_n0.cpu().numpy()
    for l, (ss, mix) in enumerate(zip(ss_list, mix_list)):
        own = ss.attn[0].argmax(0).cpu().numpy()
        live = ss.keep_mask[0].cpu().numpy()
        mu = mix.means[0].cpu().numpy()                          # [S,K,3] — ALL kernels
        wt = mix.weights[0].cpu().numpy()                        # [S,K]
        colors = [PAL[s % len(PAL)] for s in own]
        fig.add_trace(go.Scatter3d(
            x=P[:, 0], y=P[:, 1], z=P[:, 2], mode="markers",
            marker=dict(size=3.2, color=colors, opacity=0.85),
            text=[f"node {i} · slot {s}" for i, s in enumerate(own)],
            hoverinfo="text", name=f"GT nodes (b{l})", showlegend=(l == 0)), 1, l + 1)
        wmax = max(float(wt[live].max()), 1e-9) if live.any() else 1e-9
        for s in range(mu.shape[0]):
            if not live[s]:
                continue
            for k in range(mu.shape[1]):
                fig.add_trace(go.Scatter3d(
                    x=[mu[s, k, 0]], y=[mu[s, k, 1]], z=[mu[s, k, 2]], mode="markers",
                    marker=dict(size=6 + 8 * float(wt[s, k] / wmax), symbol="x",
                                color=PAL[s % len(PAL)], line=dict(color=INK, width=2)),
                    text=[f"slot {s} kernel {k} · w={wt[s, k]:.2f}"], hoverinfo="text",
                    name=f"b{l} s{s}k{k}", showlegend=False), 1, l + 1)
                if mix.prec_chol is not None:
                    L = mix.prec_chol[0, s, k]
                    Sigma = torch.cholesky_inverse(L).cpu().numpy()
                    xs, ys, zs = _ellipsoid_rings(mu[s, k], Sigma)
                    fig.add_trace(go.Scatter3d(
                        x=xs, y=ys, z=zs, mode="lines",
                        line=dict(color=PAL[s % len(PAL)], width=3), opacity=0.65,
                        hoverinfo="skip", showlegend=False), 1, l + 1)
    _layout(fig, f"{run_tag} · N={n} · GT vs predicted kernels — shared canonical frame "
                 f"(X = kernel mean, rings = 1σ ellipsoid, node color = owning slot)")
    for sc in fig.select_scenes():
        sc.update(xaxis=dict(showbackground=False, gridcolor=GRID),
                  yaxis=dict(showbackground=False, gridcolor=GRID),
                  zaxis=dict(showbackground=False, gridcolor=GRID), aspectmode="data")
    return fig


@torch.no_grad()
def fig_write_read(pos_can_n0, ss_list, mix_list, n, run_tag):
    import numpy as np
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
    nb = len(ss_list)
    fig = make_subplots(rows=nb, cols=3, horizontal_spacing=0.06,
                        subplot_titles=sum([[f"b{l} WRITE attnᵀ (encoder)",
                                             f"b{l} READ densityᵀ (decoder)",
                                             f"b{l} WRITE − READ"] for l in range(nb)], []))
    # precompute all bands, then use GLOBAL scales so the single colorbar per column is
    # valid for every band (review finding: per-band zmax under one colorbar misreads 1.8x)
    mats = []
    for ss, mix in zip(ss_list, mix_list):
        W = ss.attn[0].T                                         # [N,S]
        R = per_slot_density(mix, pos_can_n0.unsqueeze(0))[0].T  # [N,S]
        R = R / R.sum(-1, keepdim=True).clamp_min(1e-12)
        own = W.argmax(-1)
        order = torch.argsort(own * 10_000 - W.max(-1).values * 1_000)   # block by slot, strong first
        agree = float((R.argmax(-1) == own).float().mean())
        mats.append((W[order].cpu().numpy(), R[order].cpu().numpy(), agree))
    zmax = float(max(max(w.max(), r.max()) for w, r, _ in mats))
    lim = float(max(max(abs(w - r).max() for w, r, _ in mats), 1e-6))
    for l, (Wn, Rn, agree) in enumerate(mats):
        S = Wn.shape[1]
        common = dict(x=[f"s{j}" for j in range(S)], zmin=0, zmax=zmax)
        fig.add_trace(go.Heatmap(z=Wn, colorscale=_scale01(SEQ_BLUE), showscale=(l == 0),
                                 colorbar=dict(title="write", x=1.02, len=0.28, y=0.86),
                                 **common), l + 1, 1)
        fig.add_trace(go.Heatmap(z=Rn, colorscale=_scale01(SEQ_AQUA), showscale=(l == 0),
                                 colorbar=dict(title="read", x=1.02, len=0.28, y=0.52),
                                 **common), l + 1, 2)
        fig.add_trace(go.Heatmap(z=Wn - Rn, colorscale=_scale01(DIV_BR), zmin=-lim, zmax=lim,
                                 showscale=(l == 0),
                                 colorbar=dict(title="Δ", x=1.02, len=0.28, y=0.18),
                                 x=common["x"]), l + 1, 3)
        fig.layout.annotations[l * 3 + 1].text += f"  · argmax agree {100 * agree:.0f}%"
    _layout(fig, f"{run_tag} · N={n} · latent usage, one row per node (sorted by owning "
                 f"slot): does the decoder READ from the slots the encoder WROTE to?")
    fig.update_yaxes(autorange="reversed", showticklabels=False, title="nodes")
    return fig


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--bank", default="data/bank_e7big.pt")
    ap.add_argument("--n", type=int, nargs="+", default=[64])
    ap.add_argument("--views", type=int, default=256)            # samples per N for the tables
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--ppb", type=int, default=16384)
    ap.add_argument("--out", default=None)                       # default: alongside the ckpt run
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args(argv)
    dev = torch.device(a.device)

    model, cfg, ck = load_model(a.ckpt, dev)
    if a.bank:
        cfg.bank_path = a.bank
    cfg.n_range = (1, 10 ** 9)
    out_dir = a.out or os.path.join(os.path.dirname(os.path.dirname(a.ckpt)), "alignment")
    os.makedirs(out_dir, exist_ok=True)
    run_tag = os.path.basename(os.path.dirname(os.path.dirname(a.ckpt))) or "e7"
    loader = build_loader(cfg, dev, a.batch, a.ppb)
    torch.manual_seed(0)

    rows = []
    for n in a.n:
        accs = None
        done, fig_inputs = 0, None
        while done < a.views:
            data = loader.next(dev, force_n=n)
            pos, nm, _ = unpack(data)
            anchor = compute_anchor(pos, nm)
            frame = canonical_frame(pos, anchor)
            phys = getattr(model.cfg, "physical_frame", False)
            denom = (model.cfg.frame_scale if phys
                     else anchor.scale.reshape(-1, 1, 1).clamp_min(1e-8))
            pos_can_n = to_canonical(pos, frame, anchor) / denom
            scale_mpc = (torch.full_like(anchor.scale, model.cfg.frame_scale)
                         if phys else anchor.scale)              # canonical→Mpc factor
            out = model(pos, nm, anchor=anchor, frame=frame, query=pos_can_n)
            if any(m is None for m in out.dec.mixtures):
                raise SystemExit("[viz_alignment] decoder_primitive='field' has no Gaussian "
                                 "mixtures — alignment diagnostics support iso/anisotropic only")
            bands = list(zip(out.slots.levels, out.dec.mixtures))
            if accs is None:
                accs = [{} for _ in bands]
            for l, (ss, mix) in enumerate(bands):
                band_batch_stats(pos_can_n, scale_mpc, nm, ss, mix, accs[l])
                bs = model.band_specs[l].region_sigma or model.cfg.sigma_ceil
                # contract v2: probe against FIXED predicted anchors (shuffling codes
                # THROUGH the perm-equivariant head is vacuous — pairs move together)
                ssp = (ss if out.pred_centers is None
                       else _dc_replace(ss, centers=out.pred_centers[l]))
                for k, v in usage_probe(model.decoder, ssp, pos_can_n, bs).items():
                    accs[l][k] = accs[l].get(k, 0.0) + v
            if fig_inputs is None:                               # first batch, sample 0 → figures
                fig_inputs = (pos_can_n[0].clone(),
                              [_slice_slotset(ss, 0) for ss, _ in bands],
                              [_slice_mix(mix, 0) for _, mix in bands])
            done += pos.shape[0]
        for l, acc in enumerate(accs):
            rows.append({"N": n, "band": l, **{k: round(v, 4) for k, v in finish_acc(acc).items()}})
        p0, ssl, mxl = fig_inputs
        fig_alignment(p0, ssl, mxl, n, run_tag).write_html(
            os.path.join(out_dir, f"alignment_N{n}.html"), include_plotlyjs=True)
        fig_write_read(p0, ssl, mxl, n, run_tag).write_html(
            os.path.join(out_dir, f"write_read_N{n}.html"), include_plotlyjs=True)

    with open(os.path.join(out_dir, "rmsd_table.json"), "w") as f:
        json.dump(rows, f, indent=1)
    _write_table_html(rows, os.path.join(out_dir, "rmsd_table.html"), run_tag)
    cols = list(rows[0].keys())
    print("  ".join(f"{c:>18s}" for c in cols))
    for r in rows:
        print("  ".join(f"{r[c]:>18}" for c in cols))
    print(f"[viz_alignment] wrote {out_dir}/ (alignment_N*.html, write_read_N*.html, rmsd_table.*)")


def _slice_slotset(ss, b):
    from .types import SlotSet
    return SlotSet(codes=ss.codes[b:b + 1], keep_mask=ss.keep_mask[b:b + 1],
                   attn=ss.attn[b:b + 1], level=ss.level, routing_slice=ss.routing_slice,
                   physical_slice=ss.physical_slice,
                   centers=None if ss.centers is None else ss.centers[b:b + 1])


def _slice_mix(mix, b):
    from .types import GaussianMixture
    return GaussianMixture(means=mix.means[b:b + 1], log_sigma=mix.log_sigma[b:b + 1],
                           weights=mix.weights[b:b + 1], chi_gate=mix.chi_gate[b:b + 1],
                           keep_mask=mix.keep_mask[b:b + 1],
                           prec_chol=None if mix.prec_chol is None else mix.prec_chol[b:b + 1])


def _write_table_html(rows, path, run_tag):
    import plotly.graph_objects as go
    cols = list(rows[0].keys())
    fig = go.Figure(go.Table(
        header=dict(values=cols, fill_color="#f0efec", font=dict(color=INK, size=12),
                    align="right"),
        cells=dict(values=[[r[c] for r in rows] for c in cols], fill_color=SURF,
                   font=dict(color=INK2, size=11), align="right", height=22)))
    _layout(fig, f"{run_tag} · alignment RMSD & latent-usage summary "
                 f"(rmsd_* in Mpc / normalized canonical units; drift/cos/agree per band)")
    fig.write_html(path, include_plotlyjs=True)


if __name__ == "__main__":
    main()
