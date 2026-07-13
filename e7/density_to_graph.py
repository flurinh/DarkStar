"""Deterministic density→graph decoding: read the decoded GMM field as a discrete graph.

No sampling anywhere. For a target cardinality N:
  1. evaluate ρ = Σ_bands (analytic mixture) on a FIXED lattice over the sample bbox;
  2. greedy max-density seeding with a suppression radius → exactly N seeds
     (deterministic NMS; suppression radius = 0.75 × the GT view's mean NN spacing);
  3. a fixed number of LLOYD steps (CPU/float64 accumulation for determinism): each point
     becomes the ρ-weighted CENTER OF MASS of its cell — quantizing the field's mass, not
     seeking its few modes. The dominant-read coloring uses the GMM responsibilities
     w_s·N(x; μ_s, Σ_s) — the "decoder nodes reading latents" weights.
Edges for BOTH the GT view and the decoded points via the data pipeline's FoF rule
(r_link = 1.5 × mean NN distance, knn_analysis convention) → two comparable graphs.

Metrics per N: symmetric Chamfer (canonical units + Mpc), degree-histogram L1,
edge-length-histogram L1. Figure: side-by-side 3D graphs, decoded nodes colored by
dominant latent read.

  python -m e7.density_to_graph --ckpt <ckpt> --bank data/bank_e7big.pt --n 64 512
"""
from __future__ import annotations
import argparse
import json
import os

import torch

from .anchor import compute_anchor
from .canonical_frame import canonical_frame, to_canonical
from .eval_checkpoint import load_model
from .train_e7 import _resolve
from .viz_alignment import PAL, INK, INK2, SURF, per_slot_density


@torch.no_grad()
def mixture_density(mixes, query):
    """Full decoded density Σ bands Σ slots at query [B,Q]."""
    tot = None
    for mix in mixes:
        d = per_slot_density(mix, query).sum(1)
        tot = d if tot is None else tot + d
    return tot


def graph_readout_mixtures(model, mixtures):
    """Mixtures that define the final field for density->graph readout.

    In views mode, bands are independent field views and the readout consumes their
    sum. In transport mode, ``model.decode_bands`` returns cumulative C_j mixtures,
    so C_last already contains the full field; summing all C_j double-counts the
    prefixes and makes the decoded graph look scale/mass inflated.
    """
    if getattr(model.cfg, "compose", "views") == "transport":
        return (mixtures[-1],)
    return tuple(mixtures)


@torch.no_grad()
def extract_points(mixes, n_out: int, bbox_lo, bbox_hi, grid: int = 40,
                   ms_steps: int = 12, suppress: float = 0.0):
    """Deterministic N-point readout of the mixture for ONE sample.
    mixes: per-band GaussianMixture sliced to B=1. Returns points [n_out,3] and
    dominant-read KERNEL ids [n_out] — flat index over bands concatenated band-0-first
    (band0 kernels 0..S0*K-1, then band1, ...); coloring maps it mod palette size."""
    dev = bbox_lo.device
    ax = [torch.linspace(float(bbox_lo[i]), float(bbox_hi[i]), grid, device=dev) for i in range(3)]
    G = torch.stack(torch.meshgrid(*ax, indexing="ij"), dim=-1).reshape(1, -1, 3)   # [1,g^3,3]
    rho = mixture_density(mixes, G)[0]                                              # [g^3]
    pts_grid = G[0]
    # greedy max-density with suppression (deterministic NMS) → n_out seeds.
    # Auto radius is MASS-AWARE: spacing from the volume carrying the top 50% of density
    # mass, not the bbox volume (a bbox rule explodes for shifted/scaled scenes or wide
    # coarse kernels and starves the NMS of seeds), floored at the lattice cell scale.
    if suppress <= 0:
        vol = float((bbox_hi - bbox_lo).prod())
        tot = float(rho.sum())
        if tot > 0:
            srt = rho.flatten().sort(descending=True).values
            k = int(torch.searchsorted(srt.cumsum(0), 0.5 * tot)) + 1
            v_eff = vol * k / rho.numel()
        else:
            v_eff = vol
        cell = float((bbox_hi - bbox_lo).mean()) / grid
        suppress = max(0.6 * (v_eff / max(n_out, 1)) ** (1.0 / 3.0), 1.5 * cell)
    order = torch.argsort(rho, descending=True)
    seeds, taken = [], torch.zeros_like(rho, dtype=torch.bool)
    for i in order.tolist():
        if taken[i]:
            continue
        seeds.append(i)
        if len(seeds) >= n_out:
            break
        taken |= (pts_grid - pts_grid[i]).norm(dim=-1) < suppress
    while len(seeds) < n_out:                        # pathological fallback: pad from order
        for i in order.tolist():
            if i not in seeds:
                seeds.append(i)
                if len(seeds) >= n_out:
                    break
    x = pts_grid[torch.as_tensor(seeds, device=dev)].clone()                         # [n_out,3]
    # LLOYD quantization of the density mass (NOT mean-shift: mode-seeking collapses
    # n_out ≫ #kernels points onto the few modes → clumped graph). Each point becomes the
    # ρ-weighted CENTER OF MASS of its nearest-point cell — a deterministic fixed-count
    # iteration that spreads points in proportion to the decoded mass.
    # Lloyd on CPU/float64: CUDA index_add_ float atomics are NONDETERMINISTIC — the whole
    # point of this tool is a reproducible readout, so the accumulation runs deterministically
    # (grid^3 x n cdist on CPU is ~100ms/iter at worst; the density eval above stays on GPU).
    pg64 = pts_grid.detach().to("cpu", torch.float64)
    w64 = rho.clamp_min(0).detach().to("cpu", torch.float64)
    x64 = x.detach().to("cpu", torch.float64)
    for _ in range(ms_steps):
        assign = torch.cdist(pg64, x64).argmin(-1)                                   # [g^3]
        num = torch.zeros(n_out, 3, dtype=torch.float64)
        den = torch.zeros(n_out, dtype=torch.float64)
        num.index_add_(0, assign, pg64 * w64.unsqueeze(-1))
        den.index_add_(0, assign, w64)
        moved = num / den.unsqueeze(-1).clamp_min(1e-12)
        x64 = torch.where(den.unsqueeze(-1) > 1e-12, moved, x64)                     # empty cells stay put
    # peak-weighted re-centering, ANALYTIC (verified fix, it9 audit): the old
    # rho^3 pass on the LATTICE destroyed sub-cell accuracy whenever kernels are
    # narrower than ~1 cell — cubing lattice weights kills the Gaussian-tail
    # interpolation and snaps points onto lattice nodes (measured rmsd == the
    # h/2 quantization floor; deg_hist_l1 doubled via 4 spurious FoF edges).
    # Instead: per final point, evaluate the ANALYTIC mixture on a 9^3
    # sub-lattice of half-width one cell centered on the point and take the
    # rho^3-weighted CoM — same peak-snap-against-smooth-background intent, on
    # the true density instead of the aliased lattice. Deterministic; the
    # allocation (assignment of points to blobs) stays frozen by construction
    # because each refinement is local to its own cell neighborhood.
    x = x64.to(dev, pts_grid.dtype)
    cell = (torch.as_tensor(
        [float(bbox_hi[i] - bbox_lo[i]) for i in range(3)],
        device=dev, dtype=pts_grid.dtype) / max(grid - 1, 1))
    off1 = torch.linspace(-1.0, 1.0, 9, device=dev, dtype=pts_grid.dtype)
    OFF = torch.stack(torch.meshgrid(off1, off1, off1, indexing="ij"),
                      dim=-1).reshape(-1, 3) * cell                          # [729,3]
    sub = x.unsqueeze(1) + OFF.unsqueeze(0)                                  # [n,729,3]
    rs = mixture_density(mixes, sub.reshape(1, -1, 3))[0].reshape(n_out, -1) # [n,729]
    w3 = (rs.to(torch.float64) ** 3)
    den = w3.sum(-1, keepdim=True)
    ref = (w3.unsqueeze(-1) * sub.to(torch.float64)).sum(1) / den.clamp_min(1e-30)
    x = torch.where(den > 1e-30, ref, x.to(torch.float64)).to(dev, pts_grid.dtype)
    # dominant latent read per final point (responsibility argmax over all kernels)
    means, prec, wts = [], [], []
    for mix in mixes:
        S, K = mix.means.shape[1], mix.means.shape[2]
        means.append(mix.means[0].reshape(S * K, 3))
        if mix.prec_chol is not None:
            L = mix.prec_chol[0].reshape(S * K, 3, 3)
            prec.append(L @ L.transpose(-1, -2))
        else:
            s2 = (2.0 * mix.log_sigma[0].reshape(S * K)).exp().clamp_min(1e-8)
            prec.append(torch.eye(3, device=dev).unsqueeze(0) / s2.reshape(-1, 1, 1))
        wts.append((mix.weights[0] * mix.keep_mask[0].unsqueeze(-1).to(mix.weights.dtype))
                   .reshape(S * K))
    MU, PR, W = torch.cat(means), torch.cat(prec), torch.cat(wts)
    d = x.unsqueeze(1) - MU.unsqueeze(0)
    quad = torch.einsum("nmi,mij,nmj->nm", d, PR, d)
    r = W.unsqueeze(0) * torch.exp(-0.5 * quad)
    dom = r.argmax(-1)                                                               # [n] kernel index
    return x, dom


@torch.no_grad()
def kernel_extents(mixes, pad: float = 3.0):
    """GT-free bbox from pure latents: mass-weighted center ± pad × mass-weighted RMS
    extent (kernel spread ⊕ kernel width). RMS, not min/max: a single wide coarse-band
    kernel would otherwise inflate the box, and its background mass across the inflated
    volume siphons quantizer points away from the structure (measured on real models)."""
    mus, sig2s, ws = [], [], []
    for mix in mixes:
        S, K = mix.means.shape[1], mix.means.shape[2]
        mu = mix.means[0].reshape(S * K, 3)
        w = (mix.weights[0] * mix.keep_mask[0].unsqueeze(-1).to(mix.weights.dtype)).reshape(S * K)
        if mix.prec_chol is not None:
            L = mix.prec_chol[0].reshape(S * K, 3, 3)
            cov_eig = torch.linalg.eigvalsh(L @ L.transpose(-1, -2)).clamp_min(1e-12)
            sig2 = 1.0 / cov_eig.min(-1).values              # largest variance per kernel
        else:
            sig2 = (2.0 * mix.log_sigma[0].reshape(S * K)).exp()
        mus.append(mu); sig2s.append(sig2.unsqueeze(-1).expand_as(mu)); ws.append(w)
    mu = torch.cat(mus); sig2 = torch.cat(sig2s); w = torch.cat(ws).clamp_min(0)
    wn = (w / w.sum().clamp_min(1e-12)).unsqueeze(-1)
    c = (wn * mu).sum(0)
    spread = ((wn * ((mu - c) ** 2 + sig2)).sum(0)).sqrt()
    return c - pad * spread, c + pad * spread


@torch.no_grad()
def fit_structure(mixes, n_out: int, grid: int = 48, ms_steps: int = 12,
                  bbox=None, suppress: float = 0.0):
    """Public it4 API: exactly n_out galaxy positions from the decoded mixture alone.
    bbox=None → kernel-derived extents (GT-FREE: the whole readout then consumes nothing
    but latents). Deterministic end to end."""
    if bbox is None:
        lo, hi = kernel_extents(mixes)
    else:
        lo, hi = bbox
    return extract_points(mixes, n_out, lo, hi, grid=grid, ms_steps=ms_steps,
                          suppress=suppress)


@torch.no_grad()
def match_points(gt: torch.Tensor, dec: torch.Tensor):
    """Mutual-nearest-neighbor 1:1 matching (no Hungarian). Returns (pairs [M,2],
    match_frac, rmsd_matched) — exact bijection metrics when the fit is tight."""
    D = torch.cdist(gt, dec)
    g2d = D.argmin(1)                                        # for each gt, nearest dec
    d2g = D.argmin(0)                                        # for each dec, nearest gt
    gi = torch.arange(gt.shape[0], device=gt.device)
    mutual = d2g[g2d] == gi
    pairs = torch.stack([gi[mutual], g2d[mutual]], -1)
    if pairs.shape[0] == 0:
        return pairs, 0.0, float("inf")
    rmsd = float(((gt[pairs[:, 0]] - dec[pairs[:, 1]]) ** 2).sum(-1).mean().sqrt())
    return pairs, float(pairs.shape[0]) / gt.shape[0], rmsd


def fof_edges(pts: torch.Tensor, r_link: float = 0.0):
    """FoF linking (knn_analysis convention): r_link = 1.5 × mean NN unless given."""
    D = torch.cdist(pts, pts) + torch.eye(pts.shape[0], device=pts.device) * 1e9
    if r_link <= 0:
        r_link = 1.5 * float(D.min(-1).values.mean())
    src, dst = torch.where((D < r_link).triu(1))
    return torch.stack([src, dst], -1), r_link, D


def _components(n: int, edges: torch.Tensor) -> torch.Tensor:
    lab = torch.arange(n)
    adj = [[] for _ in range(n)]
    for a, b in edges.cpu().tolist():
        adj[a].append(b); adj[b].append(a)
    seen = [False] * n
    for s in range(n):
        if seen[s]:
            continue
        stack, seen[s] = [s], True
        while stack:
            v = stack.pop()
            lab[v] = s
            for u in adj[v]:
                if not seen[u]:
                    seen[u] = True; stack.append(u)
    return lab


def bridge_edges(pts: torch.Tensor, edges: torch.Tensor):
    """Connect components by repeatedly adding the shortest inter-component link —
    mirrors the pipeline's bridging so the decoded graph, like the GT web, is CONNECTED."""
    n = pts.shape[0]
    D = torch.cdist(pts, pts)
    added = []
    while True:
        lab = _components(n, edges if not added else
                          torch.cat([edges, torch.tensor(added, device=edges.device)]))
        uniq = lab.unique()
        if len(uniq) <= 1:
            break
        mask = (lab.unsqueeze(0) == lab.unsqueeze(1))
        Dx = D.masked_fill(mask.to(D.device), 1e9)
        i = int(Dx.argmin())
        a, b = i // n, i % n
        added.append([min(a, b), max(a, b)])
    n_comp_pre = len(_components(n, edges).unique())
    if added:
        edges = torch.cat([edges, torch.tensor(added, device=edges.device)])
    return edges, n_comp_pre


def graph_metrics(gt: torch.Tensor, dec: torch.Tensor, gt_edges: torch.Tensor) -> dict:
    """gt_edges = TRUE induced edges from the pipeline (connected by construction);
    decoded edges = FoF(1.5×mean NN of decoded pts) + shortest-link bridging."""
    Dg = torch.cdist(gt.unsqueeze(0), dec.unsqueeze(0))[0]
    chamfer = float(Dg.min(1).values.mean() + Dg.min(0).values.mean()) / 2.0
    DG = torch.cdist(gt, gt)
    ed, rl_d, DD = fof_edges(dec)
    ed, n_comp_pre = bridge_edges(dec, ed)
    eg = gt_edges.to(gt.device)
    len_max = float(DG[eg[:, 0], eg[:, 1]].max()) * 1.2 if eg.shape[0] else 1.0
    def deg_hist(E, n):
        deg = torch.bincount(E.flatten(), minlength=n).float()
        h = torch.bincount(deg.long().clamp(max=15), minlength=16).float()
        return h / h.sum().clamp_min(1)
    def len_hist(E, D):
        if E.shape[0] == 0:
            return torch.zeros(16, device=D.device)
        ln = D[E[:, 0], E[:, 1]]
        h = torch.histc(ln, bins=16, min=0.0, max=len_max)
        return h / h.sum().clamp_min(1)
    n = gt.shape[0]
    _, match_frac, rmsd_matched = match_points(gt, dec)
    return {"chamfer_u": chamfer, "r_link_dec_u": rl_d,
            "match_frac": match_frac, "rmsd_matched_u": rmsd_matched,
            "edges_gt": int(eg.shape[0]), "edges_dec": int(ed.shape[0]),
            "n_comp_dec_prebridge": n_comp_pre,
            "deg_hist_l1": float((deg_hist(eg, n) - deg_hist(ed, n)).abs().sum()),
            "len_hist_l1": float((len_hist(eg, DG) - len_hist(ed, DD)).abs().sum()),
            "_edges": (eg, ed)}


def _graph_trace(go, pts, edges, color, name):
    xs, ys, zs = [], [], []
    P = pts.cpu().numpy()
    for e in edges.cpu().numpy():
        xs += [P[e[0], 0], P[e[1], 0], None]
        ys += [P[e[0], 1], P[e[1], 1], None]
        zs += [P[e[0], 2], P[e[1], 2], None]
    return go.Scatter3d(x=xs, y=ys, z=zs, mode="lines", line=dict(color=color, width=1.5),
                        opacity=0.5, name=name, hoverinfo="skip")


def main(argv=None):
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--bank", default="data/bank_e7big.pt")
    ap.add_argument("--n", type=int, nargs="+", default=[64])
    ap.add_argument("--samples", type=int, default=16)           # views to average metrics over
    ap.add_argument("--grid", type=int, default=40)
    ap.add_argument("--ms-steps", type=int, default=12)
    ap.add_argument("--gt-free", action="store_true")        # bbox + seed spacing from the
                                                             # KERNELS only (pure-latent readout)
    ap.add_argument("--out", default=None)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args(argv)
    dev = torch.device(a.device)
    model, cfg, ck = load_model(a.ckpt, dev)
    d = torch.load(_resolve(a.bank), weights_only=False)
    # TRUE induced GT edges: in-bank (new exports) or sidecar (replayed); refuse the FoF
    # re-derivation for GT — it strands nodes and misrepresents the connected web.
    gt_edges = d.get("edges")
    if gt_edges is None:
        sc = _resolve(a.bank).replace(".pt", "_edges.pt")
        if os.path.exists(sc):
            gt_edges = torch.load(sc, weights_only=False)["edges"]
    if gt_edges is None:
        raise SystemExit("[density_to_graph] no induced GT edges (bank['edges'] or "
                         "<bank>_edges.pt sidecar) — refusing FoF-derived GT")
    out_dir = a.out or os.path.join(os.path.dirname(os.path.dirname(a.ckpt)), "graph_decode")
    os.makedirs(out_dir, exist_ok=True)

    from .viz_alignment import _slice_mix
    all_rows = []
    for n in a.n:
        P = d["bank"][n][: a.samples].to(dev)
        nm = torch.ones(P.shape[0], n, dtype=torch.bool, device=dev)
        anchor = compute_anchor(P, nm)
        frame = canonical_frame(P, anchor)
        phys = getattr(model.cfg, "physical_frame", False)
        denom = (model.cfg.frame_scale if phys
                 else anchor.scale.reshape(-1, 1, 1).clamp_min(1e-8))
        pc = to_canonical(P, frame, anchor) / denom
        out = model(P, nm, anchor=anchor, frame=frame, query=pc)
        if any(m is None for m in out.dec.mixtures):
            raise SystemExit("[density_to_graph] field primitive unsupported (no analytic mixture)")
        agg, fig_dat = {}, None
        for b in range(P.shape[0]):
            readout_mixtures = graph_readout_mixtures(model, out.dec.mixtures)
            mixes = [_slice_mix(m, b) for m in readout_mixtures]
            if a.gt_free:
                x, dom = fit_structure(mixes, n, grid=a.grid, ms_steps=a.ms_steps)
            else:
                lo = pc[b].amin(0) - 0.15
                hi = pc[b].amax(0) + 0.15
                Dgt = torch.cdist(pc[b], pc[b]) + torch.eye(n, device=dev) * 1e9
                nn_gt = float(Dgt.min(-1).values.mean())            # GT NN scale sets the NMS radius
                x, dom = extract_points(mixes, n, lo, hi, grid=a.grid, ms_steps=a.ms_steps,
                                        suppress=0.75 * nn_gt)
            met = graph_metrics(pc[b], x, gt_edges[n][b])
            eg, ed = met.pop("_edges")
            met["chamfer_mpc"] = met["chamfer_u"] * (float(model.cfg.frame_scale) if phys
                                                     else float(anchor.scale[b]))
            for k, v in met.items():
                if isinstance(v, (int, float)):
                    agg[k] = agg.get(k, 0.0) + v / P.shape[0]
            if fig_dat is None:
                fig_dat = (pc[b], x, dom, eg, ed, met)
        row = {"n": n, **{k: round(v, 4) for k, v in agg.items()}}
        all_rows.append(row)
        print(json.dumps(row))
        # figure: GT graph vs decoded graph (sample 0)
        gt, x, dom, eg, ed, met = fig_dat
        fig = make_subplots(rows=1, cols=2, specs=[[{"type": "scene"}] * 2],
                            subplot_titles=[f"GT graph (N={n}, {eg.shape[0]} edges)",
                                            f"DECODED graph ({ed.shape[0]} edges, Chamfer="
                                            f"{met['chamfer_u']:.3f}u / {met['chamfer_mpc']:.2f} Mpc) "
                                            f"· grid+NMS+Lloyd"])
        fig.add_trace(_graph_trace(go, gt, eg, INK2, "gt edges"), 1, 1)
        g = gt.cpu().numpy()
        fig.add_trace(go.Scatter3d(x=g[:, 0], y=g[:, 1], z=g[:, 2], mode="markers",
                                   marker=dict(size=3.4, color=INK2), name="gt nodes"), 1, 1)
        fig.add_trace(_graph_trace(go, x, ed, PAL[0], "dec edges"), 1, 2)
        xn = x.cpu().numpy()
        cols = [PAL[int(s) % len(PAL)] for s in dom.cpu()]
        fig.add_trace(go.Scatter3d(x=xn[:, 0], y=xn[:, 1], z=xn[:, 2], mode="markers",
                                   marker=dict(size=3.4, color=cols),
                                   text=[f"read kernel {int(s)}" for s in dom.cpu()],
                                   hoverinfo="text", name="decoded (color = dominant latent read)"), 1, 2)
        fig.update_scenes(aspectmode="data", xaxis=dict(visible=False),
                          yaxis=dict(visible=False), zaxis=dict(visible=False))
        fig.update_layout(title=f"density→graph decode · N={n} · deterministic (grid+NMS+mean-shift)",
                          paper_bgcolor=SURF, height=620, width=1280,
                          font=dict(color=INK2, size=11))
        fig.write_html(os.path.join(out_dir, f"graph_N{n}.html"), include_plotlyjs=True)
    with open(os.path.join(out_dir, "graph_metrics.json"), "w") as f:
        json.dump(all_rows, f, indent=1)
    print(f"[density_to_graph] wrote {out_dir}/")


if __name__ == "__main__":
    main()
