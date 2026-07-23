"""Codex round-6 Q2 retrieval probe — read-side artifact vs identity-information loss.

it13_full20k halved same-galaxy retrieval vs it12 (6.6% vs 11.5% top-1 @N=512,
eval_retrieval_galaxy pooled cosine) while decoder code-use ROSE. This probe
decides whether the drop is a READ-side artifact of naive pooling or genuine
identity-information loss, following the codex round-6 §4 spec exactly:

  1. reproduce the legacy pooled-cosine numbers on both ckpts (sanity anchor);
  2. extract pre-decoder slot codes per band; align slots identity-blind via
     anchor-based Hungarian matching (slot CENTERS only, never codes) to a
     fixed per-band template fit on training galaxies; zero-mask inactive
     slots; standardize per-dim on training data only; run an anchor/mask-only
     control for alignment leakage;
  3. fit the SAME rank-64 regularized linear metric projection per checkpoint
     on supervised contrastive pairs (within = same-galaxy cross-view pair
     diffs, between = galaxy-mean scatter), selecting ONLY the ridge
     coefficient on a common grid (validation top-1);
  4. identity-disjoint cross-validation: metric trained on one galaxy set,
     gallery/query retrieval on UNSEEN galaxies (3 disjoint eval folds);
  5. report top-1 + MRR with paired galaxy-level bootstrap + label-shuffle
     null; margin: it13 learned-probe top-1 non-inferior to it12 within 20%
     relative;
  6. ONLY IF the linear gap persists (verdict loss/mixed), one small identical
     DeepSets pooler per ckpt (same arch/budget/seeds).

Verdict semantics (deficit d = 1 - top1_it13/top1_it12, bootstrap CI [lo,hi]):
  artifact  hi < margin  (non-inferior; also report raw-pooling-gap recovery)
  loss      lo > margin  (linear-accessible identity loss)
  mixed     CI crosses the margin

  python -m e7.eval_retrieval_probe --ckpt12 <it12.pt> --ckpt13 <it13.pt> \
      --bank /abs/path/bank_galaxy10k.pt --n 512 [--out results.json]
"""
from __future__ import annotations
import argparse
import json

import numpy as np
import torch
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment

PROBE_SEMANTICS = "retrieval-probe-v1"     # version tag: spec = codex round-6 §4


# ═══════════════════════ pure math (CPU-safe, unit-tested) ═══════════════════════

def kmeans_template(pts: torch.Tensor, k: int, seed: int, iters: int = 50) -> torch.Tensor:
    """Deterministic k-means (k-means++ init from a seeded generator) → [k,3] template.

    Identity-blind: consumes only slot centers pooled over TRAINING galaxies.
    Empty clusters are reseeded to the point farthest from its assigned center."""
    pts = pts.to(torch.float32)
    g = torch.Generator().manual_seed(seed)
    M = pts.shape[0]
    assert M >= k, f"need >= {k} points for a {k}-slot template, got {M}"
    # k-means++ seeding
    idx = torch.randint(M, (1,), generator=g)
    C = pts[idx]
    for _ in range(k - 1):
        d2 = torch.cdist(pts, C).pow(2).min(dim=1).values
        p = (d2 / d2.sum().clamp_min(1e-12)).clamp_min(0)
        idx = torch.multinomial(p, 1, generator=g)
        C = torch.cat([C, pts[idx]])
    for _ in range(iters):
        assign = torch.cdist(pts, C).argmin(dim=1)
        newC = torch.zeros_like(C)
        cnt = torch.zeros(k)
        newC.index_add_(0, assign, pts)
        cnt.index_add_(0, assign, torch.ones(M))
        far = torch.cdist(pts, C).min(dim=1).values.argsort(descending=True)
        fi = 0
        for j in range(k):
            if cnt[j] == 0:
                newC[j] = pts[far[fi]]
                fi += 1
            else:
                newC[j] /= cnt[j]
        if torch.allclose(newC, C, atol=1e-7):
            C = newC
            break
        C = newC
    return C


def align_to_template(codes: torch.Tensor, centers: torch.Tensor, live: torch.Tensor,
                      template: torch.Tensor) -> tuple:
    """Hungarian-align ONE view's slots to a fixed template — identity-blind
    (cost uses slot CENTERS only, never codes).

    codes [S,D], centers [S,3], live [S] bool, template [K,3] →
      aligned [K,D]  matched slot's code at its template position, zeros elsewhere
      anchor  [K,4]  (matched flag, center xyz) — the leakage-control feature
    """
    K = template.shape[0]
    D = codes.shape[1]
    aligned = torch.zeros(K, D, dtype=codes.dtype)
    anchor = torch.zeros(K, 4, dtype=torch.float32)
    li = torch.nonzero(live, as_tuple=False).squeeze(-1)
    if li.numel() == 0:
        return aligned, anchor
    cost = torch.cdist(centers[li].to(torch.float32), template.to(torch.float32)).pow(2)
    r, c = linear_sum_assignment(cost.numpy())
    r = torch.from_numpy(r).long()
    c = torch.from_numpy(c).long()
    aligned[c] = codes[li[r]]
    anchor[c, 0] = 1.0
    anchor[c, 1:] = centers[li[r]].to(torch.float32)
    return aligned, anchor


def make_folds(n_usable: int, n_folds: int, eval_size: int, val_size: int,
               train_size: int, seed: int) -> list:
    """Deterministic identity-disjoint folds over usable-pair indices.

    Layout on a seeded permutation: [eval_0 … eval_{F-1} | val_0 … val_{F-1} | pool].
    Per fold: train = a train_size window into the pool (windows spread across the
    pool; they may overlap ACROSS folds — CV only requires eval ⟂ train/val within
    a fold and eval folds pairwise disjoint). Returns [(train, val, eval), …]."""
    need = n_folds * (eval_size + val_size) + train_size
    assert n_usable >= need, f"need {need} usable galaxies, have {n_usable}"
    g = torch.Generator().manual_seed(seed)
    perm = torch.randperm(n_usable, generator=g)
    folds = []
    pool = perm[n_folds * (eval_size + val_size):]
    span = len(pool) - train_size
    for f in range(n_folds):
        ev = perm[f * eval_size:(f + 1) * eval_size]
        va = perm[n_folds * eval_size + f * val_size:
                  n_folds * eval_size + (f + 1) * val_size]
        off = 0 if n_folds == 1 else (f * span) // (n_folds - 1)
        tr = pool[off:off + train_size]
        folds.append((tr, va, ev))
    return folds


def fit_standardizer(X: torch.Tensor) -> tuple:
    """Per-dim mean/std on TRAINING data only (std clamped for dead dims)."""
    mu = X.mean(0)
    sd = X.std(0, unbiased=False).clamp_min(1e-6)
    return mu, sd


def fit_pca(X: torch.Tensor, dim: int) -> torch.Tensor:
    """PCA components [D, dim] via economy SVD on (already standardized) train data.
    dim >= D → identity (control features are lower-dimensional than pca_dim)."""
    D = X.shape[1]
    if dim >= D:
        return torch.eye(D, dtype=X.dtype, device=X.device)
    Xc = X - X.mean(0)
    _, _, Vh = torch.linalg.svd(Xc, full_matrices=False)
    return Vh[:dim].T.contiguous()


def fit_metric(Z: torch.Tensor, gal: torch.Tensor, lam: float, rank: int) -> torch.Tensor:
    """Rank-`rank` regularized linear metric from supervised contrastive pairs.

    Within-scatter Sw = deviation of each view from its galaxy mean (== half the
    positive-pair difference scatter for 2 views/galaxy); between-scatter Sb =
    galaxy-mean scatter. W = top-`rank` generalized eigenvectors of
    (Sw + lam·tr(Sw)/r·I)^{-1} Sb. Only `lam` is selectable (common grid)."""
    uniq, inv = torch.unique(gal, return_inverse=True)
    G, r = len(uniq), Z.shape[1]
    M = torch.zeros(G, r, dtype=Z.dtype, device=Z.device).index_add_(0, inv, Z)
    cnt = torch.zeros(G, dtype=Z.dtype, device=Z.device).index_add_(
        0, inv, torch.ones(len(Z), dtype=Z.dtype, device=Z.device))
    M = M / cnt.unsqueeze(1)
    mu = M.mean(0)
    Sb = (M - mu).T @ (M - mu) / max(G - 1, 1)
    Dv = Z - M[inv]
    Sw = Dv.T @ Dv / max(len(Z) - G, 1)
    lam_eff = lam * float(Sw.diagonal().mean().clamp_min(1e-12))
    L = torch.linalg.cholesky(Sw + lam_eff * torch.eye(r, dtype=Z.dtype, device=Z.device))
    Li = torch.linalg.solve_triangular(L, torch.eye(r, dtype=Z.dtype, device=Z.device),
                                       upper=False)
    B = Li @ Sb @ Li.T
    evals, U = torch.linalg.eigh((B + B.T) / 2)
    W = Li.T @ U[:, -min(rank, r):]
    return W.flip(1)                                   # descending eigenvalue order


def embed(Z: torch.Tensor, W: torch.Tensor) -> torch.Tensor:
    return F.normalize(Z @ W, dim=-1)


def retrieval_stats(q: torch.Tensor, g: torch.Tensor) -> dict:
    """Query view-0 vs gallery view-1 (paired by index). Per-galaxy top-1
    indicator + reciprocal rank (forward), plus reverse top-1."""
    sim = q @ g.T
    G = sim.shape[0]
    gi = torch.arange(G, device=sim.device)
    top1 = (sim.argmax(1) == gi).to(torch.float32)
    rank = (sim > sim[gi, gi].unsqueeze(1)).sum(1) + 1
    rr = 1.0 / rank.to(torch.float32)
    top1_rev = (sim.argmax(0) == gi).to(torch.float32)
    return {"top1_ind": top1.cpu(), "rr": rr.cpu(), "top1_rev_ind": top1_rev.cpu(),
            "sim_argmax": sim.argmax(1).cpu()}


def paired_bootstrap(ind_a: torch.Tensor, ind_b: torch.Tensor, fold_id: torch.Tensor,
                     n_boot: int, seed: int) -> dict:
    """Galaxy-level PAIRED bootstrap, stratified by fold. Returns point estimates,
    95% percentile CIs, and the CI of the relative deficit d = 1 - mean_b/mean_a."""
    g = torch.Generator().manual_seed(seed)
    idxs = []
    for f in fold_id.unique(sorted=True):
        fi = torch.nonzero(fold_id == f, as_tuple=False).squeeze(-1)
        idxs.append(fi[torch.randint(len(fi), (n_boot, len(fi)), generator=g)])
    idx = torch.cat(idxs, dim=1)                       # [n_boot, G]
    ta = ind_a[idx].mean(1)
    tb = ind_b[idx].mean(1)
    d = 1.0 - tb / ta.clamp_min(1e-9)
    q = torch.tensor([0.025, 0.975])
    out = {"a_mean": float(ind_a.mean()), "b_mean": float(ind_b.mean()),
           "a_ci": [float(x) for x in torch.quantile(ta, q)],
           "b_ci": [float(x) for x in torch.quantile(tb, q)],
           "deficit": float(1.0 - ind_b.mean() / max(float(ind_a.mean()), 1e-9)),
           "deficit_ci": [float(x) for x in torch.quantile(d, q)]}
    return out


def verdict_from_ci(lo: float, hi: float, margin: float = 0.20) -> str:
    """Codex round-6 margin arithmetic on the relative-deficit CI [lo, hi]."""
    if hi < margin:
        return "artifact"
    if lo > margin:
        return "loss"
    return "mixed"


def shuffle_null(argmax_idx: torch.Tensor, n_gallery: int, n_perm: int, seed: int) -> dict:
    """Label-shuffle null: permute the query→gallery correspondence and rescore
    top-1. Analytic expectation is 1/G; this certifies the scoring path."""
    g = torch.Generator().manual_seed(seed)
    hits = []
    for _ in range(n_perm):
        perm = torch.randperm(n_gallery, generator=g)
        hits.append(float((argmax_idx == perm[:len(argmax_idx)]).to(torch.float32).mean()))
    h = torch.tensor(hits)
    return {"null_top1_mean": float(h.mean()), "null_top1_max": float(h.max()),
            "chance": 1.0 / n_gallery}


# ═══════════════════════ GPU feature extraction ═══════════════════════

@torch.no_grad()
def extract_slots(model, P: torch.Tensor, batch: int) -> list:
    """Encode views (decode=False) → per band dict of codes [V,S,D] (fp16, cpu),
    centers [V,S,3], live [V,S]."""
    per_band = None
    for i in range(0, P.shape[0], batch):
        pos = P[i:i + batch]
        nm = torch.ones(pos.shape[0], pos.shape[1], dtype=torch.bool, device=pos.device)
        out = model(pos, nm, decode=False)
        if per_band is None:
            per_band = [{"codes": [], "centers": [], "live": []} for _ in out.slots.levels]
        for b, ss in enumerate(out.slots.levels):
            per_band[b]["codes"].append(ss.codes.to(torch.float16).cpu())
            per_band[b]["centers"].append(ss.centers.to(torch.float32).cpu())
            per_band[b]["live"].append(ss.keep_mask.cpu())
    return [{k: torch.cat(v) for k, v in d.items()} for d in per_band]


def build_aligned(bands: list, templates: list) -> tuple:
    """Align every view to the fixed templates. → X [V, Σ K_b·D] fp16 (codes only,
    zero-masked), A [V, Σ K_b·4] fp32 (anchor/mask-only control)."""
    V = bands[0]["codes"].shape[0]
    Xs, As = [], []
    for v in range(V):
        xrow, arow = [], []
        for b, T in zip(bands, templates):
            al, an = align_to_template(b["codes"][v], b["centers"][v], b["live"][v], T)
            xrow.append(al.reshape(-1))
            arow.append(an.reshape(-1))
        Xs.append(torch.cat(xrow))
        As.append(torch.cat(arow))
    return torch.stack(Xs), torch.stack(As)


@torch.no_grad()
def pooled_embed_from_slots(bands: list, view_idx: torch.Tensor) -> torch.Tensor:
    """Legacy 'mean' pooling recomputed from extracted slots (per-fold raw-pooling
    anchor on the SAME galaxies the probe scores)."""
    zs = []
    for b in bands:
        keep = b["live"][view_idx].to(torch.float32).unsqueeze(-1)
        denom = keep.sum(1).clamp_min(1.0)
        mu = (b["codes"][view_idx].to(torch.float32) * keep).sum(1) / denom
        zs.append(F.normalize(mu, dim=-1))
    return F.normalize(torch.cat(zs, dim=-1), dim=-1)


# ═══════════════════════ optional DeepSets pooler (step 6) ═══════════════════════

class DeepSetsPooler(torch.nn.Module):
    """Small permutation-invariant readout: shared per-slot MLP → masked mean per
    band → concat → linear head, L2-normalized. Identical arch/budget/seed per ckpt."""

    def __init__(self, code_dim: int, n_bands: int, hidden: int = 256, out: int = 128):
        super().__init__()
        self.phi = torch.nn.Sequential(
            torch.nn.Linear(code_dim + n_bands, hidden), torch.nn.ReLU(),
            torch.nn.Linear(hidden, hidden), torch.nn.ReLU())
        self.rho = torch.nn.Linear(hidden * n_bands, out)

    def forward(self, slots: list) -> torch.Tensor:
        # slots: per band (codes [B,S,Dc+n_bands], live [B,S])
        pooled = []
        for codes, live in slots:
            h = self.phi(codes)
            keep = live.to(h.dtype).unsqueeze(-1)
            pooled.append((h * keep).sum(1) / keep.sum(1).clamp_min(1.0))
        return F.normalize(self.rho(torch.cat(pooled, dim=-1)), dim=-1)


def _ds_batch(bands, mu_sd, view_idx, dev):
    n_bands = len(bands)
    out = []
    for b, (mu, sd) in enumerate(zip(*mu_sd)):
        codes = bands[b]["codes"][view_idx].to(dev, torch.float32)
        codes = (codes - mu.to(dev)) / sd.to(dev)
        live = bands[b]["live"][view_idx].to(dev)
        codes = codes * live.unsqueeze(-1).to(codes.dtype)
        oh = torch.zeros(*codes.shape[:2], n_bands, device=dev)
        oh[..., b] = 1.0
        out.append((torch.cat([codes, oh], dim=-1), live))
    return out


def fit_deepsets(bands, tr, va, seed: int, dev, steps: int = 1500, bs: int = 192,
                 lr: float = 1e-3, tau: float = 0.1) -> tuple:
    """Train one small DeepSets pooler with InfoNCE on TRAIN galaxies; snapshot by
    val top-1 every 250 steps (identical budget/protocol per checkpoint)."""
    torch.manual_seed(seed)
    n_bands = len(bands)
    D = bands[0]["codes"].shape[2]
    # per-band per-dim standardizer on train views only (slot axis flattened, live only)
    mus, sds = [], []
    tr_views = torch.cat([tr * 2, tr * 2 + 1])
    for b in bands:
        c = b["codes"][tr_views].to(torch.float32)
        m = b["live"][tr_views]
        flat = c[m]
        mu = flat.mean(0) if len(flat) else torch.zeros(D)
        sd = flat.std(0).clamp_min(1e-6) if len(flat) > 1 else torch.ones(D)
        mus.append(mu)
        sds.append(sd)
    net = DeepSetsPooler(D, n_bands).to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=1e-4)
    g = torch.Generator().manual_seed(seed)
    best = (-1.0, None)
    for step in range(1, steps + 1):
        gi = tr[torch.randint(len(tr), (bs,), generator=g)]
        z0 = net(_ds_batch(bands, (mus, sds), gi * 2, dev))
        z1 = net(_ds_batch(bands, (mus, sds), gi * 2 + 1, dev))
        logits = z0 @ z1.T / tau
        lab = torch.arange(bs, device=dev)
        loss = 0.5 * (F.cross_entropy(logits, lab) + F.cross_entropy(logits.T, lab))
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % 250 == 0:
            net.eval()
            with torch.no_grad():
                q = net(_ds_batch(bands, (mus, sds), va * 2, dev))
                ga = net(_ds_batch(bands, (mus, sds), va * 2 + 1, dev))
                t1 = float(retrieval_stats(q, ga)["top1_ind"].mean())
            net.train()
            if t1 > best[0]:
                best = (t1, {k: v.detach().clone() for k, v in net.state_dict().items()})
    net.load_state_dict(best[1])
    net.eval()
    return net, (mus, sds), best[0]


# ═══════════════════════ main ═══════════════════════

def main(argv=None):
    from .eval_checkpoint import load_model
    from .eval_retrieval import encode_bank
    from .train_e7 import _resolve

    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt12", required=True, help="it12 checkpoint (reference)")
    ap.add_argument("--ckpt13", required=True, help="it13 checkpoint (candidate)")
    ap.add_argument("--bank", default="data/bank_galaxy10k.pt")
    ap.add_argument("--n", type=int, default=512)
    ap.add_argument("--folds", type=int, default=3)
    ap.add_argument("--eval-size", type=int, default=512)
    ap.add_argument("--val-size", type=int, default=512)
    ap.add_argument("--train-size", type=int, default=3000)
    ap.add_argument("--template-galaxies", type=int, default=1000)
    ap.add_argument("--pca-dim", type=int, default=1024)
    ap.add_argument("--rank", type=int, default=64)
    ap.add_argument("--lam-grid", type=float, nargs="+",
                    default=[3e-3, 1e-2, 3e-2, 1e-1, 3e-1, 1.0, 3.0, 10.0, 30.0])
    ap.add_argument("--margin", type=float, default=0.20)
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--perms", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ppb", type=int, default=16384)
    ap.add_argument("--nonlinear", default="auto", choices=["auto", "on", "off"])
    ap.add_argument("--ds-seeds", type=int, nargs="+", default=[0, 1])
    ap.add_argument("--out", default=None, help="write full results JSON here")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args(argv)
    dev = torch.device(a.device)
    res = {"semantics": PROBE_SEMANTICS, "n": a.n, "margin": a.margin, "args": vars(a)}

    d = torch.load(_resolve(a.bank), weights_only=False)
    assert "views" in d, "probe needs the galaxy volume-view bank"
    groups = [g for g in d["views"][a.n]
              if len(g) >= 2 and g[0]["pos"].shape[0] == a.n
              and g[1]["pos"].shape[0] == a.n]
    print(f"[probe] N={a.n}: {len(groups)} usable galaxy pairs")
    bs = max(1, min(256, a.ppb // a.n))

    # ── step 1: legacy pooled-cosine sanity anchor (first eval-size pairs, legacy path)
    ckpts = {"it12": a.ckpt12, "it13": a.ckpt13}
    legacy = {}
    models = {}
    for name, path in ckpts.items():
        model, cfg, ck = load_model(path, dev)
        models[name] = model
        P0 = torch.stack([g[0]["pos"] for g in groups[:a.eval_size]]).to(dev)
        P1 = torch.stack([g[1]["pos"] for g in groups[:a.eval_size]]).to(dev)
        row = {}
        for pool in ("mean", "meanstd"):
            z0 = encode_bank(model, P0, bs, pool)
            z1 = encode_bank(model, P1, bs, pool)
            sim = z0 @ z1.T
            gi = torch.arange(len(P0), device=dev)
            row[pool] = float((sim.argmax(1) == gi).to(torch.float32).mean())
        legacy[name] = row
        print(json.dumps({"stage": "legacy", "ckpt": name, "step": ck.get("step"), **row}))
    res["legacy"] = legacy

    # ── splits (shared across checkpoints — paired comparison on identical galaxies)
    folds = make_folds(len(groups), a.folds, a.eval_size, a.val_size,
                       a.train_size, a.seed)
    res["fold_meta"] = {"n_usable": len(groups), "n_folds": a.folds,
                        "sizes": {"train": a.train_size, "val": a.val_size,
                                  "eval": a.eval_size}, "seed": a.seed}
    used = torch.unique(torch.cat([torch.cat(f) for f in folds]))
    # view layout: galaxy i → rows (2i, 2i+1) in the extracted feature tensors
    gidx_of = {int(g): i for i, g in enumerate(used.tolist())}

    per_ckpt = {}
    for name, model in models.items():
        print(f"[probe] {name}: extracting slots for {len(used)} galaxies …")
        P = torch.stack([v["pos"] for gi in used.tolist()
                         for v in (groups[gi][0], groups[gi][1])]).to(dev)
        bands = extract_slots(model, P, bs)
        del P
        torch.cuda.empty_cache()
        # fixed identity-blind template per band: k-means on TRAINING-pool centers
        tpl_gal = folds[0][0][:a.template_galaxies]
        tpl_rows = torch.cat([torch.tensor([gidx_of[int(g)] * 2, gidx_of[int(g)] * 2 + 1])
                              for g in tpl_gal])
        templates = []
        for b in bands:
            c = b["centers"][tpl_rows]
            m = b["live"][tpl_rows]
            templates.append(kmeans_template(c[m], b["codes"].shape[1], seed=a.seed))
        print(f"[probe] {name}: aligning {bands[0]['codes'].shape[0]} views "
              f"(K={[t.shape[0] for t in templates]}) …")
        X, A = build_aligned(bands, templates)
        per_ckpt[name] = {"bands": bands, "X": X, "A": A}

    def rows_of(gal_idx: torch.Tensor, view: int) -> torch.Tensor:
        return torch.tensor([gidx_of[int(g)] * 2 + view for g in gal_idx.tolist()])

    # ── steps 3–5: per fold, per ckpt — standardize/PCA/metric on train only
    fold_stats = {name: {"probe": [], "control": [], "aligned_raw": [], "pooled": []}
                  for name in ckpts}
    picked_lams = {name: [] for name in ckpts}
    for fi, (tr, va, ev) in enumerate(folds):
        for name in ckpts:
            pc = per_ckpt[name]
            for feat_key, out_key in (("X", "probe"), ("A", "control")):
                Xall = pc[feat_key]
                tr_rows = torch.cat([rows_of(tr, 0), rows_of(tr, 1)])
                Xtr = Xall[tr_rows].to(dev, torch.float32)
                mu, sd = fit_standardizer(Xtr)
                Xtr = (Xtr - mu) / sd
                Pc = fit_pca(Xtr, a.pca_dim)
                Ztr = Xtr @ Pc
                del Xtr
                gal_tr = torch.cat([tr, tr]).to(dev)

                def zview(gal_idx, view):
                    Xv = Xall[rows_of(gal_idx, view)].to(dev, torch.float32)
                    return ((Xv - mu) / sd) @ Pc

                Zva = (zview(va, 0), zview(va, 1))
                Zev = (zview(ev, 0), zview(ev, 1))
                best = (-1.0, None, None)
                for lam in a.lam_grid:
                    W = fit_metric(Ztr, gal_tr, lam, a.rank)
                    t1 = float(retrieval_stats(embed(Zva[0], W),
                                               embed(Zva[1], W))["top1_ind"].mean())
                    if t1 > best[0] or (t1 == best[0] and best[1] is not None and lam > best[1]):
                        best = (t1, lam, W)
                _, lam, W = best
                st = retrieval_stats(embed(Zev[0], W), embed(Zev[1], W))
                st["lam"] = lam
                st["val_top1"] = best[0]
                fold_stats[name][out_key].append(st)
                if out_key == "probe":
                    picked_lams[name].append(lam)
                    # diagnostic: aligned codes, no learned metric (cosine)
                    fold_stats[name]["aligned_raw"].append(
                        retrieval_stats(F.normalize(Zev[0], dim=-1),
                                        F.normalize(Zev[1], dim=-1)))
                del Ztr, W
                torch.cuda.empty_cache()
            # per-fold pooled-cosine on the SAME eval galaxies (raw-pooling anchor)
            q = pooled_embed_from_slots(pc["bands"], rows_of(ev, 0)).to(dev)
            g_ = pooled_embed_from_slots(pc["bands"], rows_of(ev, 1)).to(dev)
            fold_stats[name]["pooled"].append(retrieval_stats(q, g_))
        msg = {n_: round(float(fold_stats[n_]["probe"][fi]["top1_ind"].mean()), 4)
               for n_ in ckpts}
        print(json.dumps({"stage": "fold", "fold": fi, "probe_top1": msg,
                          "lam": {n_: picked_lams[n_][fi] for n_ in ckpts}}))

    # ── pooled inference over eval folds (disjoint galaxies → clean concat)
    def pooled(name, key, field="top1_ind"):
        return torch.cat([st[field] for st in fold_stats[name][key]])

    fold_id = torch.cat([torch.full((len(ev),), fi)
                         for fi, (_, _, ev) in enumerate(folds)])
    summary = {}
    for key in ("probe", "control", "aligned_raw", "pooled"):
        boot = paired_bootstrap(pooled("it12", key), pooled("it13", key),
                                fold_id, a.boot, a.seed + 1)
        mrr = {n_: float(pooled(n_, key, "rr").mean()) for n_ in ckpts}
        rev = {n_: float(pooled(n_, key, "top1_rev_ind").mean()) for n_ in ckpts}
        # label-shuffle null PER FOLD (gallery correspondence permuted within a fold)
        null = {}
        for n_ in ckpts:
            per_fold = [shuffle_null(st["sim_argmax"], a.eval_size, a.perms,
                                     a.seed + 2 + fi)
                        for fi, st in enumerate(fold_stats[n_][key])]
            null[n_] = {"null_top1_mean": float(np.mean([x["null_top1_mean"]
                                                         for x in per_fold])),
                        "null_top1_max": float(np.max([x["null_top1_max"]
                                                       for x in per_fold])),
                        "chance": 1.0 / a.eval_size}
        summary[key] = {"bootstrap": boot, "mrr": mrr, "top1_rev": rev, "null": null}
        print(json.dumps({"stage": "summary", "readout": key,
                          "it12_top1": round(boot["a_mean"], 4),
                          "it13_top1": round(boot["b_mean"], 4),
                          "deficit": round(boot["deficit"], 4),
                          "deficit_ci": [round(x, 4) for x in boot["deficit_ci"]],
                          "mrr": {k: round(v, 4) for k, v in mrr.items()}}))

    lo, hi = summary["probe"]["bootstrap"]["deficit_ci"]
    vd = verdict_from_ci(lo, hi, a.margin)
    pooled_deficit = summary["pooled"]["bootstrap"]["deficit"]
    probe_deficit = summary["probe"]["bootstrap"]["deficit"]
    recovery = 1.0 - probe_deficit / pooled_deficit if pooled_deficit > 0 else float("nan")
    res["summary"] = summary
    res["picked_lams"] = picked_lams
    res["verdict"] = {"linear": vd, "deficit": probe_deficit, "deficit_ci": [lo, hi],
                      "pooled_deficit": pooled_deficit, "gap_recovery": recovery}
    print(json.dumps({"stage": "verdict", "linear": vd,
                      "probe_deficit": round(probe_deficit, 4),
                      "deficit_ci": [round(lo, 4), round(hi, 4)],
                      "pooled_deficit_same_galaxies": round(pooled_deficit, 4),
                      "gap_recovery": round(recovery, 4)}))

    # ── step 6: shallow nonlinear pooler, ONLY if the linear gap persists
    if a.nonlinear == "on" or (a.nonlinear == "auto" and vd != "artifact"):
        ds = {n_: [] for n_ in ckpts}
        for seed in a.ds_seeds:
            for name in ckpts:
                inds, rrs = [], []
                for (tr, va, ev) in folds:
                    tr_l = torch.tensor([gidx_of[int(g)] for g in tr.tolist()])
                    va_l = torch.tensor([gidx_of[int(g)] for g in va.tolist()])
                    ev_l = torch.tensor([gidx_of[int(g)] for g in ev.tolist()])
                    net, mu_sd, vt1 = fit_deepsets(per_ckpt[name]["bands"], tr_l, va_l,
                                                   seed, dev)
                    with torch.no_grad():
                        q = net(_ds_batch(per_ckpt[name]["bands"], mu_sd, ev_l * 2, dev))
                        g_ = net(_ds_batch(per_ckpt[name]["bands"], mu_sd, ev_l * 2 + 1, dev))
                    st = retrieval_stats(q, g_)
                    inds.append(st["top1_ind"])
                    rrs.append(st["rr"])
                    del net
                    torch.cuda.empty_cache()
                ds[name].append({"seed": seed, "top1_ind": torch.cat(inds),
                                 "rr": torch.cat(rrs)})
        # average indicator over seeds per galaxy, then paired bootstrap
        indA = torch.stack([r["top1_ind"] for r in ds["it12"]]).mean(0)
        indB = torch.stack([r["top1_ind"] for r in ds["it13"]]).mean(0)
        boot = paired_bootstrap(indA, indB, fold_id, a.boot, a.seed + 3)
        lo2, hi2 = boot["deficit_ci"]
        vd2 = verdict_from_ci(lo2, hi2, a.margin)
        res["deepsets"] = {"bootstrap": boot, "verdict": vd2,
                           "per_seed_top1": {n_: [float(r["top1_ind"].mean())
                                                  for r in ds[n_]] for n_ in ckpts},
                           "mrr": {n_: float(torch.stack([r["rr"] for r in ds[n_]])
                                             .mean()) for n_ in ckpts}}
        print(json.dumps({"stage": "deepsets", "verdict": vd2,
                          "it12_top1": round(boot["a_mean"], 4),
                          "it13_top1": round(boot["b_mean"], 4),
                          "deficit_ci": [round(lo2, 4), round(hi2, 4)]}))

    if a.out:
        def clean(o):
            if isinstance(o, dict):
                return {k: clean(v) for k, v in o.items() if k not in
                        ("top1_ind", "rr", "top1_rev_ind", "sim_argmax")}
            if isinstance(o, list):
                return [clean(v) for v in o]
            if isinstance(o, torch.Tensor):
                return o.tolist()
            return o
        with open(a.out, "w") as f:
            json.dump(clean(res), f, indent=1, default=str)
        print(f"[probe] results → {a.out}")


if __name__ == "__main__":
    main()
