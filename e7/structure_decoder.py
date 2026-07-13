"""it6 structure trunk — the siamese decoder's second arm (full 1:1 reconstruction).

North-star rule (user): latents carry the FIELD and the STRUCTURE plus how to relate
it; the density trunk renders the field, this trunk reconstructs the discrete galaxy
constellation — N decoder-owned particles relaxed from a deterministic blob, reading
the latents only. Both trunks live in the SAME canonical frame and share the SAME
contract-v2 bottleneck: {codes, predicted anchors ĉ, keep_mask}. Nothing else — no
encoder centers, no attention, no node features, no N-dimensional GT (N itself is the
requested cardinality, as in the deterministic readout).

Mechanism (adapted from the e6a relaxation family, copied_models_from_geo_project):
  init  = mindist_blob(N) — deterministic FPS blob, closest pair = blob_scale·N^(-1/3)
  step  = kNN adjacency on CURRENT positions → invariant feature MP (RBF distances +
          chirality pseudoscalar) → CLAIM (per-latent softmax over nodes — the read)
          → SE(3) steer: radial force + chirality-correct pseudovector force +
          ANCHOR PULL toward the ĉ of the latents claiming each node.
  bands = the e6 coarse-first curriculum needed an encoder scale tag; e7's slots are
          BANDED, so the band index is the scale tag for free.
The trunk is chirality-SENSITIVE (pseudovector force), pose is absorbed by the
canonical frame (like the density trunk — no equivariance burden on the module).
Trajectory is returned for deep supervision (loss on every step).
"""
from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.utils.checkpoint as _ckpt


# ── deterministic init (ported from copied_models_from_geo_project/decoders.py) ──

def canonical_blob(n: int, radius: float, device=None, dtype=torch.float32):
    i = torch.arange(n, device=device, dtype=torch.float32)
    y = 1.0 - 2.0 * (i + 0.5) / n
    r_xy = (1.0 - y * y).clamp_min(0).sqrt()
    theta = 2.0 * math.pi * i / ((1.0 + 5.0 ** 0.5) / 2.0)
    dirs = torch.stack([r_xy * torch.cos(theta), y, r_xy * torch.sin(theta)], dim=-1)
    rad = radius * ((i + 0.5) / n).pow(1.0 / 3.0)
    return (dirs * rad.unsqueeze(-1)).to(dtype)


def mindist_blob(n: int, min_dist: float, device=None, dtype=torch.float32):
    """FPS-sampled uniform ball scaled so the closest pair == min_dist (deterministic)."""
    M = max(n * 12, n + 1)
    dense = canonical_blob(M, 1.0, device, torch.float32)
    idx = [0]
    d2 = ((dense - dense[0]) ** 2).sum(-1)
    for _ in range(n - 1):
        j = int(torch.argmax(d2))
        idx.append(j)
        d2 = torch.minimum(d2, ((dense - dense[j]) ** 2).sum(-1))
    pts = dense[idx]
    d = torch.cdist(pts, pts) + torch.eye(n, device=device, dtype=torch.float32) * 1e9
    return (pts * (min_dist / d.min().clamp_min(1e-9))).to(dtype)


# ── geometry helpers (ported from e6a_decoder; positions-only, self-contained) ──

def _knn_sym_adj(x, node_mask, k):
    B, N, _ = x.shape
    D = torch.cdist(x.float(), x.float())
    eye = torch.eye(N, device=x.device, dtype=torch.bool).unsqueeze(0)
    valid = node_mask.bool().unsqueeze(1) & node_mask.bool().unsqueeze(2)
    D = D.masked_fill(eye | ~valid, float("inf"))
    kk = min(k, N - 1)
    idx = D.topk(kk, dim=-1, largest=False).indices
    A = torch.zeros(B, N, N, device=x.device, dtype=torch.bool)
    A.scatter_(-1, idx, True)
    A = A & torch.isfinite(D)
    return A | A.transpose(1, 2)


def _chiral(disp, dist, A):
    """Pseudovector c_i = S×m and bounded pseudoscalar chi_i = tanh((S×m)·t)."""
    Am = A.unsqueeze(-1).to(disp.dtype)
    deg = Am.sum(2).clamp_min(1)
    S = (Am * disp).sum(2) / deg
    m = (Am * dist * disp).sum(2) / deg
    t = (Am * dist * dist * disp).sum(2) / deg
    c = torch.cross(S, m, dim=-1)
    chi = torch.tanh((c * t).sum(-1, keepdim=True))
    return c, chi


class _RBF(nn.Module):
    def __init__(self, num_rbf=16, cutoff=1.0):
        super().__init__()
        self.register_buffer("centers", torch.linspace(0, cutoff, num_rbf))
        self.width = cutoff / num_rbf

    def forward(self, dist):
        return torch.exp(-((dist - self.centers) / self.width) ** 2)


class _FeatMP(nn.Module):
    def __init__(self, feat_dim, hidden, num_rbf):
        super().__init__()
        self.msg = nn.Sequential(nn.Linear(2 * feat_dim + num_rbf + 1, hidden), nn.SiLU(),
                                 nn.Linear(hidden, feat_dim))
        self.upd = nn.Sequential(nn.Linear(2 * feat_dim, hidden), nn.SiLU(),
                                 nn.Linear(hidden, feat_dim))
        self.norm = nn.LayerNorm(feat_dim)

    def forward(self, h, rbf, A, chi):
        B, N, F = h.shape
        hi = h.unsqueeze(2).expand(-1, -1, N, -1)
        hj = h.unsqueeze(1).expand(-1, N, -1, -1)
        chi_pair = chi.unsqueeze(2) * chi.unsqueeze(1)
        m = self.msg(torch.cat([hi, hj, rbf, chi_pair], dim=-1))
        m = m * A.unsqueeze(-1).to(m.dtype)
        deg = A.sum(-1, keepdim=True).clamp_min(1).to(m.dtype)
        h = h + self.upd(torch.cat([h, m.sum(2) / deg], dim=-1))
        return self.norm(h)


# ── the trunk ──

class StructureDecoder(nn.Module):
    """Relax N particles into the latent constellation. Inputs are ONLY the
    contract-v2 bottleneck: codes [B,S,D], anchors ĉ [B,S,3], keep [B,S],
    band_tag [S] (public structure, like keep_mask), node_mask [B,N]."""

    def __init__(self, slot_dim: int, feat_dim: int = 64, hidden: int = 128,
                 k: int = 8, n_steps: int = 5, mp_layers: int = 2, num_rbf: int = 16,
                 cutoff: float = 1.0, blob_scale: float = 0.8, coarse_first: bool = True,
                 checkpoint_steps: bool = True):
        super().__init__()
        self.k, self.n_steps, self.blob_scale = k, n_steps, blob_scale
        self.coarse_first = coarse_first
        # it9.5 blocker fix (memory): activation-checkpoint each relaxation step —
        # only ONE step's O(N²·F) pair tensors are live during backward (recompute),
        # the trajectory positions themselves stay (tiny). Numerically identical.
        self.checkpoint_steps = checkpoint_steps
        self._blob_cache: dict = {}                           # (N, device, dtype) → blob [N,3]
        self.rbf = _RBF(num_rbf, cutoff)
        self.h0 = nn.Parameter(torch.zeros(feat_dim))         # shared identity — NO per-node seeds
        self.feat_mp = nn.ModuleList([_FeatMP(feat_dim, hidden, num_rbf)
                                      for _ in range(mp_layers)])
        self.lat_key = nn.Linear(slot_dim, feat_dim, bias=False)
        self.lat_val = nn.Linear(slot_dim, feat_dim, bias=False)
        self.h_key = nn.Linear(feat_dim, feat_dim, bias=False)
        self.steer = nn.Sequential(
            nn.Linear(2 * feat_dim + num_rbf + 2 * feat_dim, hidden),
            nn.SiLU(), nn.Linear(hidden, 1, bias=False))
        nn.init.normal_(self.steer[-1].weight, std=1e-3)
        self.coord_scale = nn.Parameter(torch.tensor(0.3))
        self.chiral_gate = nn.Linear(feat_dim, 1)
        nn.init.normal_(self.chiral_gate.weight, std=1e-3)
        nn.init.zeros_(self.chiral_gate.bias)
        self.chiral_scale = nn.Parameter(torch.tensor(0.1))
        # anchor pull: each node is drawn toward the ĉ of the latents claiming it —
        # the decoder-side "anchors drag the latents' galaxies into place"
        self.glue_scale = nn.Parameter(torch.tensor(0.1))

    def make_init(self, B: int, N: int, device, dtype=torch.float32):
        # it9.5 blocker fix (perf): mindist_blob is a ~N-iteration python FPS loop;
        # it is DETERMINISTIC per N, so recomputing it every training step was pure
        # waste (~N cdist launches/step at N=512). Cache the constant.
        key = (N, str(device), dtype)
        blob = self._blob_cache.get(key)
        if blob is None:
            blob = mindist_blob(N, self.blob_scale * N ** (-1.0 / 3.0), device, dtype)
            self._blob_cache[key] = blob
        return blob.unsqueeze(0).expand(B, -1, -1).contiguous()

    def _visible(self, band_tag, keep, step, n_steps, first_live=None):
        """Coarse-first curriculum, per-sample. it9.5 blocker fix: the unlock used
        to key on ABSOLUTE band index — a sample whose coarse bands are content-
        gated OFF (volume-tied depth: small clouds have no coarse bands) then had
        an all-False visibility for the early steps while still being supervised.
        The unlock now starts from each sample's own coarsest LIVE band
        (`first_live`, the structural mirror of the loss-side first_active)."""
        if not self.coarse_first or band_tag is None:
            return keep
        nb = int(band_tag.max()) + 1
        k = int(step * nb / max(n_steps, 1))                    # bands unlocked so far
        if first_live is None:
            first_live = keep.new_zeros(keep.shape[0], dtype=torch.long)
        max_band = (first_live + k).clamp_max(nb - 1)           # [B]
        return keep & (band_tag.unsqueeze(0) <= max_band.unsqueeze(1))

    def _claim(self, h, codes, vis, node_mask):
        q = self.h_key(h)
        kk = self.lat_key(codes)
        vv = self.lat_val(codes)
        sim = torch.einsum("bsf,bnf->bsn", kk.float(), q.float()) / (h.shape[-1] ** 0.5)
        sim = sim.masked_fill(~vis.unsqueeze(-1), float("-inf"))
        sim = sim.masked_fill(~node_mask.bool().unsqueeze(1), float("-inf"))
        claim_w = torch.nan_to_num(torch.softmax(sim, dim=-1)).to(h.dtype)   # [B,S,N]
        num = torch.einsum("bsn,bsf->bnf", claim_w, vv)
        den = claim_w.sum(1).clamp_min(1e-6).unsqueeze(-1)
        return num / den, claim_w

    def forward(self, codes: torch.Tensor, anchors: torch.Tensor, keep: torch.Tensor,
                band_tag: Optional[torch.Tensor], node_mask: torch.Tensor,
                x_init: Optional[torch.Tensor] = None, n_steps: Optional[int] = None,
                x_bound: Optional[torch.Tensor] = None) -> dict:
        B, S, _ = codes.shape
        N = node_mask.shape[1]
        if x_init is None:
            x_init = self.make_init(B, N, codes.device, codes.dtype)
        nm = node_mask.to(codes.dtype).unsqueeze(-1)
        x = x_init * nm
        h = self.h0.view(1, 1, -1).expand(B, N, -1).contiguous() * nm
        T = n_steps or self.n_steps
        # per-sample coarsest LIVE band — the curriculum base under volume-tied depth
        first_live = None
        if band_tag is not None:
            nb = int(band_tag.max()) + 1
            live = torch.stack([(keep & (band_tag.unsqueeze(0) == j)).any(dim=1)
                                for j in range(nb)], dim=1)               # [B,nb]
            first_live = torch.where(live.any(dim=1), live.to(torch.uint8).argmax(dim=1),
                                     torch.zeros(B, dtype=torch.long, device=keep.device))

        def _step(x, h, t: int):
            A = _knn_sym_adj(x, node_mask, self.k)
            xf = x.float()
            disp = xf.unsqueeze(1) - xf.unsqueeze(2)                      # [B,N,N,3] x_j−x_i
            dist = disp.norm(dim=-1, keepdim=True).clamp_min(1e-8)
            # it9.5 blocker fix (RBF underflow): distances enter the RBF in units of
            # 4× the per-graph median NN spacing (detached) — at a large blob radius
            # the raw distances sit far past every RBF center and the features were
            # EXACT zero; scale-relative distances keep the shells resolving local
            # geometry at any absolute scale (the trunk has no other length prior).
            with torch.no_grad():
                dnn = dist.squeeze(-1).masked_fill(~A, float("inf")).amin(dim=-1)  # [B,N]
                dnn = dnn.masked_fill(~node_mask.bool() | ~torch.isfinite(dnn), float("nan"))
                L = 4.0 * dnn.nanmedian(dim=1).values.clamp_min(1e-6)      # [B]
            rbf = self.rbf(dist / L.view(B, 1, 1, 1)).to(h.dtype)
            cvec, chi = _chiral(disp, dist, A)
            cvec = cvec.clamp(-50.0, 50.0).to(x.dtype)
            for mp in self.feat_mp:
                h = mp(h, rbf, A, chi.to(h.dtype)) * nm
            vis = self._visible(band_tag, keep, t, T, first_live)
            node_claim, claim_w = self._claim(h, codes, vis, node_mask)
            hi = h.unsqueeze(2).expand(-1, -1, N, -1)
            hj = h.unsqueeze(1).expand(-1, N, -1, -1)
            ci = node_claim.unsqueeze(2).expand(-1, -1, N, -1)
            cj = node_claim.unsqueeze(1).expand(-1, N, -1, -1)
            w = self.steer(torch.cat([hi, hj, rbf, ci, cj], dim=-1))
            w = w * A.unsqueeze(-1).to(w.dtype)
            deg = A.sum(-1, keepdim=True).clamp_min(1).to(w.dtype)
            radial = (w * disp.to(x.dtype)).sum(2) / deg
            chiral = self.chiral_gate(h) * cvec
            # anchor pull: node-normalized read over VISIBLE latents → pull toward their ĉ
            read = claim_w / claim_w.sum(1, keepdim=True).clamp_min(1e-6)  # [B,S,N]
            target = torch.einsum("bsn,bsc->bnc", read, anchors.to(x.dtype))
            pull = (target - x) * (claim_w.sum(1).unsqueeze(-1) > 1e-6).to(x.dtype)
            dx = radial * self.coord_scale + chiral * self.chiral_scale + pull * self.glue_scale
            xn = x + dx * nm
            if x_bound is not None:
                # it12 containment (2026-07-09): the steer scales are GLOBAL
                # scalars shared across a ~50× range of sample scales — at N=8
                # extents they overshoot, and beyond ~20σ the fp32 MMD gradient
                # is EXACTLY zero (race caveat), so escapees never return
                # (measured: chamfer 73…2.3e7 on struct_n=8 draws while the
                # relative MMD saturates). Radial soft-projection onto the
                # per-graph canvas ball: no point may leave the sample volume
                # (the same GT-scale sanction as the 2·r_g init). Gradients flow.
                r = xn.norm(dim=-1, keepdim=True).clamp_min(1e-12)
                xn = xn * (x_bound.reshape(-1, 1, 1) / r).clamp(max=1.0)
            return xn, h, claim_w

        traj, claim_w = [], None
        use_ckpt = self.checkpoint_steps and torch.is_grad_enabled() \
            and (codes.requires_grad or anchors.requires_grad)
        for t in range(T):
            if use_ckpt:
                x, h, claim_w = _ckpt.checkpoint(_step, x, h, t, use_reentrant=False)
            else:
                x, h, claim_w = _step(x, h, t)
            traj.append(x)
        return {"x": x, "traj": traj, "claim": claim_w}


# ── it12 unified σ-anneal supervision (e7/specs/unify_race.md, user unification) ──
# The trunk's relaxation IS a learned σ-anneal: step t is scored against the
# σ_t-smoothed GT field with the CLOSED-FORM σ-MMD below (identity verified to
# 5e-16 vs a dense-grid integral), σ_t on a log ladder from the sample scale down
# to ~0.3·NN spacing. Race verdict: anneal-only places 1:1 (matched 1.000, RMSD
# 1e-9) where the legacy (t+1)/T chamfer is a measured local-minimum trap (0.68).

def mmd_sigma_sq(x: torch.Tensor, gt: torch.Tensor, node_mask: torch.Tensor,
                 sigma: float, drop_gg: bool = True,
                 gt_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
    """‖KDE_σ(x) − KDE_σ(gt)‖²_{L²} for two point sets, exactly, per graph [B].

    Gaussian convolution identity: ∫N(q;a,σ²)N(q;b,σ²)dq = N(a−b; 0, 2σ²), so the
    smoothed-field L2 collapses to pairwise kernel sums — no queries, O(N²) (the
    trunk's native complexity). Normalized by 1/N² (mean pairwise) so magnitudes
    are comparable across N. The gt–gt self-term is GRADIENT-DEAD w.r.t. x and is
    dropped by default (~1/3 cost; the loss is then exact up to an x-independent
    constant — fine for optimization, do NOT compare values across drop_gg modes).
    fp32 caveat (race-measured): gradients hard-zero beyond 20.5σ — the anneal's
    σ_hi must cover the init→target distance."""
    m = node_mask.to(x.dtype)
    mg = gt.new_ones(gt.shape[:2]) if gt_mask is None else gt_mask.to(x.dtype)
    nx = m.sum(dim=1).clamp_min(1.0)                             # [B]
    ng = mg.sum(dim=1).clamp_min(1.0)
    sig = sigma if torch.is_tensor(sigma) else x.new_tensor(float(sigma))
    sig = sig.reshape(-1)                                        # [B] or [1] (broadcasts)
    s2 = (2.0 * sig * sig).reshape(-1, 1, 1)
    c = (2.0 * math.pi * s2.reshape(-1)) ** -1.5
    def _k(a, b, ma, mb):
        d2 = torch.cdist(a.float(), b.float()) ** 2
        g = torch.exp(-d2 / (2.0 * s2)).to(x.dtype)
        return (g * ma.unsqueeze(2) * mb.unsqueeze(1)).sum(dim=(1, 2))
    out = _k(x, x, m, m) / (nx * nx) - 2.0 * _k(x, gt, m, mg) / (nx * ng)
    if not drop_gg:
        out = out + _k(gt, gt, mg, mg) / (ng * ng)
    return c * out


def mmd_sigma_rel(x: torch.Tensor, gt: torch.Tensor, node_mask: torch.Tensor,
                  sigma) -> torch.Tensor:
    """RELATIVE σ-MMD — the trainable form (it12 hotfix, 2026-07-09): the raw
    closed form carries a (4πσ²)^{-3/2} density prefactor, so its VALUE scales as
    σ⁻³ — at N=8 galaxy scales that is ~1e5, and inside a multi-prong loss it
    monopolized the clipped gradient budget and blew up the trunk (measured:
    struct_mmd 353k, chamfer 559k, total loss tracking the struct prong alone).
    Normalizing by the DETACHED gt-self-energy at the same σ cancels the
    prefactor exactly — every anneal step becomes an O(1) relative field error at
    its own scale (the density_l2_rel analogue). Zero iff match, σ-comparable."""
    m = node_mask.to(x.dtype)
    n = m.sum(dim=1).clamp_min(1.0)
    sig = sigma if torch.is_tensor(sigma) else x.new_tensor(float(sigma))
    s2 = (2.0 * sig.reshape(-1) ** 2).reshape(-1, 1, 1)
    def _k(a, b):
        d2 = torch.cdist(a.float(), b.float()) ** 2
        g = torch.exp(-d2 / (2.0 * s2)).to(x.dtype)
        return (g * m.unsqueeze(2) * m.unsqueeze(1)).sum(dim=(1, 2)) / (n * n)
    kgg = _k(gt, gt).detach().clamp_min(1e-30)                   # the σ-scale normalizer
    return (_k(x, x) - 2.0 * _k(x, gt) + kgg) / kgg


def anneal_sigmas(sigma_hi: torch.Tensor, sigma_lo: torch.Tensor,
                  n_steps: int) -> torch.Tensor:
    """Per-graph log ladder σ_hi → σ_lo over n_steps (race: end at ~0.3·NN — 1:1
    pins at ≤0.5·NN, RMSD optimal near 0.3·NN, degrades again below ~0.05·NN)."""
    t = torch.linspace(0.0, 1.0, max(n_steps, 1),
                       device=sigma_hi.device, dtype=sigma_hi.dtype)
    lh, ll = sigma_hi.clamp_min(1e-8).log(), sigma_lo.clamp_min(1e-8).log()
    return torch.exp(lh.unsqueeze(1) + (ll - lh).unsqueeze(1) * t.unsqueeze(0))  # [B,T]


def sample_anchors_init(means: torch.Tensor, prec_chol: torch.Tensor,
                        masses: torch.Tensor, n: int) -> torch.Tensor:
    """it12 'sample the anchors' warm start (e7/specs/unify_warmstart.md, ADOPTED):
    deterministic kernels→exactly-N points. Largest-remainder apportionment on the
    kernel masses (exactly n replicas for ANY non-negative mass vector; ties break
    by kernel index), replicas placed at μ_k + L_k⁻ᵀ·blob offsets (Mahalanobis-
    scaled — each kernel's own ellipsoid), fully deterministic (contract-v2 clean:
    inputs are decoder outputs = functions of the bottleneck only).

    means [M,3], prec_chol [M,3,3], masses [M] (≥0), n → [n,3]. Race: starts
    4.6–11× closer than the blob and makes the COARSE anneal phase redundant."""
    M = means.shape[0]
    mass = masses.clamp_min(0.0)
    tot = float(mass.sum())
    if tot <= 0 or M == 0:                                       # degenerate: fall back to origin blob
        return canonical_blob(n, 1.0, means.device, means.dtype)
    quota = mass * (n / tot)                                     # [M]
    base = torch.floor(quota).long()
    short = n - int(base.sum())
    if short > 0:
        rem = quota - base.to(quota.dtype)
        order = torch.argsort(rem - torch.arange(M, device=rem.device,
                                                 dtype=rem.dtype) * 1e-9,
                              descending=True)                   # index tiebreak
        base[order[:short]] += 1
    elif short < 0:                                              # floor overshoot impossible; guard anyway
        order = torch.argsort(base.to(quota.dtype), descending=True)
        for i in order.tolist():
            if short == 0:
                break
            take = min(int(base[i]), -short)
            base[i] -= take
            short += take
    pts = []
    for k in range(M):
        c = int(base[k])
        if c == 0:
            continue
        blob = canonical_blob(c, 1.0, means.device, means.dtype)   # deterministic pattern
        off = torch.linalg.solve_triangular(
            prec_chol[k].transpose(-1, -2).to(means.dtype),
            blob.unsqueeze(-1), upper=True).squeeze(-1)            # Mahalanobis-scaled
        pts.append(means[k].unsqueeze(0) + off)
    out = torch.cat(pts, dim=0)
    assert out.shape[0] == n, f"apportionment produced {out.shape[0]} != {n}"
    return out


# ── correspondence-free losses (canonical frame ⇒ direct association, no alignment) ──

def chamfer_canonical(pred: torch.Tensor, gt: torch.Tensor,
                      node_mask: torch.Tensor) -> torch.Tensor:
    """Symmetric Chamfer per graph [B]; both clouds in the SAME canonical frame."""
    D = torch.cdist(pred.float(), gt.float())                              # [B,Np,Ng]
    big = torch.finfo(D.dtype).max
    m = node_mask.bool()
    D = D.masked_fill(~m.unsqueeze(1), big)                                # mask GT cols
    a = D.min(dim=2).values                                                # pred→gt
    a = (a * m.to(a.dtype)).sum(1) / m.sum(1).clamp_min(1)
    D2 = D.masked_fill(~m.unsqueeze(2), big)                               # mask pred rows
    b = D2.min(dim=1).values
    b = (b * m.to(b.dtype)).sum(1) / m.sum(1).clamp_min(1)
    return 0.5 * (a + b)


def sorted_pairdist_mse(pred: torch.Tensor, gt: torch.Tensor,
                        node_mask: torch.Tensor) -> torch.Tensor:
    """MSE of SORTED pairwise distances per graph [B] — permutation-invariant shape
    loss (uniform-N batches: node_mask assumed all-True rows of equal length)."""
    B, N, _ = pred.shape
    iu = torch.triu_indices(N, N, offset=1, device=pred.device)
    dp = torch.cdist(pred.float(), pred.float())[:, iu[0], iu[1]].sort(dim=1).values
    dg = torch.cdist(gt.float(), gt.float())[:, iu[0], iu[1]].sort(dim=1).values
    return ((dp - dg) ** 2).mean(dim=1)
