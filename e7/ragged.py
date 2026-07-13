"""it7 ragged backbone, module 1: RaggedBatch + segment ops + anchor/frame.

NO padding: nodes of all graphs concatenated [ΣN,3] with a batch vector — the
PyG convention — so a micro-batch can mix any graph sizes at exact cost. This
file is the foundation; encoder/slots/decoder glue convert on top of it
(see RAGGED_PLAN.md), each gated by a dense-parity test.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Optional

import torch

from .types import AnchorContext, CanonicalFrame
from .anchor import compute_anchor
from .canonical_frame import canonical_frame


@dataclass
class RaggedBatch:
    x: torch.Tensor            # [ΣN,3] node positions (physical Mpc)
    batch: torch.Tensor        # [ΣN] long, sorted graph index
    counts: torch.Tensor       # [B] nodes per graph
    num_graphs: int

    @staticmethod
    def from_list(clouds: List[torch.Tensor]) -> "RaggedBatch":
        counts = torch.tensor([c.shape[0] for c in clouds], device=clouds[0].device)
        batch = torch.repeat_interleave(
            torch.arange(len(clouds), device=clouds[0].device), counts)
        return RaggedBatch(x=torch.cat(clouds, 0), batch=batch,
                           counts=counts, num_graphs=len(clouds))

    @staticmethod
    def from_padded(pos: torch.Tensor, node_mask: torch.Tensor) -> "RaggedBatch":
        clouds = [pos[b][node_mask[b]] for b in range(pos.shape[0])]
        return RaggedBatch.from_list(clouds)


def size_buckets(counts: torch.Tensor, device):
    """Group graphs by identical node count → [(n, gsel [G], node_idx [G,n])].
    THE ragged-performance idiom: mixed micros hold ≤ ~5 distinct sizes, so every
    per-graph loop becomes a handful of dense batched ops at exact cost."""
    starts = torch.cat([counts.new_zeros(1), counts.cumsum(0)[:-1]])
    groups = {}
    for gi, n in enumerate(counts.tolist()):
        groups.setdefault(n, []).append(gi)
    out = []
    for n, gis in groups.items():
        gsel = torch.tensor(gis, device=device)
        idx = starts[gsel].unsqueeze(1) + torch.arange(n, device=device).unsqueeze(0)
        out.append((n, gsel, idx))
    return out


def radius_edges(x: torch.Tensor, batch: torch.Tensor, counts: torch.Tensor,
                 r: float, knn: int = 0) -> torch.Tensor:
    """Exact intra-graph radius edges [2,E] (src j, dst i; i≠j), no neighbor cap,
    no compiled deps (pyg-lib has no torch-2.10 wheels yet). Size-bucketed batched
    cdist — one nonzero per bucket, not per graph.

    knn>0 (it11, GALAXY_CONSTANTS.md): UNION with the symmetric kNN(knn) graph —
    the isolation fallback. On galaxy views the pre-registered <2%-isolated cutoff
    rule is UNSATISFIABLE (halo/gc periphery: 18.7% isolated at cutoff 2.0, still
    4.3% at 8.0 where mean degree is 221); kNN-union bounds the fix at ≤knn extra
    edges/node and is a no-op wherever the radius graph already covers. NB the
    encoder's cosine envelope and RBF shells fade smooth features to ~0 beyond the
    cutoff — fallback edges mainly give periphery nodes DEFINED hard stats
    (deg/d_min/d_max) and message-passing connectivity; the full adaptive-
    neighborhood treatment is the encoder-read redesign's job."""
    srcs, dsts = [], []
    for n, gsel, idx in size_buckets(counts, x.device):
        xb = x[idx]                                            # [G,n,3]
        d = torch.cdist(xb, xb)
        eye = torch.eye(n, dtype=torch.bool, device=x.device)
        adj = (d < r) & ~eye
        if knn > 0 and n > 1:
            kk = min(knn, n - 1)
            nn_idx = (d + eye.to(d.dtype) * torch.finfo(d.dtype).max) \
                .topk(kk, dim=-1, largest=False).indices        # [G,n,kk]
            ka = torch.zeros_like(adj)
            ka.scatter_(-1, nn_idx, True)
            adj = adj | ka | ka.transpose(1, 2)                 # symmetric union
        g, i, j = torch.nonzero(adj, as_tuple=True)
        dsts.append(idx[g, i])
        srcs.append(idx[g, j])
    return torch.stack([torch.cat(srcs), torch.cat(dsts)], dim=0)


def kde_target_ragged(x_can: torch.Tensor, counts: torch.Tensor,
                      query: torch.Tensor, qcounts: torch.Tensor,
                      sigma: float) -> torch.Tensor:
    """it7 module 5: mass-mode KDE target on ragged queries — size-bucketed exact
    blocks (no cross-graph work, no truncation). Each galaxy carries mass 1 at
    every σ (absolute-mass semantics). Assumes uniform queries-per-graph."""
    out = query.new_zeros(query.shape[0])
    norm = (2.0 * math.pi * sigma * sigma) ** 1.5
    qpg = int(qcounts[0])
    # the qidx construction below is only valid for uniform queries-per-graph;
    # non-uniform counts silently zero the tail rows (or index out of bounds)
    assert bool((qcounts == qcounts[0]).all()), \
        "kde_target_ragged: qcounts must be uniform across graphs"
    qstarts = torch.cat([qcounts.new_zeros(1), qcounts.cumsum(0)[:-1]])
    for n, gsel, idx in size_buckets(counts, x_can.device):
        qidx = qstarts[gsel].unsqueeze(1) + torch.arange(qpg, device=x_can.device).unsqueeze(0)
        d2 = torch.cdist(query[qidx], x_can[idx]) ** 2          # [G,qpg,n]
        out[qidx.reshape(-1)] = (torch.exp(-d2 / (2.0 * sigma * sigma)).sum(-1)
                                 / norm).reshape(-1)
    return out


def seg_sum(v: torch.Tensor, batch: torch.Tensor, B: int) -> torch.Tensor:
    out = v.new_zeros((B,) + v.shape[1:])
    return out.index_add_(0, batch, v)


def seg_mean(v: torch.Tensor, batch: torch.Tensor, B: int,
             counts: Optional[torch.Tensor] = None) -> torch.Tensor:
    s = seg_sum(v, batch, B)
    if counts is None:
        counts = seg_sum(torch.ones_like(batch, dtype=v.dtype), batch, B)
    return s / counts.reshape((B,) + (1,) * (v.dim() - 1)).clamp_min(1e-8)


def ragged_anchor(rb: RaggedBatch) -> AnchorContext:
    """Per-graph mass centroid + RMS radius — parity with anchor.compute_anchor."""
    B = rb.num_graphs
    anchor = seg_mean(rb.x, rb.batch, B, rb.counts.to(rb.x.dtype))          # [B,3]
    rt = rb.x - anchor[rb.batch]
    r2 = (rt * rt).sum(-1)
    scale = (seg_sum(r2, rb.batch, B) /
             rb.counts.to(rb.x.dtype).clamp_min(1e-8)).clamp_min(1e-12).sqrt()
    return AnchorContext(anchor=anchor, scale=scale, node_mask=None)


def ragged_frame(rb: RaggedBatch, anchor: AnchorContext,
                 skew_eps: float = 1e-6) -> CanonicalFrame:
    """Per-graph PCA frame from the segment covariance — FULL parity with
    canonical_frame (audit fix: the previous version used only the top eigen-gap
    for confidence — wrong for the entire prolate/filament class — and lacked
    the skew fallback, the 0.5 degeneracy penalty, the defensive eigh detach,
    and built det=+1 by an in-place column flip after det() saved R for
    backward)."""
    B = rb.num_graphs
    rt = rb.x - anchor.anchor[rb.batch]                                     # [ΣN,3]
    outer = rt.unsqueeze(-1) * rt.unsqueeze(-2)                             # [ΣN,3,3]
    cov = seg_sum(outer, rb.batch, B) / rb.counts.to(rb.x.dtype).reshape(B, 1, 1).clamp_min(1e-8)
    evals, evecs = torch.linalg.eigh(cov)                                   # ascending
    # defensive detach (parity with canonical_frame.py): eigh's backward
    # diverges as 1/(λi−λj) for near-degenerate clouds
    evals, evecs = evals.detach(), evecs.detach()
    evals = evals.flip(-1)                                                  # descending
    V = evecs.flip(-1)                                                      # columns desc
    # sign convention: third-moment positivity per axis (matches canonical_frame)
    proj = torch.einsum("nij,nj->ni", V.transpose(-1, -2)[rb.batch], rt)    # [ΣN,3]
    m3 = seg_sum(proj ** 3, rb.batch, B)                                    # [B,3]
    sign = torch.sign(m3)
    # skew fallback (parity): where |m3| ≈ 0 the sign would be summation noise;
    # use the sign of the largest-|projection| node per (graph, axis) — via the
    # SAME argmax/gather primitive as canonical_frame on a per-size-bucket dense
    # view, so the tie rule matches the dense path exactly (a summed-tied-signs
    # variant gave sign(0)→+1 for mirror pairs where dense picks the first
    # argmax node) and no beta/nondeterministic index_reduce is involved
    fb = torch.ones(B, 3, dtype=rt.dtype, device=rt.device)
    for _, gsel, idx in size_buckets(rb.counts, rb.x.device):
        pb = proj[idx]                                                       # [G,n,3]
        nstar = pb.abs().argmax(dim=1)                                       # [G,3]
        fb[gsel] = torch.sign(torch.gather(pb, 1, nstar.unsqueeze(1)).squeeze(1))
    degenerate = m3.abs() < skew_eps
    sign = torch.where(degenerate, fb, sign)
    sign = torch.where(sign == 0, torch.ones_like(sign), sign)
    e1 = V[..., 0] * sign[:, 0:1]
    e2 = V[..., 1] * sign[:, 1:2]
    e3 = torch.cross(e1, e2, dim=-1)                                        # forced → det(R)=+1
    R = torch.stack([e1, e2, e3], dim=-1)                                   # columns = axes
    # confidence = smallest RELATIVE adjacent eigen-gap, locally normalized
    # (parity: top-gap-only reads a filament λ0≫λ1≈λ2 as fully confident while
    # its minor-axis pair is rotationally ambiguous)
    lam = evals.clamp_min(1e-12)
    gap1 = (lam[:, 0] - lam[:, 1]) / lam[:, 0]
    gap2 = (lam[:, 1] - lam[:, 2]) / lam[:, 1]
    conf = torch.minimum(gap1, gap2).clamp(0.0, 1.0)
    conf = torch.where(degenerate.any(dim=1), conf * 0.5, conf)
    return CanonicalFrame(R=R, confidence=conf)


def ragged_to_canonical(rb: RaggedBatch, frame: CanonicalFrame,
                        anchor: AnchorContext) -> torch.Tensor:
    rt = rb.x - anchor.anchor[rb.batch]
    return torch.einsum("nji,nj->ni", frame.R[rb.batch], rt)                # Rᵀ·rt
