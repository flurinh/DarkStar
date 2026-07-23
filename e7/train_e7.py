"""E7 Phase-0 training entry (`python -m autoencoder.e7.train_e7 --phase 0`).

Reuses the existing GPU bank loader read-only; trains ONLY the coarse competitive
level against a heavily-smoothed density target; every eval runs the mechanical
Phase-0 gate (E7/DESIGN §7): partition-without-collapse (normalized purity, active
slot count, slot overlap) + collapse monitor (RankMe) + reflection audit + SO(3)
equivariance probe. Does NOT touch train.py / the e6 code.

Phase-0 unlocks coarse competition + coarse density only — no AdaSlot, no residual
bands, no JEPA (those gate behind later phases).
"""
from __future__ import annotations

import argparse
import math
from dataclasses import fields
from dataclasses import replace as _dc_replace
from typing import Optional

import torch

from .config import E7Config
from .model import E7Model
from .anchor import compute_anchor
from .canonical_frame import canonical_frame, to_canonical
from .capacity_gate import capacity_score_weights
from .losses import (smoothed_target_density, density_l2_loss, density_l2_rel,
                     vicreg_var, vicreg_cov, content_weights, octave_excess_ragged,
                     rankme, slot_purity, slot_overlap, active_k)
from .density_decoder import eval_density, eval_density_ragged, smooth_mixture
from .runlog import RunLogger
from .types import GaussianMixture
from .viz_html import save_figures


# ─────────────────────────────── data ───────────────────────────────────────
def _resolve(path: str) -> str:
    import os
    if os.path.isabs(path) or os.path.exists(path):
        return path
    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # autoencoder/
    cand = os.path.join(repo, path)
    return cand if os.path.exists(cand) else path


def _bank_tensors(path: str) -> dict:
    """Load a point bank as {N: pos [num_views, N, 3]} — the ONE shape every consumer
    (E7Sampler, RaggedSampler, ProbeSet) speaks. Two formats:
      - laminate banks: d['bank'] already has it;
      - galaxy volume-view banks (it9.5, export_galaxy_bank v2): d['views'][n] =
        [galaxy][view] dicts (pos/mass/comp/sub) — stacked here. Per-star masses and
        decomposition labels are deliberately NOT loaded into the training path yet
        (unit-mass KDE semantics = the theorem-battery contract; the mass-weighted
        target is a separate, un-made design decision — see IT9 notes)."""
    d = torch.load(_resolve(path), weights_only=False)
    if "bank" in d:
        return {int(n): P for n, P in d["bank"].items()}
    if "views" in d:
        # views are RAGGED (~0.6% undersized — BFS/volume windows on small
        # galaxies); uniform-N consumers get the full-size views only (the same
        # rule the constants derivation used). The ragged tail is dropped, not
        # padded — padding would poison anchor/frame/KDE with phantom nodes.
        out = {}
        for n in d["ns"]:
            vs = [v["pos"] for g in d["views"][n] for v in g
                  if v["pos"].shape[0] == n]
            assert vs, f"bank has no full-size views at N={n}"
            out[int(n)] = torch.stack(vs)
        return out
    raise ValueError(f"unrecognized bank format at {path}: keys={list(d.keys())}")


class E7Sampler:
    """Lightweight GPU-resident bank sampler for E7 — returns pos_pad ONLY. Skips the
    radius-graph the old loader built every step (E7's encoder recomputes its own dense
    edges and never reads edge_index → that graph was pure wasted compute)."""

    def __init__(self, path, device, seed, n_range, batch, points_per_batch: int = 0):
        import numpy as np
        self.bank = {n: P.to(device) for n, P in _bank_tensors(path).items()}
        self.dev = device
        self.rng = np.random.default_rng(seed)
        self.n_range = n_range
        self.batch = batch                      # fixed batch (ppb=0) or CAP (ppb>0)
        self.ppb = points_per_batch             # >0: batch(N) ≈ ppb/N — constant points/micro-batch
                                                # so N=512 doesn't cost 64x an N=64 batch (dense O(N²) encoder)

    def batch_for(self, n: int) -> int:
        if self.ppb <= 0:
            return self.batch
        return min(self.batch, max(4, int(round(self.ppb / n))))   # floor, then user cap wins

    def next(self, device=None, force_n=None):
        lo, hi = self.n_range
        ns = [n for n in self.bank if lo <= n <= hi]
        n = int(force_n) if force_n is not None else int(ns[self.rng.integers(len(ns))])
        P = self.bank[n]
        b = self.batch_for(n)
        idx = torch.as_tensor(self.rng.integers(0, P.shape[0], size=b),
                              dtype=torch.long, device=self.dev)
        return {"pos_pad": P[idx], "B": b, "N": n}


def build_loader(cfg: E7Config, device, batch: int, points_per_batch: int = 0):
    return E7Sampler(cfg.bank_path, device, cfg.seed, cfg.n_range, batch, points_per_batch)


def unpack(data):
    """→ pos_pad [B,N,3], node_mask [B,N] (uniform-N → all True), labels [B,N] or None."""
    pos = data["pos_pad"]
    B, N = data["B"], data["N"]
    nm = torch.ones(B, N, dtype=torch.bool, device=pos.device)
    labels = data["assign"].reshape(B, N).long() if "assign" in data else None
    return pos, nm, labels


@torch.no_grad()
def coarse_spatial_labels(pos_can: torch.Tensor, node_mask: torch.Tensor, k: int) -> torch.Tensor:
    """Coarse ground-truth partition: k FPS seeds on canonical coords, nearest-seed
    assignment → [B,N] region ids. The natural label for a coarse-partition gate
    (the fine 96-way `assign` cache would make 6 slots fail by construction)."""
    B, N, _ = pos_can.shape
    dev = pos_can.device
    seeds = torch.zeros(B, k, dtype=torch.long, device=dev)
    d2 = torch.full((B, N), float("inf"), device=dev)
    # ARCHITECTURE.md B7: seed from the farthest-from-centroid node (order-
    # independent) instead of node 0 — same permutation fix as slots._fps_init
    m = node_mask.to(pos_can.dtype)
    centroid = (pos_can * m.unsqueeze(-1)).sum(1) / m.sum(1, keepdim=True).clamp_min(1e-8)
    d_c = torch.where(node_mask, ((pos_can - centroid.unsqueeze(1)) ** 2).sum(-1),
                      torch.full((B, N), -1.0, device=dev))
    cur = d_c.argmax(dim=1)
    for i in range(k):
        seeds[:, i] = cur
        seed_pt = torch.gather(pos_can, 1, cur.view(B, 1, 1).expand(B, 1, 3))  # [B,1,3]
        dist = ((pos_can - seed_pt) ** 2).sum(-1)                   # [B,N]
        d2 = torch.minimum(d2, dist)
        cur = d2.argmax(dim=1)
    seed_pts = torch.gather(pos_can, 1, seeds.unsqueeze(-1).expand(B, k, 3))    # [B,k,3]
    dall = ((pos_can.unsqueeze(2) - seed_pts.unsqueeze(1)) ** 2).sum(-1)        # [B,N,k]
    return dall.argmin(dim=-1)                                      # [B,N]


def sample_query(pos_can: torch.Tensor, n_query: int, jitter: float, bbox_frac: float,
                 half_extent: Optional[torch.Tensor] = None) -> torch.Tensor:
    """Canonical-frame eval points: jittered particle positions ⊕ uniform bbox fill.

    it6 (half_extent [B] given): the fill volume is a cube ±half_extent around the
    anchor, derived from the encoded GT SCALE (one scalar) — the loss CANVAS we
    expand into, never a decoder feature (same sanction as the GT-jittered half and
    the KDE targets). Scale, like N, is a generative-time global to be predicted
    from the latents later; at training it only sizes the volume."""
    B, N, _ = pos_can.shape
    dev = pos_can.device
    n_bbox = int(n_query * bbox_frac)
    n_part = n_query - n_bbox
    idx = torch.randint(0, N, (B, n_part), device=dev)
    part = torch.gather(pos_can, 1, idx.unsqueeze(-1).expand(B, n_part, 3))
    part = part + jitter * torch.randn(B, n_part, 3, device=dev)
    if half_extent is not None:
        h = half_extent.reshape(B, 1, 1)
        bbox = (torch.rand(B, n_bbox, 3, device=dev) * 2.0 - 1.0) * h
    else:
        lo = pos_can.amin(dim=1, keepdim=True)
        hi = pos_can.amax(dim=1, keepdim=True)
        bbox = lo + torch.rand(B, n_bbox, 3, device=dev) * (hi - lo)
    return torch.cat([part, bbox], dim=1)


# ───────────────────── it7 ragged path (RAGGED_PLAN.md module 6) ─────────────────────
class RaggedSampler:
    """TRUE mixed-N micro-batches: m samples from EVERY N in range per micro —
    balanced by construction, zero padding (ragged concat)."""

    def __init__(self, path, device, seed, n_range, per_n: int):
        import numpy as np
        self.bank = {n: P.to(device) for n, P in _bank_tensors(path).items()}
        self.rng = np.random.default_rng(seed)
        self.ns = [n for n in sorted(self.bank) if n_range[0] <= n <= n_range[1]]
        self.per_n = per_n

    def next(self, device=None):
        from .ragged import RaggedBatch
        xs, cnts = [], []
        for n in self.ns:
            P = self.bank[n]
            idx = torch.as_tensor(self.rng.integers(0, P.shape[0], size=self.per_n),
                                  dtype=torch.long, device=P.device)
            xs.append(P[idx].reshape(-1, 3))
            cnts += [n] * self.per_n
        counts = torch.tensor(cnts, device=xs[0].device)
        batch = torch.repeat_interleave(torch.arange(len(cnts), device=xs[0].device),
                                        counts)
        return RaggedBatch(x=torch.cat(xs, 0), batch=batch, counts=counts,
                           num_graphs=len(cnts))


def sample_query_ragged(pc: torch.Tensor, batch: torch.Tensor, counts: torch.Tensor,
                        q_per_graph: int, jitter: float,
                        bbox_frac: float, half_extent: torch.Tensor):
    """Ragged twin of sample_query: per graph, jittered own-node picks ⊕ scale-cube
    fill. Returns (query [ΣQ,3], qbatch [ΣQ], qcounts [B])."""
    B = counts.shape[0]
    dev = pc.device
    n_bbox = int(q_per_graph * bbox_frac)
    n_part = q_per_graph - n_bbox
    starts = torch.cat([counts.new_zeros(1), counts.cumsum(0)[:-1]])
    ridx = (torch.rand(B, n_part, device=dev)
            * counts.to(pc.dtype).unsqueeze(1)).long().clamp_max_(counts.max() - 1)
    part = pc[(starts.unsqueeze(1) + ridx).reshape(-1)]
    part = part + jitter * torch.randn_like(part)
    bbox = ((torch.rand(B, n_bbox, 3, device=dev) * 2.0 - 1.0)
            * half_extent.reshape(B, 1, 1)).reshape(-1, 3)
    query = torch.cat([part.reshape(B, n_part, 3), bbox.reshape(B, n_bbox, 3)],
                      dim=1).reshape(-1, 3)
    qb = torch.repeat_interleave(torch.arange(B, device=dev), q_per_graph)
    return query, qb, torch.full((B,), q_per_graph, device=dev, dtype=counts.dtype)


def _band_contents_ragged(model: E7Model, cfg: E7Config, er: dict, rb, anchor):
    """it12 scale-anchored band reads (encoder_decomposition_spec §2): per-band
    ragged slot contents via the ONE composer model.compose_band_contents, or
    None when the read path is inactive (legacy shared content — byte-identical)."""
    if not cfg.band_reads_active:
        return None
    from .model import compose_band_contents
    reads = model.encoder.band_reads_ragged(rb.x, rb.batch, rb.counts, anchor.anchor)
    scale_pn = (2.0 * anchor.scale)[rb.batch]                  # 2·R_rms, BANK units
    return compose_band_contents(cfg, er["node_inv"], er["node_pseudo"],
                                 er.get("taps"), reads, scale_pn)


def eval_density_ragged_train(
    mix: GaussianMixture,
    query: torch.Tensor,
    qbatch: torch.Tensor,
    use_checkpoint: bool = False,
) -> torch.Tensor:
    """Training-time ragged render with optional exact activation recomputation.

    The it14 K=2 x S2=192 arm triples the finest cumulative's kernel count.
    Checkpointing discards the large query x kernel intermediates after each
    render and recreates them during backward; model outputs and gradients stay
    mathematically unchanged.
    """
    if not use_checkpoint or not torch.is_grad_enabled():
        return eval_density_ragged(mix, query, qbatch)

    from torch.utils.checkpoint import checkpoint

    if mix.prec_chol is None:
        def render(means, log_sigma, weights, chi_gate, keep_mask, q, qb):
            rebuilt = GaussianMixture(
                means=means,
                log_sigma=log_sigma,
                weights=weights,
                chi_gate=chi_gate,
                keep_mask=keep_mask,
                prec_chol=None,
            )
            return eval_density_ragged(rebuilt, q, qb)

        return checkpoint(
            render,
            mix.means,
            mix.log_sigma,
            mix.weights,
            mix.chi_gate,
            mix.keep_mask,
            query,
            qbatch,
            use_reentrant=False,
        )

    def render_anisotropic(
        means, log_sigma, weights, chi_gate, keep_mask, prec_chol, q, qb
    ):
        rebuilt = GaussianMixture(
            means=means,
            log_sigma=log_sigma,
            weights=weights,
            chi_gate=chi_gate,
            keep_mask=keep_mask,
            prec_chol=prec_chol,
        )
        return eval_density_ragged(rebuilt, q, qb)

    return checkpoint(
        render_anisotropic,
        mix.means,
        mix.log_sigma,
        mix.weights,
        mix.chi_gate,
        mix.keep_mask,
        mix.prec_chol,
        query,
        qbatch,
        use_reentrant=False,
    )


def phase0_step_ragged(model: E7Model, rb, cfg: E7Config, phase: int = 2,
                       floor_scale: float = 0.0, center_alpha: float = 1.0):
    """it7 trainer step on a RaggedBatch — mirrors the it6.1 objective exactly:
    multi-σ absolute-mass peak-units ÷N draws on the TOTAL mixture, σ-gates,
    distill, global heads, VICReg floor. Dense heads run unchanged (slots are
    dense [B,S,D]); only node/query tensors are ragged."""
    from .ragged import (ragged_anchor, ragged_frame, ragged_to_canonical,
                         kde_target_ragged, seg_mean)
    assert cfg.physical_frame and cfg.multi_sigma > 0 and cfg.target_norm == "mass", \
        "--ragged requires --physical-frame --multi-sigma --target-norm mass"
    B = rb.num_graphs
    anchor = ragged_anchor(rb)
    frame = ragged_frame(rb, anchor)
    pc = ragged_to_canonical(rb, frame, anchor) / cfg.frame_scale
    er = model.encoder.forward_ragged(rb.x, rb.batch, rb.counts,
                                      anchor.anchor, anchor.scale)
    contents = _band_contents_ragged(model, cfg, er, rb, anchor)   # it12 (None = legacy)
    content = (torch.cat([er["node_inv"], er["node_pseudo"]], dim=-1)
               if contents is None else None)
    slotsets = []
    for j, (band, spec) in enumerate(zip(model.bands, model.band_specs)):
        ss = band.forward_ragged(contents[j] if contents is not None else content,
                                 pc, rb.batch, rb.counts, spec)
        if cfg.band_gate_gamma > 0:                            # content gate (per graph)
            act = (2.0 * anchor.scale
                   >= cfg.band_gate_gamma * spec.target_sigma * cfg.frame_scale)
            ss = _dc_replace(ss, keep_mask=ss.keep_mask & act.unsqueeze(1))
        slotsets.append(ss)
    pred_centers = model.geometry(slotsets) if model.geometry is not None else None
    use = slotsets
    if pred_centers is not None:
        a = float(min(max(center_alpha, 0.0), 1.0))
        use = [_dc_replace(ss, centers=(ph if a >= 1.0 else (1.0 - a) * ss.centers + a * ph))
               for ss, ph in zip(slotsets, pred_centers)]
    mixes = [model.decoder(ss, base_sigma=(spec.region_sigma or cfg.sigma_ceil))
             for ss, spec in zip(use, model.band_specs)]

    n_live = rb.counts.to(pc.dtype)
    half = 2.5 * anchor.scale / cfg.frame_scale + max(s.region_sigma for s in model.band_specs)
    tot_k = sum(ss.keep_mask.sum(dim=1) for ss in slotsets) * cfg.kernels_per_slot
    s_lo = min(s.target_sigma for s in model.band_specs)
    s_hi = max(s.target_sigma for s in model.band_specs)
    qpg = max(cfg.n_query // cfg.multi_sigma, 128)
    # graph-connected zero (codex 2026-07-09): if every draw gates off, a float
    # 0.0 reaches backward() and crashes — same bug class as the pyramid fix
    loss = 0.0 * mixes[0].weights.sum()
    logs = {"phase": phase, "n_scored": float(cfg.multi_sigma)}
    for md in range(cfg.multi_sigma):
        u = float(torch.rand(()))
        sig = math.exp(math.log(s_lo) + u * (math.log(s_hi) - math.log(s_lo)))
        q, qb, qc = sample_query_ragged(pc, rb.batch, rb.counts, qpg,
                                        max(0.5 * sig, 0.02), cfg.query_bbox_frac, half)
        t = kde_target_ragged(pc, rb.counts, q, qc, sig)
        # σ-responsibility (it8.3): only bands coarse enough to OWN this scale render
        # — coarse fields cannot be tiled by smoothed fine mass (band-collapse fix)
        if cfg.sigma_responsibility > 0:
            mix_use = [mx for mx, sp in zip(mixes, model.band_specs)
                       if sp.target_sigma >= cfg.sigma_responsibility * sig]
            if not mix_use:
                mix_use = [mixes[-1]]
        else:
            mix_use = mixes
        p = sum(eval_density_ragged(smooth_mixture(mx, sig), q, qb) for mx in mix_use)
        sig_mpc = sig * cfg.frame_scale
        act = (2.0 * anchor.scale >= cfg.band_gate_gamma * sig_mpc) if cfg.band_gate_gamma > 0 \
            else torch.ones(B, dtype=torch.bool, device=pc.device)
        if cfg.cap_gate_eta > 0:
            need = torch.minimum(n_live, (2.0 * anchor.scale / sig_mpc) ** 1.5)
            act = act & (tot_k >= cfg.cap_gate_eta * need)
        if not bool(act.any()):
            continue
        csig = (2.0 * math.pi * sig * sig) ** 1.5
        res2 = ((p - t) * csig) ** 2
        l2_per = pc.new_zeros(B).index_add_(0, qb, res2) / qc.to(pc.dtype)
        l2_per = l2_per / n_live.clamp_min(1.0)                # equal budget per sample
        am = act.to(pc.dtype)
        l2 = (l2_per * am).sum() / am.sum().clamp_min(1.0)
        loss = loss + cfg.w_l2 * l2 / cfg.multi_sigma
        logs[f"l2_sig{md}"] = float(l2.detach())
        logs[f"sig{md}"] = sig
    logs["l2_0"] = logs.get("l2_sig0", 0.0)
    logs["fine_energy"] = 0.0

    if pred_centers is not None and cfg.center_distill > 0:
        dl = 0.0
        for j, (ss, ph) in enumerate(zip(slotsets, pred_centers)):
            m = ss.keep_mask.unsqueeze(-1).to(ph.dtype)
            err2 = ((ph - ss.centers.detach()) ** 2 * m).sum() / m.sum().clamp_min(1.0)
            dl = dl + err2
            logs[f"center_err_{j}"] = float(err2.detach().sqrt())
        loss = loss + cfg.center_distill * dl
        logs["center_distill"] = float((cfg.center_distill * dl).detach())
    if getattr(model, "global_head", None) is not None:
        std = (seg_mean(pc ** 2, rb.batch, B) - seg_mean(pc, rb.batch, B) ** 2)
        gt_vec = torch.cat([n_live.clamp_min(1.0).log().unsqueeze(1),
                            std.clamp_min(1e-8).sqrt().clamp_min(1e-4).log()], dim=1)
        gl = 0.0
        for j, ss in enumerate(slotsets):
            predg = model.global_head(ss, j)
            rowm = ss.keep_mask.any(dim=1).to(predg.dtype)
            e2 = (((predg - gt_vec) ** 2).mean(dim=1) * rowm).sum() / rowm.sum().clamp_min(1.0)
            gl = gl + e2
            logs[f"ghead_{j}"] = float(e2.detach())
        loss = loss + cfg.global_head * gl
    if floor_scale > 0:
        fl = 0.0
        for ss in slotsets:
            fl = fl + cfg.w_vicreg_var * vicreg_var(ss) + cfg.w_vicreg_cov * vicreg_cov(ss)
        loss = loss + floor_scale * fl
        logs["floor"] = float((floor_scale * fl).detach()) if torch.is_tensor(fl) else 0.0
    return loss, logs, slotsets


def phase0_step_pyramid(model: E7Model, rb, cfg: E7Config, phase: int = 2,
                        floor_scale: float = 0.0, center_alpha: float = 1.0):
    """it9: the 4-prong synthesis on a RaggedBatch (sigma/README.md §5).

    1. PYRAMID (views-that-agree): each band SEPARATELY through the one decoder
       vs its own σ_b-target — generalized KL (the exact Poisson-expansion
       object; relative gradients ⇒ dwarf-in-void weighs like a cluster).
       ONE query draw per step; the [Q,N] distance work is shared in spirit
       (same canvas, per-band σ weighting). Collapse is unrepresentable: no
       summation channel exists.
    2. POISSON NLL at the GT sources on the total mixture: ∫ρ̂ analytic
       (mixture_mass) − mean log ρ̂(x_i); ε = background/void intensity.
    3. SEMIGROUP CONSISTENCY (GT-free): adjacent bands blurred by the SAME
       coarse σ must agree — agreement, not burden-sharing.
    4. Latent prongs: distill + global heads + VICReg floor (unchanged)."""
    from .ragged import (ragged_anchor, ragged_frame, ragged_to_canonical,
                         kde_target_ragged, seg_mean, seg_sum)
    from .density_decoder import mixture_mass
    assert cfg.physical_frame and cfg.target_norm == "mass", \
        "--objective pyramid requires --physical-frame --target-norm mass"
    B = rb.num_graphs
    anchor = ragged_anchor(rb)
    frame = ragged_frame(rb, anchor)
    pc = ragged_to_canonical(rb, frame, anchor) / cfg.frame_scale
    er = model.encoder.forward_ragged(rb.x, rb.batch, rb.counts,
                                      anchor.anchor, anchor.scale)
    contents = _band_contents_ragged(model, cfg, er, rb, anchor)   # it12 (None = legacy)
    content = (torch.cat([er["node_inv"], er["node_pseudo"]], dim=-1)
               if contents is None else None)
    is_transport = getattr(cfg, "compose", "views") == "transport"
    slotsets = []
    for j, (band, spec) in enumerate(zip(model.bands, model.band_specs)):
        ss = band.forward_ragged(contents[j] if contents is not None else content,
                                 pc, rb.batch, rb.counts, spec)
        if cfg.band_gate_gamma > 0 and not (is_transport
                                            and j == len(model.band_specs) - 1):
            # it10: the finest band is ALWAYS live under transport (band_suffix
            # fallback — no sample may lose every band; 36% of N=8 galaxy views
            # would otherwise go dead at the derived ladder)
            act_c = (2.0 * anchor.scale
                     >= cfg.band_gate_gamma * spec.target_sigma * cfg.frame_scale)
            ss = _dc_replace(ss, keep_mask=ss.keep_mask & act_c.unsqueeze(1))
        slotsets.append(ss)
    pred_centers = model.geometry(slotsets) if model.geometry is not None else None
    use = slotsets
    if pred_centers is not None:
        a = float(min(max(center_alpha, 0.0), 1.0))
        use = [_dc_replace(ss, centers=(ph if a >= 1.0
                                        else (1.0 - a) * ss.centers + a * ph))
               for ss, ph in zip(slotsets, pred_centers)]
    mixes = [model.decoder(ss, base_sigma=(spec.region_sigma or cfg.sigma_ceil))
             for ss, spec in zip(use, model.band_specs)]

    n_live = rb.counts.to(pc.dtype)
    half = 2.5 * anchor.scale / cfg.frame_scale + max(s.region_sigma for s in model.band_specs)
    nb = len(model.band_specs)
    qpg = max(cfg.n_query // nb, 128)
    # graph-connected zero: with every prong conditional, a float 0.0 init can
    # reach loss.backward() as a plain float (audit minor, train_e7.py:350)
    loss = 0.0 * mixes[0].weights.sum()
    logs = {"phase": phase, "n_scored": float(nb)}

    # coarsest content-active band per sample — the cap gate must never strip a
    # sample of ALL density gradient (audit major: the dense path's review fix
    # `cap_ok | (first_active == j)` was dropped here; measured 88% of N=512
    # samples lost every band under default gates)
    act_any = torch.stack([s.keep_mask.any(dim=1) for s in slotsets], dim=1)   # [B,nb]
    first_active = act_any.to(torch.uint8).argmax(dim=1)                       # first True (0 if none)

    # ── it12 content gate (spec §3): extent decides WHAT EXISTS (act/j_min
    # byte-identical above), content decides WHAT COUNTS — soft w_j from the
    # deterministic LOO-KDE octave excess multiply prong-1's per-sample weights
    # ONLY (never composition/slot counts/Sinkhorn/shapes). E_j is also logged
    # as the zero-innovation loss floor (judge mod b: floors vary 0.3–0.9
    # across views — never compare raw per-band KL across views without it). ──
    gate_w, gate_E = None, None
    if getattr(cfg, "gate_content", "off") == "weights":
        with torch.no_grad():
            sig_phys = [s.target_sigma * cfg.frame_scale for s in model.band_specs]
            gate_X, gate_E = octave_excess_ragged(rb.x, rb.counts, sig_phys)
            gate_w = content_weights(gate_X, getattr(cfg, "gate_kappa", 2.0),
                                     getattr(cfg, "gate_wfloor", 0.1)).to(pc.dtype)
        for j in range(nb):
            logs[f"gate_w_{j}"] = float(gate_w[:, j].mean())
            logs[f"gate_X_{j}"] = float(gate_X[:, j].mean())
            logs[f"efloor_{j}"] = float(gate_E[:, j].mean())

    # ── it10 transport composition (CUMULATIVE_SPEC.md §2): the masked cumsum over
    # the band axis. C_{j_min} = that band's base render; finer C_j = children of
    # the DETACHED prefix ⇒ scale purity is loss-topological, mass is structural.
    cums = None
    if is_transport:
        from .density_decoder import compose_cumulative
        base_scale = None
        if getattr(cfg, "base_mass_renorm", False):
            oh = torch.nn.functional.one_hot(first_active, nb).to(pc.dtype)
            m_b0 = (torch.stack([mixture_mass(mx) for mx in mixes], dim=1) * oh).sum(1)
            base_scale = (n_live / m_b0.clamp_min(1e-6)).detach()   # zero-query exact R1
        cums = compose_cumulative(model.decoder, use, mixes, model.band_specs,
                                  first_active, base_scale=base_scale)

    # ── prong 1: per-band pyramid KL ──
    q, qb, qc = sample_query_ragged(pc, rb.batch, rb.counts, qpg,
                                    max(0.5 * min(s.target_sigma for s in model.band_specs), 0.02),
                                    cfg.query_bbox_frac, half)
    for j, (mx, spec) in enumerate(zip(mixes, model.band_specs)):
        kap = max(cfg.pyr_sigma_jitter, 1.0)
        u = float(torch.rand(()))
        sig = spec.target_sigma * kap ** (2.0 * u - 1.0)       # logU[σ_b/κ, σ_b·κ]
        keepj = slotsets[j].keep_mask
        # it14 factor A: legacy hard eligibility or proportional supervision
        # below the same capacity threshold. The first-active rescue stays at
        # full weight so every content-live sample keeps a density gradient.
        cap_w, cap_coverage = capacity_score_weights(
            keepj, n_live, anchor.scale, sig * cfg.frame_scale,
            cfg.kernels_per_slot, cfg.cap_gate_eta, first_active, j,
            getattr(cfg, "cap_gate_mode", "hard"),
        )
        act = cap_w > 0
        logs[f"act_frac_{j}"] = float(act.float().mean())
        live = keepj.any(dim=1)
        live_f = live.to(pc.dtype)
        logs[f"cap_weight_{j}"] = float(
            (cap_w * live_f).sum() / live_f.sum().clamp_min(1.0)
        )
        logs[f"cap_full_frac_{j}"] = float(
            (((cap_coverage >= 1.0) & live).to(pc.dtype).sum())
            / live_f.sum().clamp_min(1.0)
        )
        if not bool(act.any()):
            continue
        t = kde_target_ragged(pc, rb.counts, q, qc, sig)
        # transport: band j is scored on the CUMULATIVE C_j (base scored alone
        # automatically — C_{j_min} IS the base render); views: the band's own mix
        p = eval_density_ragged_train(
            smooth_mixture(cums[j] if cums is not None else mx, sig),
            q,
            qb,
            getattr(cfg, "density_checkpoint", False),
        )
        # generalized KL against the ADDITIVE-background intensity λ = p + ε
        # (audit critical: clamp_min(eps) on p blocks the log-term gradient
        # below ε, leaving the raw +p term's +1 — a wrong-SIGN push that repels
        # kernels from uncovered clusters; λ = p+ε keeps the pull 1 − t/λ ≈
        # −t/ε: the 'missed galaxy screams' mechanism the σ-study derived).
        lam = p + cfg.nll_eps
        # t floored INSIDE the ratio: xlogy's d/dr = t/r is 0/0 = NaN where the
        # KDE target underflows to exactly 0 (forward is fine — xlogy(0,·)=0 —
        # only the backward is poisoned; this corrupted every pyramid run).
        # ratio ALSO floored: t/λ can underflow fp32 to exact 0 when λ is huge,
        # reopening the same 0/0 backward (t=0) or a -inf forward (t>0) through
        # the denominator — the floor engages only in that pathology
        klq = torch.xlogy(t, (t.clamp_min(1e-30) / lam).clamp_min(1e-30)) - t + lam
        kl_g = (pc.new_zeros(B).index_add_(0, qb, klq)
                / seg_sum(t, qb, B).clamp_min(1e-8))
        am = cap_w.to(pc.dtype)
        if gate_w is not None:
            # it12: weighted mean over act samples — w_j multiplies the
            # per-sample weight AND the normalizer (a batch of energy-dead
            # views still trains, at floor weight)
            am = am * gate_w[:, j]
            klb = (kl_g * am).sum() / am.sum().clamp_min(1e-6)
        else:
            klb = (kl_g * am).sum() / am.sum().clamp_min(1.0)
        loss = loss + cfg.pyr_kl * klb / nb
        logs[f"kl_{j}"] = float(klb.detach())
        logs[f"sig{j}"] = sig
        if gate_E is not None:                                 # zero-innovation floor bar
            af = cap_w.to(pc.dtype)
            ef = float((gate_E[:, j] * af).sum() / af.sum().clamp_min(1.0))
            logs[f"kl_{j}_minus_floor"] = float(klb.detach()) - ef
    if "kl_0" in logs:                                         # 0.0 for a gated band
        logs["l2_0"] = logs["kl_0"]                            # reads as perfect fit
    logs["fine_energy"] = 0.0

    masses = [mixture_mass(mx) for mx in mixes]                # [B] analytic ∫ per band
    if is_transport:
        # ── it10 prong 2: Poisson NLL on the FINEST CUMULATIVE, placement-only.
        # Transport removes the mass degree of freedom the views-era renorm and
        # mean-of-views division existed to kill: ∫C_last ≡ m_base structurally
        # (children can't buy mass; the prefix is detached so the log term can't
        # reach base mass either). The audit-#2 sum-vs-views conflict is moot.
        if cfg.pyr_nll > 0:
            rho = eval_density_ragged_train(
                cums[-1],
                pc,
                rb.batch,
                getattr(cfg, "density_checkpoint", False),
            ) + cfg.nll_eps
            logp = seg_sum(torch.log(rho), rb.batch, B)
            nll = -logp / n_live.clamp_min(1.0)                # per-source placement budget
            if getattr(cfg, "mass_param", "amplitude") == "fraction":
                # it13 codex blocker: dropping ∫ρ̂ was valid ONLY under the GT
                # renorm (mass structurally ≡ N, no mass dof). With learned N̂
                # the bare log term inflates N̂ against 2b's finite anchor
                # (scalar equilibrium N̂/N ≈ 1.145 at weights 0.1/0.3 — matched
                # the 2k plateau 1.07-1.12). Full Poisson NLL = (∫ρ̂ − Σlog ρ̂)/N
                # restores the opposing mass force AND train ≡ eval_nll parity.
                nll = nll + mixture_mass(cums[-1]) / n_live.clamp_min(1.0)
            nll_m = nll.mean()
            loss = loss + cfg.pyr_nll * nll_m
            logs["nll"] = float(nll_m.detach())
        # ── it10 prong 2b: ONE mass anchor, at the BASE only (judge caveat #4:
        # a finite-weight anchor leaves slack — watch mass_ratio_base; flip
        # base_mass_renorm if it drifts >2-3%) ──
        if getattr(cfg, "pyr_mass", 0.0) > 0:
            oh = torch.nn.functional.one_hot(first_active, nb).to(pc.dtype)
            m_base = (torch.stack(masses, dim=1) * oh).sum(dim=1)
            anyact = act_any.any(dim=1).to(pc.dtype)           # exclude fully-dead samples
            mc = ((((m_base / n_live.clamp_min(1.0)) - 1.0) ** 2) * anyact).sum() \
                / anyact.sum().clamp_min(1.0)
            loss = loss + cfg.pyr_mass * mc
            logs["mass_cal"] = float(mc.detach())
            logs["mass_ratio_base"] = float(
                ((m_base / n_live.clamp_min(1.0)) * anyact).sum().detach()
                / anyact.sum().clamp_min(1.0))
        # structural monitors (T13's runtime shadow): cumulative mass MUST equal
        # the base's at every level — any drift is a transport-invariant breach
        for j, C in enumerate(cums):
            logs[f"mass_ratio_{j}"] = float(
                (mixture_mass(C) / n_live.clamp_min(1.0)).mean().detach())
        logs["mass_ratio"] = logs[f"mass_ratio_{nb - 1}"]
        # far-mass monitor (2026-07-09 finding): every prong is BLIND to mass
        # parked outside the query canvas (queries never visit it, the NLL reads
        # at sources, the anchor counts total mass) — ĉ outliers at N=512 were
        # measured parking kernel mass at |μ| ≫ canvas. Center-based approximate
        # share of C_last mass beyond the canvas half-extent; it12 run bar ≈ 0.
        with torch.no_grad():
            Cl = cums[-1]
            dLf = torch.diagonal(Cl.prec_chol, dim1=-2, dim2=-1).prod(-1)
            mkf = ((Cl.weights * Cl.keep_mask.unsqueeze(-1).to(pc.dtype))
                   * (2.0 * math.pi) ** 1.5 / dLf.clamp_min(1e-30)).squeeze(-1)
            farsel = (Cl.means.squeeze(2).norm(dim=-1) > half.unsqueeze(1)).to(pc.dtype)
            logs["mass_far"] = float(((mkf * farsel).sum(1)
                                      / n_live.clamp_min(1.0)).mean())
    else:
        # ── prong 2 (views): Poisson NLL at the sources (MEAN of band views) ──
        # Views semantics: each band ALONE carries full mass N (prong 1), so the
        # ensemble intensity is the MEAN of bands, not the sum — the sum has mass
        # nb·N and would make prong 2 fight prong 1 (measured: mass_ratio stalls
        # between nb and 1). Mean-of-views has mass N when every view is calibrated.
        live = act_any.sum(dim=1).to(pc.dtype).clamp_min(1.0)  # [B] content-live views —
        # dividing by the static nb averages in gated ZERO-views (audit: NLL then
        # drives the lone live band's mass toward nb·N — the sum-vs-views conflict
        # resurfacing per-sample; 73.5% of N=8 have only the fine band live)
        if cfg.pyr_nll > 0:
            # detached per-view mass renorm: prong 2 is the PLACEMENT force (σ-study
            # role: the log term pulls density onto every source). Without renorm the
            # log term's responsibility pull buys mass against 2b's finite-weight
            # quadratic anchor (verified stationary point m_b/N = (1+√(1+8nb))/4 —
            # 'pins exactly' is false at finite weight). Renormalizing every view to
            # analytic mass N (scale detached) removes the mass degree of freedom
            # from the NLL entirely; 2b becomes the ONLY mass force and does pin.
            scl = [(n_live / m.clamp_min(1e-6)).detach() for m in masses]
            rho = sum(s[rb.batch] * eval_density_ragged_train(
                          mx, pc, rb.batch,
                          getattr(cfg, "density_checkpoint", False))
                      for s, mx in zip(scl, mixes)) / live[rb.batch] + cfg.nll_eps
            logp = seg_sum(torch.log(rho), rb.batch, B)
            nll = -logp / n_live.clamp_min(1.0)                # per-source placement budget
            nll_m = nll.mean()
            loss = loss + cfg.pyr_nll * nll_m
            logs["nll"] = float(nll_m.detach())
            mass = sum(masses) / live
            logs["mass_ratio"] = float((mass / n_live.clamp_min(1.0)).mean().detach())
        # ── prong 2b: analytic per-band mass calibration over LIVE views (T1: views
        # conserve mass, so ∫ρ̂_b = N for every content-live band; gated bands have
        # keep_mask-zeroed weights → m_b ≡ 0 with zero gradient, and averaging their
        # frozen (0−1)² = 1 would bury the live signal ~nb× under heavy gating) ──
        if getattr(cfg, "pyr_mass", 0.0) > 0:
            av = act_any.to(pc.dtype)                          # [B,nb]
            errs = torch.stack([((m / n_live.clamp_min(1.0)) - 1.0) ** 2 for m in masses], dim=1)
            mc = (errs * av).sum() / av.sum().clamp_min(1.0)
            loss = loss + cfg.pyr_mass * mc
            logs["mass_cal"] = float(mc.detach())
        for j, m in enumerate(masses):
            logs[f"mass_ratio_{j}"] = float((m / n_live.clamp_min(1.0)).mean().detach())

    # ── prong 3: semigroup consistency between adjacent bands (GT-free) ──
    if cfg.pyr_cons > 0 and nb > 1:
        cons = 0.0
        for j in range(nb - 1):
            sc = model.band_specs[j].target_sigma              # common blur = coarse σ
            # transport: adjacent CUMULATIVES — identity init ⇒ residual starts at
            # EXACTLY 0; growth = coarse-visible transport (the alarm reading: rising
            # cons + flat base-alone KL = innovation compensating the base)
            mj = cums[j] if cums is not None else mixes[j]
            mj1 = cums[j + 1] if cums is not None else mixes[j + 1]
            a1 = eval_density_ragged_train(
                smooth_mixture(mj, sc), q, qb,
                getattr(cfg, "density_checkpoint", False)
            )
            a2 = eval_density_ragged_train(
                smooth_mixture(mj1, sc), q, qb,
                getattr(cfg, "density_checkpoint", False)
            )
            actj = (slotsets[j].keep_mask.any(1) & slotsets[j + 1].keep_mask.any(1)).to(pc.dtype)
            num = pc.new_zeros(B).index_add_(0, qb, (a1 - a2) ** 2)
            # ADDITIVE den floor at 1% of the OCCUPANCY-corrected render scale:
            # a hard 1e-12 clamp leaves a 1/ρ² gradient amplification window
            # (~1e6× measured) when both bands render ≈0. The floor scale is
            # n_eff·peak with n_eff = clamp(N·(σc/R)³, 1, N) — the raw N·peak
            # version grew ~N² against a signal that grows ~N (local occupancy
            # at fine blur is ~1 regardless of N) and would soft-disable the
            # fine pair at N≳1500 (audit measurement: p90 floor share 39% at
            # N=512 already).
            peak_c = (2.0 * math.pi * sc * sc) ** -1.5
            r_can = (anchor.scale / cfg.frame_scale).clamp_min(sc)
            n_eff = torch.minimum(n_live, (n_live * (sc / r_can) ** 3).clamp_min(1.0))
            den = (pc.new_zeros(B).index_add_(0, qb, (0.5 * (a1 + a2)) ** 2)
                   + qc.to(pc.dtype) * (0.01 * n_eff * peak_c) ** 2)
            cb = ((num / den) * actj).sum() / actj.sum().clamp_min(1.0)
            cons = cons + cb
            logs[f"cons_{j}"] = float(cb.detach())
        loss = loss + cfg.pyr_cons * cons / max(nb - 1, 1)

    # ── prong 4: latent-side (distill, global heads, floor) — as in it6.1 ──
    if pred_centers is not None and cfg.center_distill > 0:
        dl = 0.0
        for j, (ss, ph) in enumerate(zip(slotsets, pred_centers)):
            m = ss.keep_mask.unsqueeze(-1).to(ph.dtype)
            err2 = ((ph - ss.centers.detach()) ** 2 * m).sum() / m.sum().clamp_min(1.0)
            dl = dl + err2
            logs[f"center_err_{j}"] = float(err2.detach().sqrt())
        loss = loss + cfg.center_distill * dl
        logs["center_distill"] = float((cfg.center_distill * dl).detach())
    if getattr(model, "global_head", None) is not None:
        std = (seg_mean(pc ** 2, rb.batch, B) - seg_mean(pc, rb.batch, B) ** 2)
        gt_vec = torch.cat([n_live.clamp_min(1.0).log().unsqueeze(1),
                            std.clamp_min(1e-8).sqrt().clamp_min(1e-4).log()], dim=1)
        gl = 0.0
        for j, ss in enumerate(slotsets):
            predg = model.global_head(ss, j)
            rowm = ss.keep_mask.any(dim=1).to(predg.dtype)
            e2 = (((predg - gt_vec) ** 2).mean(dim=1) * rowm).sum() / rowm.sum().clamp_min(1.0)
            gl = gl + e2
            logs[f"ghead_{j}"] = float(e2.detach())
        loss = loss + cfg.global_head * gl
    if floor_scale > 0:
        fl = 0.0
        for ss in slotsets:
            fl = fl + cfg.w_vicreg_var * vicreg_var(ss) + cfg.w_vicreg_cov * vicreg_cov(ss)
        loss = loss + floor_scale * fl
        logs["floor"] = float((floor_scale * fl).detach()) if torch.is_tensor(fl) else 0.0

    # ── prong 5 (it9.5, user directive): siamese STRUCTURE trunk — e6a
    # relaxation reconstructs the N-node constellation from the SAME contract-v2
    # bottleneck {codes, ĉ, keep} in the SHARED canonical frame; e6a losses
    # (chamfer + sorted-pairdist) with trajectory deep supervision. The density
    # trunk owns the field; this trunk owns the discrete draw — the division of
    # labor that licenses the field to be the ensemble object.
    if getattr(model, "structure", None) is not None \
            and getattr(cfg, "struct_weight", 0.0) > 0 and pred_centers is not None:
        from .structure_decoder import chamfer_canonical, sorted_pairdist_mse
        # uniform-N subset per step. Blocker fix (CRITICAL): argmax over tied
        # counts always picked the SMALLEST N (RaggedSampler draws per_n of every
        # size → all counts equal → argmax = first = min N): the trunk only ever
        # trained on N=8. Now a uniform random draw over the distinct sizes —
        # every N regime is visited in expectation every len(vals) steps.
        vals, cnts = torch.unique(rb.counts, return_counts=True)
        n_sel = int(vals[int(torch.randint(0, vals.numel(), (1,)).item())])
        # Blocker fix (MAJOR, memory): cap the PAIR budget K·N², not the graph
        # count — K=8 at N=512 was ~54 GiB of pair activations (2× the card).
        # With step checkpointing (structure_decoder) only one step's pairs are
        # live in backward; the budget bounds that step.
        k_mem = max(1, int(getattr(cfg, "struct_pair_budget", 1 << 20)) // max(n_sel * n_sel, 1))
        k_cap = min(getattr(cfg, "struct_max_graphs", 8), k_mem)
        gsel = (rb.counts == n_sel).nonzero().reshape(-1)[:k_cap]
        K = gsel.numel()
        if K > 0:
            starts = torch.cat([rb.counts.new_zeros(1), rb.counts.cumsum(0)[:-1]])
            gt_pos = torch.stack([pc[starts[g]:starts[g] + n_sel] for g in gsel.tolist()])
            codes_c = torch.cat([ss.codes[gsel] for ss in slotsets], dim=1)      # [K,ΣS,D]
            keep_c = torch.cat([ss.keep_mask[gsel] for ss in slotsets], dim=1)
            anch_c = torch.cat([ph[gsel] for ph in pred_centers], dim=1)         # ĉ (contract v2)
            band_tag = torch.cat([torch.full((ss.codes.shape[1],), j, dtype=torch.long,
                                             device=pc.device)
                                  for j, ss in enumerate(slotsets)])
            nmask = torch.ones(K, n_sel, dtype=torch.bool, device=pc.device)
            r_g = (anchor.scale[gsel] / cfg.frame_scale).reshape(-1, 1, 1).to(pc.dtype)
            # it12 'sample the anchors' warm start (unify_warmstart.md, ADOPTED):
            # x_init = deterministic largest-remainder replication of the finest
            # cumulative's kernels — starts 4.6-11× closer; makes the coarse
            # anneal phase redundant. DETACHED: pure init, no gradient coupling
            # of the trunk loss into the cascade (v1; couple later if earned).
            if getattr(cfg, "struct_init", "blob") == "cascade" and cums is not None:
                from .structure_decoder import sample_anchors_init
                C = cums[-1]
                dLc = torch.diagonal(C.prec_chol, dim1=-2, dim2=-1).prod(-1)
                mK = ((C.weights * C.keep_mask.unsqueeze(-1).to(pc.dtype))
                      * (2.0 * math.pi) ** 1.5 / dLc.clamp_min(1e-30))
                x0 = torch.stack([sample_anchors_init(
                    C.means[g, :, 0].detach(), C.prec_chol[g, :, 0].detach(),
                    mK[g, :, 0].detach(), n_sel) for g in gsel.tolist()])
            else:
                x0 = model.structure.make_init(K, n_sel, pc.device, pc.dtype) * (2.0 * r_g)
            # it13 D2 fix: the GT-derived half was a contract-v2 leak into the
            # trunk forward. "pred" = detached code-predicted b̂ from the global
            # head's log-extents at the sample's base band (audit: drop-in).
            sb = getattr(cfg, "struct_bound", "gt")
            if sb == "pred":
                gh = torch.stack([model.global_head(ss, j)
                                  for j, ss in enumerate(slotsets)], dim=1)
                gsel_h = gh.gather(1, first_active.reshape(-1, 1, 1)
                                   .expand(-1, 1, 4)).squeeze(1)
                r_hat = (2.0 * gsel_h[:, 1:]).exp().sum(-1).sqrt()
                x_bnd = (2.5 * r_hat
                         + max(s.region_sigma for s in model.band_specs)).detach()[gsel]
            else:
                x_bnd = None if sb == "none" else half[gsel]
            out = model.structure(codes_c, anch_c, keep_c, band_tag, nmask,
                                  x_init=x0, n_steps=getattr(cfg, "struct_steps", 5),
                                  x_bound=x_bnd)                # canvas containment
            T = len(out["traj"])
            spd = sorted_pairdist_mse(out["x"], gt_pos, nmask).mean()
            if getattr(cfg, "struct_objective", "chamfer") == "anneal":
                # it12 unified σ-anneal (unify_race.md verdict: anneal-only places
                # 1:1 — matched 1.000 vs 0.68 for weighted chamfer, a measured
                # local-minimum trap). Step t scored by the CLOSED-FORM σ_t-MMD on
                # a per-graph log ladder sample-scale → η·NN spacing (GT-derived,
                # loss-side sanction like the KDE targets); chamfer + pairdist
                # demote to METRICS.
                from .structure_decoder import anneal_sigmas, mmd_sigma_rel
                with torch.no_grad():
                    dg = torch.cdist(gt_pos, gt_pos) \
                        + torch.eye(n_sel, device=pc.device).unsqueeze(0) * 1e9
                    nn_med = dg.min(dim=-1).values.median(dim=1).values      # [K]
                hi = (getattr(cfg, "struct_anneal_hi", 2.0)
                      * r_g.reshape(-1)).clamp_min(1e-6)
                lo = (getattr(cfg, "struct_sigma_end_nn", 0.3) * nn_med).clamp_min(1e-8)
                sig = anneal_sigmas(hi, torch.minimum(lo, hi), T)            # [K,T]
                # RELATIVE form only (hotfix): the raw σ⁻³-scaled MMD monopolized
                # the clipped gradient budget on fine-σ draws and starved every
                # other prong (measured step 0-1900: loss 8.8k→176k tracking the
                # struct prong alone, trunk chamfer → 5.6e5)
                sl = sum(mmd_sigma_rel(xt, gt_pos, nmask, sig[:, t]).mean()
                         for t, xt in enumerate(out["traj"])) / T
                struct_loss = sl
                logs["struct_mmd"] = float(sl.detach())
            else:                                                # legacy e6a objective
                sl = 0.0
                for t, xt in enumerate(out["traj"]):             # deep supervision (e6a)
                    wt = (t + 1.0) / T
                    sl = sl + wt * chamfer_canonical(xt, gt_pos, nmask).mean()
                sl = sl / sum((t + 1.0) / T for t in range(T))
                struct_loss = sl + 0.5 * spd
            loss = loss + cfg.struct_weight * struct_loss
            logs["struct_chamfer"] = float(chamfer_canonical(
                out["x"], gt_pos, nmask).mean().detach())
            logs["struct_pairdist"] = float(spd.detach())
            logs["struct_n"] = float(n_sel)
    return loss, logs, slotsets


# ─────────────────────────────── step / eval ────────────────────────────────
def phase0_step(model: E7Model, data, cfg: E7Config, phase: int = 2, floor_scale: float = 0.0,
                cross_weight: float = 0.0, center_alpha: float = 1.0):
    pos, nm, labels = unpack(data)
    anchor = compute_anchor(pos, nm)
    frame = canonical_frame(pos, anchor)
    if cfg.physical_frame:
        # it6: physical canonical units (Mpc / frame_scale — a GLOBAL constant, not
        # the per-sample RMS). The fill volume comes from the encoded GT SCALE "with
        # some extra" (×2.5 covers the observed span/RMS ≈ 2.25, + coarsest σ):
        # canvas-side use only — the decoder never receives it.
        pos_can = to_canonical(pos, frame, anchor) / cfg.frame_scale
        margin = max(s.region_sigma for s in model.band_specs)
        half = 2.5 * anchor.scale / cfg.frame_scale + margin              # [B]
        qn = cfg.n_query if cfg.multi_sigma <= 0 else 1        # multi-σ builds its own
        query = sample_query(pos_can, qn, cfg.query_jitter, cfg.query_bbox_frac,
                             half_extent=half)
        out = model(pos, nm, anchor=anchor, query=query, frame=frame,
                    center_alpha=center_alpha)
    else:
        # normalized canonical units throughout (matches slot centers + the scale-free σ=k^(-1/3) rule)
        pos_can = to_canonical(pos, frame, anchor) / anchor.scale.reshape(-1, 1, 1).clamp_min(1e-8)
        query = sample_query(pos_can, cfg.n_query, cfg.query_jitter, cfg.query_bbox_frac)
        out = model(pos, nm, anchor=anchor, query=query, frame=frame,   # B11: reuse, no double eigh
                    center_alpha=center_alpha)

    specs = model.band_specs
    # per-band CUMULATIVE LOW-PASS targets (unit-mean normalized so bands are same scale):
    # coarse = heavily smoothed (envelope), fine = lightly smoothed (detail).
    targets = [smoothed_target_density(pos_can, query, nm, (s.target_sigma or cfg.target_sigma),
                                       mode=cfg.target_norm)
               for s in specs]
    _l2fn = density_l2_rel if cfg.target_norm == "mass" else density_l2_loss
    # PHASE gating (the thing this run tests): phase 0 scores the COARSE band only; phase 1+
    # unlocks the fine bands. Band count is FIXED in the model — only what's SCORED ramps —
    # which structurally avoids a band-count-change crash at the boundary.
    if phase == 0:
        # physical mode: "band 0" may be content-gated OFF for most of the batch
        # (small samples) — score each sample's COARSEST ACTIVE band instead, or the
        # P0 objective starves and the codes collapse (observed: rankme 2.8 @300)
        n_use = len(specs) if cfg.physical_frame else 1
    else:
        n_use = len(specs)
        if n_use > 1 and float(torch.rand(())) < cfg.level_mask_prob:  # level-mask still active P1+
            n_use = 1
    if cfg.physical_frame:
        keeps = [ss.keep_mask for ss in out.slots.levels]
        first_active = torch.full_like(keeps[0][:, 0], len(keeps), dtype=torch.long)
        for j in range(len(keeps) - 1, -1, -1):
            first_active = torch.where(keeps[j].any(dim=1),
                                       torch.full_like(first_active, j), first_active)
    # RESIDUAL-DETACH (boosting): band j is scored on target_j given the FROZEN prediction
    # of bands 0..j-1, so it can only supply the positive residual the coarse bands left.
    dens = list(out.dec.density_at_query)                     # per-band densities (primitive-agnostic)
    # graph-connected zero (codex 2026-07-09): a physical-frame batch with every
    # band content-gated off adds no terms — float 0.0 then crashes backward()
    loss = 0.0 * dens[0].sum()
    logs = {"phase": phase, "n_scored": n_use}
    cum_det = None
    for j in range(n_use):
        pred = dens[j] if cum_det is None else dens[j] + cum_det
        if cfg.physical_frame and cfg.target_norm == "mass":
            # band-tied mass mode: same per-galaxy-peak scaling, σ_j constant
            _cj = (2.0 * math.pi * (specs[j].target_sigma or cfg.target_sigma) ** 2) ** 1.5
        else:
            _cj = 1.0
        if cfg.physical_frame:
            # σ-activation matrix (it6): CONTENT gate (band exists for the sample) ×
            # CAPACITY gate (its kernels can represent the ~structures at that scale:
            # S·K >= η·min(N, (2R/σ)^1.5) — kills fine-σ scoring at large N, so large
            # N trains coarse and small N trains fine). P0: coarsest active band only.
            keepj = out.slots.levels[j].keep_mask
            act = keepj.any(dim=1)
            if phase == 0:
                act = act & (first_active == j)
            else:
                sig_mpc = (specs[j].target_sigma or cfg.target_sigma) * cfg.frame_scale
                n_live = nm.sum(dim=1).to(anchor.scale.dtype)
                need = torch.minimum(n_live, (2.0 * anchor.scale / sig_mpc) ** 1.5)
                cap_ok = (keepj.sum(dim=1) * cfg.kernels_per_slot
                          >= cfg.cap_gate_eta * need)
                # review fix: the coarsest ACTIVE band is always scored — at the k_min
                # slot floor the cap ceiling can undercut the content threshold (K=1
                # defaults: empty intersection) and a sample must never lose ALL
                # density gradient in P1+
                act = act & (cap_ok | (first_active == j))
            actj = act.to(pred.dtype)
            logs[f"act_frac_{j}"] = float(actj.mean())
            if not bool(act.any()):
                # review fix: 0-active l2 logged as 0.0 reads as a perfect fit and
                # deflates the averaged curves — skip the term AND the log entirely
                logs.pop(f"l2_{j}", None)
                cum_det = dens[j].detach() if cum_det is None else cum_det + dens[j].detach()
                continue
            l2v = density_l2_loss(pred * _cj, targets[j].target * _cj)
            if cfg.target_norm == "mass":                   # equal per-sample budget (÷N)
                l2v = l2v / nm.sum(dim=1).to(l2v.dtype).clamp_min(1.0)
            l2 = (l2v * actj).sum() / actj.sum().clamp_min(1.0)
        else:
            l2 = _l2fn(pred, targets[j].target).mean()
        w = getattr(specs[j], "weight", 1.0)
        loss = loss + w * cfg.w_l2 * l2
        # T2 mitigation (ARCHITECTURE.md): leak a small weight of the FINEST target into
        # the coarse band so the envelope learns to leave room in voids — the fine band's
        # non-negative kernels cannot subtract a coarse overshoot (residual-detach).
        if j == 0 and cross_weight > 0 and len(targets) > 1:
            l2xv = _l2fn(pred, targets[-1].target)
            if cfg.physical_frame:                      # same gate as the band-0 term
                l2x = (l2xv * actj).sum() / actj.sum().clamp_min(1.0)
            else:
                l2x = l2xv.mean()
            loss = loss + cross_weight * cfg.w_l2 * l2x
            logs["l2_cross"] = float(l2x.detach())
        logs[f"l2_{j}"] = float(l2.detach())
        cum_det = dens[j].detach() if cum_det is None else cum_det + dens[j].detach()
    logs["l2_0"] = logs.get("l2_0", 0.0)
    # (B4: the hardcoded logs["mmd_0"]=0.0 fake is gone — density_mmd_loss
    # exists in losses.py but is deliberately NOT wired into this step.)
    # it6.1 MULTI-σ OBJECTIVE (user: "all bands' latents active at any σ"): replace the
    # band-tied prefix scoring with M variational-σ draws — the TOTAL mixture, smoothed
    # analytically to each drawn σ, scored against the mass-KDE at σ. Ownership is
    # structural (width bounds), collaboration is free at every resolution.
    if cfg.physical_frame and cfg.multi_sigma > 0:
        assert cfg.target_norm == "mass", "multi-sigma requires --target-norm mass"
        from .density_decoder import eval_density_smoothed
        loss = 0.0 * dens[0].sum()                          # graph-connected zero (codex)
        logs = {"phase": phase, "n_scored": float(cfg.multi_sigma)}
        s_lo = min(s.target_sigma for s in specs)
        s_hi = max(s.target_sigma for s in specs)
        n_live = nm.sum(dim=1).to(anchor.scale.dtype)
        tot_kernels = sum(ss.keep_mask.sum(dim=1) for ss in out.slots.levels) * cfg.kernels_per_slot
        qm = max(cfg.n_query // cfg.multi_sigma, 128)
        for mdraw in range(cfg.multi_sigma):
            u = float(torch.rand(()))
            sig = math.exp(math.log(s_lo) + u * (math.log(s_hi) - math.log(s_lo)))
            qs = sample_query(pos_can, qm, max(0.5 * sig, 0.02), cfg.query_bbox_frac,
                              half_extent=half)
            t = smoothed_target_density(pos_can, qs, nm, sig, mode="mass").target
            if cfg.sigma_responsibility > 0:                    # it8.3: see ragged path
                mix_use = [mx for mx, sp in zip(out.dec.mixtures, specs)
                           if sp.target_sigma >= cfg.sigma_responsibility * sig]
                if not mix_use:
                    mix_use = [out.dec.mixtures[-1]]
            else:
                mix_use = list(out.dec.mixtures)
            p = sum(eval_density_smoothed(mx, qs, sig) for mx in mix_use)
            sig_mpc = sig * cfg.frame_scale
            act = (2.0 * anchor.scale >= cfg.band_gate_gamma * sig_mpc) if cfg.band_gate_gamma > 0 \
                else torch.ones_like(n_live, dtype=torch.bool)
            if cfg.cap_gate_eta > 0:
                need = torch.minimum(n_live, (2.0 * anchor.scale / sig_mpc) ** 1.5)
                act = act & (tot_kernels >= cfg.cap_gate_eta * need)
            if not bool(act.any()):
                continue
            a = act.to(p.dtype)
            # ABSOLUTE L2 in per-galaxy-peak units: scale both sides by (2πσ²)^{3/2}
            # — a σ-only constant, so N and volume stay fully expressed (user rule:
            # dense regions pull harder; amplitude IS the structure at low σ)
            csig = (2.0 * math.pi * sig * sig) ** 1.5
            # equal gradient budget PER SAMPLE (÷N): amplitudes stay absolute (the
            # optimum is unchanged — σ→0 still yields true source weights), but a
            # dwarf constellation sample counts as much as a laminate sample; N-
            # upweighting would conscript fine latents into coarse storage (drift)
            l2v = density_l2_loss(p * csig, t * csig) / n_live.clamp_min(1.0)
            l2 = (l2v * a).sum() / a.sum().clamp_min(1.0)
            loss = loss + cfg.w_l2 * l2 / cfg.multi_sigma
            logs[f"l2_sig{mdraw}"] = float(l2.detach())
            logs[f"sig{mdraw}"] = sig
        logs["l2_0"] = logs.get("l2_sig0", 0.0)
        logs["fine_energy"] = 0.0
    else:
        logs["fine_energy"] = float(dens[-1].mean().detach()) if len(dens) > 1 else 0.0
    # contract v2 bootstrap: distill ĉ toward the (frozen) encoder centroids. Targets may
    # be GT-derived — exactly like the KDE targets — the contract restricts decode INPUTS.
    # Gradient flows ĉ → geometry head → CODES → encoder: this is the pressure that makes
    # the codes carry geometry.
    if out.pred_centers is not None and (cfg.center_distill > 0 or cfg.center_distill_rel > 0):
        dl, rl = 0.0, 0.0
        for j, (ss, ph) in enumerate(zip(out.slots.levels, out.pred_centers)):
            m = ss.keep_mask.unsqueeze(-1).to(ph.dtype)
            err2 = ((ph - ss.centers.detach()) ** 2 * m).sum() / m.sum().clamp_min(1.0)
            dl = dl + err2
            logs[f"center_err_{j}"] = float(err2.detach().sqrt())   # RMS anchor error, canonical units
            if cfg.center_distill_rel > 0:
                # pairwise-distance match (pose-invariant). eps inside sqrt: at init all ĉ
                # coincide (zero-init head) and d‖·‖ at 0 is nan without it.
                pm = (ss.keep_mask.unsqueeze(1) & ss.keep_mask.unsqueeze(2))     # [B,S,S]
                pm = pm & ~torch.eye(pm.shape[-1], dtype=torch.bool, device=pm.device)
                dp = (((ph.unsqueeze(1) - ph.unsqueeze(2)) ** 2).sum(-1) + 1e-8).sqrt()
                de = torch.cdist(ss.centers, ss.centers).detach()
                pmf = pm.to(ph.dtype)
                rerr2 = (((dp - de) ** 2) * pmf).sum() / pmf.sum().clamp_min(1.0)
                rl = rl + rerr2
                logs[f"center_rel_{j}"] = float(rerr2.detach().sqrt())  # RMS pair-distance error
        aux_c = cfg.center_distill * dl + cfg.center_distill_rel * rl
        loss = loss + aux_c
        logs["center_distill"] = float(aux_c.detach())
    # it6.1 global heads (user): each band's latents alone must predict log N and the
    # log PCA-box half-extents — enforced early, generative-time N/scale heads in embryo
    if cfg.physical_frame and getattr(model, "global_head", None) is not None:
        gt_vec = torch.cat([nm.sum(1).to(pos_can.dtype).clamp_min(1.0).log().unsqueeze(1),
                            pos_can.std(dim=1).clamp_min(1e-4).log()], dim=1)   # [B,4]
        gl = 0.0
        for j, ss in enumerate(out.slots.levels):
            predg = model.global_head(ss, j)
            rowm = ss.keep_mask.any(dim=1).to(predg.dtype)      # gated-off rows excluded
            e2 = (((predg - gt_vec) ** 2).mean(dim=1) * rowm).sum() / rowm.sum().clamp_min(1.0)
            gl = gl + e2
            logs[f"ghead_{j}"] = float(e2.detach())
        loss = loss + cfg.global_head * gl
    # VICReg floors on the slot codes (§G, anti-collapse). Applied from EARLY phase 0 (via a
    # ramped floor_scale): the codes collapse to rank 1 by ~step 600, long before a phase-2-only
    # floor would engage. Spatial competition warms instantly (k-means), so an early floor is
    # design-consistent. NB on self-similar data + a Gaussian primitive this props rankme up
    # but the lift is partly cosmetic (self-similar samples give the codes little to encode).
    if floor_scale > 0:
        fl = 0.0
        for ss in out.slots.levels:
            fl = fl + cfg.w_vicreg_var * vicreg_var(ss) + cfg.w_vicreg_cov * vicreg_cov(ss)
        loss = loss + floor_scale * fl
        logs["floor"] = float((floor_scale * fl).detach()) if torch.is_tensor(fl) else 0.0
    # NB: coverage + bounded overlap are STRUCTURAL (Sinkhorn inside the slot forward).
    return loss, logs, out, labels


@torch.no_grad()
def _region_spread(attn, pos_can, node_mask):
    """Mean spatial spread of each slot's argmax-owned nodes (canonical units)."""
    B, S, N = attn.shape
    asg = attn.argmax(dim=1)
    tot, cnt = 0.0, 0
    for b in range(B):
        for s in range(S):
            sel = (asg[b] == s) & node_mask[b]
            if sel.sum() >= 2:
                tot += float(pos_can[b][sel].std(0).mean())
                cnt += 1
    return tot / max(cnt, 1)


@torch.no_grad()
def _gate_one(model: E7Model, data, device) -> dict:
    pos, nm, _ = unpack(data)
    out = model(pos, nm, decode=False)
    anchor = compute_anchor(pos, nm)
    denom = (model.cfg.frame_scale if model.cfg.physical_frame
             else anchor.scale.reshape(-1, 1, 1).clamp_min(1e-8))
    pos_can = to_canonical(pos, out.frame, anchor) / denom
    g = {}
    # PER-BAND partition health (labels = that band's own FPS coarse regions, count = ACTIVE K)
    for lvl, ss in enumerate(out.slots.levels):
        k = int(ss.keep_mask.sum(dim=1).max())                 # batch-max active slots (the it6
        if k == 0:                                             # gate varies per sample; sample-0
            g[f"activeK{lvl}"] = 0.0                           # readout misreports mixed batches)
            continue
        labels = coarse_spatial_labels(pos_can, nm, k)
        _, pnorm = slot_purity(ss.attn, labels, nm)
        g[f"purity{lvl}"] = pnorm
        g[f"overlap{lvl}"] = slot_overlap(ss.attn, ss.keep_mask)
        g[f"spread{lvl}"] = _region_spread(ss.attn, pos_can, nm)
        g[f"activeK{lvl}"] = float(k)
    # SO(3) invariance + reflection parity (band-independent)
    Q, _ = torch.linalg.qr(torch.randn(3, 3, device=device))
    if torch.det(Q) < 0:
        Q[:, 0] = -Q[:, 0]
    o2 = model(torch.einsum("ij,bnj->bni", Q, pos), nm, decode=False)
    d_inv = (o2.enc.node_inv - out.enc.node_inv).abs()
    g["so3_err"] = float(d_inv.max())                      # monitor: extreme-value, flip-sensitive
    g["so3_p999"] = float(d_inv.reshape(-1).quantile(0.999))
    P = torch.diag(torch.tensor([1.0, 1.0, -1.0], device=device))
    oP = model(torch.einsum("ij,bnj->bni", P, pos), nm, decode=False)
    chi = model.encoder.graph_pseudoscalar(out.enc)
    g["refl_flip_err"] = float((chi + model.encoder.graph_pseudoscalar(oP.enc)).abs().max())
    g["n_bands"] = len(out.slots.levels)
    return g


@torch.no_grad()
def evaluate_gate(model: E7Model, loader, cfg: E7Config, device, n_batches: int = 6,
                  max_batch: int = 256) -> dict:
    """Average the gate over several batches — single-batch metrics vary a lot with the
    drawn N / sample, so a one-shot gate is misleadingly noisy. Batches are capped at
    max_batch: the gate's python-loop metrics don't scale to B~2k, and so3_err is a MAX
    (extreme-value) statistic — huge eval batches inflate it via cutoff-boundary edge
    flips without any change in model behavior."""
    model.eval()
    acc = {}
    for _ in range(n_batches):
        data = loader.next(device)
        if data["B"] > max_batch:
            data = {"pos_pad": data["pos_pad"][:max_batch], "B": max_batch, "N": data["N"]}
        for k, v in _gate_one(model, data, device).items():
            acc.setdefault(k, []).append(v)
    model.train()
    return {k: float(sum(v) / len(v)) for k, v in acc.items()}


def _gate_verdict(g: dict) -> bool:
    nb = int(round(g["n_bands"]))
    # SO(3): gate on p99.9, not max — the hard `dist<cutoff` mask makes the max an
    # extreme-value statistic of boundary edge flips (measured at N=512/deg~50: ONE
    # flipped edge under a rotation jumps a neighbor-stat channel by 6.5/52≈0.125
    # while p99.9 stays ~2e-4 and fp-only max <= ~2e-3). Max stays logged as so3_err.
    ok = g.get("so3_p999", g["so3_err"]) < 1e-3 and g["refl_flip_err"] < 1e-4
    for lvl in range(nb):
        p = g.get(f"purity{lvl}")                        # absent = band content-gated OFF
        if p is not None:                                # at every evaluated N (it6)
            ok = ok and p >= 0.30                        # each band partitions coherently
    # scale separation: coarse bands own strictly larger regions than finer ones
    # (compare consecutive bands that were both ACTIVE somewhere)
    spreads = [(lvl, g[f"spread{lvl}"]) for lvl in range(nb) if f"spread{lvl}" in g]
    for (_, a), (_, b) in zip(spreads, spreads[1:]):
        ok = ok and a > b
    return ok


def _gate_str(g: dict) -> str:
    nb = int(round(g["n_bands"]))
    bands = "  ".join(
        (f"B{l}[pur={g[f'purity{l}']:.2f} ovl={g[f'overlap{l}']:.2f} "
         f"spread={g[f'spread{l}']:.2f}]") if f"purity{l}" in g else f"B{l}[OFF]"
        for l in range(nb))
    return (f"{bands}  so3_p999={g.get('so3_p999', float('nan')):.0e} "
            f"(max={g['so3_err']:.0e}) refl={g['refl_flip_err']:.0e}")


# ─────────────────────────────── main ───────────────────────────────────────
def _lr_at(step, cfg: E7Config):
    if step < cfg.warmup:
        return cfg.lr * (step + 1) / cfg.warmup
    t = (step - cfg.warmup) / max(cfg.steps - cfg.warmup, 1)
    return 0.5 * cfg.lr * (1 + math.cos(math.pi * min(t, 1.0)))


# ── behavioral checklist: what must VISIBLY change at each phase boundary (INTEGRATION test) ──
_PHASE_SPEC = {
    0: "COARSE competition partitions (purity off chance, overlap bounded, activeK sane); only band 0 scored",
    1: "FINE band unlocks — n_scored→all, fine_energy rises, fine-band residual becomes non-trivial",
    2: "VICReg FLOOR at full strength (NB it ramps from step 0 over the first 10% of the run — "
       "see floor_scale; ARCHITECTURE.md B12); observe, don't DRIVE: rankme/purity must NOT jump",
}


def main(argv: Optional[list] = None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--p0", type=int, default=400)          # steps per phase (short: integration, not training)
    ap.add_argument("--p1", type=int, default=400)
    ap.add_argument("--p2", type=int, default=400)
    ap.add_argument("--backend", default="cuet")
    ap.add_argument("--bank", default="data/bank_e7big.pt")  # point-cloud bank (galaxus is the target source)
    ap.add_argument("--batch", type=int, default=48)
    ap.add_argument("--primitive", default="anisotropic")   # STABLE primitive first; field is a 2nd run
    ap.add_argument("--n-lo", type=int, default=32)
    ap.add_argument("--n-hi", type=int, default=64)
    ap.add_argument("--cutoff", type=float, default=1.0)       # radius-graph cutoff in BANK units (T3):
                                                               # DarkStar Mpc banks need ~2x NN spacing (~4.3)
    ap.add_argument("--edge-knn", type=int, default=0)         # it11: kNN-union isolation fallback (galaxy: 3)
    ap.add_argument("--agg", type=int, default=1)              # micro-batches (each its own N) accumulated
                                                               # per optimizer step — mixes scales per update
    ap.add_argument("--points-per-batch", type=int, default=0)  # >0: batch(N)=clamp(ppb/N, 4, --batch);
                                                               # equalizes micro-batch cost across N=8..512
    ap.add_argument("--cross-weight", type=float, default=0.0)  # T2: weight of the finest target in the
                                                               # band-0 loss (envelope leaves room in voids)
    ap.add_argument("--kernels", type=int, default=1)          # Gaussians per slot (fine-band coverage)
    ap.add_argument("--sinkhorn-iters", type=int, default=3)   # transport balance vs grown content logits
    # ── contract v2 (it5): decoder-predicted anchors ──
    ap.add_argument("--pos-in-values", action="store_true")   # coords into the slot value path (codes CAN carry geometry)
    ap.add_argument("--predict-centers", action="store_true")  # kernels anchor on ĉ=geometry(codes), not encoder centroids
    ap.add_argument("--center-distill", type=float, default=0.5)   # aux ‖ĉ − sg(c_enc)‖² weight
    ap.add_argument("--center-distill-rel", type=float, default=0.0)  # pose-invariant pair-distance distill
    ap.add_argument("--geo-dim", type=int, default=0)          # geometry-head width (0 = slot_dim)
    # ── it6: physical-scale semantics ──
    ap.add_argument("--physical-frame", action="store_true")  # NO per-sample scale norm; σ/jitter CLI in Mpc
    ap.add_argument("--frame-scale", type=float, default=10.0)  # global numerics divisor (Mpc)
    ap.add_argument("--band-gate-gamma", type=float, default=3.0)
    ap.add_argument("--cap-gate-eta", type=float, default=0.5)  # fine-σ scoring gate (0 disables)
    ap.add_argument("--cap-gate-mode", default="hard", choices=["hard", "soft"])
    ap.add_argument("--target-norm", default="mean", choices=["mean", "mass"])
    ap.add_argument("--global-head", type=float, default=0.0)  # per-band logN+extents aux weight
    ap.add_argument("--multi-sigma", type=int, default=0)      # M variational-σ draws (0 = band-tied)
    ap.add_argument("--sigma-responsibility", type=float, default=0.0)  # θ: band renders iff σ_b >= θ·σ_draw
    ap.add_argument("--objective", default="multi_sigma", choices=["multi_sigma", "pyramid"])
    # ── it10: cumulative/innovation composition via transport (CUMULATIVE_SPEC.md) ──
    ap.add_argument("--compose", default="views", choices=["views", "transport"])
    ap.add_argument("--children", type=int, default=4)         # c children per prefix kernel
    ap.add_argument("--child-alpha", type=float, default=2.0)  # Mahalanobis offset reach
    ap.add_argument("--child-frac-floor", type=float, default=0.0)  # T18 revival floor (v2)
    ap.add_argument("--child-centroid", action="store_true")   # RG bookkeeping ONLY
    ap.add_argument("--child-width-mode", default="parent", choices=["parent", "band"])
    ap.add_argument("--base-mass-renorm", action="store_true")  # zero-query exact R1 (v2)
    ap.add_argument("--pyr-kl", type=float, default=1.0)
    ap.add_argument("--pyr-nll", type=float, default=0.1)
    ap.add_argument("--pyr-cons", type=float, default=0.1)
    ap.add_argument("--pyr-mass", type=float, default=0.3)     # analytic per-band mass calibration
    ap.add_argument("--pyr-sigma-jitter", type=float, default=1.5)
    ap.add_argument("--nll-eps", type=float, default=1e-4)
    ap.add_argument("--density-checkpoint", action="store_true")  # recompute query×kernel renders
    ap.add_argument("--width-sigmoid", action="store_true")    # audit fix: no clamp freeze (new runs)
    ap.add_argument("--mace-bounded", action="store_true")     # it9 hardening (new runs)
    ap.add_argument("--encoder-cuet-layers", type=int, default=99)  # hybrid depth: K equivariant, rest agg
    ap.add_argument("--struct-weight", type=float, default=0.0)     # prong 5: siamese structure trunk
    ap.add_argument("--struct-steps", type=int, default=5)
    ap.add_argument("--struct-max-graphs", type=int, default=8)
    ap.add_argument("--struct-pair-budget", type=int, default=1 << 19)  # K·N² activation cap (profiled:
                                                               # 2^20 = OOM cliff at n_sel=512)
    ap.add_argument("--struct-no-checkpoint", action="store_true")  # disable step checkpointing (A/B only)
    # ── it12: unified σ-anneal trunk + scale-anchored band reads ──
    ap.add_argument("--struct-objective", default="chamfer", choices=["chamfer", "anneal"])
    ap.add_argument("--struct-init", default="blob", choices=["blob", "cascade"])
    ap.add_argument("--struct-sigma-end-nn", type=float, default=0.3)
    # it13 contract repair (e7/specs/it13_contract_repair_plan.md)
    ap.add_argument("--mass-param", default="amplitude", choices=["amplitude", "fraction"])
    ap.add_argument("--struct-bound", default="gt", choices=["gt", "pred", "none"])
    ap.add_argument("--band-tap", type=int, nargs="+", default=None)      # e.g. 4 1 -1
    ap.add_argument("--band-read-cutoffs", type=float, nargs="+", default=None)  # BANK units
    ap.add_argument("--band-read-mode", default="augment", choices=["augment", "sliced"])
    ap.add_argument("--band-phys-mask", action="store_true")
    ap.add_argument("--gate-content", default="off", choices=["off", "weights"])
    ap.add_argument("--slot-adaptive-exp", type=float, nargs="+", default=None)  # e.g. 0.667 0.667 1.0
    ap.add_argument("--ragged", action="store_true")           # it7: mixed-N ragged micros (train path);
    ap.add_argument("--ragged-per-n", type=int, default=24)    # gate/probe/figures stay on the dense path
    ap.add_argument("--encoder-depth", type=int, default=0)    # it8: MP layers after the hop-1 featurizer
    ap.add_argument("--encoder-mp-hidden", type=int, default=128)
    ap.add_argument("--encoder-arch", default="painn", choices=["painn", "mace"])
    ap.add_argument("--mace-channels", type=int, default=16)
    ap.add_argument("--resume", default="")                    # checkpoint path: load model+opt,
                                                               # continue from its step (RNG streams
                                                               # restart — acceptable, documented)
    ap.add_argument("--center-alpha-end", type=int, default=0)     # step where the c_enc→ĉ blend hits α=1 (0 = end of P1)
    ap.add_argument("--level-mask-prob", type=float, default=0.3)  # 0 → all bands scored every P1+ step
                                                               # (kills the tri-modal loss noise; the mask
                                                               # only drops fine-band grads ~30% of steps)
    ap.add_argument("--warmup", type=int, default=100)
    ap.add_argument("--bands", type=int, nargs="+", default=None)          # e.g. 3 12 24; overrides --kc/--kf
    ap.add_argument("--region-sigmas", type=float, nargs="+", default=None)
    ap.add_argument("--target-sigmas", type=float, nargs="+", default=None)
    ap.add_argument("--no-probe", action="store_true")         # skip the fixed probe eval (probe.py)
    ap.add_argument("--query-jitter", type=float, default=0.15)  # query spread around GT positions;
                                                               # must shrink toward the finest target σ
                                                               # (σ=0.025 is invisible to jitter 0.15)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--floor-var", type=float, default=0.005)  # gentle FLOOR (was 0.02 = drove rankme; §G)
    ap.add_argument("--floor-cov", type=float, default=0.0005)
    # ── model-size knobs (fill the card; sized empirically to ~26GB at B256/N256) ──
    ap.add_argument("--c0e", type=int, default=32)             # invariant width (routing=c0e-8, physical=8)
    ap.add_argument("--num-rbf", type=int, default=16)
    ap.add_argument("--slot-dim", type=int, default=64)
    ap.add_argument("--n-query", type=int, default=512)
    ap.add_argument("--kc", type=int, default=3)               # coarse band kmax
    ap.add_argument("--kf", type=int, default=12)              # fine band kmax
    ap.add_argument("--eval-every", type=int, default=200)
    ap.add_argument("--fig-every", type=int, default=2000)     # save HTML figures + checkpoint every N steps
    ap.add_argument("--name", default="e7run")                # run dir e7/runs/<name>/
    ap.add_argument("--no-wandb", action="store_true")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    if a.agg < 1:
        ap.error(f"--agg must be >= 1 (got {a.agg})")
    if a.density_checkpoint and a.objective != "pyramid":
        ap.error("--density-checkpoint requires --objective pyramid")

    torch.manual_seed(a.seed)
    bands = tuple(a.bands) if a.bands else (a.kc, a.kf)
    rsig = tuple(a.region_sigmas) if a.region_sigmas else ((0.8, 0.3) if len(bands) == 2 else None)
    tsig = tuple(a.target_sigmas) if a.target_sigmas else ((0.5, 0.16) if len(bands) == 2 else None)
    if rsig is None or tsig is None or not (len(bands) == len(rsig) == len(tsig)):
        ap.error("--bands needs --region-sigmas/--target-sigmas of equal length (defaults only for 2 bands)")
    if a.physical_frame:
        # CLI σ / jitter are Mpc under --physical-frame; internal canonical unit = Mpc/frame_scale
        rsig = tuple(s / a.frame_scale for s in rsig)
        tsig = tuple(s / a.frame_scale for s in tsig)
        a.query_jitter = a.query_jitter / a.frame_scale
    cfg = E7Config(backend=a.backend, bank_path=a.bank, lr=a.lr, decoder_primitive=a.primitive,
                   eval_every=a.eval_every, seed=a.seed, cutoff=a.cutoff,
                   edge_knn_fallback=a.edge_knn,
                   kernels_per_slot=a.kernels, slot_sinkhorn_iters=a.sinkhorn_iters,
                   level_mask_prob=a.level_mask_prob, warmup=a.warmup, query_jitter=a.query_jitter,
                   c0e=a.c0e, routing_dim=a.c0e - 8, physical_dim=8,
                   num_rbf=a.num_rbf, moment_bins=min(8, a.num_rbf), slot_dim=a.slot_dim,
                   n_query=a.n_query, band_kmax=bands,
                   band_region_sigma=rsig, band_target_sigma=tsig, band_weight=(1.0,) * len(bands),
                   pos_in_values=a.pos_in_values, predict_centers=a.predict_centers,
                   center_distill=a.center_distill, center_distill_rel=a.center_distill_rel,
                   geo_dim=a.geo_dim, physical_frame=a.physical_frame,
                   frame_scale=a.frame_scale, band_gate_gamma=a.band_gate_gamma,
                   cap_gate_eta=a.cap_gate_eta, cap_gate_mode=a.cap_gate_mode,
                   target_norm=a.target_norm,
                   global_head=a.global_head, multi_sigma=a.multi_sigma,
                   sigma_responsibility=a.sigma_responsibility,
                   objective=a.objective, pyr_kl=a.pyr_kl, pyr_nll=a.pyr_nll,
                   pyr_cons=a.pyr_cons, pyr_mass=a.pyr_mass,
                   compose=a.compose, children_per_kernel=a.children,
                   child_offset_alpha=a.child_alpha,
                   child_frac_floor=a.child_frac_floor,
                   child_centroid=a.child_centroid,
                   child_width_mode=a.child_width_mode,
                   base_mass_renorm=a.base_mass_renorm,
                   pyr_sigma_jitter=a.pyr_sigma_jitter,
                   nll_eps=a.nll_eps, density_checkpoint=a.density_checkpoint,
                   width_sigmoid=a.width_sigmoid,
                   mace_bounded=a.mace_bounded,
                   encoder_cuet_layers=a.encoder_cuet_layers,
                   struct_weight=a.struct_weight, struct_steps=a.struct_steps,
                   struct_max_graphs=a.struct_max_graphs,
                   struct_pair_budget=a.struct_pair_budget,
                   struct_checkpoint=not a.struct_no_checkpoint,
                   struct_objective=a.struct_objective, struct_init=a.struct_init,
                   struct_sigma_end_nn=a.struct_sigma_end_nn,
                   mass_param=a.mass_param, struct_bound=a.struct_bound,
                   band_tap=tuple(a.band_tap) if a.band_tap else (),
                   band_read_cutoffs=(tuple(a.band_read_cutoffs)
                                      if a.band_read_cutoffs else None),
                   band_read_mode=a.band_read_mode,
                   band_phys_mask=a.band_phys_mask, gate_content=a.gate_content,
                   slot_adaptive_exp=(tuple(a.slot_adaptive_exp)
                                      if a.slot_adaptive_exp else 2.0 / 3.0),
                   encoder_depth=a.encoder_depth, encoder_mp_hidden=a.encoder_mp_hidden,
                   encoder_arch=a.encoder_arch, mace_channels=a.mace_channels,
                   w_vicreg_var=a.floor_var, w_vicreg_cov=a.floor_cov)  # floor TARGETS (ramped from step 0, B12)
    cfg.n_range = (a.n_lo, a.n_hi)
    device = torch.device(a.device)
    model = E7Model(cfg).to(device)
    loader = build_loader(cfg, device, a.batch, a.points_per_batch)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    total = a.p0 + a.p1 + a.p2
    cfg.steps = total   # ARCHITECTURE.md B2: LR cosine horizon must match the ACTUAL run length

    def phase_of(step):
        return 0 if step < a.p0 else (1 if step < a.p0 + a.p1 else 2)

    rloader = (RaggedSampler(cfg.bank_path, device, cfg.seed + 1, cfg.n_range,
                             a.ragged_per_n) if a.ragged else None)
    rl = RunLogger(a.name, cfg, use_wandb=not a.no_wandb)
    probes = None
    if not a.no_probe:
        from .probe import ProbeSet, probe_eval as _probe_eval
        probes = ProbeSet(cfg, device, loader.bank)
        rl.log(f"[e7-run] probe set: {len(probes.entries)} fixed (source,N) entries "
               f"(train + held-out views); metrics -> metrics.jsonl")
    alpha_end = a.center_alpha_end if a.center_alpha_end != 0 else (a.p0 + a.p1)   # -1 => α=1 always
    rl.log(f"[e7-run] backend={model.backend.name} params={sum(p.numel() for p in model.parameters())/1e6:.2f}M "
           f"primitive={a.primitive} bands={[s.kmax for s in model.band_specs]} N∈{cfg.n_range} batch={a.batch} "
           f"cutoff={cfg.cutoff} agg={a.agg} ppb={a.points_per_batch} "
           f"xw={a.cross_weight} K={a.kernels} sink={a.sinkhorn_iters}")
    if cfg.predict_centers:
        rl.log(f"[e7-run] CONTRACT V2: decoder-predicted anchors (pos_in_values={cfg.pos_in_values} "
               f"distill={cfg.center_distill} α→1 @ step {alpha_end}); encoder centers leave the "
               f"decode path at α=1 — watch center_err_* fall and probe R² recover")
    rl.log(f"[e7-run] phase steps: P0={a.p0} P1={a.p1} P2={a.p2} (total {total})")
    for p in (0, 1, 2):
        rl.log(f"           phase {p}: {_PHASE_SPEC[p]}")

    def _fig_and_ckpt(step, tag):
        data = loader.next(device)
        pos, nm, _ = unpack(data)
        try:
            for key, path in save_figures(model, pos, nm, rl.dir, step).items():
                rl.figure(step, key, path)
        except Exception as e:      # viz must never kill a run
            rl.log(f"[runlog] figure failed @ {step}: {e}")
        try:                        # it12: one recon html across ALL N (slider)
            from .viz_html import save_figures_multi_n
            batches = {}
            for n in sorted(loader.bank):
                d = loader.next(device, force_n=n)
                p_, m_, _ = unpack(d)
                batches[n] = (p_[:1], m_[:1])
            rl.figure(step, "reconstruction_multiN",
                      save_figures_multi_n(model, batches, rl.dir, step))
        except Exception as e:
            rl.log(f"[runlog] multiN figure failed @ {step}: {e}")
        model.train()               # save_figures eval()s the model; a failure above must not leave it in eval
        try:
            from .viz_curves import render as _render_curves
            _render_curves(rl.dir)
        except Exception as e:
            rl.log(f"[runlog] curves failed @ {step}: {e}")
        rl.checkpoint(model, opt, step, cfg, tag=tag)

    start_step = 0
    if a.resume:
        ck = torch.load(_resolve(a.resume), map_location=device, weights_only=False)
        model.load_state_dict(ck["model"], strict=True)
        if "opt" in ck:
            opt.load_state_dict(ck["opt"])
        start_step = int(ck.get("step", 0))
        rl.log(f"[resume] {a.resume} → continuing at step {start_step} "
               f"(RNG streams restart; curves dedupe keep-last)")

    last_phase = -1
    for step in range(start_step, total):
        ph = phase_of(step)
        phase_boundary = ph != last_phase
        floor_scale = min(1.0, step / max(int(0.10 * total), 1))    # floor ramps in from the START (collapse is in P0)
        for pg in opt.param_groups:
            pg["lr"] = _lr_at(step, cfg)
        if phase_boundary:        # ── PHASE BOUNDARY: log active objective + snapshot ──
            if a.ragged:          # it8 hang lesson: dense N=512 gate draws at the default
                torch.cuda.empty_cache() if device.type == "cuda" else None
            g = evaluate_gate(model, loader, cfg, device,
                              max_batch=64 if a.ragged else 256)
            rl.log(f"\n=== ENTER PHASE {ph} @ step {step} ===  {_PHASE_SPEC[ph]}")
            rl.log(f"    active objective: bands scored = {'[0]' if ph == 0 else 'ALL'}, "
                   f"floor = {floor_scale:.2f}·{cfg.w_vicreg_var} (var) / {cfg.w_vicreg_cov} (cov)")
            rl.log(f"    behavior now: {_gate_str(g)}")
            rl.metrics(step, {"phase": ph, **{k: v for k, v in g.items() if isinstance(v, (int, float))}})
            if probes is not None:      # probe datapoint AT the boundary — the curves exist
                rl.metrics(step, _probe_eval(model, probes, cfg))   # to show what changes here
            if step > 0:
                _fig_and_ckpt(step, tag=f"enter_p{ph}")
            last_phase = ph

        # micro-batch aggregation: --agg draws (each a fresh random N) accumulate into one
        # optimizer step, so a single update sees several scales; agg=1 == original behavior.
        opt.zero_grad(set_to_none=True)
        # α ramp; --center-alpha-end -1 => α=1 from step 0 (scaffold-free: encoder
        # centroids NEVER enter the decode path; distill-only bootstrap)
        calpha = (1.0 if (not cfg.predict_centers or alpha_end < 0)
                  else min(1.0, step / max(alpha_end, 1)))
        if a.ragged:                                            # it7: one mixed-N ragged micro/step
            if step % 500 == 250:
                # fragmentation-livelock defense (two 50k stalls at ~27.7GiB steady
                # state): multi-σ draws allocate varying shapes every step; flush
                # the cache periodically so retries never spiral
                torch.cuda.empty_cache()
            rb = rloader.next()
            _stepfn = (phase0_step_pyramid if cfg.objective == "pyramid"
                       else phase0_step_ragged)
            loss, logs, r_slots = _stepfn(model, rb, cfg, phase=ph,
                                          floor_scale=floor_scale,
                                          center_alpha=calpha)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            opt.step()
            if step % 100 == 0:
                rk = rankme(r_slots[0])
                rl.log(f"[P{ph} {step:6d}] loss={float(loss):.4f} n_scored={logs['n_scored']} "
                       f"rankme={rk:.2f} (ragged)")
                rl.metrics(step, {"phase": ph, "loss": float(loss), "rankme": rk,
                                  "center_alpha": calpha, "lr": _lr_at(step, cfg),
                                  **{k: v for k, v in logs.items()
                                     if isinstance(v, (int, float)) and k.startswith(
                                         ("l2_", "kl_", "nll", "mass_", "cons_", "act_frac_", "center_",
                                          "cap_", "ghead_", "sig", "floor", "struct_", "gate_", "efloor_"))}})
            if step > 0 and step % cfg.eval_every == 0 and not phase_boundary:
                # dense eval path — deep encoders spike memory on N=512 gate draws
                # (allocator livelock hung it8_mace_full50k at 9000): flush the
                # training cache and cap the gate batch
                torch.cuda.empty_cache()
                g = evaluate_gate(model, loader, cfg, device, max_batch=64)
                rl.metrics(step, {k: v for k, v in g.items() if isinstance(v, (int, float))})
                if probes is not None:
                    rl.metrics(step, _probe_eval(model, probes, cfg))
                torch.cuda.empty_cache()
            if step > 0 and step % a.fig_every == 0:
                _fig_and_ckpt(step, tag="")
            continue
        loss_sum, agg_logs, agg_cnt = 0.0, {}, {}
        for _ in range(a.agg):
            data = loader.next(device)
            loss, logs, out, labels = phase0_step(model, data, cfg, phase=ph, floor_scale=floor_scale,
                                                  cross_weight=a.cross_weight, center_alpha=calpha)
            (loss / a.agg).backward()
            loss_sum += float(loss.detach())
            for k, v in logs.items():           # numeric logs averaged over PRESENT micro-batches
                if isinstance(v, (int, float)):  # (l2_1 is absent on level-masked draws — dividing
                    agg_logs[k] = agg_logs.get(k, 0.0) + v          # by a.agg would deflate it)
                    agg_cnt[k] = agg_cnt.get(k, 0) + 1
        logs = {k: v / agg_cnt[k] for k, v in agg_logs.items()}
        loss = loss_sum / a.agg                 # NB out.aux (rankme/activeK) is the LAST micro-batch's
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
        opt.step()

        if step % 100 == 0:
            rl.log(f"[P{ph} {step:6d}] loss={float(loss):.4f} n_scored={logs['n_scored']} "
                   f"fine_energy={logs['fine_energy']:.4f} floor={logs.get('floor',0.0):.4f} "
                   f"rankme={out.aux['rankme']:.2f} activeK={out.aux['active_k']:.2f}")
            rl.metrics(step, {"phase": ph, "loss": float(loss), "n_scored": logs["n_scored"],
                              "fine_energy": logs["fine_energy"], "floor": logs.get("floor", 0.0),
                              "rankme": out.aux["rankme"], "active_k": out.aux["active_k"],
                              "lr": _lr_at(step, cfg), "center_alpha": calpha,
                              **{k: v for k, v in logs.items()
                                 if k.startswith(("l2_", "center_", "act_frac_"))}})
        if step > 0 and step % cfg.eval_every == 0 and not phase_boundary:
            # (B11: the phase-boundary block above just ran this same gate)
            g = evaluate_gate(model, loader, cfg, device)
            rl.metrics(step, {k: v for k, v in g.items() if isinstance(v, (int, float))})
            if probes is not None:
                rl.metrics(step, _probe_eval(model, probes, cfg))
        if step > 0 and step % a.fig_every == 0:
            _fig_and_ckpt(step, tag="")

    g = evaluate_gate(model, loader, cfg, device)
    rl.log(f"\n[e7-run] FINAL behavior: {_gate_str(g)}")
    rl.metrics(total, {k: v for k, v in g.items() if isinstance(v, (int, float))})
    if probes is not None:
        rl.metrics(total, _probe_eval(model, probes, cfg))
    _fig_and_ckpt(total, tag="final")
    rl.log("[e7-run] read this run as: did the gears mesh + phases sequence (behavioral), NOT as a metric.")
    rl.close()


if __name__ == "__main__":
    main()
