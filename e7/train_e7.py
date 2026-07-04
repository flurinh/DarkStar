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
from typing import Optional

import torch

from .config import E7Config
from .model import E7Model
from .anchor import compute_anchor
from .canonical_frame import canonical_frame, to_canonical
from .losses import (smoothed_target_density, density_l2_loss, vicreg_var, vicreg_cov,
                     rankme, slot_purity, slot_overlap, active_k)
from .density_decoder import eval_density
from .runlog import RunLogger
from .viz_html import save_figures


# ─────────────────────────────── data ───────────────────────────────────────
def _resolve(path: str) -> str:
    import os
    if os.path.isabs(path) or os.path.exists(path):
        return path
    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # autoencoder/
    cand = os.path.join(repo, path)
    return cand if os.path.exists(cand) else path


class E7Sampler:
    """Lightweight GPU-resident bank sampler for E7 — returns pos_pad ONLY. Skips the
    radius-graph the old loader built every step (E7's encoder recomputes its own dense
    edges and never reads edge_index → that graph was pure wasted compute)."""

    def __init__(self, path, device, seed, n_range, batch):
        import numpy as np
        d = torch.load(_resolve(path), weights_only=False)
        self.bank = {int(n): P.to(device) for n, P in d["bank"].items()}
        del d
        self.dev = device
        self.rng = np.random.default_rng(seed)
        self.n_range = n_range
        self.batch = batch

    def next(self, device=None, force_n=None):
        lo, hi = self.n_range
        ns = [n for n in self.bank if lo <= n <= hi]
        n = int(force_n) if force_n is not None else int(ns[self.rng.integers(len(ns))])
        P = self.bank[n]
        idx = torch.as_tensor(self.rng.integers(0, P.shape[0], size=self.batch),
                              dtype=torch.long, device=self.dev)
        return {"pos_pad": P[idx], "B": self.batch, "N": n}


def build_loader(cfg: E7Config, device, batch: int):
    return E7Sampler(cfg.bank_path, device, cfg.seed, cfg.n_range, batch)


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


def sample_query(pos_can: torch.Tensor, n_query: int, jitter: float, bbox_frac: float) -> torch.Tensor:
    """Canonical-frame eval points: jittered particle positions ⊕ uniform bbox fill."""
    B, N, _ = pos_can.shape
    dev = pos_can.device
    n_bbox = int(n_query * bbox_frac)
    n_part = n_query - n_bbox
    idx = torch.randint(0, N, (B, n_part), device=dev)
    part = torch.gather(pos_can, 1, idx.unsqueeze(-1).expand(B, n_part, 3))
    part = part + jitter * torch.randn(B, n_part, 3, device=dev)
    lo = pos_can.amin(dim=1, keepdim=True)
    hi = pos_can.amax(dim=1, keepdim=True)
    bbox = lo + torch.rand(B, n_bbox, 3, device=dev) * (hi - lo)
    return torch.cat([part, bbox], dim=1)


# ─────────────────────────────── step / eval ────────────────────────────────
def phase0_step(model: E7Model, data, cfg: E7Config, phase: int = 2, floor_scale: float = 0.0):
    pos, nm, labels = unpack(data)
    anchor = compute_anchor(pos, nm)
    frame = canonical_frame(pos, anchor)
    # normalized canonical units throughout (matches slot centers + the scale-free σ=k^(-1/3) rule)
    pos_can = to_canonical(pos, frame, anchor) / anchor.scale.reshape(-1, 1, 1).clamp_min(1e-8)
    query = sample_query(pos_can, cfg.n_query, cfg.query_jitter, cfg.query_bbox_frac)
    out = model(pos, nm, anchor=anchor, query=query, frame=frame)   # B11: reuse, no double eigh

    specs = model.band_specs
    # per-band CUMULATIVE LOW-PASS targets (unit-mean normalized so bands are same scale):
    # coarse = heavily smoothed (envelope), fine = lightly smoothed (detail).
    targets = [smoothed_target_density(pos_can, query, nm, (s.target_sigma or cfg.target_sigma))
               for s in specs]
    # PHASE gating (the thing this run tests): phase 0 scores the COARSE band only; phase 1+
    # unlocks the fine bands. Band count is FIXED in the model — only what's SCORED ramps —
    # which structurally avoids a band-count-change crash at the boundary.
    if phase == 0:
        n_use = 1
    else:
        n_use = len(specs)
        if n_use > 1 and float(torch.rand(())) < cfg.level_mask_prob:  # level-mask still active P1+
            n_use = 1
    # RESIDUAL-DETACH (boosting): band j is scored on target_j given the FROZEN prediction
    # of bands 0..j-1, so it can only supply the positive residual the coarse bands left.
    dens = list(out.dec.density_at_query)                     # per-band densities (primitive-agnostic)
    loss, logs = 0.0, {"phase": phase, "n_scored": n_use}
    cum_det = None
    for j in range(n_use):
        pred = dens[j] if cum_det is None else dens[j] + cum_det
        l2 = density_l2_loss(pred, targets[j].target).mean()
        w = getattr(specs[j], "weight", 1.0)
        loss = loss + w * cfg.w_l2 * l2
        logs[f"l2_{j}"] = float(l2.detach())
        cum_det = dens[j].detach() if cum_det is None else cum_det + dens[j].detach()
    logs["l2_0"] = logs.get("l2_0", 0.0)
    # (B4: the hardcoded logs["mmd_0"]=0.0 fake is gone — density_mmd_loss
    # exists in losses.py but is deliberately NOT wired into this step.)
    logs["fine_energy"] = float(dens[-1].mean().detach()) if len(dens) > 1 else 0.0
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
    pos_can = to_canonical(pos, out.frame, anchor) / anchor.scale.reshape(-1, 1, 1).clamp_min(1e-8)
    g = {}
    # PER-BAND partition health (labels = that band's own FPS coarse regions, count = ACTIVE K)
    for lvl, ss in enumerate(out.slots.levels):
        k = int(ss.keep_mask[0].sum())                         # active slots (size-adaptive)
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
    g["so3_err"] = float((o2.enc.node_inv - out.enc.node_inv).abs().max())
    P = torch.diag(torch.tensor([1.0, 1.0, -1.0], device=device))
    oP = model(torch.einsum("ij,bnj->bni", P, pos), nm, decode=False)
    chi = model.encoder.graph_pseudoscalar(out.enc)
    g["refl_flip_err"] = float((chi + model.encoder.graph_pseudoscalar(oP.enc)).abs().max())
    g["n_bands"] = len(out.slots.levels)
    return g


@torch.no_grad()
def evaluate_gate(model: E7Model, loader, cfg: E7Config, device, n_batches: int = 6) -> dict:
    """Average the gate over several batches — single-batch metrics vary a lot with the
    drawn N / sample, so a one-shot gate is misleadingly noisy."""
    model.eval()
    acc = {}
    for _ in range(n_batches):
        for k, v in _gate_one(model, loader.next(device), device).items():
            acc.setdefault(k, []).append(v)
    model.train()
    return {k: float(sum(v) / len(v)) for k, v in acc.items()}


def _gate_verdict(g: dict) -> bool:
    nb = int(round(g["n_bands"]))
    ok = g["so3_err"] < 1e-3 and g["refl_flip_err"] < 1e-4
    for lvl in range(nb):
        ok = ok and g[f"purity{lvl}"] >= 0.30            # each band partitions coherently
    # scale separation: coarse bands own strictly larger regions than finer ones
    for lvl in range(nb - 1):
        ok = ok and g[f"spread{lvl}"] > g[f"spread{lvl + 1}"]
    return ok


def _gate_str(g: dict) -> str:
    nb = int(round(g["n_bands"]))
    bands = "  ".join(f"B{l}[pur={g[f'purity{l}']:.2f} ovl={g[f'overlap{l}']:.2f} "
                      f"spread={g[f'spread{l}']:.2f}]" for l in range(nb))
    return f"{bands}  so3={g['so3_err']:.0e} refl={g['refl_flip_err']:.0e}"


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

    torch.manual_seed(a.seed)
    cfg = E7Config(backend=a.backend, bank_path=a.bank, lr=a.lr, decoder_primitive=a.primitive,
                   eval_every=a.eval_every, seed=a.seed,
                   c0e=a.c0e, routing_dim=a.c0e - 8, physical_dim=8,
                   num_rbf=a.num_rbf, moment_bins=min(8, a.num_rbf), slot_dim=a.slot_dim,
                   n_query=a.n_query, band_kmax=(a.kc, a.kf),
                   band_region_sigma=(0.8, 0.3), band_target_sigma=(0.5, 0.16),
                   w_vicreg_var=a.floor_var, w_vicreg_cov=a.floor_cov)  # floor TARGETS (ramped from step 0, B12)
    cfg.n_range = (a.n_lo, a.n_hi)
    device = torch.device(a.device)
    model = E7Model(cfg).to(device)
    loader = build_loader(cfg, device, a.batch)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    total = a.p0 + a.p1 + a.p2
    cfg.steps = total   # ARCHITECTURE.md B2: LR cosine horizon must match the ACTUAL run length

    def phase_of(step):
        return 0 if step < a.p0 else (1 if step < a.p0 + a.p1 else 2)

    rl = RunLogger(a.name, cfg, use_wandb=not a.no_wandb)
    rl.log(f"[e7-run] backend={model.backend.name} params={sum(p.numel() for p in model.parameters())/1e6:.2f}M "
           f"primitive={a.primitive} bands={[s.kmax for s in model.band_specs]} N∈{cfg.n_range} batch={a.batch}")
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
        rl.checkpoint(model, opt, step, cfg, tag=tag)

    last_phase = -1
    for step in range(total):
        ph = phase_of(step)
        phase_boundary = ph != last_phase
        floor_scale = min(1.0, step / max(int(0.10 * total), 1))    # floor ramps in from the START (collapse is in P0)
        for pg in opt.param_groups:
            pg["lr"] = _lr_at(step, cfg)
        if phase_boundary:        # ── PHASE BOUNDARY: log active objective + snapshot ──
            g = evaluate_gate(model, loader, cfg, device)
            rl.log(f"\n=== ENTER PHASE {ph} @ step {step} ===  {_PHASE_SPEC[ph]}")
            rl.log(f"    active objective: bands scored = {'[0]' if ph == 0 else 'ALL'}, "
                   f"floor = {floor_scale:.2f}·{cfg.w_vicreg_var} (var) / {cfg.w_vicreg_cov} (cov)")
            rl.log(f"    behavior now: {_gate_str(g)}")
            rl.metrics(step, {"phase": ph, **{k: v for k, v in g.items() if isinstance(v, (int, float))}})
            if step > 0:
                _fig_and_ckpt(step, tag=f"enter_p{ph}")
            last_phase = ph

        data = loader.next(device)
        loss, logs, out, labels = phase0_step(model, data, cfg, phase=ph, floor_scale=floor_scale)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
        opt.step()

        if step % 100 == 0:
            rl.log(f"[P{ph} {step:6d}] loss={float(loss):.4f} n_scored={logs['n_scored']} "
                   f"fine_energy={logs['fine_energy']:.4f} floor={logs.get('floor',0.0):.4f} "
                   f"rankme={out.aux['rankme']:.2f} activeK={out.aux['active_k']:.2f}")
            rl.metrics(step, {"phase": ph, "loss": float(loss), "n_scored": logs["n_scored"],
                              "fine_energy": logs["fine_energy"], "floor": logs.get("floor", 0.0),
                              "rankme": out.aux["rankme"], "active_k": out.aux["active_k"],
                              "lr": _lr_at(step, cfg), **{k: v for k, v in logs.items() if k.startswith("l2_")}})
        if step > 0 and step % cfg.eval_every == 0 and not phase_boundary:
            # (B11: the phase-boundary block above just ran this same gate)
            g = evaluate_gate(model, loader, cfg, device)
            rl.metrics(step, {k: v for k, v in g.items() if isinstance(v, (int, float))})
        if step > 0 and step % a.fig_every == 0:
            _fig_and_ckpt(step, tag="")

    g = evaluate_gate(model, loader, cfg, device)
    rl.log(f"\n[e7-run] FINAL behavior: {_gate_str(g)}")
    rl.metrics(total, {k: v for k, v in g.items() if isinstance(v, (int, float))})
    _fig_and_ckpt(total, tag="final")
    rl.log("[e7-run] read this run as: did the gears mesh + phases sequence (behavioral), NOT as a metric.")
    rl.close()


if __name__ == "__main__":
    main()
