"""Fixed probe evaluation — the legible learning curve the raw training loss can't give.

The logged train loss mixes random N (8..512, different difficulty) with a randomly
level-masked objective, so it looks ~constant while the model improves. ProbeSet freezes,
once per run: per (source, N) a fixed batch of views, fixed query points (same jitter/bbox
distribution as training), and fixed per-band KDE targets. probe_eval then measures, at
every eval step, the SAME quantity on the SAME data:

  probe/l2_N{n}_b{l}    cumulative-prefix density L2 (the loss convention)
  probe/r2_N{n}_b{l}    pooled R² = 1 − Σ(ρ̂−t)² / Σ(t−1)²   (targets are unit-mean → the
                        denominator is exact; 0 = predicting the mean, 1 = perfect)
  probeho/...           same on HELD-OUT views (seed-1 eval bank, ~64 distinct laminates)
  usage/{code_shuffle,code_zero,center_jitter}_N{n}_b{l}
                        latent-usage probes (fixed fork_rng seed → smooth curves).
                        Contract v2: probed against FIXED predicted anchors ĉ, so the
                        keys keep their it4 meaning (kernel decoder's reliance on codes
                        vs anchors); encoder-center independence is pinned by
                        tests/test_predicted_centers.py, not by a curve.
  geo/r2_b{l}           ridge R² code→encoder-center, pooled over train probes — the
                        contract-v2 headline: "does the geometry live in the codes?"
                        (it4 baseline ≈ 0.1; predicted-anchor runs must push it high)
  geo/pred_err_b{l}     RMS ‖ĉ − c_enc‖ (canonical units), when the geometry head exists

Probe RNG is independent of the training loader's RNG stream: enabling/disabling the
probe must not change the training draw sequence.

probe/semantics_version — every probe_eval emits this key so pre-fix and post-fix
r2n series can never be silently plotted as one curve:
  1 (implicit; never emitted) = raw-mixture render scored against the σ_j-smoothed
      KDE target (it12..it13-pre-D2) — r2n values under it are ARTIFACTS.
  2 = loss-parity transport scoring: smooth_mixture(C_l, σ_l) rendered at the query,
      exactly what train_e7 prong 1 scores (locked by tests TM7).
Any r2n plot/join must filter on this key; rows without it are version-1 legacy.
"""
from __future__ import annotations

# probe/semantics_version emitted by every probe_eval — see the docstring section
# above for the version ledger (1 = raw-render artifact era, never emitted).
PROBE_SEMANTICS_VERSION = 2

import os
from dataclasses import replace as _replace
from typing import Optional

import numpy as np
import torch

from .anchor import compute_anchor
from .canonical_frame import canonical_frame, to_canonical
from .losses import smoothed_target_density, density_l2_loss


class ProbeSet:
    def __init__(self, cfg, device, train_bank: dict, b: int = 64,
                 holdout_path: str = "data/bank_eval_views.pt", seed: int = 0xE7):
        from .train_e7 import _resolve, sample_query
        rng = np.random.default_rng(seed)
        self.entries = []                                   # (source, n, pos, nm, pos_can_n, query, targets)
        sources = [("probe", train_bank)]
        hp = _resolve(holdout_path)
        if os.path.exists(hp):
            d = torch.load(hp, weights_only=False)
            sources.append(("probeho", {int(k): v for k, v in d["bank"].items()}))
        self.band_sigmas: Optional[list] = None             # filled on first probe_eval (needs model)
        lo, hi = cfg.n_range
        for si, (src, bank) in enumerate(sources):
            for n in sorted(bank):
                if not (lo <= n <= hi):
                    continue                                # never probe regimes the run doesn't train
                P = bank[n]
                if src == "probe":
                    idx = rng.choice(P.shape[0], size=min(b, P.shape[0]), replace=False)
                else:                                       # strided → ~b distinct laminates
                    idx = np.arange(0, P.shape[0], max(P.shape[0] // b, 1))[:b]
                pos = P[torch.as_tensor(idx, dtype=torch.long)].to(device)
                nm = torch.ones(pos.shape[0], n, dtype=torch.bool, device=device)
                anchor = compute_anchor(pos, nm)
                frame = canonical_frame(pos, anchor)
                denom = (cfg.frame_scale if getattr(cfg, "physical_frame", False)
                         else anchor.scale.reshape(-1, 1, 1).clamp_min(1e-8))
                pc = to_canonical(pos, frame, anchor) / denom
                # fixed query, same distribution as training (jitter ⊕ bbox fill).
                # per-(source, N) seed: sources must NOT share query-noise streams, or
                # train/holdout curve differences are noise-paired (review finding)
                s_ent = (seed * 1_000_003 + si * 97_001 + n) % (2 ** 31 - 1)
                with torch.random.fork_rng(devices=[device] if device.type == "cuda" else []):
                    torch.manual_seed(s_ent)
                    if device.type == "cuda":
                        torch.cuda.manual_seed_all(s_ent)
                    query = sample_query(pc, cfg.n_query, cfg.query_jitter, cfg.query_bbox_frac)
                self.entries.append(dict(src=src, n=n, pos=pos, nm=nm, anchor=anchor,
                                         frame=frame, pc=pc, query=query, targets=None))
        self.seed = seed
        self.device = device


def _ridge_r2(X: torch.Tensor, Y: torch.Tensor, lam: float = 1e-3) -> float:
    """Closed-form ridge X→Y with bias, fixed 80/20 split; mean R² over target dims."""
    n = X.shape[0]
    if n < 32:
        return float("nan")
    g = torch.Generator().manual_seed(0)
    idx = torch.randperm(n, generator=g)
    tr, te = idx[: int(n * 0.8)], idx[int(n * 0.8):]
    Xb = torch.cat([X, torch.ones(n, 1, dtype=X.dtype)], dim=1)
    A = Xb[tr].T @ Xb[tr] + lam * torch.eye(Xb.shape[1], dtype=X.dtype)
    W = torch.linalg.solve(A, Xb[tr].T @ Y[tr])
    pred = Xb[te] @ W
    ss_res = ((pred - Y[te]) ** 2).sum(0)
    ss_tot = ((Y[te] - Y[te].mean(0)) ** 2).sum(0).clamp_min(1e-12)
    return float((1 - ss_res / ss_tot).mean())


@torch.no_grad()
def probe_eval(model, probe: ProbeSet, cfg) -> dict:
    from .viz_alignment import usage_probe
    was_training = model.training
    model.eval()
    out_metrics = {"probe/semantics_version": PROBE_SEMANTICS_VERSION}
    geo_x, geo_y, geo_err = {}, {}, {}                      # per band, pooled over train probes
    for e in probe.entries:
        out = model(e["pos"], e["nm"], anchor=e["anchor"], frame=e["frame"], query=e["query"])
        if e["targets"] is None:                            # freeze targets on first call
            e["targets"] = [smoothed_target_density(
                e["pc"], e["query"], e["nm"], (s.target_sigma or cfg.target_sigma),
                mode=getattr(cfg, "target_norm", "mean")).target
                for s in model.band_specs]
        dens = list(out.dec.density_at_query)
        # it12 audit fix: under transport, density_at_query[l] IS the cumulative
        # C_l (model.py decode_bands) — the old prefix-sum here re-cumulated
        # cumulatives (double/triple-counted mass ⇒ garbage R², codex #7)
        _tp = getattr(cfg, "compose", "views") == "transport"
        _acts = [lvl.keep_mask.any(dim=1) for lvl in out.slots.levels]
        first_active = torch.stack(_acts, dim=1).to(torch.uint8).argmax(dim=1)
        cum = None
        for l in range(len(dens)):
            if _tp:
                # loss parity (it13 D2 audit): the trainer scores
                # smooth_mixture(C_l, σ_l) against the σ_l KDE target
                # (train_e7.py prong 1) — the raw C_l render is deliberately
                # peakier than ANY σ target (the Poisson NLL rewards spikes at
                # sources), so raw-vs-target L2 collapses even where the field
                # the KL actually fits is good
                from .density_decoder import eval_density_smoothed
                sig_l = model.band_specs[l].target_sigma or cfg.target_sigma
                cum = eval_density_smoothed(out.dec.mixtures[l], e["query"], sig_l)
            else:
                cum = dens[l] if cum is None else cum + dens[l]
            t = e["targets"][l]
            # it6 σ-activation matrix: score band l only over samples where it is
            # BOTH content-active and capacity-scoreable (same gates as the loss) —
            # a gated-off band renders 0 by design; scoring it is pure artifact.
            ss_l = out.slots.levels[l]
            act = _acts[l]
            if getattr(cfg, "physical_frame", False) and getattr(cfg, "cap_gate_eta", 0) > 0:
                sig = ((model.band_specs[l].target_sigma or cfg.target_sigma)
                       * cfg.frame_scale)
                need = torch.minimum(e["nm"].sum(dim=1).to(e["anchor"].scale.dtype),
                                     (2.0 * e["anchor"].scale / sig) ** 1.5)
                cap_ok = (ss_l.keep_mask.sum(dim=1) * cfg.kernels_per_slot
                          >= cfg.cap_gate_eta * need)
                # trainer parity (train_e7.py:460): the cap gate must never strip
                # a sample of its base band
                act = act & (cap_ok | (first_active == l))
            if not bool(act.any()):
                continue                                    # band never scoreable at this N
            cs, ts = cum[act], t[act]
            l2 = float(density_l2_loss(cs, ts).mean())
            # R² baseline: unit-mean targets → constant 1; mass targets → per-sample mean
            base = 1.0 if getattr(cfg, "target_norm", "mean") == "mean" \
                else ts.mean(dim=1, keepdim=True)
            r2 = 1.0 - float(((cs - ts) ** 2).sum() / ((ts - base) ** 2).sum().clamp_min(1e-12))
            out_metrics[f"{e['src']}/l2_N{e['n']}_b{l}"] = l2
            out_metrics[f"{e['src']}/r2_N{e['n']}_b{l}"] = r2
            out_metrics[f"{e['src']}/actfrac_N{e['n']}_b{l}"] = float(act.float().mean())
            # per-view R² median (pooled R² is dominated by the worst view) +
            # train-semantics mass counterfactual (transport conserves mass, so
            # scaling by N/mass(C_l) reproduces the trainer's detached base
            # renorm exactly — the it12-audit deployment-vs-training read)
            r2v = 1.0 - ((cs - ts) ** 2).sum(dim=1) \
                / ((ts - base) ** 2).sum(dim=1).clamp_min(1e-12)
            out_metrics[f"{e['src']}/r2med_N{e['n']}_b{l}"] = float(r2v.median())
            if _tp:
                from .density_decoder import mixture_mass
                mass_l = mixture_mass(out.dec.mixtures[l])[act]
                scl = (e["nm"].sum(dim=1).to(cs.dtype)[act]
                       / mass_l.clamp_min(1e-6)).unsqueeze(1)
                csn = cs * scl
                r2n = 1.0 - float(((csn - ts) ** 2).sum()
                                  / ((ts - base) ** 2).sum().clamp_min(1e-12))
                out_metrics[f"{e['src']}/r2n_N{e['n']}_b{l}"] = r2n
        if e["src"] == "probe":                             # usage + geo curves on train probes only
            with torch.random.fork_rng(devices=[probe.device] if probe.device.type == "cuda" else []):
                torch.manual_seed(probe.seed)
                if probe.device.type == "cuda":
                    torch.cuda.manual_seed_all(probe.seed)
                for l, ss in enumerate(out.slots.levels):
                    bs = model.band_specs[l].region_sigma or cfg.sigma_ceil
                    # contract v2: probe the kernel decoder against FIXED predicted anchors.
                    # (Perturbing codes THROUGH the perm-equivariant head is vacuous — the
                    # (code, ĉ) pairs shuffle together and the summed density is invariant.)
                    ssp = ss if out.pred_centers is None else _replace(ss, centers=out.pred_centers[l])
                    for k, v in usage_probe(model.decoder, ssp, e["query"], bs).items():
                        out_metrics[f"usage/{k.replace('usage_', '')}_N{e['n']}_b{l}"] = v
            for l, ss in enumerate(out.slots.levels):       # geometry-in-codes accumulation
                keep = ss.keep_mask
                geo_x.setdefault(l, []).append(ss.codes[keep].float().cpu())
                geo_y.setdefault(l, []).append(ss.centers[keep].float().cpu())
                if l == 0:                                  # scale-in-codes: pooled codes → log R_rms
                    pooled = (torch.cat([s.codes * s.keep_mask.unsqueeze(-1).to(s.codes.dtype)
                                         for s in out.slots.levels], dim=1).sum(1)
                              / torch.cat([s.keep_mask for s in out.slots.levels], dim=1)
                              .sum(1, keepdim=True).clamp_min(1).to(ss.codes.dtype))
                    geo_x.setdefault("scale_x", []).append(pooled.float().cpu())
                    geo_y.setdefault("scale_y", []).append(
                        e["anchor"].scale.log().unsqueeze(-1).float().cpu())
                if out.pred_centers is not None:
                    ph = out.pred_centers[l]
                    d = (ph - ss.centers)[keep]
                    # rel: pairwise-distance error — pose-invariant "shape" component.
                    # pred_err >> rel_err ⇒ constellation right but mis-REGISTERED;
                    # both high ⇒ the relationships themselves are not in the codes yet.
                    pm = (keep.unsqueeze(1) & keep.unsqueeze(2))
                    pm = pm & ~torch.eye(pm.shape[-1], dtype=torch.bool, device=pm.device)
                    dd = (torch.cdist(ph, ph) - torch.cdist(ss.centers, ss.centers))[pm]
                    geo_err.setdefault(l, []).append(
                        torch.stack([(d ** 2).sum(-1).mean(), (dd ** 2).mean()]).float().cpu())
    for l in geo_x:
        if l == "scale_x":
            out_metrics["geo/r2_scale"] = _ridge_r2(torch.cat(geo_x["scale_x"]),
                                                    torch.cat(geo_y["scale_y"]))
            continue
        out_metrics[f"geo/r2_b{l}"] = _ridge_r2(torch.cat(geo_x[l]), torch.cat(geo_y[l]))
        if l in geo_err:
            e2 = torch.stack(geo_err[l]).mean(0)
            out_metrics[f"geo/pred_err_b{l}"] = float(e2[0].sqrt())
            out_metrics[f"geo/rel_err_b{l}"] = float(e2[1].sqrt())
    if was_training:
        model.train()
    return out_metrics
