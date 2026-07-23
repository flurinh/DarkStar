"""MC tail-mass / allocation evaluator (codex round-5 Adjudication 3, it13 wrap-up).

Splits the old unconditional nearest-star TV into the three things it mixed:

  T_t        sigma_j-relative tail mass: P_{X~deploy,j}[ min_i ||X-y_i|| / sigma_j > t ]
             at t in {2,3,5} (primary t=3), with the matched GT-KDE baseline and the
             excess T_t - T_t^GT (raw values always reported alongside).
  near TV    allocation TV over nearest-star shares CONDITIONAL on T3=0 (both clouds
             restricted to samples within 3*sigma_j and renormalized) — wrong mass
             placement, cleaned of tail geometry.
  mean TV    mean-only allocation companion: each model kernel's analytic mass assigned
             to the star nearest its MEAN (no width sampling), vs the exact uniform 1/n
             GT reference — allocation cleaned of diffuseness.
  out        model mass beyond 1.2x the view's GT max radius (canvas escape), separate.
  mass_j/N   per-band analytic deployment mass over GT count (calibration row).

Protocol (per the spec): exactly --m samples per view per band from the deployed
smooth_mixture(C_j, sigma_j) render (eval_nll decode parity); deterministic per-view
seeds derived from immutable (N, band, galaxy id, view id, replicate) — checkpoint-
independent, so common random numbers hold across checkpoints and it14 arms; strata
reported per N x band and per N x band x first_active plus an equal-stratum macro
average; uncertainty = galaxy-level (clustered) bootstrap CIs over views, never the
20k MC points; N=512 j>=1 rows are labeled 'base-carried@sigma_j' (F8: the fine field
there is the carried base render, not a fine-field score). The observation kernel is
isotropic sigma_j; if it ever becomes anisotropic, replace the Euclidean min-distance
by the specified Mahalanobis distance — do not reduce it to a scalar.

Views are streamed in small decode chunks (prototype-sized) to stay well under ~4GB.
cuet-backend checkpoints are GPU-only (strict-load has no CPU fallback); the pure-math
helpers below the PURE MATH marker are CPU-safe and unit-tested in
e7/tests/test_tail_alloc.py.

  python -m e7.eval_tail_alloc --ckpt e7/runs/<run>/checkpoints/step_20000_final.pt \
      [--bank data/bank_galaxy10k.pt] [--views 8:32,64:16,128:12,512:6] [--m 20000] \
      [--boot 1000] [--rep 0] [--json out.json]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from dataclasses import replace

import numpy as np
import torch

from .density_decoder import (compose_cumulative, mixture_mass, smooth_mixture)
from .ragged import RaggedBatch, ragged_anchor, ragged_frame, ragged_to_canonical
from .types import GaussianMixture

THRESHOLDS = (2.0, 3.0, 5.0)
DEFAULT_VIEWS = {8: 32, 64: 16, 128: 12, 512: 6}    # prototype panel (decode chunk size too)


# ───────────────────────────── PURE MATH (CPU-safe, unit-tested) ─────────────────────────────

def file_sha256(path: str) -> str:
    """Streaming file fingerprint persisted with factorial evaluation metadata."""
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def view_seed(n: int, band: int, gid: int, vidx: int, rep: int = 0) -> int:
    """Deterministic 63-bit seed from immutable ids only (FNV-1a style mix) —
    checkpoint-independent by construction: common random numbers across
    checkpoints/arms for the same (N, band, galaxy, view, replicate)."""
    h = 0xCBF29CE484222325
    for x in (n, band, gid, vidx, rep):
        h ^= (int(x) + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
        h = (h * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    return h & 0x7FFFFFFFFFFFFFFF


def tv_distance(p: torch.Tensor, q: torch.Tensor) -> float:
    """Total variation between two share vectors (each summing to <=1)."""
    return float(0.5 * (p - q).abs().sum())


def kernel_masses(mix: GaussianMixture, v: int) -> torch.Tensor:
    """Analytic per-kernel mass w*(2pi)^{3/2}*|Sigma|^{1/2} for view v -> [S*K]."""
    w = (mix.weights * mix.keep_mask.unsqueeze(-1).to(mix.weights.dtype))[v].reshape(-1)
    if mix.prec_chol is not None:
        detL = torch.diagonal(mix.prec_chol[v].reshape(-1, 3, 3),
                              dim1=-2, dim2=-1).prod(-1)
        vol = (2.0 * math.pi) ** 1.5 / detL.clamp_min(1e-30)
    else:
        vol = (2.0 * math.pi * (2.0 * mix.log_sigma[v].reshape(-1)).exp()) ** 1.5
    return (w * vol).clamp_min(0)


def sample_mixture(mix: GaussianMixture, v: int, m: int,
                   gen: torch.Generator) -> torch.Tensor | None:
    """m mass-weighted samples from view v of an (already smoothed) mixture.
    Precision-Cholesky convention: precision = L L^T -> x = mu + L^{-T} z."""
    mass = kernel_masses(mix, v)
    if float(mass.sum()) <= 0:
        return None
    idx = torch.multinomial(mass / mass.sum(), m, replacement=True, generator=gen)
    mu = mix.means[v].reshape(-1, 3)[idx]
    z = torch.randn(m, 3, device=mu.device, dtype=mu.dtype, generator=gen)
    if mix.prec_chol is not None:
        L = mix.prec_chol[v].reshape(-1, 3, 3)[idx]
        step = torch.linalg.solve_triangular(
            L.transpose(-1, -2), z.unsqueeze(-1), upper=True).squeeze(-1)
    else:
        step = z * mix.log_sigma[v].reshape(-1)[idx].exp().unsqueeze(-1)
    return mu + step


def kde_sample(gt: torch.Tensor, sigma: float, m: int,
               gen: torch.Generator) -> torch.Tensor:
    """m samples from the unit-mass GT KDE at sigma (the matched baseline cloud)."""
    ridx = torch.randint(0, gt.shape[0], (m,), device=gt.device, generator=gen)
    return gt[ridx] + sigma * torch.randn(m, 3, device=gt.device,
                                          dtype=gt.dtype, generator=gen)


def nearest_stats(samples: torch.Tensor, gt: torch.Tensor):
    """(share [n_star], min-distance [m]) under nearest-star assignment."""
    d = torch.cdist(samples, gt)
    near = d.argmin(dim=1)
    mind = d.min(dim=1).values
    share = torch.bincount(near, minlength=gt.shape[0]).to(torch.float64) / samples.shape[0]
    return share, mind, near


def tail_curve(mind: torch.Tensor, sigma: float, ts=THRESHOLDS) -> dict:
    """sigma_j-relative tail masses {t: P[min_i ||X-y_i||/sigma > t]}."""
    return {t: float((mind > t * sigma).float().mean()) for t in ts}


def near_share(share_src: tuple, sigma: float, t: float = 3.0):
    """Conditional nearest-star share given T_t = 0 (samples within t*sigma),
    from (mind, near, n_star). Returns None if no sample is near."""
    mind, near, n_star = share_src
    ok = mind <= t * sigma
    k = int(ok.sum())
    if k == 0:
        return None
    return torch.bincount(near[ok], minlength=n_star).to(torch.float64) / k


def mean_only_tv(mix: GaussianMixture, v: int, gt: torch.Tensor) -> float:
    """Mean-only allocation companion: kernel analytic masses assigned to the star
    nearest each kernel MEAN, vs the exact uniform 1/n GT reference (analytic on
    both sides — no width sampling, no MC noise). NOTE: when the mixture has fewer
    kernels than stars this has a structural floor of 1 - (#kernels)/n (at most
    #kernels stars can receive mass) — read it against that floor, not zero; the
    sampled near-TV is the allocation number free of this artifact."""
    mass = kernel_masses(mix, v)
    tot = float(mass.sum())
    if tot <= 0:
        return float("nan")
    mu = mix.means[v].reshape(-1, 3)
    near = torch.cdist(mu, gt).argmin(dim=1)
    share = torch.zeros(gt.shape[0], dtype=torch.float64, device=gt.device)
    share.index_add_(0, near, mass.to(torch.float64))
    share = share / tot
    ref = torch.full_like(share, 1.0 / gt.shape[0])
    return tv_distance(share, ref)


def bootstrap_ci(vals, gids, n_boot: int = 1000, seed: int = 0, level: float = 0.95):
    """Galaxy-level (clustered) bootstrap CI of the mean: resample GALAXIES with
    replacement, pool their views' values (codex round-5/6: views of one galaxy
    are correlated — never resample rows). Returns (mean, lo, hi)."""
    vals = np.asarray(vals, dtype=np.float64)
    gids = np.asarray(gids)
    mean = float(vals.mean())
    groups = {}
    for i, g in enumerate(gids):
        groups.setdefault(g, []).append(i)
    keys = list(groups)
    if len(keys) < 2 or n_boot <= 0:
        return mean, float("nan"), float("nan")
    idx_by_g = [np.asarray(groups[k]) for k in keys]
    rng = np.random.default_rng(seed)
    stats = np.empty(n_boot)
    for b in range(n_boot):
        pick = rng.integers(0, len(keys), size=len(keys))
        stats[b] = np.concatenate([vals[idx_by_g[p]] for p in pick]).mean()
    a = 100.0 * (1.0 - level) / 2.0
    lo, hi = np.percentile(stats, [a, 100.0 - a])
    return mean, float(lo), float(hi)


# ───────────────────────────── model plumbing (GPU) ─────────────────────────────

def load_panel(bank_path: str, views_per_n: dict):
    """{N: [(gid, vidx, pos)]} — the first views_per_n[N] full-size views, in
    _bank_tensors flattening order (prototype parity), but keeping galaxy ids
    for the clustered bootstrap. Laminate banks fall back to gid = view index."""
    from .train_e7 import _resolve
    d = torch.load(_resolve(bank_path), weights_only=False)
    panel = {}
    if "views" in d:
        for n in d["ns"]:
            want = views_per_n.get(int(n), 0)
            if want <= 0:
                continue
            rows = []
            for gid, g in enumerate(d["views"][n]):
                for vidx, view in enumerate(g):
                    if view["pos"].shape[0] == n:
                        rows.append((gid, vidx, view["pos"]))
                if len(rows) >= want:
                    break
            panel[int(n)] = rows[:want]
    elif "bank" in d:
        for n, P in d["bank"].items():
            want = views_per_n.get(int(n), 0)
            if want > 0:
                panel[int(n)] = [(v, 0, P[v]) for v in range(min(want, P.shape[0]))]
    else:
        raise ValueError(f"unrecognized bank format: keys={list(d.keys())}")
    return panel


@torch.no_grad()
def decode_views(model, cfg, P):
    """Deployment decode (eval_nll parity) -> pc [sumN,3], rb, cums list, first_active."""
    from .train_e7 import _band_contents_ragged
    rb = RaggedBatch.from_list([P[v] for v in range(P.shape[0])])
    anchor = ragged_anchor(rb)
    frame = ragged_frame(rb, anchor)
    denom = cfg.frame_scale if getattr(cfg, "physical_frame", False) else 1.0
    pc = ragged_to_canonical(rb, frame, anchor) / denom
    er = model.encoder.forward_ragged(rb.x, rb.batch, rb.counts,
                                      anchor.anchor, anchor.scale)
    contents = _band_contents_ragged(model, cfg, er, rb, anchor)
    content = (torch.cat([er["node_inv"], er["node_pseudo"]], dim=-1)
               if contents is None else None)
    ss = [band.forward_ragged(contents[j] if contents is not None else content,
                              pc, rb.batch, rb.counts, spec)
          for j, (band, spec) in enumerate(zip(model.bands, model.band_specs))]
    if getattr(cfg, "band_gate_gamma", 0.0) > 0:
        nb_ = len(model.band_specs)
        ss = [s if j == nb_ - 1 else
              replace(s, keep_mask=s.keep_mask
                      & (2.0 * anchor.scale
                         >= cfg.band_gate_gamma * spec.target_sigma * cfg.frame_scale
                         ).unsqueeze(1))
              for j, (s, spec) in enumerate(zip(ss, model.band_specs))]
    if model.geometry is not None:
        ss = [replace(s, centers=p) for s, p in zip(ss, model.geometry(ss))]
    mixes = [model.decoder(s, base_sigma=(sp.region_sigma or cfg.sigma_ceil))
             for s, sp in zip(ss, model.band_specs)]
    act_any = torch.stack([s.keep_mask.any(dim=1) for s in ss], dim=1)
    first_active = act_any.to(torch.uint8).argmax(dim=1)
    cums = compose_cumulative(model.decoder, ss, mixes, model.band_specs,
                              first_active)
    return pc, rb, cums, first_active


def apply_count_calibrator(cums, counts: torch.Tensor, calibrator: dict | None):
    """Scale every cumulative level by the frozen deployed-count correction.

    Transport preserves the base mass across live cumulative levels, so one
    factor fitted from the final deployed mass is the identical calibration
    required for every it14 arm. Global per-view scaling leaves normalized
    tail/allocation draws unchanged while making ``mass_j/N`` report calibrated
    deployment mass.
    """
    if calibrator is None:
        return cums, torch.ones_like(counts, dtype=cums[-1].weights.dtype)
    from .calibrate_count import calibration_factor
    mass = mixture_mass(cums[-1])
    factor = calibration_factor(
        calibrator, mass, counts.to(device=mass.device, dtype=mass.dtype)
    )
    scaled = [
        replace(c, weights=c.weights * factor.reshape(-1, 1, 1))
        for c in cums
    ]
    return scaled, factor


def row_label(n: int, j: int) -> str:
    """N=512 j>=1 carries the base render at sigma_j — an F8 severity row, not a
    fine-field score (codex round-5 naming rule)."""
    return f"base-carried@s{j}" if n == 512 and j >= 1 else f"b{j}"


def evaluate(model, cfg, panel, m: int = 20000, rep: int = 0, boot: int = 1000,
             calibrator: dict | None = None):
    """Returns records: list of per-view dicts keyed (n, band, fa, gid, vidx, metrics)."""
    dev = next(model.parameters()).device
    records = []
    sig_js = [s.target_sigma or cfg.target_sigma for s in model.band_specs]
    for n, rows in sorted(panel.items()):
        chunk = DEFAULT_VIEWS.get(n, 8)
        for c0 in range(0, len(rows), chunk):
            part = rows[c0:c0 + chunk]
            P = torch.stack([pos for (_, _, pos) in part]).to(dev)
            pc, rb, cums, fa = decode_views(model, cfg, P)
            cums, _ = apply_count_calibrator(cums, rb.counts, calibrator)
            for j, cj in enumerate(cums):
                mass_j = mixture_mass(cj)
                live = mass_j > 1e-6
                if not bool(live.any()):
                    continue
                sm = smooth_mixture(cj, sig_js[j])
                for v, (gid, vidx, _) in enumerate(part):
                    if not bool(live[v]):
                        continue
                    gt = pc[rb.batch == v]
                    s = view_seed(n, j, gid, vidx, rep)
                    g_m = torch.Generator(device=dev.type); g_m.manual_seed(s)
                    g_g = torch.Generator(device=dev.type); g_g.manual_seed(s ^ 0x5DEECE66D)
                    x_m = sample_mixture(sm, v, m, g_m)
                    if x_m is None:
                        continue
                    x_g = kde_sample(gt, sig_js[j], m, g_g)
                    _, mind_m, near_m = nearest_stats(x_m, gt)
                    _, mind_g, near_g = nearest_stats(x_g, gt)
                    t_m = tail_curve(mind_m, sig_js[j])
                    t_g = tail_curve(mind_g, sig_js[j])
                    sh_m = near_share((mind_m, near_m, gt.shape[0]), sig_js[j])
                    sh_g = near_share((mind_g, near_g, gt.shape[0]), sig_js[j])
                    rmax = float(gt.norm(dim=1).max())
                    rec = dict(n=n, band=j, fa=int(fa[v]), gid=gid, vidx=vidx,
                               mass_ratio=float(mass_j[v]) / n,
                               out=float((x_m.norm(dim=1) > 1.2 * rmax).float().mean()),
                               near_tv=(float("nan") if sh_m is None or sh_g is None
                                        else tv_distance(sh_m, sh_g)),
                               mean_tv=mean_only_tv(cj, v, gt))
                    for t in THRESHOLDS:
                        rec[f"T{t:g}"] = t_m[t]
                        rec[f"T{t:g}_gt"] = t_g[t]
                        rec[f"ex{t:g}"] = t_m[t] - t_g[t]
                    records.append(rec)
                del sm
            del cums
    return records


def summarize(records, boot: int = 1000):
    """Aggregate per (n, band[, fa]) with galaxy-clustered bootstrap CIs on the
    primary columns; plus an equal-stratum macro average over (n, band) cells."""
    cols = ["mass_ratio"] + [f"T{t:g}" for t in THRESHOLDS] \
        + [f"T{t:g}_gt" for t in THRESHOLDS] + [f"ex{t:g}" for t in THRESHOLDS] \
        + ["near_tv", "mean_tv", "out"]
    ci_cols = ("T3", "ex3", "near_tv")

    def agg(rs, key):
        row = {"views": len(rs)}
        gids = [r["gid"] for r in rs]
        for c in cols:
            vals = [r[c] for r in rs if math.isfinite(r[c])]
            if not vals:
                row[c] = float("nan")
                continue
            row[c] = float(np.mean(vals))
            if c in ci_cols:
                _, lo, hi = bootstrap_ci(vals, [g for r, g in zip(rs, gids)
                                                if math.isfinite(r[c])],
                                         n_boot=boot, seed=view_seed(*key, 0, 7))
                row[c + "_lo"], row[c + "_hi"] = lo, hi
        return row

    by_nb, by_nbf = {}, {}
    for r in records:
        by_nb.setdefault((r["n"], r["band"]), []).append(r)
        by_nbf.setdefault((r["n"], r["band"], r["fa"]), []).append(r)
    main = {k: agg(v, k) for k, v in sorted(by_nb.items())}
    strata = {k: agg(v, k[:2]) for k, v in sorted(by_nbf.items())}
    macro = {c: float(np.nanmean([m[c] for m in main.values()])) for c in cols}
    return main, strata, macro


def print_report(main, strata, macro, sig_js, frame_scale, m):
    print(f"MC samples/view M={m}; thresholds t={list(THRESHOLDS)} (sigma_j-relative); "
          "CI = 95% galaxy-clustered bootstrap")
    for j, s in enumerate(sig_js):
        rad = ", ".join(f"{t:g}s={t * s * frame_scale:.3g} Mpc" for t in THRESHOLDS)
        print(f"  band {j}: sigma_j={s} canon ({s * frame_scale:.3g} Mpc); radii {rad}")
    hdr = (f"{'N':>4} {'row':>16} {'fa':>3} {'views':>5} {'mass_j/N':>8} "
           f"{'T2':>6} {'T3 [CI]':>20} {'T5':>7} {'T3_gt':>6} {'ex3 [CI]':>20} "
           f"{'nearTV [CI]':>20} {'meanTV':>6} {'out':>6}")

    def fmt(n, label, fa, r):
        ci = lambda c: (f"{r[c]:.3f} [{r[c + '_lo']:.3f},{r[c + '_hi']:.3f}]"
                        if math.isfinite(r.get(c + "_lo", float("nan")))
                        else f"{r[c]:.3f} [--]")
        return (f"{n:>4} {label:>16} {fa:>3} {r['views']:>5} {r['mass_ratio']:>8.3f} "
                f"{r['T2']:>6.3f} {ci('T3'):>20} {r['T5']:>7.4f} {r['T3_gt']:>6.3f} "
                f"{ci('ex3'):>20} {ci('near_tv'):>20} {r['mean_tv']:>6.3f} {r['out']:>6.4f}")

    print("\n== per N x band ==")
    print(hdr)
    for (n, j), r in main.items():
        print(fmt(n, row_label(n, j), "all", r))
    print("\n== per N x band x first_active ==")
    print(hdr)
    for (n, j, fa), r in strata.items():
        print(fmt(n, row_label(n, j), fa, r))
    print("\n== equal-stratum macro average over N x band cells ==")
    print("  " + "  ".join(f"{c}={v:.4f}" for c, v in macro.items()))


def main(argv=None):
    from .eval_checkpoint import load_model
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--bank", default=None, help="override cfg.bank_path")
    ap.add_argument("--views", default=None,
                    help="views per N, e.g. 8:32,64:16,128:12,512:6 (default = prototype panel)")
    ap.add_argument("--m", type=int, default=20000)
    ap.add_argument("--rep", type=int, default=0, help="replicate id (seed stream)")
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--calibrator", default=None,
                    help="frozen count-calibrator JSON applied identically to all levels")
    ap.add_argument("--json", default=None, help="write per-view records + aggregates")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args(argv)

    views = dict(DEFAULT_VIEWS)
    if a.views:
        views = {int(k): int(v) for k, v in
                 (kv.split(":") for kv in a.views.split(","))}
    dev = torch.device(a.device)
    model, cfg, ck = load_model(a.ckpt, dev)
    calibrator = None
    if a.calibrator:
        from .calibrate_count import load_calibrator
        calibrator = load_calibrator(a.calibrator)
    bank = a.bank or cfg.bank_path
    panel = load_panel(bank, views)
    sig_js = [s.target_sigma or cfg.target_sigma for s in model.band_specs]
    print(f"ckpt={a.ckpt} step={ck.get('step')} bank={bank} rep={a.rep} "
          f"calibrator={a.calibrator or 'off'} unit-mass GT contract")

    records = evaluate(model, cfg, panel, m=a.m, rep=a.rep, boot=a.boot,
                       calibrator=calibrator)
    main_rows, strata, macro = summarize(records, boot=a.boot)
    print_report(main_rows, strata, macro, sig_js,
                 cfg.frame_scale if getattr(cfg, "physical_frame", False) else 1.0, a.m)
    if a.json:
        from .train_e7 import _resolve
        frame_scale = (
            cfg.frame_scale if getattr(cfg, "physical_frame", False) else 1.0
        )
        protocol = {
            "bank": bank,
            "bank_sha256": file_sha256(_resolve(bank)),
            "calibrator": a.calibrator,
            "calibrator_sha256": (
                file_sha256(_resolve(a.calibrator)) if a.calibrator else None
            ),
            "views": {str(n): int(count) for n, count in sorted(views.items())},
            "m": a.m,
            "rep": a.rep,
            "thresholds": list(THRESHOLDS),
            "sig_js": sig_js,
            "frame_scale": frame_scale,
            "step": ck.get("step"),
        }
        out = dict(ckpt=a.ckpt, step=ck.get("step"), bank=bank,
                   calibrator=a.calibrator, m=a.m, rep=a.rep,
                   thresholds=list(THRESHOLDS), sig_js=sig_js,
                   protocol=protocol,
                   records=records,
                   main={f"{n}/b{j}": r for (n, j), r in main_rows.items()},
                   strata={f"{n}/b{j}/fa{f}": r for (n, j, f), r in strata.items()},
                   macro=macro)
        with open(a.json, "w") as f:
            json.dump(out, f, indent=1)
        print(f"wrote {a.json}")


if __name__ == "__main__":
    main()
