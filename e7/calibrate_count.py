"""Frozen-checkpoint count-head calibrator (it13.1, codex round-6 recommendation 1).

The it13 20k run misses the ≤3% deployment-mass bar at N=64 (4.3%) and N=128
(3.5%). This fits a POST-HOC calibrator for the deployed N̂ on the frozen
checkpoint — never retraining — and validates it on an independent fixed panel.

Candidate forms (selected by CROSS-FITTED validation — fit on one galaxy fold,
score on the other, swap; never fit and score on the same views):

  per_n        log N̂' = log N̂ + a_N            one intercept per registered N
               (N = the view's observed point count — legitimately available at
               deployment; unseen N fall back to linear interpolation of a vs
               log N). Codex's "per-N intercept"; a per-N temperature is
               degenerate (the within-N target log N is constant), so the
               temperature form is carried by the smooth candidates instead.
  affine       log N̂' = c0 + c1·log N̂          intercept/temperature on log N̂
               itself — a pure function of the bottleneck, no true-N use.
  smooth_logn  log N̂' = log N̂ + b0 + b1·log N  smooth function of log N.

None of these has a per-stratum (first_active) term — codex forbids cell-specific
parameters until the expanded N=64/fa0 panel exists; that panel is built here
(--fa0-min views scanned from a disjoint galaxy range) and reported
INFORMATIONALLY (calibrated vs uncalibrated bias with galaxy-clustered CI), with
no bar attached.

All fits are least squares on the log scale, then intercept-recentred so the
ARITHMETIC mean mass ratio is exactly 1 on the fit fold (the acceptance metric is
mean(∫ρ̂/N), not the geometric mean). Selection = smallest cross-fitted worst-N
|bias|; ties go to fewer parameters. The final calibrator refits the selected
form on the full calibration panel and is persisted as a JSON sidecar next to the
checkpoint; e7/eval_nll.py --calibrator applies it at deployment by scaling the
final cumulative's weights (default off — zero behavior change without the flag).

Acceptance (reported, not enforced in code): calibrated mean mass bias ≤3% at
every N on the held-out panel; NLL degradation ≤0.02 nats at any N.

  python -m e7.calibrate_count --ckpt e7/runs/it13_full20k/checkpoints/step_20000_final.pt \
      [--bank data/bank_galaxy10k.pt] [--cal-gal 1000:1128] [--holdout-gal 2000:2128] \
      [--views-per-n 256] [--fa0-scan-gal 3000:3400] [--fa0-min 64] [--out <sidecar.json>]
"""
from __future__ import annotations

import argparse
import json
import math
import os

import numpy as np
import torch

# ─────────────────────────── PURE MATH (CPU, unit-tested) ───────────────────────────

CAL_KINDS = ("per_n", "affine", "smooth_logn")


def split_galaxies(gids, seed: int = 0):
    """Deterministic 2-fold split BY GALAXY (views of one galaxy are correlated —
    they must never straddle a fit/score boundary). Returns {gid: 0|1}, both
    folds non-empty for >=2 galaxies, stable across runs and machines."""
    uniq = sorted(set(int(g) for g in gids))
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(uniq))
    return {uniq[i]: (0 if r < len(uniq) / 2 else 1)
            for r, i in enumerate(perm)}


def _recentre(log_f, m, n):
    """Shift the log-factor so the ARITHMETIC mean of f*m/n is exactly 1 on the
    fit data (the acceptance metric is the mean ratio, not the geometric mean)."""
    ratio = np.exp(log_f) * m / n
    return log_f - math.log(float(ratio.mean()))


def fit_calibrator(kind: str, m, n) -> dict:
    """Fit one candidate on views with deployed mass m[i] and true count n[i].
    Returns {"kind", "params"} (JSON-serializable floats only)."""
    m = np.asarray(m, dtype=np.float64)
    n = np.asarray(n, dtype=np.float64)
    lm, ln = np.log(m), np.log(n)
    if kind == "per_n":
        params = {}
        for nv in sorted(set(n.tolist())):
            sel = n == nv
            a = float((ln[sel] - lm[sel]).mean())
            a = float(_recentre(np.full(sel.sum(), a), m[sel], n[sel])[0])
            params[str(int(nv))] = a
        return {"kind": kind, "params": params}
    if kind == "affine":                       # log N̂' = c0 + c1 log N̂ (OLS)
        A = np.stack([np.ones_like(lm), lm], axis=1)
        c0, c1 = np.linalg.lstsq(A, ln, rcond=None)[0]
        log_f = c0 + (c1 - 1.0) * lm
        c0 += float(_recentre(log_f, m, n)[0] - log_f[0])
        return {"kind": kind, "params": {"c0": float(c0), "c1": float(c1)}}
    if kind == "smooth_logn":                  # log N̂' = log N̂ + b0 + b1 log N
        A = np.stack([np.ones_like(ln), ln], axis=1)
        b0, b1 = np.linalg.lstsq(A, ln - lm, rcond=None)[0]
        log_f = b0 + b1 * ln
        b0 += float(_recentre(log_f, m, n)[0] - log_f[0])
        return {"kind": kind, "params": {"b0": float(b0), "b1": float(b1)}}
    raise ValueError(f"unknown calibrator kind {kind!r}")


def calibration_factor(cal: dict | None, mass, counts):
    """Multiplicative factor f per view (N̂' = f·N̂) — torch in, torch out.
    cal=None is the exact identity (the --calibrator-off deployment path)."""
    if cal is None:
        return torch.ones_like(mass)
    kind, p = cal["kind"], cal["params"]
    m = mass.to(torch.float64)
    n = counts.to(torch.float64)
    if kind == "per_n":
        # exact-N lookup; unseen N: linear interpolation of a vs log N (clamped
        # to the end intercepts outside the fitted range)
        ns = np.array(sorted(int(k) for k in p), dtype=np.float64)
        avals = np.array([p[str(int(k))] for k in ns])
        a = np.interp(np.log(n.cpu().numpy()), np.log(ns), avals)
        return torch.as_tensor(np.exp(a), device=mass.device).to(mass.dtype)
    if kind == "affine":
        return (p["c0"] + (p["c1"] - 1.0) * m.log()).exp().to(mass.dtype)
    if kind == "smooth_logn":
        return (p["b0"] + p["b1"] * n.log()).exp().to(mass.dtype)
    raise ValueError(f"unknown calibrator kind {kind!r}")


def crossfit_select(m, n, gids, seed: int = 0):
    """2-fold galaxy-split cross-fit over CAL_KINDS. Score = worst-N |mean ratio
    − 1| on the HELD fold, averaged over the two folds. Returns
    (best_kind, {kind: score}, fold_map). Ties break toward fewer parameters
    (affine/smooth_logn = 2 < per_n = #N) via the candidate order."""
    m = np.asarray(m, dtype=np.float64)
    n = np.asarray(n, dtype=np.float64)
    gids = np.asarray(gids)
    fold_map = split_galaxies(gids, seed)
    fold = np.array([fold_map[int(g)] for g in gids])
    scores = {}
    order = ("affine", "smooth_logn", "per_n")   # ascending parameter count
    for kind in order:
        worst = []
        for hold in (0, 1):
            fit, sc = fold != hold, fold == hold
            cal = fit_calibrator(kind, m[fit], n[fit])
            f = calibration_factor(cal, torch.as_tensor(m[sc]),
                                   torch.as_tensor(n[sc])).numpy()
            ratio = f * m[sc] / n[sc]
            worst.append(max(abs(float(ratio[n[sc] == nv].mean()) - 1.0)
                             for nv in sorted(set(n[sc].tolist()))))
        scores[kind] = float(np.mean(worst))
    best = min(order, key=lambda k: scores[k])
    return best, scores, fold_map


def save_calibrator(path: str, cal: dict) -> None:
    with open(path, "w") as f:
        json.dump(cal, f, indent=1, sort_keys=True)


def load_calibrator(path: str) -> dict:
    with open(path) as f:
        cal = json.load(f)
    assert cal.get("kind") in CAL_KINDS, f"bad calibrator sidecar {path}"
    return cal


# ─────────────────────────── panels + fitting driver (GPU) ───────────────────────────

def load_galaxy_panel(bank_path: str, n_values, g0: int, g1: int,
                      max_views: int | None = None):
    """{N: [(gid, vidx, pos)]} for galaxies in [g0, g1) — full-size views only
    (same rule as _bank_tensors), galaxy ids kept for clustered CIs / splits."""
    from .train_e7 import _resolve
    d = torch.load(_resolve(bank_path), weights_only=False)
    assert "views" in d, "calibration needs the galaxy volume-view bank format"
    panel = {}
    for n in n_values:
        rows = []
        for gid in range(g0, min(g1, len(d["views"][n]))):
            for vidx, view in enumerate(d["views"][n][gid]):
                if view["pos"].shape[0] == n:
                    rows.append((gid, vidx, view["pos"]))
        panel[int(n)] = rows[:max_views] if max_views else rows
    return panel


@torch.no_grad()
def collect_views(model, cfg, rows, n, chunk: int = 32, calibrator=None):
    """Per-view deployment readout over rows [(gid, vidx, pos)] at one N:
    dict of np arrays (gid, mass, nll, first_active). Streamed in chunks."""
    from .eval_nll import nll_of_views
    dev = next(model.parameters()).device
    out = {"gid": [], "mass": [], "nll": [], "fa": []}
    for c0 in range(0, len(rows), chunk):
        part = rows[c0:c0 + chunk]
        P = torch.stack([pos for (_, _, pos) in part]).to(dev)
        r = nll_of_views(model, cfg, P, calibrator=calibrator, detail=True)
        out["gid"] += [g for (g, _, _) in part]
        out["mass"] += r["mass_v"].tolist()
        out["nll"] += r["nll_v"].tolist()
        out["fa"] += r["first_active_v"].tolist()
    return {k: np.asarray(v) for k, v in out.items()}


def _bias_row(mass, gid, n, boot=2000, seed=7):
    from .eval_tail_alloc import bootstrap_ci
    mean, lo, hi = bootstrap_ci(mass / n, gid, n_boot=boot, seed=seed)
    return mean - 1.0, lo - 1.0, hi - 1.0


def main(argv=None):
    from .eval_checkpoint import load_model
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--bank", default=None)
    ap.add_argument("--n", type=int, nargs="+", default=[8, 64, 128, 512])
    ap.add_argument("--cal-gal", default="1000:1128")
    ap.add_argument("--holdout-gal", default="2000:2128")
    ap.add_argument("--views-per-n", type=int, default=256)
    ap.add_argument("--fa0-n", type=int, default=64)
    ap.add_argument("--fa0-scan-gal", default="3000:3400")
    ap.add_argument("--fa0-min", type=int, default=64)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--out", default=None,
                    help="sidecar path (default <ckpt-stem>.count_cal.json)")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args(argv)
    dev = torch.device(a.device)
    model, cfg, ck = load_model(a.ckpt, dev)
    assert getattr(cfg, "mass_param", "amplitude") == "fraction" \
        and getattr(cfg, "compose", "views") == "transport", \
        "count calibration is defined for fraction/transport checkpoints"
    bank = a.bank or cfg.bank_path
    rng = lambda s: tuple(int(x) for x in s.split(":"))
    (c0, c1), (h0, h1) = rng(a.cal_gal), rng(a.holdout_gal)
    (s0, s1) = rng(a.fa0_scan_gal)
    print(f"ckpt={a.ckpt} step={ck.get('step')} bank={bank}")
    print(f"panels: calibration galaxies [{c0}:{c1}), holdout [{h0}:{h1}), "
          f"fa0 scan [{s0}:{s1}) — all disjoint")

    # 1. calibration panel: cross-fit model selection, then final fit on all of it
    cal_panel = load_galaxy_panel(bank, a.n, c0, c1, a.views_per_n)
    m_all, n_all, g_all = [], [], []
    for n in a.n:
        d = collect_views(model, cfg, cal_panel[n], n)
        m_all += d["mass"].tolist()
        n_all += [n] * len(d["mass"])
        g_all += d["gid"].tolist()
    best, scores, _ = crossfit_select(m_all, n_all, g_all, seed=a.seed)
    print("\ncross-fitted selection (worst-N |mean bias| on held fold, avg of 2 folds):")
    for k, s in scores.items():
        print(f"  {k:<12} {s:.4f}" + ("   <- selected" if k == best else ""))
    cal = fit_calibrator(best, m_all, n_all)
    cal["meta"] = dict(ckpt=os.path.basename(a.ckpt), step=ck.get("step"),
                       bank=os.path.basename(bank), fit_galaxies=[c0, c1],
                       views_per_n=a.views_per_n, seed=a.seed,
                       crossfit_scores=scores, semantics="N_hat' = f * N_hat")
    out = a.out or (os.path.splitext(a.ckpt)[0] + ".count_cal.json")
    save_calibrator(out, cal)
    print(f"selected {best} params={cal['params']}\nwrote {out}")

    # 2. independent held-out panel: acceptance table + NLL deltas
    hold = load_galaxy_panel(bank, a.n, h0, h1, a.views_per_n)
    print("\n== held-out acceptance panel (independent galaxies) ==")
    print(f"{'N':>4} {'views':>5} {'bias_uncal [CI]':>26} {'bias_cal [CI]':>26} "
          f"{'|cal|<=3%':>9} {'nll_uncal':>9} {'nll_cal':>9} {'dnll':>7}")
    ok_mass, ok_nll = True, True
    for n in a.n:
        du = collect_views(model, cfg, hold[n], n)
        dc = collect_views(model, cfg, hold[n], n, calibrator=cal)
        bu = _bias_row(du["mass"], du["gid"], n, a.boot)
        bc = _bias_row(dc["mass"], dc["gid"], n, a.boot)
        dn = float(dc["nll"].mean() - du["nll"].mean())
        ok = abs(bc[0]) <= 0.03
        ok_mass &= ok
        ok_nll &= dn <= 0.02
        print(f"{n:>4} {len(du['mass']):>5} "
              f"{bu[0]:+.4f} [{bu[1]:+.4f},{bu[2]:+.4f}]   "
              f"{bc[0]:+.4f} [{bc[1]:+.4f},{bc[2]:+.4f}]   "
              f"{'PASS' if ok else 'FAIL':>6} "
              f"{du['nll'].mean():>9.4f} {dc['nll'].mean():>9.4f} {dn:>+7.4f}")

    # 3. expanded N=64/first_active=0 panel (informational, NO bar, built FIRST
    #    per codex before any cell-specific parameter may even be considered)
    print(f"\n== expanded N={a.fa0_n}/first_active=0 stratum (informational) ==")
    scan = load_galaxy_panel(bank, [a.fa0_n], s0, s1)[a.fa0_n]
    d = collect_views(model, cfg, scan, a.fa0_n)
    sel = d["fa"] == 0
    print(f"scanned {len(scan)} views in [{s0}:{s1}) -> {int(sel.sum())} fa0 views "
          f"({100.0 * sel.mean():.1f}%)")
    if int(sel.sum()) < a.fa0_min:
        print(f"WARNING: fewer than {a.fa0_min} fa0 views — widen --fa0-scan-gal")
    dcal = collect_views(model, cfg,
                         [r for r, keep in zip(scan, sel) if keep], a.fa0_n,
                         calibrator=cal)
    bu = _bias_row(d["mass"][sel], d["gid"][sel], a.fa0_n, a.boot)
    bc = _bias_row(dcal["mass"], dcal["gid"], a.fa0_n, a.boot)
    print(f"fa0 mass bias uncal {bu[0]:+.4f} [{bu[1]:+.4f},{bu[2]:+.4f}]  "
          f"cal {bc[0]:+.4f} [{bc[1]:+.4f},{bc[2]:+.4f}]  ({int(sel.sum())} views)")

    print(f"\nVERDICT: mass<=3% every N: {'PASS' if ok_mass else 'FAIL'}; "
          f"dNLL<=0.02 every N: {'PASS' if ok_nll else 'FAIL'}")


if __name__ == "__main__":
    main()
