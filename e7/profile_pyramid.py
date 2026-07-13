"""Step-time profile of the REAL it9.5 pyramid step — the evidence for the CPU-offload decision.

Builds model/config/RaggedSampler exactly as train_e7.main() would for the it9.5
envelope (config loaded from e7/runs/it95_smoke/config.json — flag-identical), then:

  A  CLEAN wall time: >=40 real steps (phase0_step_pyramid + backward + clip + opt),
     5 warmup discarded -> median ms + steps/s; ~20 more with struct_weight=0 ->
     structure-trunk cost. Peak memory both arms.
  B  ATTRIBUTION: monkeypatch sync-timers around every GT-prep / model stage
     (kde_target_ragged, radius_edges, ragged_anchor/frame/to_canonical,
     sample_query_ragged, encoder/band forward_ragged, geometry, decoder,
     eval_density_ragged, smooth_mixture, mixture_mass, structure, backward, opt).
     NB the per-stage cuda syncs inflate the total — A vs B totals shown.
  C  GPU-busy: torch.profiler over ~5 steps -> device kernel time / wall.
  D  CPU-offload: torch.set_num_threads(12), one micro's FULL GT-side prep on a CPU
     copy of the bank + H2D bytes of the step kit + Amdahl arithmetic.

  PYTORCH_ALLOC_CONF=expandable_segments:True,garbage_collection_threshold:0.8 \
  python -m e7.profile_pyramid
"""
from __future__ import annotations
import argparse
import json
import os
import statistics
import time
from dataclasses import fields as _dc_fields

import torch

from .config import E7Config
from .model import E7Model
from . import ragged as _ragged
from . import density_decoder as _dd
from . import train_e7 as _tr
from .train_e7 import RaggedSampler, phase0_step_pyramid


# ─────────────────────────── plumbing ───────────────────────────
def _sync(dev):
    if dev.type == "cuda":
        torch.cuda.synchronize()


def build_cfg(config_json: str) -> E7Config:
    """The it9.5 envelope: E7Config fields straight from the smoke run's config.json
    (that file IS asdict(cfg) as main() built it from the flags). Fields added since
    (struct_pair_budget/struct_checkpoint — the fixed trunk) keep dataclass defaults."""
    raw = json.load(open(config_json))
    names = {f.name for f in _dc_fields(E7Config)}
    kw = {k: (tuple(v) if isinstance(v, list) else v) for k, v in raw.items() if k in names}
    return E7Config(**kw)


def real_step(model, rloader, opt, cfg):
    """ONE real trainer step, verbatim from train_e7.main()'s ragged branch
    (steady state: phase 2, floor fully ramped, alpha=1)."""
    rb = rloader.next()
    opt.zero_grad(set_to_none=True)
    loss, logs, _ = phase0_step_pyramid(model, rb, cfg, phase=2,
                                        floor_scale=1.0, center_alpha=1.0)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
    opt.step()
    return logs


class StageTimer:
    """Sync-fenced accumulating timers, installed by monkeypatch. Nested wrapped
    calls (radius_edges inside encoder.forward_ragged) double-count by design —
    presented as a sub-line."""

    def __init__(self, dev):
        self.dev = dev
        self.acc: dict[str, float] = {}
        self.cnt: dict[str, int] = {}
        self.enabled = False
        self._restore = []

    def wrap(self, name, fn):
        def w(*a, **k):
            if not self.enabled:
                return fn(*a, **k)
            _sync(self.dev)
            t0 = time.perf_counter()
            out = fn(*a, **k)
            _sync(self.dev)
            self.acc[name] = self.acc.get(name, 0.0) + (time.perf_counter() - t0)
            self.cnt[name] = self.cnt.get(name, 0) + 1
            return out
        return w

    def patch_module(self, mod, attr, name):
        orig = getattr(mod, attr)
        self._restore.append((mod, attr, orig, False))
        setattr(mod, attr, self.wrap(name, orig))

    def patch_instance(self, obj, attr, name):
        orig = getattr(obj, attr)                     # bound method (class lookup)
        self._restore.append((obj, attr, orig, True))
        object.__setattr__(obj, attr, self.wrap(name, orig))

    def unpatch(self):
        for obj, attr, orig, inst in self._restore:
            if inst:
                obj.__dict__.pop(attr, None)          # restore class-level method
            else:
                setattr(obj, attr, orig)
        self._restore.clear()

    def timed(self, name, fn):
        _sync(self.dev)
        t0 = time.perf_counter()
        out = fn()
        _sync(self.dev)
        self.acc[name] = self.acc.get(name, 0.0) + (time.perf_counter() - t0)
        self.cnt[name] = self.cnt.get(name, 0) + 1
        return out


# struct-trunk draw recorder: phase0_step_pyramid draws n_sel internally; on an OOM
# the logs never come back, so a passthrough shim on structure.forward remembers it.
_LAST_STRUCT = {"n": -1}


def install_struct_probe(model):
    if model.structure is None:
        return
    orig = model.structure.forward
    def rec(*args, **kw):
        nm = kw.get("node_mask", args[4] if len(args) > 4 else None)
        if nm is not None:
            _LAST_STRUCT["n"] = int(nm.shape[1])
        return orig(*args, **kw)
    object.__setattr__(model.structure, "forward", rec)


# ─────────────────────────── arms ───────────────────────────
def arm_a(model, rloader, opt, cfg, dev, steps, warmup, label):
    times, struct_ns, peaks, ooms = [], [], [], []
    for it in range(steps + warmup):
        if dev.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        _sync(dev)
        _LAST_STRUCT["n"] = -1
        t0 = time.perf_counter()
        try:
            logs = real_step(model, rloader, opt, cfg)
            oom = False
        except torch.OutOfMemoryError:
            oom = True
            logs = {"struct_n": _LAST_STRUCT["n"]}
            opt.zero_grad(set_to_none=True)
            torch.cuda.empty_cache()
        _sync(dev)
        dt = (time.perf_counter() - t0) * 1e3
        pk = torch.cuda.max_memory_allocated() / 2 ** 30 if dev.type == "cuda" else 0.0
        if it >= warmup:
            if oom:
                ooms.append(dict(struct_n=int(logs.get("struct_n", -1)), peak_gb=pk))
                print(f"    [A:{label}] step {it - warmup}: OOM at struct_n="
                      f"{logs.get('struct_n', -1)} (peak-at-fail {pk:.2f}GB)")
            else:
                times.append(dt)
                struct_ns.append(int(logs.get("struct_n", -1)))
                peaks.append(pk)
    if not times:
        print(f"[A:{label}] every step OOMed")
        return dict(times=[], oom_steps=ooms, median=float("nan"), mean=float("nan"),
                    peak_gb=max(o["peak_gb"] for o in ooms), by_struct_n={})
    peak = max(peaks + [o["peak_gb"] for o in ooms])
    med = statistics.median(times)
    print(f"[A:{label}] steps={len(times)} (+{len(ooms)} OOM) median={med:.1f}ms "
          f"mean={statistics.mean(times):.1f}ms "
          f"p10={sorted(times)[len(times)//10]:.1f} p90={sorted(times)[-max(len(times)//10,1)]:.1f} "
          f"steps/s={1e3/med:.3f} peak_mem={peak:.2f}GB")
    by_n, pk_n = {}, {}
    for t, n, p in zip(times, struct_ns, peaks):
        by_n.setdefault(n, []).append(t)
        pk_n.setdefault(n, []).append(p)
    for n in sorted(by_n):
        print(f"    struct_n={n:4d}: {len(by_n[n]):2d} steps  mean={statistics.mean(by_n[n]):7.1f}ms  "
              f"peak={max(pk_n[n]):.2f}GB")
    return dict(times=times, struct_ns=struct_ns, peaks=peaks, oom_steps=ooms, median=med,
                mean=statistics.mean(times), peak_gb=peak,
                by_struct_n={int(n): statistics.mean(v) for n, v in by_n.items()},
                peak_by_struct_n={int(n): max(v) for n, v in pk_n.items()})


def arm_b(model, rloader, opt, cfg, dev, steps, warmup):
    tm = StageTimer(dev)
    # GT-side prep (in-function imports in train_e7/encoder resolve module attrs at call time)
    tm.patch_module(_ragged, "kde_target_ragged", "kde_target")
    tm.patch_module(_ragged, "radius_edges", "radius_edges")
    tm.patch_module(_ragged, "ragged_anchor", "anchor")
    tm.patch_module(_ragged, "ragged_frame", "frame")
    tm.patch_module(_ragged, "ragged_to_canonical", "to_canonical")
    tm.patch_module(_tr, "sample_query_ragged", "sample_query")
    # density eval — patch BOTH the source module and the names train_e7 imported at top
    tm.patch_module(_dd, "eval_density_ragged", "eval_density")
    tm.patch_module(_dd, "smooth_mixture", "smooth_mixture")
    tm.patch_module(_dd, "mixture_mass", "mixture_mass")
    tm.patch_module(_tr, "eval_density_ragged", "eval_density")
    tm.patch_module(_tr, "smooth_mixture", "smooth_mixture")
    # model stages (instance patch: nn.Module.__call__ reads self.forward from __dict__ first)
    tm.patch_instance(model.encoder, "forward_ragged", "encoder")
    for j, band in enumerate(model.bands):
        tm.patch_instance(band, "forward_ragged", f"band{j}")
    if model.geometry is not None:
        tm.patch_instance(model.geometry, "forward", "geometry")
    tm.patch_instance(model.decoder, "forward", "decoder")
    if model.structure is not None:
        tm.patch_instance(model.structure, "forward", "structure")

    total, done, n_oom = 0.0, 0, 0
    it = 0
    while done < steps or it < warmup:
        tm.enabled = it >= warmup
        it += 1
        snap_acc, snap_cnt = dict(tm.acc), dict(tm.cnt)
        _sync(dev)
        t0 = time.perf_counter()
        try:
            rb = tm.timed("draw", rloader.next) if tm.enabled else rloader.next()
            opt.zero_grad(set_to_none=True)
            loss, logs, _ = phase0_step_pyramid(model, rb, cfg, phase=2,
                                                floor_scale=1.0, center_alpha=1.0)
            if tm.enabled:
                tm.timed("backward", loss.backward)
                tm.timed("clip", lambda: torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip))
                tm.timed("opt", opt.step)
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
                opt.step()
        except torch.OutOfMemoryError:
            tm.acc, tm.cnt = snap_acc, snap_cnt          # discard the partial step
            n_oom += 1
            opt.zero_grad(set_to_none=True)
            torch.cuda.empty_cache()
            continue
        _sync(dev)
        if tm.enabled:
            total += time.perf_counter() - t0
            done += 1
    tm.unpatch()
    if n_oom:
        print(f"[B] {n_oom} OOM step(s) discarded")
    ms = {k: v / done * 1e3 for k, v in tm.acc.items()}
    calls = {k: v / done for k, v in tm.cnt.items()}
    tot_ms = total / done * 1e3
    # encoder wrapper time includes the nested radius_edges wrapper — split for display
    enc_excl = ms.get("encoder", 0.0) - ms.get("radius_edges", 0.0)
    toplevel = ["draw", "anchor", "frame", "to_canonical", "encoder",
                "band0", "band1", "band2", "band3", "geometry", "decoder",
                "sample_query", "kde_target", "smooth_mixture", "eval_density",
                "mixture_mass", "structure", "backward", "clip", "opt"]
    resid = tot_ms - sum(ms.get(k, 0.0) for k in toplevel)
    print(f"[B] instrumented step total = {tot_ms:.1f}ms/step (sync-inflated; compare arm A)")
    order = ["draw", "anchor", "frame", "to_canonical", "radius_edges", "encoder",
             "band0", "band1", "band2", "band3", "geometry", "decoder",
             "sample_query", "kde_target", "smooth_mixture", "eval_density",
             "mixture_mass", "structure", "backward", "clip", "opt"]
    for k in order:
        if k not in ms:
            continue
        v = enc_excl if k == "encoder" else ms[k]
        tag = " (excl. radius_edges)" if k == "encoder" else ""
        sub = "  └─ " if k == "radius_edges" else ""
        print(f"    {sub}{k:14s}{tag:22s} {v:8.2f}ms  {100*v/tot_ms:5.1f}%   x{calls.get(k,0):.0f}/step")
    print(f"    {'residual':36s} {resid:8.2f}ms  {100*resid/tot_ms:5.1f}%   (untimed python/sync)")
    return dict(stage_ms=ms, calls=calls, total_ms=tot_ms, resid_ms=resid, enc_excl_ms=enc_excl)


def arm_c(model, rloader, opt, cfg, dev, steps):
    from torch.profiler import profile, ProfilerActivity
    for attempt, n in enumerate([steps, steps, max(steps - 2, 3), max(steps - 2, 3)]):
        try:
            real_step(model, rloader, opt, cfg)      # warm (also skips past OOM draws)
            _sync(dev)
            t0 = time.perf_counter()
            with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
                for _ in range(n):
                    real_step(model, rloader, opt, cfg)
                _sync(dev)
            wall_ms = (time.perf_counter() - t0) * 1e3
            steps = n
            break
        except torch.OutOfMemoryError:
            opt.zero_grad(set_to_none=True)
            torch.cuda.empty_cache()
            print(f"[C] attempt {attempt}: OOM (an oversized struct draw) — retrying")
    else:
        print("[C] all attempts OOMed — no GPU-busy number")
        return dict(wall_ms=float("nan"), dev_ms=float("nan"), busy_pct=float("nan"),
                    per_step_ms=float("nan"), dev_ms_per_step=float("nan"))
    ka = prof.key_averages()
    def _dev_us(e):
        return getattr(e, "self_device_time_total", getattr(e, "self_cuda_time_total", 0))
    # kernel time is attributed TWICE in key_averages (to the kernel event AND the
    # launching CPU op) — count device-side events only (matches the table footer)
    from torch.autograd import DeviceType
    dev_ms = sum(_dev_us(e) for e in ka if e.device_type == DeviceType.CUDA) / 1e3
    if dev_ms == 0.0:
        dev_ms = sum(_dev_us(e) for e in ka) / 2e3
    busy = 100.0 * dev_ms / wall_ms
    print(f"[C] profiled {steps} steps: wall={wall_ms:.0f}ms ({wall_ms/steps:.0f}ms/step) "
          f"device-kernel={dev_ms:.0f}ms -> GPU busy {busy:.1f}% of PROFILED wall")
    try:
        print(ka.table(sort_by="self_cpu_time_total", row_limit=12))
    except Exception:
        pass
    try:
        print(ka.table(sort_by="self_device_time_total", row_limit=12))
    except Exception:
        try:
            print(ka.table(sort_by="self_cuda_time_total", row_limit=12))
        except Exception:
            pass
    return dict(wall_ms=wall_ms, dev_ms=dev_ms, busy_pct=busy, per_step_ms=wall_ms / steps,
                dev_ms_per_step=dev_ms / steps)


def arm_d(cfg, per_n, threads=12, reps=5):
    """One micro's FULL GT-side prep on CPU — everything grad-free a DataLoader
    worker could ship: bank index, anchor, frame, canonical, query, 4x KDE, edges."""
    cpu = torch.device("cpu")
    smp = RaggedSampler(cfg.bank_path, cpu, cfg.seed + 2, cfg.n_range, per_n)
    nb = len(cfg.band_target_sigma)
    qpg = max(cfg.n_query // nb, 128)
    jit = max(0.5 * min(cfg.band_target_sigma), 0.02)
    margin = max(cfg.band_region_sigma)

    def once():
        t = {}
        def tick(name, fn):
            t0 = time.perf_counter()
            out = fn()
            t[name] = (time.perf_counter() - t0) * 1e3
            return out
        rb = tick("bank_index", smp.next)
        anchor = tick("anchor", lambda: _ragged.ragged_anchor(rb))
        frame = tick("frame", lambda: _ragged.ragged_frame(rb, anchor))
        pc = tick("to_canonical", lambda: _ragged.ragged_to_canonical(rb, frame, anchor) / cfg.frame_scale)
        half = 2.5 * anchor.scale / cfg.frame_scale + margin
        q, qb, qc = tick("sample_query", lambda: _tr.sample_query_ragged(
            pc, rb.batch, rb.counts, qpg, jit, cfg.query_bbox_frac, half))
        tgt = []
        for i, ts in enumerate(cfg.band_target_sigma):
            tgt.append(tick(f"kde_s{i}", lambda s=ts: _ragged.kde_target_ragged(pc, rb.counts, q, qc, s)))
        edges = tick("radius_edges", lambda: _ragged.radius_edges(rb.x, rb.batch, rb.counts, cfg.cutoff))
        return t, rb, pc, anchor, frame, q, qb, qc, tgt, edges

    def run(nthreads, r):
        torch.set_num_threads(nthreads)
        rows = []
        for _ in range(r + 1):                        # +1 warmup
            rows.append(once())
        stages = {}
        for t, *_ in rows[1:]:
            for k, v in t.items():
                stages.setdefault(k, []).append(v)
        med = {k: statistics.median(v) for k, v in stages.items()}
        return med, rows[-1]

    med12, last = run(threads, reps)
    med1, _ = run(1, 2)
    tot12 = sum(med12.values())
    tot1 = sum(med1.values())
    print(f"[D] CPU GT-side prep, ONE micro ({per_n}/N):")
    for k in med12:
        print(f"    {k:14s} {med12[k]:8.1f}ms ({threads}t)   {med1[k]:8.1f}ms (1t)")
    print(f"    {'TOTAL':14s} {tot12:8.1f}ms ({threads}t)   {tot1:8.1f}ms (1t)")

    _, rb, pc, anchor, frame, q, qb, qc, tgt, edges = last
    nB = rb.num_graphs
    sq = q.shape[0]
    h2d = {
        "x[ΣN,3]f32": rb.x.numel() * 4,
        "pc[ΣN,3]f32": pc.numel() * 4,
        "batch[ΣN]i64": rb.batch.numel() * 8,
        "counts[B]i64": rb.counts.numel() * 8,
        "edges[2,E]i64": edges.numel() * 8,
        "query[ΣQ,3]f32": q.numel() * 4,
        "qbatch[ΣQ]i64": qb.numel() * 8,
        "qcounts[B]i64": qc.numel() * 8,
        "targets 4x[ΣQ]f32": sum(t.numel() for t in tgt) * 4,
        "anchor+scale f32": (anchor.anchor.numel() + anchor.scale.numel()) * 4,
        "frame R+conf f32": (frame.R.numel() + frame.confidence.numel()) * 4,
    }
    tot_mb = sum(h2d.values()) / 2 ** 20
    print(f"[D] step-kit H2D: ΣN={rb.x.shape[0]} B={nB} E={edges.shape[1]} ΣQ={sq}")
    for k, v in h2d.items():
        print(f"    {k:20s} {v/2**20:7.2f} MB")
    print(f"    {'TOTAL':20s} {tot_mb:7.2f} MB  (~{tot_mb/10:.2f}ms at 10GB/s pageable, "
          f"~{tot_mb/25:.2f}ms pinned)")
    return dict(cpu_ms_12t=tot12, cpu_ms_1t=tot1, stages_12t=med12, stages_1t=med1,
                h2d_mb=tot_mb, h2d_bytes=h2d, sum_n=int(rb.x.shape[0]),
                n_edges=int(edges.shape[1]), sum_q=int(sq))


# ─────────────────────────── main ───────────────────────────
def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="e7/runs/it95_smoke/config.json")
    ap.add_argument("--per-n", type=int, default=48)
    ap.add_argument("--steps-a", type=int, default=40)
    ap.add_argument("--steps-off", type=int, default=20)
    ap.add_argument("--steps-b", type=int, default=20)
    ap.add_argument("--steps-c", type=int, default=5)
    ap.add_argument("--pair-budget", type=int, default=0)   # >0: override cfg.struct_pair_budget
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--threads", type=int, default=12)
    ap.add_argument("--out", default="")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args(argv)
    dev = torch.device(a.device)
    alloc = os.environ.get("PYTORCH_ALLOC_CONF", "")
    if "expandable_segments" not in alloc:
        print(f"[WARN] PYTORCH_ALLOC_CONF={alloc!r} — expandable_segments:True is the "
              f"training envelope; numbers may not transfer.")

    cfg = build_cfg(a.config)
    if a.pair_budget > 0:
        cfg.struct_pair_budget = a.pair_budget
    torch.manual_seed(cfg.seed)
    model = E7Model(cfg).to(dev)
    install_struct_probe(model)
    rloader = RaggedSampler(cfg.bank_path, dev, cfg.seed + 1, cfg.n_range, a.per_n)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    sum_n = a.per_n * sum(rloader.ns)
    print(f"[profile] backend={model.backend.name} params="
          f"{sum(p.numel() for p in model.parameters())/1e6:.2f}M cutoff={cfg.cutoff} "
          f"ns={rloader.ns} per_n={a.per_n} -> {a.per_n*len(rloader.ns)} graphs, "
          f"ΣN={sum_n}/micro; bands={cfg.band_kmax} n_query={cfg.n_query} "
          f"struct_w={cfg.struct_weight} pair_budget=2^{cfg.struct_pair_budget.bit_length()-1} "
          f"alloc_conf={alloc!r}")

    res = {"env": {"ns": rloader.ns, "per_n": a.per_n, "sum_n": sum_n,
                   "params_m": sum(p.numel() for p in model.parameters()) / 1e6}}
    res["A"] = arm_a(model, rloader, opt, cfg, dev, a.steps_a, a.warmup, "struct ON")
    if res["A"].get("oom_steps"):
        # the given envelope OOMs on some struct draws — measure the nearest
        # RUNNABLE budget so the 512-struct step cost is still on the record
        pb = cfg.struct_pair_budget
        cfg.struct_pair_budget = pb // 2
        res["A_halfbudget"] = arm_a(model, rloader, opt, cfg, dev, 12, 1,
                                    f"struct ON, pair_budget/2=2^{(pb//2).bit_length()-1}")
        cfg.struct_pair_budget = pb
    sw = cfg.struct_weight
    cfg.struct_weight = 0.0
    res["A_off"] = arm_a(model, rloader, opt, cfg, dev, a.steps_off, a.warmup, "struct OFF")
    cfg.struct_weight = sw
    print(f"[A] structure-trunk cost: median {res['A']['median']-res['A_off']['median']:+.1f}ms "
          f"mean {res['A']['mean']-res['A_off']['mean']:+.1f}ms")

    res["B"] = arm_b(model, rloader, opt, cfg, dev, a.steps_b, 3)
    prep_keys = ["draw", "anchor", "frame", "to_canonical", "sample_query",
                 "kde_target", "radius_edges"]
    prep_ms = sum(res["B"]["stage_ms"].get(k, 0.0) for k in prep_keys)
    res["B"]["gt_prep_ms"] = prep_ms
    res["B"]["gt_prep_pct"] = 100 * prep_ms / res["B"]["total_ms"]
    print(f"[B] GT-side prep (draw+anchor+frame+canon+query+KDE+edges) = {prep_ms:.1f}ms "
          f"= {res['B']['gt_prep_pct']:.1f}% of the instrumented step")

    res["C"] = arm_c(model, rloader, opt, cfg, dev, a.steps_c)
    busy_clean = 100 * res["C"]["dev_ms_per_step"] / res["A"]["median"]
    res["C"]["busy_vs_clean_pct"] = busy_clean
    print(f"[C] device-kernel/CLEAN-median-step = {busy_clean:.1f}% "
          f"(profiler inflates wall; this uses arm-A wall)")

    if dev.type == "cuda":
        del model, opt, rloader
        torch.cuda.empty_cache()
    res["D"] = arm_d(cfg, a.per_n, a.threads)

    # Amdahl: a 12-worker prefetch pipeline hides the GT-side prep iff it can deliver
    # one kit per residual step time; each worker is single-threaded -> per-worker
    # time ~= the 1-thread prep; pipeline period ~= cpu_ms_1t / 12.
    f = res["B"]["gt_prep_pct"] / 100.0
    step = res["A"]["median"]
    h2d_ms = res["D"]["h2d_mb"] / 10.0                 # 10 GB/s pageable, conservative
    new_step = step * (1 - f) + h2d_ms
    period = res["D"]["cpu_ms_1t"] / 12.0
    hidden = period <= new_step
    res["amdahl"] = dict(f=f, step_ms=step, new_step_ms=new_step, h2d_ms=h2d_ms,
                         pipeline_period_ms=period, prep_hidden=hidden,
                         speedup=step / max(new_step, period),
                         new_steps_per_s=1e3 / max(new_step, period))
    print(f"[VERDICT] offloadable fraction f={f:.3f}; step {step:.0f}ms -> "
          f"{step*(1-f):.0f}ms + {h2d_ms:.1f}ms H2D = {new_step:.0f}ms; "
          f"12-worker pipeline period = {res['D']['cpu_ms_1t']:.0f}/12 = {period:.0f}ms "
          f"({'hidden' if hidden else 'NOT hidden — pipeline-bound'}); "
          f"speedup x{res['amdahl']['speedup']:.2f} -> {res['amdahl']['new_steps_per_s']:.2f} steps/s")

    if a.out:
        with open(a.out, "w") as fh:
            json.dump(res, fh, indent=1, default=float)
        print(f"[profile] results -> {a.out}")


if __name__ == "__main__":
    main()
