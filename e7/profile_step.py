"""Step-time breakdown of phase0_step, per bank N — the evidence for pipeline decisions.

Times each stage with explicit cuda syncs: batch draw, anchor+frame, query sampling,
KDE targets (the only grad-free stage a CPU thread could in principle overlap), model
forward, backward, optimizer step. If `targets` is a few % of the step there is nothing
to win by overlapping it; the throughput lever is then batch size / --agg.

  python -m e7.profile_step --bank data/bank_e7big.pt --cutoff 4.3 --ppb 3072 --batch 256
"""
from __future__ import annotations
import argparse
import time

import torch

from .config import E7Config
from .model import E7Model
from .anchor import compute_anchor
from .canonical_frame import canonical_frame, to_canonical
from .losses import smoothed_target_density, density_l2_loss
from .train_e7 import build_loader, unpack, sample_query


def _sync(dev):
    if dev.type == "cuda":
        torch.cuda.synchronize()


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--bank", default="data/bank_e7big.pt")
    ap.add_argument("--backend", default="cuet")
    ap.add_argument("--cutoff", type=float, default=1.0)
    ap.add_argument("--batch", type=int, default=48)            # cap when --ppb > 0
    ap.add_argument("--ppb", type=int, default=0)               # points-per-batch budget
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args(argv)
    dev = torch.device(a.device)

    cfg = E7Config(backend=a.backend, bank_path=a.bank, cutoff=a.cutoff)
    cfg.n_range = (1, 10 ** 9)                                  # profile every N in the bank
    torch.manual_seed(0)
    model = E7Model(cfg).to(dev)
    loader = build_loader(cfg, dev, a.batch, a.ppb)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    print(f"[profile] backend={model.backend.name} cutoff={cfg.cutoff} "
          f"params={sum(p.numel() for p in model.parameters()) / 1e6:.2f}M device={dev}")

    stages = ("draw", "anchor+frame", "query", "targets", "forward", "loss", "backward", "opt")
    for n in sorted(loader.bank):
        acc = {s: 0.0 for s in stages}
        if dev.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        b = loader.batch_for(n)
        for it in range(a.steps + 5):                           # 5 warmup
            rec = {}
            t0 = time.perf_counter()

            data = loader.next(dev, force_n=n)
            _sync(dev); t1 = time.perf_counter(); rec["draw"] = t1 - t0
            pos, nm, _ = unpack(data)
            anchor = compute_anchor(pos, nm)
            frame = canonical_frame(pos, anchor)
            pos_can = to_canonical(pos, frame, anchor) / anchor.scale.reshape(-1, 1, 1).clamp_min(1e-8)
            _sync(dev); t2 = time.perf_counter(); rec["anchor+frame"] = t2 - t1
            query = sample_query(pos_can, cfg.n_query, cfg.query_jitter, cfg.query_bbox_frac)
            _sync(dev); t3 = time.perf_counter(); rec["query"] = t3 - t2
            targets = [smoothed_target_density(pos_can, query, nm, (s.target_sigma or cfg.target_sigma))
                       for s in model.band_specs]
            _sync(dev); t4 = time.perf_counter(); rec["targets"] = t4 - t3
            out = model(pos, nm, anchor=anchor, query=query, frame=frame)
            _sync(dev); t5 = time.perf_counter(); rec["forward"] = t5 - t4
            dens = list(out.dec.density_at_query)
            loss, cum = 0.0, None
            for j in range(len(dens)):
                pred = dens[j] if cum is None else dens[j] + cum
                loss = loss + density_l2_loss(pred, targets[j].target).mean()
                cum = dens[j].detach() if cum is None else cum + dens[j].detach()
            _sync(dev); t6 = time.perf_counter(); rec["loss"] = t6 - t5
            opt.zero_grad(set_to_none=True)
            loss.backward()
            _sync(dev); t7 = time.perf_counter(); rec["backward"] = t7 - t6
            opt.step()
            _sync(dev); t8 = time.perf_counter(); rec["opt"] = t8 - t7

            if it >= 5:
                for s in stages:
                    acc[s] += rec[s]
        tot = sum(acc.values()) / a.steps * 1e3
        parts = "  ".join(f"{s}={acc[s] / a.steps * 1e3:6.2f}ms({100 * acc[s] / sum(acc.values()):4.1f}%)"
                          for s in stages)
        mem = (torch.cuda.max_memory_allocated() / 2 ** 30) if dev.type == "cuda" else 0.0
        print(f"N={n:4d} B={b:4d}  step={tot:7.2f}ms  peak_mem={mem:5.2f}GB\n         {parts}")


if __name__ == "__main__":
    main()
