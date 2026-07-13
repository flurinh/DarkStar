"""Cold-reload verification: rebuild the model from a checkpoint in a fresh process,
re-run the mechanical gate, and compare per-band density L2 against a random-init
model of identical config on identical batches (trained must be <= 0.5x random).

  python -m e7.eval_checkpoint --ckpt e7/runs/<name>/checkpoints/step_XXXX_final.pt
Exit code 0 = pass.
"""
from __future__ import annotations
import argparse
import sys
from dataclasses import fields

import torch

from .config import E7Config
from .model import E7Model
from .train_e7 import build_loader, evaluate_gate, _gate_verdict, _gate_str, phase0_step


def cfg_from_ckpt(ck: dict) -> E7Config:
    names = {f.name for f in fields(E7Config)}
    raw = {k: (tuple(v) if isinstance(v, list) else v) for k, v in ck["config"].items() if k in names}
    return E7Config(**raw)


def load_model(ckpt_path: str, device) -> tuple:
    ck = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = cfg_from_ckpt(ck)
    model = E7Model(cfg).to(device)
    model.load_state_dict(ck["model"], strict=True)
    model.eval()
    return model, cfg, ck


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--bank", default=None)                     # override cfg.bank_path
    ap.add_argument("--batches", type=int, default=20)
    ap.add_argument("--batch", type=int, default=48)
    ap.add_argument("--ppb", type=int, default=0)
    ap.add_argument("--ratio", type=float, default=0.5)         # trained/random l2 must be <= this
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args(argv)
    dev = torch.device(a.device)

    model, cfg, ck = load_model(a.ckpt, dev)
    if a.bank:
        cfg.bank_path = a.bank
    cfg.level_mask_prob = 0.0                                   # deterministic: score ALL bands
    print(f"[reload] step={ck.get('step')} backend={model.backend.name} cutoff={cfg.cutoff} "
          f"params={sum(p.numel() for p in model.parameters()) / 1e6:.2f}M strict-load OK")

    loader = build_loader(cfg, dev, a.batch, a.ppb)
    torch.manual_seed(0)
    g = evaluate_gate(model, loader, cfg, dev)
    ok_gate = _gate_verdict(g)
    print(f"[reload] gate: {_gate_str(g)}  ->  {'PASS' if ok_gate else 'FAIL'}")
    model.eval()                    # evaluate_gate() restores train mode — undo, or the trained
                                    # model gets slot-content noise the random reference doesn't

    torch.manual_seed(123)                                      # random-init reference, same config
    rand = E7Model(cfg).to(dev)
    rand.eval()
    sums = {}
    with torch.no_grad():
        for i in range(a.batches):
            data = loader.next(dev)
            for tag, m in (("trained", model), ("random", rand)):
                torch.manual_seed(10_000 + i)                   # identical query draw for both models
                _, logs, _, _ = phase0_step(m, data, cfg, phase=2, floor_scale=0.0)
                for k, v in logs.items():
                    if k.startswith("l2_"):
                        sums.setdefault((tag, k), 0.0)
                        sums[(tag, k)] += v / a.batches
    ok_l2 = True
    for band in sorted({k for (_, k) in sums}):
        tr, rd = sums[("trained", band)], sums[("random", band)]
        ratio = tr / max(rd, 1e-12)
        ok_l2 &= ratio <= a.ratio
        print(f"[reload] {band}: trained={tr:.4f} random={rd:.4f} ratio={ratio:.3f} "
              f"(need <= {a.ratio}) -> {'PASS' if ratio <= a.ratio else 'FAIL'}")

    ok = ok_gate and ok_l2
    print(f"[reload] VERDICT: {'PASS' if ok else 'FAIL'}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
