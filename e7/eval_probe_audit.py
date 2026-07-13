"""it12 audit: corrected fixed-probe readout on a frozen checkpoint.

Runs probe_eval with the transport-parity fixes (C_j scored directly, cap-gate
first_active rescue, per-view R² median, train-semantics mass counterfactual)
on views drawn from the given bank. probeho is intentionally skipped unless a
--holdout bank is supplied: the training-time default pointed galaxy runs at
the LAMINATE eval bank (cross-domain — audit finding).

  python -m e7.eval_probe_audit --ckpt <ckpt> --bank data/bank_galaxy10k.pt
"""
from __future__ import annotations
import argparse
import json

import torch

from .eval_checkpoint import load_model
from .probe import ProbeSet, probe_eval
from .train_e7 import _bank_tensors


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--bank", default="data/bank_galaxy10k.pt")
    ap.add_argument("--holdout", default="/nonexistent")   # skip laminate default
    ap.add_argument("--views", type=int, default=64)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args(argv)
    dev = torch.device(a.device)
    model, cfg, _ = load_model(a.ckpt, dev)
    bank = _bank_tensors(a.bank)
    probes = ProbeSet(cfg, dev, bank, b=a.views, holdout_path=a.holdout)
    m = probe_eval(model, probes, cfg)
    for k in sorted(m):
        if any(t in k for t in ("l2_", "r2", "actfrac")):
            print(f"{k:32s} {m[k]:.4f}")
    print(json.dumps({k: round(v, 5) for k, v in m.items()
                      if "usage/" in k or "geo/" in k}, indent=1))


if __name__ == "__main__":
    main()
