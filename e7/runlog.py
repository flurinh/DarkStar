"""Run persistence for E7 — the harness had none (stdout only). Provides a per-run
directory with a file log, wandb logging, config dump, checkpoints, and a place for
HTML/PNG figures. Wandb is best-effort (falls back to offline, then to disabled).

  run_dir = e7/runs/<name>/
    ├── config.json          full E7Config
    ├── log.txt              everything printed
    ├── checkpoints/         step_*.pt (model+opt+cfg), phase boundaries + end
    └── figures/             slot-partition + assoc HTML/PNG snapshots

Note: probe r2n rows in metrics.jsonl are only comparable within one
probe/semantics_version (see e7/probe.py — pre-fix version-1 r2n is an artifact).
"""
from __future__ import annotations

import dataclasses
import json
import math
import pathlib
import time
from typing import Optional

import torch


class RunLogger:
    def __init__(self, name: str, cfg, use_wandb: bool = True, root: Optional[str] = None):
        root = pathlib.Path(root) if root else pathlib.Path(__file__).resolve().parent / "runs"
        self.dir = root / name
        (self.dir / "checkpoints").mkdir(parents=True, exist_ok=True)
        (self.dir / "figures").mkdir(parents=True, exist_ok=True)
        self.name = name
        self._log = open(self.dir / "log.txt", "a")
        self._mfile = open(self.dir / "metrics.jsonl", "a")   # always-on on-disk metrics
                                                              # (wandb-independent; viz_curves reads it)
        cfgd = dataclasses.asdict(cfg) if dataclasses.is_dataclass(cfg) else dict(cfg)
        (self.dir / "config.json").write_text(json.dumps(cfgd, indent=2, default=str))
        self.wandb = None
        if use_wandb:
            try:
                import wandb
                self.wandb = wandb.init(project="e7", name=name, config=cfgd,
                                        dir=str(self.dir), settings=wandb.Settings(start_method="thread"))
                self.log(f"[runlog] wandb online: {self.wandb.url}")
            except Exception as e:
                try:
                    import wandb, os
                    os.environ["WANDB_MODE"] = "offline"
                    self.wandb = wandb.init(project="e7", name=name, config=cfgd, dir=str(self.dir))
                    self.log(f"[runlog] wandb OFFLINE ({e}); syncs later from {self.dir}")
                except Exception as e2:
                    self.log(f"[runlog] wandb disabled ({e2})")
        self.log(f"[runlog] run dir: {self.dir}")

    def log(self, msg: str):
        print(msg, flush=True)
        self._log.write(msg + "\n")
        self._log.flush()

    def metrics(self, step: int, d: dict):
        clean = {k: (float(v) if isinstance(v, (int, float)) else v) for k, v in d.items()}
        safe = {k: (None if isinstance(v, float) and not math.isfinite(v) else v)
                for k, v in clean.items()}                    # bare NaN breaks strict JSON parsers
        self._mfile.write(json.dumps({**safe, "step": int(step), "t": round(time.time(), 2)}) + "\n")
        self._mfile.flush()
        if self.wandb is not None:
            self.wandb.log(clean, step=step)

    def figure(self, step: int, key: str, path):
        path = str(path)
        if self.wandb is None:
            return
        import wandb
        if path.endswith(".html"):
            self.wandb.log({key: wandb.Html(open(path).read())}, step=step)
        else:
            self.wandb.log({key: wandb.Image(path)}, step=step)

    def checkpoint(self, model, opt, step: int, cfg, tag: str = ""):
        p = self.dir / "checkpoints" / f"step_{step}{('_' + tag) if tag else ''}.pt"
        cfgd = dataclasses.asdict(cfg) if dataclasses.is_dataclass(cfg) else dict(cfg)
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(),
                    "step": step, "config": cfgd}, p)
        self.log(f"[runlog] checkpoint → {p.name}")
        return p

    def close(self):
        try:
            self._log.close()
            self._mfile.close()
        finally:
            if self.wandb is not None:
                self.wandb.finish()
