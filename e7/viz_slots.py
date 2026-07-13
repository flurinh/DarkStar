"""Visualize the slot partition: color the ORIGINAL cloud's nodes by which slot they
belong to, one row per pyramid band (coarse → fine). Lets you SEE whether structurally
cohesive, differently-sized regions emerge at each coarseness. Slot centers = black ✕.

  python -m autoencoder.e7.viz_slots --steps 500 --bank data/bank_e7big.pt --sizes 24,48,64
"""
from __future__ import annotations
import argparse
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from .config import E7Config
from .model import E7Model
from .train_e7 import build_loader, phase0_step, unpack, _lr_at, _resolve
from .anchor import compute_anchor
from .canonical_frame import canonical_frame, to_canonical


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=500)
    ap.add_argument("--bank", default="data/bank_e7big.pt")
    ap.add_argument("--sizes", default="24,48,64")
    ap.add_argument("--batch", type=int, default=48)
    ap.add_argument("--backend", default="cuet")
    ap.add_argument("--cutoff", type=float, default=1.0)   # bank units; Mpc banks need ~2x NN (~4.3)
    ap.add_argument("--out", default="e7/slot_viz.png")
    a = ap.parse_args(argv)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    sizes = [int(s) for s in a.sizes.split(",")]

    torch.manual_seed(0)
    cfg = E7Config(backend=a.backend, bank_path=a.bank, steps=a.steps, cutoff=a.cutoff)
    m = E7Model(cfg).to(dev)
    loader = build_loader(cfg, dev, a.batch)
    opt = torch.optim.Adam(m.parameters(), lr=cfg.lr)
    print(f"training {a.steps} steps on {a.bank} ...")
    for step in range(a.steps):
        for pg in opt.param_groups:
            pg["lr"] = _lr_at(step, cfg)
        loss, logs, out, _ = phase0_step(m, loader.next(dev), cfg)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
    m.eval()

    nb = len(m.band_specs)
    fig = plt.figure(figsize=(4.2 * len(sizes), 4.2 * nb))
    with torch.no_grad():
        for col, N in enumerate(sizes):
            data = loader.next(dev, force_n=N)
            pos, nm, _ = unpack(data)
            anchor = compute_anchor(pos, nm)
            frame = canonical_frame(pos, anchor)
            pc = (to_canonical(pos, frame, anchor) / anchor.scale.reshape(-1, 1, 1))[0].cpu().numpy()  # sample 0
            o = m(pos, nm, anchor=anchor, decode=False)
            for row, ss in enumerate(o.slots.levels):
                asg = ss.attn[0].argmax(0).cpu().numpy()            # [N] slot per node
                centers = ss.centers[0].cpu().numpy()               # [S,3]
                k = ss.codes.shape[1]
                ax = fig.add_subplot(nb, len(sizes), row * len(sizes) + col + 1, projection="3d")
                colors = plt.cm.tab20(np.linspace(0, 1, max(k, 2)))
                ax.scatter(pc[:, 0], pc[:, 1], pc[:, 2], c=colors[asg], s=28, depthshade=False)
                ax.scatter(centers[:, 0], centers[:, 1], centers[:, 2], c="k", marker="X", s=70)
                cnt = np.bincount(asg, minlength=k)
                ax.set_title(f"N={N}  band{row}: {k} slots · region sizes {int(cnt.min())}–{int(cnt.max())} "
                             f"(mean {cnt.mean():.1f})", fontsize=9)
                ax.set_xticks([]); ax.set_yticks([]); ax.set_zticks([])
    fig.suptitle("E7 slot partition — nodes colored by slot, rows=bands (coarse→fine)", fontsize=11)
    fig.tight_layout()
    out = _resolve(a.out) if "/" in a.out else a.out
    fig.savefig(a.out, dpi=110, bbox_inches="tight")
    print(f"saved {a.out}")


if __name__ == "__main__":
    main()
