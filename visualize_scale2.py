#!/usr/bin/env python3
"""
visualize_scale2.py — figures for the 100k+ scaling story.

    fig_scaling.png   S(N) slot-budget law, per-level allocation, FLOPs
    fig_100k.png      100k-point galaxy & web with slot anchors overlaid
    fig_masks.png     structured masks; hidden objects keep dynamical imprint
    fig_edges.png     typed edges: parent / scale-aware local / filament MST

Usage:  python visualize_scale2.py --out figs
"""
import argparse
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.patches import Circle
from matplotlib.lines import Line2D

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from astro_synth import (Universe, TIERS, LABELS, ENV, MORPH, KPC, MPC, AU,
                         plummer_radii, unit_vectors)
from hierarchy import (slot_budget, build_edges, local_edges, parent_edges,
                       filament_mst, mask_completeness, mask_cone,
                       mask_wedge_extinction, mask_dark_objects,
                       mask_binary_companion, _knn)

LC = {0: "#3d85c8", 1: "#e8a33d", 2: "#111111", 3: "#8e44ad",
      4: "#d62728", 5: "#666666", 6: "#aaaaaa"}
LS = {0: 26, 1: 34, 2: 90, 3: 60, 4: 220, 5: 8, 6: 7}
ENV_C = {0: "#d5d8dc", 1: "#7fb3d5", 2: "#e67e22", 3: "#c0392b"}
plt.rcParams.update({"figure.dpi": 110, "axes.titlesize": 9,
                     "axes.labelsize": 8, "xtick.labelsize": 7,
                     "ytick.labelsize": 7, "legend.fontsize": 7})


# ------------------------------------------------------------------ scaling
def fig_scaling(u, out):
    gi = next(i for i, g in enumerate(u.galaxies)
              if g.morph == MORPH["SPIRAL"])
    Ns = np.array([250, 1000, 4000, 16000, 64000, 100000])
    g_tot, g_levels = [], []
    for N in Ns:
        s = u.sample("galaxy", gi, 0, rotate=False, n_override=int(N))
        b = slot_budget(s)
        g_tot.append(b["total"])
        g_levels.append([l["n_slots"] for l in b["levels"]])
    Nw = np.array([500, 4000, 32000, 100000])
    w_tot = [slot_budget(u.sample("web", 0, 0, rotate=False,
                                  n_override=int(N)))["total"] for N in Nw]
    rr = np.random.default_rng(3)
    p_tot, q_tot = [], []
    for N in Ns:
        r = plummer_radii(rr, int(N), 2.0, r_max=40.0)
        p_tot.append(slot_budget(r[:, None] * unit_vectors(rr, int(N)))["total"])
        q_tot.append(slot_budget(rr.normal(size=(int(N), 3)))["total"])

    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.0))

    ax = axes[0]
    ax.loglog(Ns, Ns / 12, "k--", lw=1,
              label="naive: slots ∝ N/12 (global slot attention)")
    ax.loglog(Ns, g_tot, "o-", color="#c0392b", label="spiral galaxy (measured)")
    ax.loglog(Nw, w_tot, "s-", color="#e67e22", label="cosmic web (measured)")
    ax.loglog(Ns, p_tot, "^-", color="#7f8c8d", label="Plummer sphere (control)")
    ax.loglog(Ns, q_tot, "v-", color="#bdc3c7", label="Gaussian blob (floor)")
    ax.annotate("28× fewer\nat N=100k", xy=(1e5, 300), xytext=(1.3e4, 1500),
                fontsize=8, arrowprops=dict(arrowstyle="->", lw=0.8))
    ax.set_xlabel("points per sample N")
    ax.set_ylabel("latent slots required S")
    ax.set_title("slot budget follows STRUCTURE, not point count\n"
                 "(surprise vs anisotropic-Gaussian parent, z=3, tol=30%)")
    ax.legend(loc="upper left")
    ax.grid(alpha=0.25, which="both")

    ax = axes[1]
    Lmax = max(len(l) for l in g_levels)
    mat = np.zeros((Lmax, len(Ns)))
    for j, l in enumerate(g_levels):
        mat[:len(l), j] = l
    cmap = plt.cm.viridis(np.linspace(0.1, 0.95, Lmax))
    bottom = np.zeros(len(Ns))
    for lev in range(Lmax):
        ax.bar(np.arange(len(Ns)), mat[lev], bottom=bottom,
               color=cmap[lev], width=0.72,
               label=f"lvl {lev}" if 1 < lev < 8 else None)
        bottom += mat[lev]
    ax.set_xticks(np.arange(len(Ns)))
    ax.set_xticklabels([f"{n//1000}k" if n >= 1000 else str(n) for n in Ns])
    ax.set_xlabel("points per sample N")
    ax.set_ylabel("slots per octree level")
    ax.set_title("WHERE the slots live: mid scales (arms, bar, knots)\n"
                 "fine levels stay silent — smooth sheets cost nothing")
    ax.legend(ncol=2)

    ax = axes[2]
    d, T, k = 64, 3, 16
    Ngrid = np.logspace(np.log10(500), 5, 24)
    S_int = np.exp(np.interp(np.log(Ngrid), np.log(Ns), np.log(g_tot)))
    naive = T * Ngrid * (Ngrid / 12) * d + Ngrid * (Ngrid / 12) * d
    L = np.log2(Ngrid)
    hier = T * Ngrid * k * d + T * S_int * k * d + Ngrid * (L + 8) * d
    ax.loglog(Ngrid, naive, "k--", label="global slot attention  O(N·S)")
    ax.loglog(Ngrid, hier, "-", color="#2e86c1",
              label="scale tree  O(N·k + N·logN)")
    ax.fill_between(Ngrid, hier, naive, color="#2e86c1", alpha=0.08)
    ax.annotate(f"{naive[-1]/hier[-1]:.0f}× at 100k", xy=(9e4, hier[-1] * 3),
                fontsize=8)
    ax.set_xlabel("points per sample N")
    ax.set_ylabel("attention FLOPs (enc + dec)")
    ax.set_title("compute: points talk to k local slots;\n"
                 "slots talk along tree + same-level kNN")
    ax.legend(loc="upper left")
    ax.grid(alpha=0.25, which="both")

    fig.suptitle("Scaling to 100k+ points: latents governed by cosmic structure "
                 "— prior ladder at 100k pts: no prior 8333 → smooth-parent 3494 "
                 "→ Gaussian-parent 300 → true physics 32", y=1.00, fontsize=10)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(os.path.join(out, "fig_scaling.png"), dpi=150)
    plt.close(fig)


# --------------------------------------------------------------------- 100k
def fig_100k(u, out):
    gi = next(i for i, g in enumerate(u.galaxies)
              if g.morph == MORPH["SPIRAL"])
    s = u.sample("galaxy", gi, 0, rotate=False, n_override=100000)
    b = slot_budget(s)
    sw = u.sample("web", 0, 0, rotate=False, n_override=100000)
    bw = slot_budget(sw)

    fig, axes = plt.subplots(2, 2, figsize=(11.5, 10.6))

    ax = axes[0, 0]
    ax.scatter(s.pos[:, 0] / KPC, s.pos[:, 1] / KPC, s=0.25, c="#111111",
               alpha=0.18, lw=0)
    ax.set_aspect("equal")
    ax.set_title(f"one galaxy draw, N = {s.n:,} points (face-on)")
    ax.set_xlabel("kpc")

    ax = axes[0, 1]
    ax.scatter(s.pos[:, 0] / KPC, s.pos[:, 1] / KPC, s=0.25, c="#111111",
               alpha=0.10, lw=0)
    cols = {3: "#c0392b", 4: "#e67e22", 5: "#f1c40f"}
    for lev, col in cols.items():
        if lev >= len(b["levels"]):
            continue
        L = b["levels"][lev]
        for a in L["anchors"]:
            ax.add_patch(Circle((a[0] / KPC, a[1] / KPC),
                                L["size"] / 2 / KPC, fill=False,
                                color=col, lw=0.9, alpha=0.85))
    h = [Line2D([0], [0], color=c, lw=1.4,
                label=f"lvl {l}: {b['levels'][l]['n_slots']} slots "
                      f"({b['levels'][l]['size']/KPC:.1f} kpc cells)")
         for l, c in cols.items() if l < len(b["levels"])]
    ax.legend(handles=h, loc="upper right")
    ax.set_aspect("equal")
    ax.set_title(f"the SAME 100k points need {b['total']} slots total\n"
                 "slots sit on arms / bar / knots — smooth disk & halo are free")
    ax.set_xlabel("kpc")

    ax = axes[1, 0]
    z0 = np.median(sw.pos[:, 2])
    m = np.abs(sw.pos[:, 2] - z0) < 6 * MPC
    for e in (0, 1, 2, 3):
        mm = m & (sw.env == e)
        ax.scatter(sw.pos[mm, 0] / MPC, sw.pos[mm, 1] / MPC,
                   s=0.6 if e < 2 else 1.4, c=ENV_C[e], lw=0,
                   alpha=0.5 if e == 0 else 0.9)
    ax.set_aspect("equal")
    ax.set_title(f"one web draw, N = {sw.n:,} (12 Mpc slab)\n"
                 "void / wall / filament / node")
    ax.set_xlabel("Mpc")

    ax = axes[1, 1]
    ax.scatter(sw.pos[:, 0] / MPC, sw.pos[:, 1] / MPC, s=0.25, c="#444444",
               alpha=0.08, lw=0)
    for lev, col in {2: "#c0392b", 3: "#e67e22", 4: "#f1c40f"}.items():
        if lev >= len(bw["levels"]):
            continue
        L = bw["levels"][lev]
        for a in L["anchors"]:
            ax.add_patch(Circle((a[0] / MPC, a[1] / MPC),
                                L["size"] / 2 / MPC, fill=False, color=col,
                                lw=1.1))
    ax.set_aspect("equal")
    ax.set_title(f"{bw['total']} slots for {sw.n:,} web points\n"
                 "walls are planar-Gaussian-free; the skeleton pays")
    ax.set_xlabel("Mpc")

    fig.suptitle("Latent count is governed by structure at each cosmic scale, "
                 "not by how many tracers sample it", y=0.995, fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    fig.savefig(os.path.join(out, "fig_100k.png"), dpi=150)
    plt.close(fig)


# -------------------------------------------------------------------- masks
def _scatter_sample(ax, s, unit=1.0, size_mult=1.0, alpha=0.9):
    order = np.argsort([LS[l] for l in s.label])
    p, lab = s.pos[order], s.label[order]
    for l in np.unique(lab):
        m = lab == l
        ax.scatter(p[m, 0] / unit, p[m, 1] / unit, s=LS[l] * size_mult,
                   c=LC[l], alpha=alpha, lw=0)
    ax.set_aspect("equal")


def fig_masks(u, out):
    rng = np.random.default_rng(4)
    fig, axes = plt.subplots(2, 3, figsize=(14.5, 8.6))

    # -- planetary binary: original with host velocities
    bidx = max((i for i, e in enumerate(u.planetary) if e.binary),
               key=lambda i: u.planetary[i].a_bin)
    sp = u.sample("planetary", bidx, 0, rotate=False)
    hosts = np.where(np.isin(sp.label, [LABELS["STAR"], LABELS["BLACK_HOLE"],
                                        LABELS["NEUTRON_STAR"]]))[0]
    ax = axes[0, 0]
    _scatter_sample(ax, sp, unit=AU, size_mult=1.3)
    ext = np.abs(sp.pos).max() / AU
    for h in hosts:
        v = sp.vel[h]
        vm = np.linalg.norm(v)
        ax.annotate("", xy=(sp.pos[h, 0] / AU + v[0] / vm * 0.25 * ext,
                            sp.pos[h, 1] / AU + v[1] / vm * 0.25 * ext),
                    xytext=(sp.pos[h, 0] / AU, sp.pos[h, 1] / AU),
                    arrowprops=dict(arrowstyle="->", color="#c0392b", lw=1.6))
    ax.set_title(f"binary system #{bidx}: GROUND TRUTH\n"
                 "hosts orbit the barycenter (arrows = velocities)")
    ax.set_xlabel("AU")

    # -- companion hidden: reflex betrays it
    mb = mask_binary_companion(sp)
    ax = axes[0, 1]
    _scatter_sample(ax, mb.visible, unit=AU, size_mult=1.3)
    hp = mb.hidden["pos"][0] / AU
    ax.scatter([hp[0]], [hp[1]], s=140, marker="x", c="#c0392b", lw=2)
    prim = int(np.argmax(mb.visible.log_mass))
    v = mb.visible.vel[prim]
    vm = np.linalg.norm(v)
    ax.annotate(f"host reflex\n|v| = {vm:.1f} km/s",
                xy=(mb.visible.pos[prim, 0] / AU + v[0] / vm * 0.25 * ext,
                    mb.visible.pos[prim, 1] / AU + v[1] / vm * 0.25 * ext),
                xytext=(0.05, 0.05), textcoords="axes fraction", fontsize=8,
                arrowprops=dict(arrowstyle="->", color="#c0392b", lw=1.6))
    ax.set_title("MASK dark companion (×): momentum conservation\n"
                 "means the visible host's state pins mass × separation")
    ax.set_xlabel("AU")

    # -- galaxy completeness + cone
    sg = u.sample("galaxy", 1, 0, rotate=False)
    m1 = mask_completeness(sg, rng)
    m2 = mask_cone(m1.visible, rng, half_angle_deg=32)
    ax = axes[0, 2]
    hid_pos = np.vstack([m1.hidden["pos"], m2.hidden["pos"]])
    ax.scatter(hid_pos[:, 0] / KPC, hid_pos[:, 1] / KPC, s=8, c="#e74c3c",
               alpha=0.35, lw=0, marker="x")
    _scatter_sample(ax, m2.visible, unit=KPC, size_mult=0.4)
    ax.set_title(f"galaxy: completeness (faint stars) + survey cone\n"
                 f"visible {m2.visible.n} / hidden {len(hid_pos)} (red ×)")
    ax.set_xlabel("kpc")

    # -- neighborhood extinction wedge
    sn = u.sample("neighborhood", 0, 0, rotate=False)
    mw = mask_wedge_extinction(sn, rng)
    ax = axes[1, 0]
    ax.scatter(mw.hidden["pos"][:, 0], mw.hidden["pos"][:, 1], s=10,
               c="#e74c3c", alpha=0.4, marker="x", lw=0.8)
    _scatter_sample(ax, mw.visible, size_mult=0.45)
    ax.set_title(f"neighborhood: dust-lane wedge absorbs "
                 f"{len(mw.hidden['index'])} stars\n(gap geometry ≠ low density "
                 "— the model must learn the difference)")
    ax.set_xlabel("pc")

    # -- web cone
    swb = u.sample("web", 0, 1, rotate=False)
    mc = mask_cone(swb, rng, half_angle_deg=35)
    ax = axes[1, 1]
    ax.scatter(mc.hidden["pos"][:, 0] / MPC, mc.hidden["pos"][:, 1] / MPC,
               s=10, c="#e74c3c", alpha=0.4, marker="x", lw=0.8)
    for e in (0, 1, 2, 3):
        mm = mc.visible.env == e
        ax.scatter(mc.visible.pos[mm, 0] / MPC, mc.visible.pos[mm, 1] / MPC,
                   s=7, c=ENV_C[e], lw=0)
    ax.set_aspect("equal")
    ax.set_title("web: footprint cone — filaments continue\n"
                 "through the gap (inpainting task)")
    ax.set_xlabel("Mpc")

    # -- galaxy dark objects
    md = mask_dark_objects(sg)
    ax = axes[1, 2]
    _scatter_sample(ax, md.visible, unit=KPC, size_mult=0.4, alpha=0.55)
    hp = md.hidden["pos"] / KPC
    ax.scatter(hp[:, 0], hp[:, 1], s=70, marker="x", c="#111111", lw=1.6,
               label=f"hidden BH/NS ({len(hp)})")
    ax.legend(loc="upper right")
    ax.set_title("galaxy: dark objects hidden — but v_c(R) is set by\n"
                 "ENCLOSED mass incl. f_dm & SMBH (targets in meta)")
    ax.set_xlabel("kpc")

    fig.suptitle("Masking + tasks: every mask returns (visible sample, hidden "
                 "truth); physics guarantees the hidden part leaves an imprint",
                 y=0.995, fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.965])
    fig.savefig(os.path.join(out, "fig_masks.png"), dpi=150)
    plt.close(fig)


# -------------------------------------------------------------------- edges
def fig_edges(u, out):
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.6))

    sp = u.sample("planetary", 13, 0, rotate=False)
    E = build_edges(sp, k=6)
    ax = axes[0]
    for name, col, lw in (("local", "#7fb3d5", 0.7), ("parent", "#555555", 1.1)):
        e = E[name]
        if len(e):
            segs = np.stack([sp.pos[e[:, 0]], sp.pos[e[:, 1]]], axis=1) / AU
            ax.add_collection(LineCollection(segs[:, :, :2], colors=col,
                                             lw=lw, alpha=0.85, zorder=1))
    _scatter_sample(ax, sp, unit=AU, size_mult=1.2)
    ax.set_title(f"planetary: parent edges (planet→host, grey)\n"
                 "+ local kNN with LOG-GAP cut (blue) — no cross-scale links")
    ax.set_xlabel("AU")

    sn = u.sample("neighborhood", 0, 0, rotate=False)
    En, cut = local_edges(sn.pos, k=8)
    ax = axes[1]
    segs = np.stack([sn.pos[En[:, 0]], sn.pos[En[:, 1]]], axis=1)
    ax.add_collection(LineCollection(segs[:, :, :2], colors="#7fb3d5", lw=0.6,
                                     alpha=0.8, zorder=1))
    pb = parent_edges(sn)
    if len(pb):
        mid = 0.5 * (sn.pos[pb[:, 0]] + sn.pos[pb[:, 1]])
        ax.scatter(mid[:, 0], mid[:, 1], s=120, facecolors="none",
                   edgecolors="#c0392b", lw=1.4, zorder=3)
    _scatter_sample(ax, sn, size_mult=0.4)
    ax.set_title(f"neighborhood: local edges; {len(pb)} tight binaries "
                 "(red circles —\ntheir 1e-3 pc edges are sub-pixel here); "
                 "inset: NN distances are bimodal in log")
    ax.set_xlabel("pc")
    axin = ax.inset_axes([0.63, 0.06, 0.34, 0.30])
    _, d1 = _knn(sn.pos, 1)
    axin.hist(np.log10(d1[:, 0]), bins=28, color="#7f8c8d")
    axin.set_xlabel("log10 NN dist [pc]", fontsize=6)
    axin.tick_params(labelsize=6)
    axin.axvline(np.log10(0.05), color="#c0392b", lw=1)

    sw = u.sample("web", 0, 0, rotate=False)
    fe, kept = filament_mst(sw.pos, sw.env)
    ax = axes[2]
    for e in (0, 1, 2, 3):
        mm = sw.env == e
        ax.scatter(sw.pos[mm, 0] / MPC, sw.pos[mm, 1] / MPC, s=8, c=ENV_C[e],
                   lw=0, alpha=0.9, zorder=1)
    segs = np.stack([sw.pos[fe[:, 0]], sw.pos[fe[:, 1]]], axis=1) / MPC
    ax.add_collection(LineCollection(segs[:, :, :2], colors="#8b1a1a", lw=0.9,
                                     alpha=0.9, zorder=2))
    ax.set_aspect("equal")
    ax.set_title(f"web: MST skeleton over filament/node points "
                 f"({len(fe)} edges,\npruned at q=0.98) — the 'threads' become "
                 "explicit graph structure")
    ax.set_xlabel("Mpc")

    fig.suptitle("Typed edges: parent (physics ownership) · local (scale-aware "
                 "kNN, log-gap cut) · filament (MST skeleton)", y=1.00,
                 fontsize=11)
    fig.tight_layout(rect=[0, 0.0, 1, 0.94])
    fig.savefig(os.path.join(out, "fig_edges.png"), dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="figs")
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    u = Universe(master_seed=args.seed,
                 counts=dict(planetary=24, cluster=6, neighborhood=8,
                             galaxy=24, web=2))
    fig_scaling(u, args.out); print("fig_scaling.png")
    fig_100k(u, args.out);    print("fig_100k.png")
    fig_masks(u, args.out);   print("fig_masks.png")
    fig_edges(u, args.out);   print("fig_edges.png")


if __name__ == "__main__":
    main()
