"""it9 behavior study: train the 4-prong pyramid on SYNTHETIC universes (CPU).

Universes with KNOWN structure: 2-3 clusters (coarse scale ~15-25 Mpc apart),
a filament between two of them, and isolated 'void dwarfs'. Checks that the
pyramid actually behaves as derived:
  B1  every band's KL falls (each view is being learned)
  B2  mass_ratio → ~1 (the NLL prong drives total rendered mass toward N)
  B3  NO band collapse: the coarse band ALONE explains the coarse field
      (shape-R² @ its own σ well above the collapsed-run value)
  B4  consistency residuals fall (bands converge to agreeing views)
  B5  void dwarfs are not abandoned: min-galaxy ρ̂(x_i) rises during training
Outputs: sigma/figs/it9_behavior.png (curves) + it9_universe.html (plotly 3D).
"""
import sys
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import plotly.graph_objects as go

sys.path.insert(0, "/data/fast/projects/DarkStar")
from e7.config import E7Config
from e7.model import E7Model
from e7.ragged import RaggedBatch
from e7.train_e7 import phase0_step_pyramid
from e7.density_decoder import eval_density_ragged, smooth_mixture
from e7.ragged import ragged_anchor, ragged_frame, ragged_to_canonical, kde_target_ragged

torch.manual_seed(0)
rng = np.random.default_rng(0)


def make_universe(n):
    """Clusters + filament + void dwarfs, physical Mpc, centered."""
    ncl = rng.integers(2, 4)
    centers = rng.normal(0, 9.0, (ncl, 3))
    pts = []
    n_dwarf = max(2, n // 10)
    n_fil = max(3, n // 5)
    n_cl = n - n_dwarf - n_fil
    for i in range(n_cl):
        c = centers[rng.integers(ncl)]
        pts.append(c + rng.normal(0, 1.2, 3))
    a, b = centers[0], centers[1 % ncl]
    for i in range(n_fil):
        t = rng.random()
        pts.append(a * (1 - t) + b * t + rng.normal(0, 0.5, 3))
    for i in range(n_dwarf):
        pts.append(rng.normal(0, 16.0, 3))                    # isolated
    P = np.array(pts)
    return torch.tensor(P - P.mean(0), dtype=torch.float32)


cfg = E7Config(backend="ref", cutoff=6.5, physical_frame=True, frame_scale=10.0,
               band_gate_gamma=0.0, cap_gate_eta=0.0, target_norm="mass",
               objective="pyramid", pyr_kl=1.0, pyr_nll=0.1, pyr_cons=0.1,
               nll_eps=1e-4, n_query=384, global_head=0.1,
               predict_centers=True, pos_in_values=True, center_distill=0.5,
               w_vicreg_var=0.005, w_vicreg_cov=0.0005,
               encoder_depth=2, encoder_arch="mace", mace_channels=8,
               width_sigmoid=True, mace_bounded=True,
               slot_dim=64, geo_dim=48, c0e=32, routing_dim=24, physical_dim=8,
               num_rbf=16, moment_bins=6, kernels_per_slot=2,
               band_kmax=(3, 8, 24), band_region_sigma=(1.5, 0.5, 0.12),
               band_target_sigma=(0.8, 0.25, 0.06), band_weight=(1.0,) * 3)

def main():
    torch.manual_seed(0)
    model = E7Model(cfg)
    opt = torch.optim.Adam(model.parameters(), lr=2e-3)

    STEPS = 800
    hist = {k: [] for k in ("kl_0", "kl_1", "kl_2", "nll", "mass_ratio",
                            "mass_ratio_0", "mass_ratio_1", "mass_ratio_2",
                            "cons_0", "cons_1", "min_rho", "p5_rho", "frac_dark")}
    argmin_info = {}
    model.train()
    for step in range(STEPS):
        clouds = [make_universe(int(n)) for n in (16, 16, 48, 48, 128)]
        rb = RaggedBatch.from_list(clouds)
        opt.zero_grad()
        loss, logs, slotsets = phase0_step_pyramid(model, rb, cfg, phase=2,
                                                   floor_scale=min(1.0, step / 40),
                                                   center_alpha=1.0)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step % 20 == 0:
            for k in hist:
                if k in logs:
                    hist[k].append(logs[k])
            # per-galaxy explanation: min ρ̂(x_i) over the batch (void-dwarf tracker)
            with torch.no_grad():
                model.eval()
                anchor = ragged_anchor(rb)
                frame = ragged_frame(rb, anchor)
                pc = ragged_to_canonical(rb, frame, anchor) / cfg.frame_scale
                er = model.encoder.forward_ragged(rb.x, rb.batch, rb.counts,
                                                  anchor.anchor, anchor.scale)
                content = torch.cat([er["node_inv"], er["node_pseudo"]], dim=-1)
                ss = [band.forward_ragged(content, pc, rb.batch, rb.counts, spec)
                      for band, spec in zip(model.bands, model.band_specs)]
                pcs = model.geometry(ss)
                from dataclasses import replace
                use = [replace(s, centers=p) for s, p in zip(ss, pcs)]
                mixes = [model.decoder(s, base_sigma=sp.region_sigma)
                         for s, sp in zip(use, model.band_specs)]
                # mean-of-views intensity, RAW (no eps floor — diagnostic honesty:
                # the floor hid true abandonment as a flat 1e-4 reading)
                rho = sum(eval_density_ragged(m, pc, rb.batch) for m in mixes) / len(mixes)
                hist["min_rho"].append(float(rho.min()))
                hist["p5_rho"].append(float(rho.quantile(0.05)))
                hist["frac_dark"].append(float((rho < cfg.nll_eps).float().mean()))
                # who is abandoned? (graph, N, radius) of the argmin galaxy
                i = int(rho.argmin())
                g = int(rb.batch[i])
                argmin_info = dict(step=step, graph=g, n=int(rb.counts[g]),
                                   r_mpc=float((rb.x[i] ** 2).sum().sqrt()))
                model.train()

    # ── verdicts ──
    def first_last(k):
        v = [x for x in hist[k] if x == x]
        return (v[0], v[-1]) if v else (float("nan"), float("nan"))

    lines = []
    ok = True
    for k in ("kl_0", "kl_1", "kl_2"):
        f, l = first_last(k)
        good = l < f * 0.7
        ok &= good
        lines.append(f"B1 {k}: {f:.3f} -> {l:.3f} {'OK' if good else 'FAIL'}")
    f, l = first_last("mass_ratio")
    good = abs(l - 1.0) < abs(f - 1.0) and abs(l - 1.0) < 0.5
    ok &= good
    per_band = "/".join(f"{first_last(f'mass_ratio_{j}')[1]:.2f}" for j in range(3))
    lines.append(f"B2 mass_ratio: {f:.2f} -> {l:.2f} (target 1; per-band {per_band}) "
                 f"{'OK' if good else 'FAIL'}")
    f, l = first_last("cons_0")
    lines.append(f"B4 cons_0: {f:.3f} -> {l:.3f} {'OK' if l < f else 'WARN'}")
    f, l = first_last("min_rho")
    lines.append(f"B5 min rho(x_i): {f:.2e} -> {l:.2e} {'OK' if l > f else 'WARN'}")
    f, l = first_last("p5_rho")
    lines.append(f"B5 p5  rho(x_i): {f:.2e} -> {l:.2e} {'OK' if l > f else 'WARN'}")
    lines.append(f"B5 argmin galaxy: graph {argmin_info.get('graph')} "
                 f"N={argmin_info.get('n')} r={argmin_info.get('r_mpc', 0):.1f} Mpc")
    f, l = first_last("frac_dark")
    lines.append(f"B5 frac rho<eps (abandonment): {f:.3f} -> {l:.3f} "
                 f"{'OK' if l <= f else 'WARN'}")

    # B3: coarse band alone, shape-R² at its σ on fresh universes
    with torch.no_grad():
        model.eval()
        clouds = [make_universe(128) for _ in range(6)]
        rb = RaggedBatch.from_list(clouds)
        anchor = ragged_anchor(rb)
        frame = ragged_frame(rb, anchor)
        pc = ragged_to_canonical(rb, frame, anchor) / cfg.frame_scale
        er = model.encoder.forward_ragged(rb.x, rb.batch, rb.counts,
                                          anchor.anchor, anchor.scale)
        content = torch.cat([er["node_inv"], er["node_pseudo"]], dim=-1)
        ss = [band.forward_ragged(content, pc, rb.batch, rb.counts, spec)
              for band, spec in zip(model.bands, model.band_specs)]
        from dataclasses import replace
        use = [replace(s, centers=p) for s, p in zip(ss, model.geometry(ss))]
        mixes = [model.decoder(s, base_sigma=sp.region_sigma)
                 for s, sp in zip(use, model.band_specs)]
        qc = torch.full((rb.num_graphs,), 256, dtype=rb.counts.dtype)
        starts = torch.cat([rb.counts.new_zeros(1), rb.counts.cumsum(0)[:-1]])
        q = torch.cat([pc[starts[b]:starts[b] + rb.counts[b]][
            torch.randint(0, int(rb.counts[b]), (256,))] + 0.4 * torch.randn(256, 3)
            for b in range(rb.num_graphs)])
        qb = torch.repeat_interleave(torch.arange(rb.num_graphs), 256)
        SIG = 0.8
        t = kde_target_ragged(pc, rb.counts, q, qc, SIG)
        p0 = eval_density_ragged(smooth_mixture(mixes[0], SIG), q, qb)
        tc = t - t.mean()
        p0c = p0 - p0.mean()
        a = float((p0c * tc).sum() / (p0c * p0c).sum().clamp_min(1e-12))
        r2 = float(1 - ((a * p0c - tc) ** 2).sum() / (tc * tc).sum())
        good = r2 > 0.4
        ok &= good
        lines.append(f"B3 coarse band ALONE shape-R2 @sigma=8Mpc: {r2:.2f} "
                     f"{'OK (no collapse)' if good else 'FAIL'}")

    print("\n".join(lines))
    print("VERDICT:", "PASS" if ok else "FAIL")

    # figures
    fig, ax = plt.subplots(1, 3, figsize=(14, 3.6))
    for k in ("kl_0", "kl_1", "kl_2"):
        ax[0].plot(hist[k], label=k)
    ax[0].set_yscale("log"); ax[0].legend(); ax[0].set_title("per-band pyramid KL")
    ax[1].plot(hist["mass_ratio"], label="mass/N")
    ax[1].axhline(1, ls="--", c="gray"); ax[1].legend(); ax[1].set_title("NLL mass control")
    ax[2].plot(hist["cons_0"], label="cons_0")
    ax[2].plot(hist["cons_1"], label="cons_1")
    ax[2].set_yscale("log"); ax[2].legend(); ax[2].set_title("semigroup consistency")
    fig.tight_layout(); fig.savefig("/data/fast/projects/DarkStar/sigma/figs/it9_behavior.png", dpi=110)

    # 3D (plotly): one universe, GT + fine-band kernels
    P0 = clouds[0]
    m2 = mixes[2]
    mu = m2.means[0][m2.keep_mask[0]].reshape(-1, 3) * cfg.frame_scale
    fig3 = go.Figure()
    fig3.add_trace(go.Scatter3d(x=P0[:, 0], y=P0[:, 1], z=P0[:, 2], mode="markers",
                                marker=dict(size=3.5, color="#334455"), name="GT galaxies"))
    pcs0 = pc[:clouds[0].shape[0]] * cfg.frame_scale
    fig3.add_trace(go.Scatter3d(x=mu[:, 0], y=mu[:, 1], z=mu[:, 2], mode="markers",
                                marker=dict(size=2.5, color="#ee6677", symbol="x"),
                                name="fine-band kernels (canonical frame)"))
    fig3.update_layout(title="it9 behavior universe (note: GT in world frame, kernels in canonical)",
                       height=600)
    fig3.write_html("/data/fast/projects/DarkStar/sigma/figs/it9_universe.html",
                    include_plotlyjs=True)
    with open("/data/fast/projects/DarkStar/sigma/README.md", "a") as f:
        f.write("\n### it9 behavior study (synthetic universes, CPU, 400 steps)\n"
                + "\n".join("- " + l for l in lines) + "\n")



if __name__ == "__main__":
    main()