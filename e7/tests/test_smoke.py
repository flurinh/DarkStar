"""E7 integration smoke tests — import cleanly, phases gate the objective, forward runs."""
import torch


def test_e7_imports_clean_on_cpu():
    """Importing the E7 model on a CPU-only box must fall back to RefBackend, not
    hard-crash on missing cuet kernels."""
    from ..config import E7Config
    from ..model import E7Model
    m = E7Model(E7Config(backend="cuet"))               # cuet requested; falls back to ref on CPU
    assert m.backend.name in ("cuet", "ref")


def test_phase_gating():
    """Phase schedule changes the objective composition: P0 scores coarse only, P1 unlocks
    all bands, P2 activates the floor."""
    from ..config import E7Config
    from ..model import E7Model
    from ..train_e7 import phase0_step
    torch.manual_seed(0)
    cfg = E7Config(backend="ref", level_mask_prob=0.0, w_vicreg_var=0.01, w_vicreg_cov=0.001)
    m = E7Model(cfg)
    B, N = 2, 32
    data = {"pos_pad": torch.randn(B, N, 3), "B": B, "N": N}
    _, l0, _, _ = phase0_step(m, data, cfg, phase=0)
    assert l0["n_scored"] == 1                            # coarse band only
    _, l1, _, _ = phase0_step(m, data, cfg, phase=1)
    assert l1["n_scored"] == len(m.band_specs)            # all bands (level-mask off)
    _, l2, _, _ = phase0_step(m, data, cfg, phase=2, floor_scale=1.0)
    assert "floor" in l2 and l2["floor"] > 0              # floor active in phase 2


def test_e7_forward_smoke():
    from ..config import E7Config
    from ..model import E7Model
    m = E7Model(E7Config(backend="ref"))
    B, N = 3, 32
    pos = torch.randn(B, N, 3)
    nm = torch.ones(B, N, dtype=torch.bool)
    out = m(pos, nm)
    assert out.dec is not None
    assert torch.isfinite(out.dec.density_at_query[0]).all()
