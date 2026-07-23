"""Pure-math gates for the pre-registered it14 supervision factor.

I14-A1  hard mode exactly reproduces the legacy capacity comparison + rescue.
I14-A2  soft mode gives proportional gradient exposure below the threshold.
I14-A3  content-dead rows stay dead and eta=0 disables capacity gating.
I14-A4  the configuration default is legacy-hard and invalid modes fail closed.
I14-A6  production profiler applies the frozen ABC levels exactly.
I14-A7  production profiler requires a successful largest-N structure draw.
I14-A8  production profiler's control config is tracked and hash-pinned.
I14-A9  production profiler refuses an implicit CPU gate.
I14-A10 density checkpointing fails closed outside the pyramid objective.
"""
import hashlib

import pytest
import torch

from ..capacity_gate import capacity_score_weights
from ..config import E7Config
from ..model import E7Model
from ..profile_it14 import (
    CONTROL_CONFIG_PATH,
    CONTROL_CONFIG_SHA256,
    _structure_coverage,
    configure_arm,
    load_config,
    main as profile_main,
)
from ..ragged import RaggedBatch
from ..train_e7 import main as train_main, phase0_step_pyramid


def _case():
    # need = min(N=8, (2R/sigma)^1.5 = 8); eta=.5 -> threshold capacity 4.
    keep = torch.tensor([
        [True, True, True, True],
        [True, True, False, False],
        [True, False, False, False],
        [False, False, False, False],
    ])
    n = torch.full((4,), 8.0)
    radius = torch.full((4,), 2.0)
    first_active = torch.tensor([0, 2, 0, 2])
    return keep, n, radius, first_active


def test_I14_A1_hard_matches_legacy_gate():
    keep, n, radius, first_active = _case()
    got, coverage = capacity_score_weights(
        keep, n, radius, sigma_phys=1.0, kernels_per_slot=1, eta=0.5,
        first_active=first_active, band=2, mode="hard",
    )
    capacity = keep.sum(1)
    need = torch.minimum(n, (2.0 * radius) ** 1.5)
    legacy = (keep.any(1)
              & ((capacity >= 0.5 * need) | first_active.eq(2))).float()
    assert torch.equal(got, legacy)
    assert torch.allclose(coverage, torch.tensor([1.0, 0.5, 0.25, 0.0]))


def test_I14_A2_soft_weights_partial_coverage():
    keep, n, radius, first_active = _case()
    got, _ = capacity_score_weights(
        keep, n, radius, sigma_phys=1.0, kernels_per_slot=1, eta=0.5,
        first_active=first_active, band=2, mode="soft",
    )
    # Full coverage, rescued half coverage, quarter coverage, content-dead rescue.
    assert torch.allclose(got, torch.tensor([1.0, 1.0, 0.25, 0.0]))


def test_I14_A3_disabled_gate_and_dead_rows():
    keep, n, radius, first_active = _case()
    got, coverage = capacity_score_weights(
        keep, n, radius, sigma_phys=1.0, kernels_per_slot=1, eta=0.0,
        first_active=first_active, band=2, mode="soft",
    )
    assert torch.equal(got, keep.any(1).float())
    assert torch.equal(coverage, torch.ones_like(radius))


def test_I14_A4_config_defaults_and_validation():
    assert E7Config().cap_gate_mode == "hard"
    with pytest.raises(AssertionError):
        E7Config(cap_gate_mode="fractional")


def test_I14_A5_soft_mode_reaches_trainer_weighting():
    common = dict(
        backend="ref", cutoff=6.5, physical_frame=True, frame_scale=10.0,
        band_gate_gamma=0.0, cap_gate_eta=100.0, target_norm="mass",
        objective="pyramid", compose="transport", children_per_kernel=2,
        n_query=64, slot_dim=32, c0e=24, routing_dim=16, physical_dim=8,
        num_rbf=8, moment_bins=4, kernels_per_slot=1,
        encoder_depth=1, encoder_arch="painn",
        band_kmax=(2, 3, 4), band_region_sigma=(0.76, 0.24, 0.076),
        band_target_sigma=(0.40, 0.126, 0.040), band_weight=(1.0,) * 3,
        predict_centers=True, global_head=0.1,
    )
    cfg_soft = E7Config(**common, cap_gate_mode="soft")
    cfg_hard = E7Config(**common, cap_gate_mode="hard")
    model = E7Model(cfg_soft)
    gen = torch.Generator().manual_seed(7)
    rb = RaggedBatch.from_list([
        torch.randn(16, 3, generator=gen) * 4.0,
        torch.randn(24, 3, generator=gen) * 4.0,
    ])

    torch.manual_seed(11)
    soft_loss, soft_logs, _ = phase0_step_pyramid(model, rb, cfg_soft, phase=2)
    torch.manual_seed(11)
    hard_loss, hard_logs, _ = phase0_step_pyramid(model, rb, cfg_hard, phase=2)

    assert torch.isfinite(soft_loss) and torch.isfinite(hard_loss)
    assert 0.0 < soft_logs["cap_weight_2"] < 1.0
    assert soft_logs["act_frac_2"] == 1.0 and "kl_2" in soft_logs
    assert hard_logs["cap_weight_2"] == 0.0
    assert hard_logs["act_frac_2"] == 0.0 and "kl_2" not in hard_logs


def test_I14_A6_profile_arm_mapping():
    control = E7Config()
    assert configure_arm(control, "000") == {
        "arm": "000",
        "cap_gate_mode": "hard",
        "kernels_per_slot": 1,
        "band_kmax": [6, 24, 96],
        "slot_adaptive_exp": [0.667, 0.667, 1.0],
    }
    worst = E7Config()
    configure_arm(worst, "111")
    assert worst.cap_gate_mode == "soft"
    assert worst.kernels_per_slot == 2
    assert worst.band_kmax == (6, 24, 192)
    with pytest.raises(ValueError, match="three-bit"):
        configure_arm(E7Config(), "12")


def test_I14_A7_profile_requires_largest_structure_draw():
    trials = [
        {"status": "pass", "struct_n": 8},
        {"status": "pass", "struct_n": 128},
        {"status": "oom", "struct_n": 512},
    ]
    assert _structure_coverage(trials, [8, 64, 128, 512]) == {
        "required_n": 512,
        "seen": [8, 128],
        "passed": False,
    }
    trials.append({"status": "pass", "struct_n": 512})
    assert _structure_coverage(trials, [8, 64, 128, 512])["passed"]


def test_I14_A8_profile_control_config_is_hash_pinned():
    payload = CONTROL_CONFIG_PATH.read_bytes()
    assert hashlib.sha256(payload).hexdigest() == CONTROL_CONFIG_SHA256
    cfg = load_config(str(CONTROL_CONFIG_PATH))
    assert cfg.band_kmax == (6, 24, 96)
    assert cfg.n_range == (8, 512)
    assert cfg.kernels_per_slot == 1
    assert cfg.mass_param == "fraction"
    assert cfg.struct_bound == "pred"


def test_I14_A9_profile_refuses_implicit_cpu_gate():
    with pytest.raises(SystemExit):
        profile_main(["--device", "cpu", "--steps", "1", "--warmup", "0"])


def test_I14_A10_density_checkpoint_rejects_unsupported_objective():
    with pytest.raises(SystemExit):
        train_main(["--objective", "multi_sigma", "--density-checkpoint"])
