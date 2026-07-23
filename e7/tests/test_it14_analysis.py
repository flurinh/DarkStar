"""Pure analysis tests for the paired it14 factorial adjudicator."""
import json

import pytest

from ..analyze_it14_factorial import (
    ARMS,
    analyze,
    factor_contrast,
    interaction_contrast,
    load_runs,
    parse_arm_seed,
    validate_design,
)


def _synthetic_runs(seeds=(0, 1, 2)):
    runs = {}
    for arm in ARMS:
        a, b, c = (int(x) for x in arm)
        for seed in seeds:
            rows = []
            for gid in range(6):
                common = 0.001 * gid + 0.0001 * seed
                rows.append({
                    "n": 512, "band": 2, "fa": 0, "gid": gid, "vidx": 0,
                    "T3": 0.60 + common - 0.08 * a - 0.02 * c,
                    "near_tv": 0.30 + common - 0.03 * a,
                    "mean_tv": 0.40 + common - 0.02 * a,
                })
                rows.append({
                    "n": 64, "band": 2, "fa": 2, "gid": gid, "vidx": 0,
                    "T3": 0.247 + common - 0.04 * b - 0.01 * c,
                    "near_tv": 0.20 + common - 0.04 * b,
                    "mean_tv": 0.25 + common - 0.01 * b,
                })
            runs[(arm, seed)] = rows
    return runs


def test_I14_F1_design_and_main_effects():
    runs = _synthetic_runs()
    assert validate_design(runs) == [0, 1, 2]
    a_p1 = factor_contrast(runs, factor=0, endpoint="P1", n_boot=100, seed=1)
    b_p2 = factor_contrast(runs, factor=1, endpoint="P2", n_boot=100, seed=2)
    assert abs(a_p1["effect"] + 0.08) < 1e-12
    assert abs(b_p2["effect"] + 0.04) < 1e-12
    assert a_p1["galaxies"] == 6 and a_p1["pairs"] == 72


def test_I14_F2_arm_contrasts_and_screening_label():
    result = analyze(_synthetic_runs(seeds=(0,)), n_boot=100, seed=3)
    assert result["mode"] == "screening"
    assert abs(result["arm_vs_000"]["111"]["P1"]["effect"] + 0.10) < 1e-12
    assert abs(result["arm_vs_000"]["111"]["P2"]["effect"] + 0.05) < 1e-12
    allocation = result["secondary_allocation"]
    assert abs(allocation["near_tv"]["factor_effects"]["A"]["mean"] + 0.015) < 1e-12
    assert abs(allocation["mean_tv"]["factor_effects"]["B"]["mean"] + 0.005) < 1e-12


def test_I14_F3_panel_mismatch_fails_closed():
    runs = _synthetic_runs(seeds=(0,))
    runs[("100", 0)] = runs[("100", 0)][1:]
    with pytest.raises(ValueError, match="panel mismatch"):
        factor_contrast(runs, factor=0, endpoint="P1", n_boot=10)


def test_I14_F4_arm_seed_metadata():
    assert parse_arm_seed(
        {"arm": "101", "train_seed": 7}, "anything.json"
    ) == ("101", 7)
    assert parse_arm_seed(
        {"ckpt": "e7/runs/it14_inferential_011_s2/checkpoints/final.pt"},
        "tail.json",
    ) == ("011", 2)
    with pytest.raises(ValueError):
        parse_arm_seed({}, "tail.json")


def test_I14_F5_interaction_difference_in_differences():
    runs = _synthetic_runs(seeds=(0,))
    for (arm, _), rows in runs.items():
        if arm[0:2] == "11":
            for row in rows:
                if row["n"] == 512:
                    row["T3"] -= 0.03
    ab = interaction_contrast(
        runs, factors=(0, 1), endpoint="P1", n_boot=100, seed=4
    )
    assert abs(ab["effect"] + 0.03) < 1e-12
    abc = interaction_contrast(
        runs, factors=(0, 1, 2), endpoint="P1", n_boot=100, seed=5
    )
    assert abs(abc["effect"]) < 1e-12


def test_I14_F6_nonregistered_seed_block_fails():
    with pytest.raises(ValueError, match="frozen inferential"):
        validate_design(_synthetic_runs(seeds=(3, 4, 5)))


def test_I14_F7_inferential_ci_resamples_training_seed_blocks():
    runs = _synthetic_runs()
    seed_shift = {0: 0.06, 1: 0.0, 2: -0.06}
    for (arm, seed), rows in runs.items():
        if arm[0] == "1":
            for row in rows:
                if row["n"] == 512:
                    row["T3"] += seed_shift[seed]
    result = factor_contrast(
        runs, factor=0, endpoint="P1", n_boot=2000, seed=17
    )
    assert result["seeds"] == 3
    assert result["ci"][1] - result["ci"][0] > 0.05


def test_I14_F8_evaluation_protocol_mismatch_fails_closed(tmp_path):
    protocol = {
        "bank": "data/bank_galaxy10k.pt",
        "bank_sha256": "c9949fd519d7a342366582854ebc2c9f26bf0cb13502be919cece65c868eb9c3",
        "calibrator": "e7/specs/it14_count_calibrator.json",
        "calibrator_sha256": "4a0c6b905d0412b7e3972689f6c0bcfbfdb06c09454f1f03c53aefdc3cea54ba",
        "views": {"8": 192, "64": 192, "128": 192, "512": 192},
        "m": 20000,
        "rep": 0,
        "thresholds": [2.0, 3.0, 5.0],
        "sig_js": [0.26666666666666666, 0.084, 0.02666666666666667],
        "frame_scale": 15.0,
        "step": 20000,
    }
    records = [
        {"n": n, "band": 2, "gid": view // 2, "vidx": view % 2, "T3": 0.1}
        for n in (64, 512)
        for view in range(192)
    ]
    p0 = tmp_path / "it14_inferential_000_s0.json"
    p1 = tmp_path / "it14_inferential_001_s0.json"
    p0.write_text(json.dumps({"protocol": protocol, "records": records}))
    p1.write_text(json.dumps({"protocol": protocol, "records": records}))
    assert len(load_runs([p0, p1])) == 2

    changed = {**protocol, "m": 1000}
    p1.write_text(json.dumps({"protocol": changed, "records": records}))
    with pytest.raises(ValueError, match="frozen it14 protocol: m"):
        load_runs([p0, p1])
