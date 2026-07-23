"""Paired analysis for the pre-registered it14 2x2x2 factorial.

Consumes JSON outputs from ``e7.eval_tail_alloc``.  Arm bits are ABC:

  A = soft capacity supervision, B = K=2, C = S2=192.

Every comparison is paired on blocked training seed and immutable view identity.
Inferential confidence intervals use a crossed bootstrap over training-seed
blocks and galaxy clusters; rows, slots, and MC samples are never treated as
independent experimental units.

Example:

  python -m e7.analyze_it14_factorial \
      e7/runs/it14_inferential_*/it14_tail.json \
      --boot 5000 --out e7/runs/it14_factorial_summary.json
"""
from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path

import numpy as np

ARMS = tuple(f"{i:03b}" for i in range(8))
FACTORS = ("A", "B", "C")
ALLOCATION_COLUMNS = ("near_tv", "mean_tv")
ENDPOINTS = {
    "P1": {"n": 512, "band": 2, "column": "T3", "practical": -0.060},
    "P2": {"n": 64, "band": 2, "column": "T3", "practical": -0.025},
}
_ARM_RE = re.compile(r"it14_(?:screening|inferential)_([01]{3})_s([0-9]+)")
_PROTOCOL_FIELDS = (
    "bank",
    "bank_sha256",
    "calibrator",
    "calibrator_sha256",
    "views",
    "m",
    "rep",
    "thresholds",
    "sig_js",
    "frame_scale",
    "step",
)
_FROZEN_PROTOCOL = {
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


def parse_arm_seed(payload: dict, path: str | Path) -> tuple[str, int]:
    """Read explicit metadata when present, otherwise parse the frozen run name."""
    if "arm" in payload and "train_seed" in payload:
        arm, seed = str(payload["arm"]), int(payload["train_seed"])
    else:
        text = f"{payload.get('ckpt', '')} {path}"
        m = _ARM_RE.search(text)
        if m is None:
            raise ValueError(f"cannot infer it14 arm/seed from {path}")
        arm, seed = m.group(1), int(m.group(2))
    if arm not in ARMS:
        raise ValueError(f"invalid it14 arm {arm!r} in {path}")
    return arm, seed


def load_runs(paths) -> dict[tuple[str, int], list[dict]]:
    runs = {}
    reference_protocol = None
    reference_path = None
    for path in paths:
        with open(path) as f:
            payload = json.load(f)
        key = parse_arm_seed(payload, path)
        if key in runs:
            raise ValueError(f"duplicate it14 arm/seed {key}: {path}")
        protocol = payload.get("protocol")
        if not isinstance(protocol, dict):
            raise ValueError(f"{path} has no frozen evaluation protocol metadata")
        missing = [field for field in _PROTOCOL_FIELDS if field not in protocol]
        if missing:
            raise ValueError(
                f"{path} evaluation protocol is missing: {', '.join(missing)}"
            )
        protocol = {field: protocol[field] for field in _PROTOCOL_FIELDS}
        drift = [
            field for field in _PROTOCOL_FIELDS
            if protocol[field] != _FROZEN_PROTOCOL[field]
        ]
        if drift:
            raise ValueError(
                f"{path} evaluation protocol differs from the frozen it14 "
                f"protocol: {', '.join(drift)}"
            )
        if reference_protocol is None:
            reference_protocol = protocol
            reference_path = path
        elif protocol != reference_protocol:
            changed = [
                field for field in _PROTOCOL_FIELDS
                if protocol[field] != reference_protocol[field]
            ]
            raise ValueError(
                f"evaluation protocol mismatch between {reference_path} and {path}: "
                f"{', '.join(changed)}"
            )
        records = payload.get("records")
        if not isinstance(records, list):
            raise ValueError(f"{path} has no per-view records")
        for endpoint, spec in ENDPOINTS.items():
            endpoint_rows = _endpoint_rows(records, endpoint)
            expected = int(protocol["views"][str(spec["n"])])
            if len(endpoint_rows) != expected:
                raise ValueError(
                    f"{path} has {len(endpoint_rows)} {endpoint} rows; "
                    f"frozen protocol requires {expected}"
                )
        runs[key] = records
    return runs


def _endpoint_rows(records: list[dict], endpoint: str) -> dict[tuple[int, int], dict]:
    spec = ENDPOINTS[endpoint]
    rows = {}
    for row in records:
        if int(row["n"]) != spec["n"] or int(row["band"]) != spec["band"]:
            continue
        key = (int(row["gid"]), int(row["vidx"]))
        if key in rows:
            raise ValueError(f"duplicate view {key} for endpoint {endpoint}")
        value = float(row[spec["column"]])
        if not math.isfinite(value):
            raise ValueError(f"non-finite {endpoint} value at view {key}")
        rows[key] = row
    if not rows:
        raise ValueError(f"no rows for endpoint {endpoint}")
    return rows


def _paired_differences(records_hi: list[dict], records_lo: list[dict],
                        endpoint: str) -> list[tuple[int, int, float]]:
    hi = _endpoint_rows(records_hi, endpoint)
    lo = _endpoint_rows(records_lo, endpoint)
    if hi.keys() != lo.keys():
        missing_hi = sorted(lo.keys() - hi.keys())[:5]
        missing_lo = sorted(hi.keys() - lo.keys())[:5]
        raise ValueError(
            f"{endpoint} panel mismatch: missing high={missing_hi}, missing low={missing_lo}"
        )
    col = ENDPOINTS[endpoint]["column"]
    return [(gid, vidx,
             float(hi[(gid, vidx)][col]) - float(lo[(gid, vidx)][col]))
            for gid, vidx in sorted(hi)]


def blocked_galaxy_ci(pairs: list[tuple[int, int, object, float]],
                      n_boot: int = 5000, seed: int = 0,
                      level: float = 0.95) -> dict:
    """Crossed seed/galaxy bootstrap with all within-cluster rows attached.

    The frozen training seeds are model-level experimental blocks, while views
    from one galaxy are correlated measurement rows. Inferential intervals
    therefore resample both dimensions independently. A screening run has one
    seed and reduces to the registered galaxy-clustered bootstrap.
    """
    if not pairs:
        raise ValueError("paired contrast is empty")
    grouped = {}
    panels = {}
    for train_seed, gid, unit, value in pairs:
        key = (int(train_seed), int(gid))
        row_key = (int(gid), unit)
        if row_key in panels.setdefault(int(train_seed), set()):
            raise ValueError(
                f"duplicate contrast row for seed={train_seed}, galaxy={gid}, unit={unit}"
            )
        panels[int(train_seed)].add(row_key)
        grouped.setdefault(key, []).append(float(value))
    seeds = sorted(panels)
    reference_panel = panels[seeds[0]]
    if any(panels[s] != reference_panel for s in seeds[1:]):
        raise ValueError("panel mismatch across blocked training seeds")
    gids = sorted({gid for gid, _ in reference_panel})
    observed = float(np.mean([value for *_, value in pairs]))
    if len(gids) < 2 or n_boot <= 0:
        lo = hi = float("nan")
    else:
        rng = np.random.default_rng(seed)
        boots = np.empty(n_boot, dtype=np.float64)
        for b in range(n_boot):
            seed_draw = rng.choice(seeds, size=len(seeds), replace=True)
            galaxy_draw = rng.choice(gids, size=len(gids), replace=True)
            boots[b] = np.mean([
                value
                for train_seed in seed_draw
                for gid in galaxy_draw
                for value in grouped[(int(train_seed), int(gid))]
            ])
        alpha = (1.0 - level) / 2.0
        lo, hi = np.quantile(boots, [alpha, 1.0 - alpha]).tolist()
    return {
        "effect": observed,
        "ci": [float(lo), float(hi)],
        "pairs": len(pairs),
        "galaxies": len(gids),
        "seeds": len(seeds),
    }


def validate_design(runs: dict[tuple[str, int], list[dict]]) -> list[int]:
    present = {arm for arm, _ in runs}
    missing = sorted(set(ARMS) - present)
    if missing:
        raise ValueError(f"factorial is missing arms: {', '.join(missing)}")
    seeds_by_arm = {arm: {seed for a, seed in runs if a == arm} for arm in ARMS}
    seed_sets = {tuple(sorted(v)) for v in seeds_by_arm.values()}
    if len(seed_sets) != 1:
        raise ValueError(f"blocked seeds differ across arms: {seeds_by_arm}")
    seeds = list(next(iter(seed_sets)))
    if seeds not in ([0], [0, 1, 2]):
        raise ValueError(
            f"seeds must be screening [0] or frozen inferential [0, 1, 2], got {seeds}"
        )
    return seeds


def factor_contrast(runs, factor: int, endpoint: str, n_boot: int = 5000,
                    seed: int = 0) -> dict:
    """Average level-1 minus level-0 effect over other factors and blocked seeds."""
    pairs = []
    for arm0 in ARMS:
        if arm0[factor] != "0":
            continue
        arm1 = arm0[:factor] + "1" + arm0[factor + 1:]
        seeds = sorted(s for a, s in runs if a == arm0)
        for train_seed in seeds:
            pairs.extend(
                (train_seed, gid, (arm0, vidx), value)
                for gid, vidx, value in _paired_differences(
                    runs[(arm1, train_seed)], runs[(arm0, train_seed)], endpoint
                )
            )
    return blocked_galaxy_ci(pairs, n_boot=n_boot, seed=seed)


def arm_contrast(runs, arm: str, endpoint: str, n_boot: int = 5000,
                 seed: int = 0) -> dict:
    """Arm minus 000 control, paired within blocked seed and view."""
    if arm == "000":
        raise ValueError("control has no arm-minus-control contrast")
    pairs = []
    seeds = sorted(s for a, s in runs if a == "000")
    for train_seed in seeds:
        pairs.extend(
            (train_seed, gid, vidx, value)
            for gid, vidx, value in _paired_differences(
                runs[(arm, train_seed)], runs[("000", train_seed)], endpoint
            )
        )
    return blocked_galaxy_ci(pairs, n_boot=n_boot, seed=seed)


def interaction_contrast(runs, factors: tuple[int, ...], endpoint: str,
                         n_boot: int = 5000, seed: int = 0) -> dict:
    """Factorial difference-in-differences for a two- or three-factor interaction."""
    selected = tuple(sorted(factors))
    if len(selected) not in (2, 3) or len(set(selected)) != len(selected):
        raise ValueError("interaction needs two or three distinct factor indices")
    if any(i < 0 or i >= len(FACTORS) for i in selected):
        raise ValueError(f"bad factor indices: {selected}")

    other = tuple(i for i in range(len(FACTORS)) if i not in selected)
    seeds = sorted(s for a, s in runs if a == "000")
    pairs = []
    for rest_bits in range(1 << len(other)):
        base = ["0"] * len(FACTORS)
        for k, idx in enumerate(other):
            base[idx] = "1" if (rest_bits >> k) & 1 else "0"
        cells = {}
        for selected_bits in range(1 << len(selected)):
            bits = list(base)
            sign = 1
            for k, idx in enumerate(selected):
                bit = (selected_bits >> k) & 1
                bits[idx] = str(bit)
                sign *= 1 if bit else -1
            cells["".join(bits)] = sign

        for train_seed in seeds:
            rows_by_arm = {
                arm: _endpoint_rows(runs[(arm, train_seed)], endpoint)
                for arm in cells
            }
            panels = [set(rows) for rows in rows_by_arm.values()]
            if any(panel != panels[0] for panel in panels[1:]):
                raise ValueError(
                    f"{endpoint} panel mismatch in interaction "
                    f"{''.join(FACTORS[i] for i in selected)}"
                )
            col = ENDPOINTS[endpoint]["column"]
            for gid, vidx in sorted(panels[0]):
                value = sum(
                    cells[arm] * float(rows[(gid, vidx)][col])
                    for arm, rows in rows_by_arm.items()
                )
                pairs.append((train_seed, gid, (rest_bits, vidx), value))
    return blocked_galaxy_ci(pairs, n_boot=n_boot, seed=seed)


def allocation_analysis(runs) -> dict:
    """Descriptive registered mean/worst-cell allocation-TV contrasts.

    A run is first reduced to equal-cell mean TV and the maximum cell-mean TV
    over the fixed N x band panel. Factor, interaction, and arm-minus-control
    contrasts are then formed from those run-level blocked-seed summaries.
    Primary inferential claims remain confined to P1/P2.
    """
    summaries = {}
    reference_keys = {}
    for key, records in runs.items():
        summaries[key] = {}
        for column in ALLOCATION_COLUMNS:
            rows = {}
            for row in records:
                row_key = (
                    int(row["n"]), int(row["band"]),
                    int(row["gid"]), int(row["vidx"]),
                )
                if row_key in rows:
                    raise ValueError(
                        f"duplicate allocation row {row_key} for arm/seed {key}"
                    )
                value = float(row[column])
                if not math.isfinite(value):
                    raise ValueError(
                        f"non-finite {column} at {row_key} for arm/seed {key}"
                    )
                rows[row_key] = value
            if not rows:
                raise ValueError(f"no {column} allocation rows for arm/seed {key}")
            if column not in reference_keys:
                reference_keys[column] = set(rows)
            elif set(rows) != reference_keys[column]:
                raise ValueError(
                    f"allocation panel mismatch for {column} at arm/seed {key}"
                )
            by_cell = {}
            for (n, band, _, _), value in rows.items():
                by_cell.setdefault((n, band), []).append(value)
            cell_means = {
                cell: float(np.mean(values))
                for cell, values in sorted(by_cell.items())
            }
            worst_cell = max(cell_means, key=cell_means.get)
            summaries[key][column] = {
                "mean": float(np.mean(list(cell_means.values()))),
                "worst_cell": cell_means[worst_cell],
                "worst_cell_id": f"N{worst_cell[0]}/b{worst_cell[1]}",
            }

    seeds = sorted(s for a, s in runs if a == "000")
    interaction_sets = ((0, 1), (0, 2), (1, 2), (0, 1, 2))
    result = {}
    for column in ALLOCATION_COLUMNS:
        absolute = {}
        for arm in ARMS:
            absolute[arm] = {
                field: float(np.mean([
                    summaries[(arm, train_seed)][column][field]
                    for train_seed in seeds
                ]))
                for field in ("mean", "worst_cell")
            }
            absolute[arm]["worst_cell_by_seed"] = {
                str(train_seed): summaries[(arm, train_seed)][column]["worst_cell_id"]
                for train_seed in seeds
            }

        factors = {}
        for factor, name in enumerate(FACTORS):
            factors[name] = {}
            for field in ("mean", "worst_cell"):
                values = []
                for arm0 in ARMS:
                    if arm0[factor] != "0":
                        continue
                    arm1 = arm0[:factor] + "1" + arm0[factor + 1:]
                    values.extend(
                        summaries[(arm1, train_seed)][column][field]
                        - summaries[(arm0, train_seed)][column][field]
                        for train_seed in seeds
                    )
                factors[name][field] = float(np.mean(values))

        interactions = {}
        for selected in interaction_sets:
            name = "".join(FACTORS[i] for i in selected)
            other = tuple(i for i in range(len(FACTORS)) if i not in selected)
            interactions[name] = {}
            for field in ("mean", "worst_cell"):
                values = []
                for rest_bits in range(1 << len(other)):
                    base = ["0"] * len(FACTORS)
                    for k, idx in enumerate(other):
                        base[idx] = "1" if (rest_bits >> k) & 1 else "0"
                    cells = {}
                    for selected_bits in range(1 << len(selected)):
                        bits = list(base)
                        sign = 1
                        for k, idx in enumerate(selected):
                            bit = (selected_bits >> k) & 1
                            bits[idx] = str(bit)
                            sign *= 1 if bit else -1
                        cells["".join(bits)] = sign
                    for train_seed in seeds:
                        values.append(sum(
                            sign * summaries[(arm, train_seed)][column][field]
                            for arm, sign in cells.items()
                        ))
                interactions[name][field] = float(np.mean(values))

        arm_vs_000 = {
            arm: {
                field: float(np.mean([
                    summaries[(arm, train_seed)][column][field]
                    - summaries[("000", train_seed)][column][field]
                    for train_seed in seeds
                ]))
                for field in ("mean", "worst_cell")
            }
            for arm in ARMS if arm != "000"
        }
        result[column] = {
            "aggregation": "equal-cell mean and per-run maximum cell mean",
            "absolute_by_arm": absolute,
            "factor_effects": factors,
            "interactions": interactions,
            "arm_vs_000": arm_vs_000,
        }
    return result


def analyze(runs, n_boot: int = 5000, seed: int = 0) -> dict:
    seeds = validate_design(runs)
    mode = "inferential" if len(seeds) >= 3 else "screening"
    factors = {}
    for i, name in enumerate(FACTORS):
        factors[name] = {
            endpoint: factor_contrast(
                runs, i, endpoint, n_boot=n_boot, seed=seed + 100 * i + j
            )
            for j, endpoint in enumerate(ENDPOINTS)
        }
    arms = {
        arm: {
            endpoint: arm_contrast(
                runs, arm, endpoint, n_boot=n_boot,
                seed=seed + 1000 + 10 * int(arm, 2) + j,
            )
            for j, endpoint in enumerate(ENDPOINTS)
        }
        for arm in ARMS if arm != "000"
    }
    interaction_sets = ((0, 1), (0, 2), (1, 2), (0, 1, 2))
    interactions = {
        "".join(FACTORS[i] for i in factors): {
            endpoint: interaction_contrast(
                runs, factors, endpoint, n_boot=n_boot,
                seed=seed + 2000 + 100 * k + j,
            )
            for j, endpoint in enumerate(ENDPOINTS)
        }
        for k, factors in enumerate(interaction_sets)
    }
    return {
        "mode": mode,
        "seeds": seeds,
        "bootstrap": {
            "clusters": ("training-seed x galaxy" if len(seeds) > 1 else "galaxy"),
            "replicates": n_boot,
            "seed": seed,
        },
        "endpoints": ENDPOINTS,
        "factor_effects": factors,
        "interactions": interactions,
        "arm_vs_000": arms,
        "secondary_allocation": allocation_analysis(runs),
    }


def _fmt(x):
    return "nan" if not math.isfinite(float(x)) else f"{float(x):+.4f}"


def print_report(result: dict) -> None:
    print(f"it14 {result['mode']} factorial; blocked seeds={result['seeds']}; "
          f"bootstrap={result['bootstrap']['replicates']} "
          f"{result['bootstrap']['clusters']}-clustered")
    print("\n== main effects (level 1 - level 0; lower is better) ==")
    for factor, rows in result["factor_effects"].items():
        for endpoint, row in rows.items():
            print(f"{factor}/{endpoint}: effect={_fmt(row['effect'])} "
                  f"CI=[{_fmt(row['ci'][0])},{_fmt(row['ci'][1])}] "
                  f"pairs={row['pairs']} galaxies={row['galaxies']}")
    print("\n== factorial interactions (difference-in-differences) ==")
    for factors, rows in result["interactions"].items():
        for endpoint, row in rows.items():
            print(f"{factors}/{endpoint}: effect={_fmt(row['effect'])} "
                  f"CI=[{_fmt(row['ci'][0])},{_fmt(row['ci'][1])}] "
                  f"pairs={row['pairs']} galaxies={row['galaxies']}")
    print("\n== arm - 000 contrasts ==")
    for arm, rows in result["arm_vs_000"].items():
        vals = []
        for endpoint, row in rows.items():
            vals.append(f"{endpoint}={_fmt(row['effect'])}"
                        f"[{_fmt(row['ci'][0])},{_fmt(row['ci'][1])}]")
        print(f"{arm}: " + " ".join(vals))
    print("\n== secondary allocation TV (descriptive level 1 - level 0) ==")
    for metric, block in result["secondary_allocation"].items():
        for factor, row in block["factor_effects"].items():
            print(f"{metric}/{factor}: mean={_fmt(row['mean'])} "
                  f"worst-cell={_fmt(row['worst_cell'])}")
    if result["mode"] == "screening":
        print("\nSCREENING ONLY: no factor or arm is promotion-eligible without "
              "fresh matched-seed confirmation.")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("inputs", nargs="+", help="it14 eval_tail_alloc JSON files")
    ap.add_argument("--boot", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    result = analyze(load_runs(a.inputs), n_boot=a.boot, seed=a.seed)
    print_report(result)
    if a.out:
        with open(a.out, "w") as f:
            json.dump(result, f, indent=1)
        print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
