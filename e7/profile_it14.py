"""Production-shape readiness profile for the frozen it14 factorial.

Runs real phase-2 pyramid training steps (forward, backward, gradient clipping,
optimizer update) for selected ABC arms using the it13 control configuration.
The default compares the control ``000`` with worst-case ``111`` at the
registered ``per_n=48`` mixed-N envelope.

This is a launch gate, not a science run: it writes small generated evidence
under ``/data/fast/tmp`` and exits nonzero on OOM, non-finite loss/gradient, or
any other arm failure.

Example:

  PYTORCH_ALLOC_CONF=expandable_segments:True,garbage_collection_threshold:0.8 \
  python -m e7.profile_it14 --arms 000 111 --steps 8 --warmup 2
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import statistics
import time
from dataclasses import fields as dataclass_fields
from pathlib import Path

import torch

from .config import E7Config
from .model import E7Model
from .train_e7 import RaggedSampler, phase0_step_pyramid


CONTROL_CONFIG_PATH = (
    Path(__file__).resolve().parent / "specs" / "it14_control_config.json"
)
CONTROL_CONFIG_SHA256 = (
    "803647e1273e08cc842743557a7a09ccb048b014616ccfe97f55177752e64316"
)


def load_config(path: str) -> E7Config:
    """Load a RunLogger ``config.json`` while tolerating newer dataclass fields."""
    config_path = Path(path)
    payload = config_path.read_bytes()
    digest = hashlib.sha256(payload).hexdigest()
    if (
        config_path.resolve() == CONTROL_CONFIG_PATH.resolve()
        and digest != CONTROL_CONFIG_SHA256
    ):
        raise ValueError(
            "frozen it14 control config hash mismatch: "
            f"expected {CONTROL_CONFIG_SHA256}, got {digest}"
        )
    raw = json.loads(payload)
    names = {field.name for field in dataclass_fields(E7Config)}
    values = {
        key: (tuple(value) if isinstance(value, list) else value)
        for key, value in raw.items()
        if key in names
    }
    return E7Config(**values)


def configure_arm(cfg: E7Config, arm: str) -> dict:
    """Apply one frozen ABC arm to ``cfg`` and return its explicit factor levels."""
    if len(arm) != 3 or any(bit not in "01" for bit in arm):
        raise ValueError(f"arm must be a three-bit ABC code, got {arm!r}")
    soft, multi_kernel, fine_growth = (bit == "1" for bit in arm)
    cfg.cap_gate_mode = "soft" if soft else "hard"
    cfg.kernels_per_slot = 2 if multi_kernel else 1
    cfg.band_kmax = (6, 24, 192 if fine_growth else 96)
    cfg.slot_adaptive_exp = (0.667, 0.667, 1.0)
    return {
        "arm": arm,
        "cap_gate_mode": cfg.cap_gate_mode,
        "kernels_per_slot": cfg.kernels_per_slot,
        "band_kmax": list(cfg.band_kmax),
        "slot_adaptive_exp": list(cfg.slot_adaptive_exp),
    }


def _synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _memory(device: torch.device) -> dict:
    if device.type != "cuda":
        return {
            "allocated_gb": 0.0,
            "reserved_gb": 0.0,
            "free_gb": 0.0,
            "total_gb": 0.0,
        }
    free, total = torch.cuda.mem_get_info(device)
    return {
        "allocated_gb": torch.cuda.memory_allocated(device) / 2**30,
        "reserved_gb": torch.cuda.memory_reserved(device) / 2**30,
        "free_gb": free / 2**30,
        "total_gb": total / 2**30,
    }


def _install_struct_probe(model: E7Model, state: dict):
    if model.structure is None:
        return None

    def record(_module, args, kwargs):
        node_mask = kwargs.get("node_mask", args[4] if len(args) > 4 else None)
        if node_mask is not None:
            state["n"] = int(node_mask.shape[1])

    return model.structure.register_forward_pre_hook(record, with_kwargs=True)


def _structure_coverage(trials: list[dict], ns: list[int]) -> dict:
    seen = sorted(
        {
            trial["struct_n"]
            for trial in trials
            if trial["status"] == "pass" and trial["struct_n"] > 0
        }
    )
    required = max(ns)
    return {
        "required_n": required,
        "seen": seen,
        "passed": required in seen,
    }


def profile_arm(
    config_path: str,
    arm: str,
    per_n: int,
    steps: int,
    warmup: int,
    seed: int,
    device: torch.device,
    density_checkpoint: bool,
) -> dict:
    cfg = load_config(config_path)
    cfg.seed = seed
    levels = configure_arm(cfg, arm)
    cfg.density_checkpoint = density_checkpoint
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
        torch.cuda.empty_cache()

    model = E7Model(cfg).to(device)
    struct_state = {"n": -1}
    struct_probe = _install_struct_probe(model, struct_state)
    loader = RaggedSampler(cfg.bank_path, device, seed + 1, cfg.n_range, per_n)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    result = {
        **levels,
        "density_checkpoint": density_checkpoint,
        "seed": seed,
        "per_n": per_n,
        "ns": list(loader.ns),
        "graphs_per_micro": per_n * len(loader.ns),
        "points_per_micro": per_n * sum(loader.ns),
        "params_m": sum(parameter.numel() for parameter in model.parameters()) / 1e6,
        "memory_before": _memory(device),
        "trials": [],
        "status": "pass",
    }

    total_steps = warmup + steps
    for index in range(total_steps):
        trial = {"index": index, "warmup": index < warmup}
        struct_state["n"] = -1
        optimizer.zero_grad(set_to_none=True)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        _synchronize(device)
        started = time.perf_counter()
        try:
            batch = loader.next()
            loss, logs, _ = phase0_step_pyramid(
                model,
                batch,
                cfg,
                phase=2,
                floor_scale=1.0,
                center_alpha=1.0,
            )
            if not bool(torch.isfinite(loss)):
                raise FloatingPointError(f"non-finite loss: {float(loss.detach())}")
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(
                model.parameters(), cfg.grad_clip
            )
            if not bool(torch.isfinite(grad_norm)):
                raise FloatingPointError(
                    f"non-finite gradient norm: {float(grad_norm.detach())}"
                )
            optimizer.step()
            _synchronize(device)
            trial.update(
                status="pass",
                loss=float(loss.detach()),
                grad_norm=float(grad_norm.detach()),
                elapsed_ms=(time.perf_counter() - started) * 1000.0,
                struct_n=int(logs.get("struct_n", struct_state["n"])),
                logs={
                    key: float(value)
                    for key, value in logs.items()
                    if isinstance(value, (int, float))
                    and (
                        key.startswith(
                            (
                                "act_frac_",
                                "cap_",
                                "kl_",
                                "nll",
                                "mass_",
                                "cons_",
                                "struct_",
                                "gate_",
                            )
                        )
                        or key in ("phase", "n_scored")
                    )
                    and math.isfinite(float(value))
                },
            )
        except torch.OutOfMemoryError as exc:
            trial.update(
                status="oom",
                error=str(exc),
                elapsed_ms=(time.perf_counter() - started) * 1000.0,
                struct_n=struct_state["n"],
            )
            result["status"] = "fail"
            optimizer.zero_grad(set_to_none=True)
            if device.type == "cuda":
                torch.cuda.empty_cache()
        except Exception as exc:
            trial.update(
                status="error",
                error=f"{type(exc).__name__}: {exc}",
                elapsed_ms=(time.perf_counter() - started) * 1000.0,
                struct_n=struct_state["n"],
            )
            result["status"] = "fail"
            optimizer.zero_grad(set_to_none=True)
        if device.type == "cuda":
            trial["peak_allocated_gb"] = (
                torch.cuda.max_memory_allocated(device) / 2**30
            )
            trial["peak_reserved_gb"] = (
                torch.cuda.max_memory_reserved(device) / 2**30
            )
        result["trials"].append(trial)
        label = "warmup" if trial["warmup"] else "measure"
        print(
            f"[it14-profile {arm}] {label} {index}: {trial['status']} "
            f"{trial['elapsed_ms']:.1f}ms struct_n={trial['struct_n']} "
            f"peak={trial.get('peak_allocated_gb', 0.0):.2f}GB",
            flush=True,
        )
        if trial["status"] != "pass":
            break

    measured = [
        trial
        for trial in result["trials"]
        if not trial["warmup"] and trial["status"] == "pass"
    ]
    if len(measured) != steps:
        result["status"] = "fail"
    coverage = _structure_coverage(result["trials"], list(loader.ns))
    result["structure_coverage"] = coverage
    if not coverage["passed"]:
        result["status"] = "fail"
        result["failure_reason"] = (
            f"largest structure draw N={coverage['required_n']} was not exercised"
        )
    if measured:
        result["summary"] = {
            "steps": len(measured),
            "median_ms": statistics.median(
                trial["elapsed_ms"] for trial in measured
            ),
            "mean_ms": statistics.mean(trial["elapsed_ms"] for trial in measured),
            "peak_allocated_gb": max(
                trial.get("peak_allocated_gb", 0.0) for trial in measured
            ),
            "peak_reserved_gb": max(
                trial.get("peak_reserved_gb", 0.0) for trial in measured
            ),
            "max_grad_norm": max(trial["grad_norm"] for trial in measured),
            "struct_n_seen": sorted({trial["struct_n"] for trial in measured}),
        }
    result["memory_after"] = _memory(device)

    if struct_probe is not None:
        struct_probe.remove()
    del optimizer, loader, model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return result


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config", default=str(CONTROL_CONFIG_PATH)
    )
    parser.add_argument("--arms", nargs="+", default=["000", "111"])
    parser.add_argument("--per-n", type=int, default=48)
    parser.add_argument("--steps", type=int, default=8)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--no-density-checkpoint",
        action="store_false",
        dest="density_checkpoint",
        help="profile the uncheckpointed render path (expected to OOM for 111)",
    )
    parser.set_defaults(density_checkpoint=True)
    parser.add_argument(
        "--out",
        default="/data/fast/tmp/darkstar-it14/production_profile.json",
    )
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--allow-cpu-smoke",
        action="store_true",
        help="permit a non-production CPU smoke run with zero CUDA memory metrics",
    )
    args = parser.parse_args(argv)

    if args.per_n < 1 or args.steps < 1 or args.warmup < 0:
        parser.error("--per-n and --steps must be positive; --warmup must be >= 0")
    if len(set(args.arms)) != len(args.arms):
        parser.error("--arms contains duplicates")
    for arm in args.arms:
        try:
            configure_arm(E7Config(), arm)
        except ValueError as exc:
            parser.error(str(exc))

    device = torch.device(args.device)
    if device.type == "cpu" and not args.allow_cpu_smoke:
        parser.error(
            "the production readiness gate requires CUDA; "
            "use --allow-cpu-smoke explicitly for a non-gating CPU check"
        )
    if device.type not in ("cpu", "cuda"):
        parser.error("--device must select CUDA or explicit CPU smoke mode")
    if device.type == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable; the production readiness gate cannot run")
    try:
        load_config(args.config)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        parser.error(f"invalid profile config: {exc}")

    alloc = os.environ.get("PYTORCH_ALLOC_CONF", "")
    if device.type == "cuda" and "expandable_segments" not in alloc:
        print(
            f"[it14-profile] WARNING: PYTORCH_ALLOC_CONF={alloc!r}; "
            "the registered envelope uses expandable_segments:True",
            flush=True,
        )
    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)

    report = {
        "kind": "it14-production-shape-profile",
        "config": args.config,
        "config_sha256": hashlib.sha256(Path(args.config).read_bytes()).hexdigest(),
        "allocator": alloc,
        "device": str(device),
        "production_gpu_gate": device.type == "cuda",
        "arms": [],
    }
    failed = False
    for arm in args.arms:
        arm_result = profile_arm(
            args.config,
            arm,
            args.per_n,
            args.steps,
            args.warmup,
            args.seed,
            device,
            args.density_checkpoint,
        )
        report["arms"].append(arm_result)
        failed = failed or arm_result["status"] != "pass"

    output.write_text(json.dumps(report, indent=2))
    print(f"[it14-profile] results -> {output}", flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
