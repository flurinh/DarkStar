# it9.5 real-step GPU profile + CPU-offload verdict (Action 2)

**Tool**: `e7/profile_pyramid.py` (new repo tool, style-matched to `e7/profile_step.py`).
**Command**: `PYTORCH_ALLOC_CONF=expandable_segments:True,garbage_collection_threshold:0.8 conda run -n darkstar python -m e7.profile_pyramid`
**Envelope**: E7Config loaded field-for-field from `e7/runs/it95_smoke/config.json` (the exact it9.5 flag set: bands 3/12/24/48, slot_dim 320, c0e 64, MACE depth-5 hybrid cuet-2, kernels 4, n_query 1024, cutoff 6.5, struct_weight 0.5) + the just-fixed structure trunk defaults (`struct_pair_budget=2^20`, step checkpointing ON, uniform-random `n_sel`). RaggedSampler per_n=48 → ns [8,16,64,128,512], 240 graphs, ΣN=34,944 nodes/micro, ΣQ=61,440 queries, E=1,851,596 edges @ cutoff 6.5. Model 7.00M params, backend cuet. Steady-state step: phase 2, floor=1.0, α=1. GPU was free (985 MiB display-only) before start.

## A — Clean wall time (real `phase0_step_pyramid` + backward + clip + opt)

| arm | steps | median | mean | p10 / p90 | steps/s | peak mem |
|---|---|---|---|---|---|---|
| struct ON, budget 2^20 | 39 (+1 OOM) | **622.4 ms** | 655.7 ms | 579 / 852 | **1.61** | **29.24 GB** (at the OOM) |
| struct ON, budget 2^19 | 12 | 637.2 ms | 643.5 ms | 593 / 726 | 1.57 | 24.20 GB |
| struct OFF | 20 | **606.2 ms** | 601.9 ms | 574 / 633 | 1.65 | 24.50 GB |

Per-`struct_n` (budget 2^20): n_sel=8: 624 ms / 24.2 GB · 16: 605 / 23.5 · 64: 606 / 24.6 · 128: 667 / 23.5 · **512: 855 ms / 28.4 GB** (6 ok, **1 of 7 OOMed at 29.24 GB**).

**Structure-trunk cost (now real and N-dependent, as warned)**: median +16 ms (draws are usually small-N), mean +54 ms; the n_sel=512 draw costs ~+250 ms (855 vs 602 ms struct-off mean) — 1/5 of steps pay it. At budget 2^19 the 512 draw drops to 706 ms and 23.8 GB.

**MEMORY BLOCKER (new, from the just-fixed trunk)**: the base density path already peaks ~24.5 GB; a `struct_n=512` draw at pair budget 2^20 (K=4 graphs × 512² pairs) adds ~4–5 GB → 28.4–29.2 GB on a 31.3 GB card that keeps ~1 GB for the display. It OOMed once in 7 draws (in `loss.backward`, allocated 29.23 GiB, only 124 MB reserved-unallocated — genuine allocation pressure, not fragmentation). **The given envelope is at the OOM cliff; run it9.5 with `--struct-pair-budget 524288` (2^19 → K=2 @ N=512): peak 24.2 GB, ~2% throughput cost, cliff gone.**

## B — Attribution (sync-fenced monkeypatch timers, 20 steps; total 678.7 ms/step vs clean 622.4 — ~9% sync inflation, distortion visible)

| stage | ms | % | calls/step |
|---|---|---|---|
| draw (bank index, GPU-resident) | 0.85 | 0.1% | 1 |
| ragged_anchor | 0.21 | 0.0% | 1 |
| ragged_frame | 1.14 | 0.2% | 1 |
| ragged_to_canonical | 0.11 | 0.0% | 1 |
| radius_edges (inside encoder) | 1.14 | 0.2% | 1 |
| encoder.forward_ragged (excl. edges) | 56.44 | 8.3% | 1 |
| band0/1/2/3 forward_ragged | 12.7 / 15.5 / 18.4 / 27.0 = 73.7 | 10.9% | 4 |
| geometry head | 1.54 | 0.2% | 1 |
| decoder.forward | 1.14 | 0.2% | 4 |
| sample_query_ragged | 0.22 | 0.0% | 1 |
| kde_target_ragged | 3.88 | 0.6% | 4 |
| smooth_mixture | 5.38 | 0.8% | 10 |
| eval_density_ragged | 60.10 | 8.9% | 14 |
| mixture_mass | 0.63 | 0.1% | 4 |
| structure trunk fwd | 16.69 | 2.5% | 1 |
| **loss.backward** | **437.98** | **64.5%** | 1 |
| grad clip | 2.86 | 0.4% | 1 |
| opt.step | 1.75 | 0.3% | 1 |
| residual (python/sync) | 12.91 | 1.9% | — |

**GT-side prep (draw+anchor+frame+canon+query+KDE targets+radius_edges) = 7.6 ms = 1.1% of the step.** Forward+backward of the model is ~97%. This replicates, on the it9.5 ragged pyramid, the earlier dense-path finding (KDE targets 1.4% of step).

## C — GPU busy (torch.profiler, CPU+CUDA, 5 steps)

Device kernel time = 2696 ms / 5 steps = **539 ms/step** → **86.6% of the clean 622 ms median** (the profiled wall itself doubles to 1208 ms/step from instrumenting 140,572 `cudaLaunchKernel`s — 28k launches/step — so 44.6%-of-profiled-wall is an artifact; the clean-wall ratio is the meaningful one). >70% ⇒ **not launch/CPU-bound**. The ~13% idle is python choreography: ~1,390 `cudaStreamSynchronize`/step (from `float(...)` log extraction and `bool(act.any())` gate checks in the step) plus launch gaps between the 28k small kernels.

Where the device time goes: `aten::bmm` 45.3% (735 calls/step, 332 µs avg — slot-attention einsums, KL/eval mixture math), `aten::mm` 16.6%, gemv pairs ~21%, `sgemm_largek` 3.2–3.8 ms × ~26/step (~90 ms — the big band matmuls), index_put/gather ~13% (ragged scatters, heavy in backward).

## D — CPU-offload feasibility (bank copied to CPU, `torch.set_num_threads(12)`)

One micro's full GT-side prep (median of 5):

| stage | 12 threads | 1 thread |
|---|---|---|
| bank_index | 0.4 ms | 0.5 ms |
| ragged_anchor | 0.6 | 0.5 |
| ragged_frame | 1.8 | 2.6 |
| ragged_to_canonical | 0.2 | 0.6 |
| sample_query_ragged (256 q/graph) | 0.8 | 0.6 |
| kde_target × 4 σ | 36.9 | 183.2 |
| radius_edges @ 6.5 | 12.6 | 39.8 |
| **TOTAL** | **53.4 ms** | **227.8 ms** |

Step-kit H2D: x + pc [ΣN,3] 0.8 MB, batch/counts 0.3 MB, **edges [2,E] i64 28.25 MB**, query+qbatch 1.2 MB, 4 targets 0.94 MB, anchor/frame 0.01 MB → **31.45 MB ≈ 3.1 ms** at 10 GB/s pageable (1.3 ms pinned; int32 edges would halve the big item).

**Amdahl arithmetic**: offloadable fraction f = 0.011 (7.6 ms of the 622 ms step). A 12-worker DataLoader (single-threaded workers, 227.8 ms each) delivers a kit every 227.8/12 = **19 ms ≪ 615 ms** — the pipeline hides trivially, but there is almost nothing to hide:
new step = 622.4×(1−0.011) + 3.1 ms H2D ≈ 619 ms → **1.62 steps/s vs 1.61 — a ×1.01 (≈0.6%) speedup. CPU offload is NOT worth building.**

## Verdict and the real levers

1. **Do not build the 12-worker prefetch pipeline.** GT-side prep is 1.1% of the step; even a perfect pipeline buys ≤0.6% (and pays 31 MB/step H2D it doesn't pay today, since the bank is GPU-resident).
2. The step is **GPU-compute-bound in backward** (65% backward, 87% device-busy; bmm/gemm = ~62% of kernel time). Throughput levers, in order of measured leverage: (a) the 14 `eval_density_ragged` + 10 `smooth_mixture` calls and 4 band forwards whose activations make backward pay ~438 ms — fewer prong-3 pairs or shared smoothed evals attack the dominant cost; (b) the ~28k kernel launches and ~1.4k stream syncs per step (move per-prong `float(...)` log extraction off the hot path / behind `step % 100`, batch the gate `bool(...)` checks) to reclaim the ~13% idle; (c) AMP/bf16 for the bmm-heavy paths.
3. **Memory, not speed, is the actionable finding**: launch it9.5 with `--struct-pair-budget 524288` (2^19). At 2^20 the n_sel=512 struct draw peaks 28.4–29.2 GB and OOMed 1-of-7 on the 31.3 GB card; at 2^19 it peaks 23.8 GB and costs ~2% throughput.

Raw data: `profile_full.log`, `profile_results.json` (this dir). Repro: the command at top.
