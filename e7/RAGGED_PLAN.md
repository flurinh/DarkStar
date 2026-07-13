# it7: ragged/PyG backbone — implementation spec (user-directed, 2026-07-08)

Goal: NO padding anywhere — PyG-style varying-graph-size batches throughout,
cuet kernels on edge lists. CPU-tested, dense-parity-gated, no performance loss
(profile ragged vs dense at N=512 before switching science runs).

## Data structure (e7/ragged.py — BUILT FIRST)
- `RaggedBatch`: x [ΣN,3] float, batch [ΣN] long (sorted), counts [B], B.
  From bank: concat samples of ARBITRARY mixed N (the balance end-state:
  equal sample count per N-regime per micro, zero padding waste).
- segment ops: seg_sum/mean via index_add (CPU deterministic; CUDA note:
  index_add nondeterministic — acceptable for training, readouts stay CPU).

## Module conversion order (each with dense-parity test before the next)
1. **anchor/frame** (ragged.py): per-graph mass centroid (seg_mean), covariance
   via seg_sum of outer products [B,3,3], batched eigh → same CanonicalFrame.
   Parity: uniform-N batch → allclose vs compute_anchor/canonical_frame.
2. **encoder** (e7/encoder_ragged.py): radius_graph(x, 6.5/…, batch) edge_index
   [2,E]; per-edge dist → RBF [E,R]; messages scatter-added to nodes; the
   equivariant features (node_inv 0e, node_pseudo 0o, vectors) rebuilt edge-wise
   reusing irreps_backend cuet descriptors per edge (segmented tensor products).
   READ equivariant_encoder.py fully first; port feature-for-feature.
   Parity: node_inv/node_pseudo allclose vs dense on identical batch (the dense
   encoder also uses cutoff masking → same graph, same features).
   THIS KILLS the [B,N,N,32] tensor (measured 43% of N=512 micro, 11GiB alloc).
3. **slots** (e7/slots_ragged.py): slots stay DENSE [B,S,D] (S small) — only the
   node side goes ragged: logits [ΣN,S] (dist to own graph's centers via
   batch-gather), Sinkhorn: node-marginal = softmax over S (dense per node);
   slot-marginal = seg_sum over nodes per graph; iterate as in sinkhorn_plan.
   FPS init: torch_geometric.nn.pool.fps(x, batch, ratio per graph) or small
   per-graph loop (K ≤ 48). active-K slicing + content gate as in dense.
   Parity: codes/centers/keep allclose vs SpatialSlotAttention (same seed/noise
   handling: eval mode → zero noise → deterministic parity).
4. **decoder glue**: geometry head / global head / kernel heads UNCHANGED
   (operate on dense [B,S,*]). Queries ragged [ΣQ,3]+qbatch;
   eval_density(_smoothed)_ragged: gather mixture params by qbatch → [ΣQ,S,K]
   eval, seg-free (per-query sum). Parity vs eval_density on uniform batch.
5. **losses**: KDE targets sparse via torch_geometric radius(x=nodes, y=query,
   r=4σ, batch_x, batch_y) cross-radius → exp weights scatter to queries
   (+ (2πσ²)^{3/2} mass norm; truncation r=4σ: error < 3e-4 relative — document).
   Parity within truncation tolerance. Peak-units ÷N weighting as in dense.
6. **trainer path** (flag `--ragged`): mixed-N sampler (m samples per N value
   per micro, e.g. m=24 → {8,16,64,128,512}×24 = 120 graphs, Σnodes ≈ 17.8k,
   edges ≈ 20·17.8k — LIGHT); phase0_step_ragged mirroring the it6.1 objective
   (multi-σ absolute-mass peak-units ÷N, global heads, distill, floor).
7. **perf gate**: profile ragged vs dense, N=512-only micro B=288 AND the mixed
   micro; require ≥ dense throughput per sample at N=512 (expect ≫: sparse
   encoder) BEFORE any science run switches. GPU determinism caveat logged.

## Invariants that must survive (tests exist)
contract v2 (codes+ĉ only), bit-independence from encoder centers, slot
permutation symmetry, σ-activation gates, analytic smoothing identity,
absolute-mass semantics, per-sample ÷N weighting, geo/scale probes.

## Status ledger (update as modules land)
- [x] plan written; PyG 2.8.0 installed & verified (torch 2.10+cu128)
- [x] ragged.py: RaggedBatch + seg ops + anchor/frame + PARITY GREEN (CPU)
- [x] encoder forward_ragged (same module/weights) + parity: fp64 6e-14 exact, fp32 1e-4 (reassociation); own radius_edges (pyg-lib has no torch-2.10 wheels)
- [x] slots forward_ragged (same module; sinkhorn_plan_ragged segment-LSE; S-chunked scatters; per-graph FPS reuse) + parity 2e-4 fp32, keep exact
- [x] decoder glue: smooth_mixture split + eval_density_ragged + parity 1e-5
- [x] kde_target_ragged (size-bucketed exact blocks) + parity 1e-5
- [x] --ragged trainer + RaggedSampler + phase0_step_ragged (full it6.1 objective) + end-to-end grad test
- [x] PERF GATE PASS: dense 294ms/19.9GiB; ragged N512 298ms/12.9GiB (1.01x); MIXED 290-graph micro 234ms/6.8GiB. Lessons: bucket-by-size EVERYWHERE (gather-einsum autograd-saves [ΣN,S,D]; per-graph python loops = 13.8k micro-kernels)
