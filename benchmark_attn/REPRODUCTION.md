# REPRODUCTION.md — Attention / Memory Benchmarks (`benchmark_attn/`)

Reproduction guide for every experiment in this directory: exact CLI invocations, required
environments, output files, and the measured-results index.

Authoritative sources: the benchmark scripts, `slurm/run_full_bench.slurm`, the CSVs under
`results/`, and the local environment managed by `uv sync` (Python 3.14.4, torch 2.12.0+cu130).

---

## 1. Local (A500) vs Cluster (H100) split

Two hardware environments are involved. All benchmarks in this directory run **locally on the
RTX A500 Laptop** (4096 MiB, compute cap 8.6, Ampere) except `slurm/run_full_bench.slurm`,
which targets an H100 (80 GB) on the TU Dresden Capella cluster.

| Environment | Hardware | GPU VRAM | Invocation | Used for |
|---|---|---|---|---|
| Local (this repo) | NVIDIA RTX A500 Laptop | 4 GiB | `uv run python <script>` | `scripts/benchmarks/benchmark_sweep.py`, `scripts/benchmarks/benchmark_cached_dist.py`, `tests/validate_equivalence.py`, `analysis/plot_sparse.py` |
| Cluster (Capella) | NVIDIA H100 | 80 GiB | `uv run python <script>` | `slurm/run_full_bench.slurm` → `scripts/benchmarks/benchmark_sweep.py` → `full_bench_h100.csv` |

All local benchmarks use fp16 on CUDA (`dtype = torch.float16`). Scripts assert
`torch.cuda.is_available()` and are not intended to run on CPU.

Verified local packages: `torch 2.12.0+cu130`, `native_sparse_attention_pytorch`,
`seaborn 0.13.2`, `pandas 3.0.3`, `matplotlib 3.11.0`.

```bash
cd benchmark_attn
uv sync   # one-time setup; creates .venv/ and installs all deps from pyproject.toml
```

Run every local benchmark from inside `benchmark_attn/` so `src/attention_modules.py` and the
CSV paths resolve.

---

## 2. Local (A500) experiments

### 2.1 `scripts/benchmarks/benchmark_sweep.py` — method × L × N × K sweep

Purpose: forward time + incremental peak GPU memory for every registered method
(`dense_masked`, `dense_flash`, `nsa`, `sparse_gather_sdpa`, `sparse_gather_fused`, `sparse_gather_matmul`,
`sparse_mask`, `sparse_gather_relpos`, `minimax`) over L × N × K. Writes `method,L,N,K,time_ms,memory_mb,error`
rows; OOM and other failures land in the `error` column.

```bash
cd benchmark_attn && uv run python scripts/benchmarks/benchmark_sweep.py \
    --methods sparse_gather_sdpa,sparse_gather_fused,sparse_gather_matmul,sparse_mask,dense_flash,dense_masked,nsa,sparse_gather_relpos,minimax \
    --Ns 128,256,512,1024,2048,4096,8192 --Ks 4,16,64 --layers 1,4 \
    --mode none --dist-mode v1 --d 320 --nhead 8 --coord-dim 2 --seed 42 \
    --out results/full_bench_a500.csv
```

Notes:
- NSA `K` column is `num_selected_blocks` (block selection), **not** a KNN-K. On the A500 keep
  N ≤ 512 for NSA K=16/64 (sel≥16 OOMs at N≥2048; L=4 N=512 sel≥16 OOMs).
- `--warmup`/`--rep` are accepted for CLI compatibility; the harness governs effective timing
  (5 warmup iterations, 0.3 s autorange).
- Reproducing the on-disk superset CSV `results/benchmark_sparse_results.csv`
  (N=128..8192, NSA sel_blocks={2,4,8,16,64}) requires the full `--Ns`/`--Ks`/`--layers` flags
  above; a smaller sweep overwrites it.

### 2.2 Gather variants (same script)

```bash
cd benchmark_attn && uv run python scripts/benchmarks/benchmark_sweep.py \
    --methods sparse_gather_sdpa,sparse_gather_fused,sparse_gather_matmul \
    --out results/sweep_results.csv
```

Pre-consolidation measurements live in `results/gather_v3_results.csv` (V1=SDPA, V2=Fused,
V3=Matmul); see §6.4.

### 2.3 `scripts/benchmarks/benchmark_cached_dist.py` — CachedDistAttention measurement

Purpose: per-layer forward of `dense_masked` (RelativePositionalAttention) vs
`CachedDistAttention` plus the one-time 2D `torch.cdist` cost; reports the amortized L=12
(6 enc + 6 dec) totals. Classes are self-contained copies in `src/attention_modules.py` — no
trackastra dependency.

```bash
cd benchmark_attn && uv run python scripts/benchmarks/benchmark_cached_dist.py
# writes results/cached_dist_results.csv  (method,N,time_ms,memory_mb,error)
```

Note: `dist_2d` must be cast to the model dtype before the v1 decay add (the real model
computes it in fp32, which breaks the fp16 SDPA mask dtype on torch 2.12+cu130).

### 2.4 `tests/validate_equivalence.py` — numerical equivalence

Purpose: verifies `SparseGatherAttention` vs `SparseMaskAttention` produce numerically
identical outputs (forward cosine similarity, forward max abs diff, gradient relative error)
across 18 configs (N∈{128,256,512}, K∈{4,16}, 3 seeds each) in fp16. Console output only.

```bash
cd benchmark_attn && uv run python tests/validate_equivalence.py
```

Result: cosine similarity 0.9995–1.0010, forward |Δ| < 5e-4, gradient relative error < 8e-4.

### 2.7 `analysis/plot_sparse.py` — visualization

Purpose: seaborn/matplotlib figures from `results/benchmark_sparse_results.csv` into a single
self-contained HTML (figures embedded as base64 PNGs). No CLI args, no GPU.

```bash
cd benchmark_attn && uv run python analysis/plot_sparse.py
# reads  results/benchmark_sparse_results.csv
# writes results/benchmark_sparse.html
```

### 2.8 Full-model inference grid (SPEC 0062)

Purpose: benchmark the **full Trackastra inference chain** — `Trackastra.from_folder`
model from the `checkpoints/k16` checkpoint, embedding, encoder, decoder,
association head, logits `einsum`, `normalize_output`, and (B=1 only) the CPU
linker — with the four attention variants swapped into every encoder/decoder
layer (`relative_pos`, `cached_dist`, `sparse_mask_k16`, `sparse_gather_k16`).
**Timing-only** on synthetic inputs (seed 42, uniform layout, KNN indices
precomputed outside the timed region); **no accuracy, tracking-quality, or
out-of-distribution claim**. Two grids: B=1 (`N=512,1024,2048,4096,8192,16384,32768`,
the primary production-large-`N` case) and B=64 (`N=512,1024,2048,4096,8192`,
batch-replicated sample). Full protocol:
`benchmark_attn/docs/FULL_MODEL_INFERENCE_GRID.md`.

Exact cluster commands (H100, job `4525463`, 2026-11-04, partition `capella`;
interpreter `$TRK/.venv/bin/python` — the Trackastra checkout's venv, which has
dask/trackastra installed editable, unlike `benchmark_attn/.venv`):

```bash
# B=1 primary grid (84 raw rows, all ok)
cd "$BENCH/benchmark_attn" && "$TRK/.venv/bin/python" scripts/benchmarks/benchmark_full_model_inference_grid.py \
    --checkpoint ../checkpoints/k16 \
    --variants relative_pos,cached_dist,sparse_mask_k16,sparse_gather_k16 \
    --Ns 512,1024,2048,4096,8192,16384,32768 \
    --batch-sizes 1 \
    --repeats 3 \
    --warmup 5 \
    --seed 42 \
    --device cuda \
    --dtype fp16 \
    --coord-layout uniform \
    --linker-mode greedy \
    --out results/full_model_inference_grid.csv \
    --env-json results/full_model_inference_grid_env.json \
    --summary results/full_model_inference_grid_summary.csv

# B=64 batch grid (60 raw rows: 54 ok, 6 oom)
cd "$BENCH/benchmark_attn" && "$TRK/.venv/bin/python" scripts/benchmarks/benchmark_full_model_inference_grid.py \
    --checkpoint ../checkpoints/k16 \
    --variants relative_pos,cached_dist,sparse_mask_k16,sparse_gather_k16 \
    --Ns 512,1024,2048,4096,8192 \
    --batch-sizes 64 \
    --repeats 3 \
    --warmup 5 \
    --seed 42 \
    --device cuda \
    --dtype fp16 \
    --coord-layout uniform \
    --linker-mode greedy \
    --out results/full_model_inference_grid_b64.csv \
    --env-json results/full_model_inference_grid_b64_env.json \
    --summary results/full_model_inference_grid_b64_summary.csv
```

Job `4525463` ran both grids in one job; logs
`benchmark_attn/logs/full_model_memclean_4525463.{out,err}`. It is the final
**memory-cleanup rerun**: the repeat loop runs `gc.collect()` +
`torch.cuda.empty_cache()` before every repeat's baseline capture and releases
each repeat's `association`/`normalized_association` tensors in its `finally`
block. The same-day job `4525220` is superseded — its memory values were
contaminated by retained tensors and must not be quoted.

Rendering. Five of the eight curated figures are integrated under SPEC 0066 R2
(one main, four appendix); the three B=1 forward-time/memory/component-ratio
candidates remain unused in `curated/figures/` (see `REPRODUCIBILITY.md` §1a
and `docs/figure_provenance.md` §2c). The integrated figures come from the
v2 rerun (job `4558334`, 2026-11-09; five variants including FlexAttention;
corrected linker protocol — totals not comparable with the job-`4525463`
figures). From the repository root:

```bash
python curated/generate_report.py   # panel_full_model_inference_grid
```

or the standalone analyzer (writes PNG analysis artifacts):

```bash
cd benchmark_attn && .venv/bin/python analysis/summarize_full_model_inference_grid.py \
    --raw results/full_model_inference_grid_v2.csv \
    --env-json results/full_model_inference_grid_v2_env.json \
    --out results/full_model_inference_grid_v2_summary.csv \
    --plot-parts results/full_model_inference_grid_v2_parts \
    --plot-ratios results/full_model_inference_grid_v2_ratios

cd benchmark_attn && .venv/bin/python analysis/summarize_full_model_inference_grid.py \
    --raw results/full_model_inference_grid_b64_v2.csv \
    --env-json results/full_model_inference_grid_b64_v2_env.json \
    --out results/full_model_inference_grid_b64_v2_summary.csv \
    --plot-batch 64 \
    --plot-parts results/full_model_inference_grid_b64_v2_parts \
    --plot-ratios results/full_model_inference_grid_b64_v2_ratios
```

Artifacts:

- Raw / summary / environment CSVs and JSONs:
  `results/full_model_inference_grid{,_summary}.csv` +
  `results/full_model_inference_grid_env.json` (B=1);
  `results/full_model_inference_grid_b64{,_summary}.csv` +
  `results/full_model_inference_grid_b64_env.json` (B=64).
- Curated figure set under `curated/figures/` (PDF + SVG + `.meta.json`
  sidecar each): `full_model_inference_grid_parts_{time_fractions,forward_time,memory}`,
  `full_model_inference_grid_component_ratios` (B=1) and
  `full_model_inference_grid_b64_parts_{time_fractions,forward_time,memory}`,
  `full_model_inference_grid_b64_component_ratios` (B=64).
- Standalone analyzer PNGs under `benchmark_attn/results/`:
  `full_model_inference_grid_parts_{time_fractions,forward_time,memory}.png`,
  `full_model_inference_grid_component_ratios.png`, plus the `_b64_`/`_b64`
  prefixed counterparts, `full_model_inference_grid_summary.png`, and
  `full_model_inference_grid_all_metrics.png`.

Caveats:

- **B=64 dense OOM at `N=8192`:** `relative_pos` and `cached_dist` OOM in all
  3 repeats (the `N×N` allocations of the dense path exceed the H100's 80 GB
  at this batch); the rows are recorded, not dropped, and speedups there are
  `n/a` because the baseline OOMed.
- **Linker skipped for `B>1`:** all B=64 rows carry
  `linker_status=skipped_b_gt_1`, so `total_ms = full_forward_ms +
  normalize_ms` there. Never compare a B=64 `total_ms` against the B=1 one as
  if both included linker time.
- **Total peak VRAM, not delta:** the memory figure plots
  `peak_mem_reserved_mb_max` — the total peak VRAM reserved by the caching
  allocator during a repeat (segments including cached free blocks;
  reserved ≥ allocated, includes the model-weight baseline). The incremental
  `peak_mem_mb` delta is a separate column and is never plotted as "memory".
- **Synthetic data, no accuracy claim:** inputs are seeded synthetic
  coordinates/features; the k16 checkpoint was trained at `N≈50–200` cells per
  frame, so the large-`N` grid is a synthetic timing stress test only.

---

### 2.9 `analysis/plot_mask_cost.py` — caller-side mask-cost figure

Purpose: aggregate the cuDNN/FA2 decomposition CSV into a stable long-format
summary and render the two-panel figure used by the report/deck: (a) mask
build / bool->float path / masked kernel / unmasked kernel vs N; (b) stored
float-bias memory vs kernel working set vs N. Stage C uses the v1 +
cache-on arm (the report's headline configuration); stages B/D/E average
their successful repeats.

```bash
python benchmark_attn/analysis/plot_mask_cost.py
# reads  results/cudnn_vs_fa2_mask_decomposition.csv
# writes results/mask_cost_summary.csv (+ .meta.json)
# writes report-shorten/figs/mask_cost_scaling.{pdf,svg} (+ .meta.json)
```

The intermediate CSV is one row per `(series, N)` with `time_ms`, `mem_mb`,
`n_repeats`, and the source CSV; the figure meta sidecar points at it. The
figure is the evidence for "mask cost is build + store, not the kernel":
4.41 ms build and 1032 MB stored float bias at N=8192, against a 0.66 ms
masked / 0.31 ms unmasked kernel.

### 2.10 `analysis/plot_real_sequence_pipeline.py` — real-sequence stage shares

Purpose: plot the stage shares of the real vanvliet aggregate inference
pipeline from `results/real_sequence_pipeline_v2_summary.csv`. The
`--feature-label` option is for deck/report variants that name the
feature-extraction stage (`fast-regionprops features` in the current deck);
the default keeps the report label.

```bash
python benchmark_attn/analysis/plot_real_sequence_pipeline.py
# reads  results/real_sequence_pipeline_v2_summary.csv
# writes curated/figures/real_sequence_pipeline_stage_shares.{pdf,svg}
```

For the deck label variant:

```bash
python benchmark_attn/analysis/plot_real_sequence_pipeline.py \
    --feature-label "fast-regionprops features" \
    --out report-shorten/figs/real_sequence_pipeline_stage_shares_fastrp
```

### 2.11 `analysis/generate_amdahl_figure.py` — Amdahl bound

Purpose: plot the Amdahl training-speedup bound. The default `report`
variant writes `report-shorten/figs/15_amdahl_law.{pdf,svg}` (k = 1.78
FlashAttention-2 illustration). The `sparse-mask` variant writes
`report-shorten/figs/amdahl_sparsemask.{pdf,svg}` for the deck: deployable
SparseMask `k=2.3` (B=64, N=512), `s=0.098`, predicted `1.06`, measured
DenseFlash swap 2.9 % as a cross-check. The parameters are documented in
the function docstring; no runtime data is needed.

```bash
python benchmark_attn/analysis/generate_amdahl_figure.py
python benchmark_attn/analysis/generate_amdahl_figure.py --variant sparse-mask
```

## 3. Cluster requirements

### 3.1 One-time setup (login node)

```bash
git clone <repo-url> bench-transformer-cell-tracking
cd bench-transformer-cell-tracking
bash slurm/setup_env.sh          # creates ~/.bench.env, runs uv sync
```

`setup_env.sh` will prompt you to edit `~/.bench.env` — replace the
`/path/to/...` placeholders with your actual cluster paths.  Then re-run
the script to complete the setup.

This creates `.venv/` in each subproject and installs all dependencies
from `pyproject.toml`.  Slurm jobs use `.venv/bin/python` directly —
**no `uv sync` runs inside the job**, so the full time budget is
available for the actual benchmark.

### 3.2 Updating dependencies

If `pyproject.toml` changes after a `git pull`:

```bash
cd benchmark_attn && uv sync    # re-syncs .venv/
```

### 3.3 Cluster access

Access: SSH host `capella` (VPN required). Partition `gpu-h100`, account
`p_scads_celltracking`, 1 GPU per node.

---

## 4. `slurm/run_full_bench.slurm` — H100 full attention benchmark

SBATCH resources (as declared in the script): job `attn_full_bench`, account
`p_scads_celltracking`, partition `gpu-h100`, time `01:00:00`, 1 GPU, 8 CPUs, 90 GB mem,
logs `logs/full_bench_%j.{out,err}`.

In-script env: `OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK`,
`MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK`, `NCCL_DEBUG=WARN`,
`CUBLAS_WORKSPACE_CONFIG=:4096:8`, `PYTHONNOUSERSITE=1`, `unset PYTHONPATH PYTHONHOME`.
The script sources `~/.bench.env` (gitignored, set once via `slurm/setup_env.sh`),
sources `slurm/load_cluster_env.sh`, then invokes `.venv/bin/python` directly
(no `uv sync` overhead — the `.venv/` was created during one-time setup).

Submit:

```bash
sbatch slurm/run_full_bench.slurm
```

Equivalent manual command (also the one the slurm script should run):

```bash
cd "$BENCH/benchmark_attn" && .venv/bin/python scripts/benchmarks/benchmark_sweep.py \
    --methods sparse_gather_sdpa,sparse_gather_fused,sparse_gather_matmul,sparse_mask,dense_flash,dense_masked,nsa,sparse_gather_relpos,minimax \
    --d 320 --nhead 8 --warmup 10 --rep 50 --with-knn \
    --out results/full_bench_h100.csv
```

(`$BENCH` comes from `~/.bench.env`.)

Purpose: full-method attention benchmark on the H100 (80 GB) with
KNN index computation included in timing (`--with-knn` flag). This
matches real training behavior where `TrackingTransformer.forward()`
recomputes KNN indices every forward pass.

### Benchmark bug fixes (2026-08-17)

Two bugs were found in the benchmark harness and fixed:

1. **`dense_masked` class fix.** The registry mapped `dense_masked` to
   `RelativePositionalAttention`, which recomputes `torch.cdist` per layer
   (O(N²) × 12 layers). Fixed to `CachedDistAttention`, which uses the
   pre-computed `dist_2d` once — matching real
   `TrackingTransformer.forward()` behavior.

2. **KNN cost inclusion.** The old benchmark pre-computed KNN indices
   *before* the timing loop (`benchmark_sweep.py:169`), hiding the O(N²)
   `cdist + topk` cost. The `--with-knn` flag now includes this cost in
   timing, matching training behavior.

**Effect at N=2048:** `dense_masked` dropped from 0.41 ms → 0.344 ms (correct
class). `sparse_mask` rose from 0.15 ms → 0.396 ms (KNN cost included). The
ranking flipped: `dense_masked` is now faster than `sparse_mask` at N≤2048.

Completed run: job `3920627` (logs `logs/full_bench_3920627.{out,err}`)
finished successfully. Output: `results/full_bench_h100.csv` — 169 rows, all
successful (zero OOMs). Largest single-layer memory: minimax@N=8192 = 44 GB,
i.e. 55 % of the 80 GB GPU. NSA timing is near-constant at ~2.5 ms from
N=128 up to N=4096, then doubles to 5.87 ms at N=8192.

### `slurm/run_cudnn_vs_fa2_mask.slurm` — cuDNN flash vs FA2 mask-overhead decomposition (SPEC 0045)

Answers the owner question "is the `dense_flash` vs `dense_masked` gap
kernel-intrinsic or mask overhead?" by separating three effects that the
sweep rows bundle together:

1. **Stage A — backend census.** Forced-backend probes under
   `torch.profiler`; records the dispatched CUDA kernel names for
   FLASH_ATTENTION (vendored FA2), CUDNN_ATTENTION, and EFFICIENT_ATTENTION,
   unmasked and with the additive mask. Flash/FA2 refusing masks is recorded
   as a row, not silently swallowed.
2. **Stage B — kernel-intrinsic pair.** Identical seeded Q/K/V, no mask,
   forced FLASH vs forced CUDNN per (N, d_head). At `d_head=40` flash/FA2
   dispatch depends on the torch build — the census decides, not an assumption.
3. **Stage C — isolated mask build.** Times ONLY
   `CachedDistAttention._build_mask` (imported unchanged from
   `src/attention_modules.py`) per `dist_mode` (v0/v1) × `dist_cache`
   (on/off).
4. **Stage D — mask carriage + anchor.** cuDNN/mem-efficient/auto dispatch
   with a pre-built mask, plus unmodified `dense_flash` / `dense_masked`
   module forwards. Closure check:
   t(dense_masked) − t(dense_flash) ≈ mask build (C) + carriage (D) +
   kernel swap (D vs B).

Submit (same env contract as `run_full_bench.slurm`: `~/.bench.env`,
`load_cluster_env.sh`, `OMP/MKL/CUBLAS/PYTHONNOUSERSITE` exports):

```bash
sbatch slurm/run_cudnn_vs_fa2_mask.slurm
```

Local smoke test (CPU plumbing check; forced fused backends report `err`
statuses on CPU by design; on the A500 add `--device cuda` for a real
small-GPU run):

```bash
.venv/bin/python scripts/benchmarks/benchmark_cudnn_vs_fa2_mask.py \
    --device cpu --seq-lens 128,256 --d-heads 40,64 \
    --out results/cudnn_vs_fa2_mask_smoke.csv
```

Output: `results/cudnn_vs_fa2_mask_decomposition.csv` (schema
`stage, method, N, d_head, time_ms, time_std_ms, mem_mb, dist_mode,
dist_cache, backend, kernel_name, error`) plus
`results/cudnn_vs_fa2_mask_decomposition_env.json` (torch/cuDNN versions,
GPU identity, backend flags, CLI config). Every timed row carries the
profiler-captured kernel names of its exact configuration, so no number is
attributed to a kernel that did not run.

---

## 5. Experiment inventory

Artifacts on disk are the source of truth; this table maps each experiment to its entrypoint
and output.

| Experiment | Entrypoint | Output artifact |
|---|---|---|
| Dense/sparse sweep incl. NSA sel_blocks (superset) | `scripts/benchmarks/benchmark_sweep.py` | `results/benchmark_sparse_results.csv`, `results/benchmark_sparse.html` |
| Full method set × N (A500) | `scripts/benchmarks/benchmark_sweep.py` | `results/full_bench_a500.csv` |
| Gather SDPA/Fused/Matmul | `scripts/benchmarks/benchmark_sweep.py` | `results/gather_v3_results.csv` |
| CachedDistAttention measurement | `scripts/benchmarks/benchmark_cached_dist.py` | `results/cached_dist_results.csv` |
| Mask vs gather (N ≤ 512) | `scripts/benchmarks/benchmark_mask_vs_gather.py` | `benchmark_mask_vs_gather.csv` (CWD) |
| Spatial-cutoff methods | `scripts/benchmarks/benchmark_all_spatial_methods.py` | `results/all_spatial_methods.csv` |
| KNN equivalence validation | `tests/validate_equivalence.py` | console only |
| Sparse sweep visualization | `analysis/plot_sparse.py` | `results/benchmark_sparse.html` |
| H100 full benchmark | `slurm/run_full_bench.slurm` | `results/full_bench_h100.csv` (cluster) |
| cuDNN flash vs FA2 mask decomposition (SPEC 0045) | `slurm/run_cudnn_vs_fa2_mask.slurm` | `results/cudnn_vs_fa2_mask_decomposition.csv` (+ `_env.json`) |
| Caller-side mask-cost figure | `analysis/plot_mask_cost.py` | `results/mask_cost_summary.csv`; `report-shorten/figs/mask_cost_scaling.{pdf,svg,meta.json}` |
| Real-sequence stage shares | `analysis/plot_real_sequence_pipeline.py` | `curated/figures/real_sequence_pipeline_stage_shares.{pdf,svg}` (+ deck variant in `report-shorten/figs/`) |
| Amdahl bound | `analysis/generate_amdahl_figure.py` | `report-shorten/figs/15_amdahl_law.{pdf,svg}`; `--variant sparse-mask` → `amdahl_sparsemask.{pdf,svg}` |
| Backward pass at N=8192 | `../deprecated/benchmark_backward/benchmark_sparse_backward.py` | `../deprecated/benchmark_backward/sparse_backward_results_8192.csv` |
| Full-model speed/mem (K × N) | `../benchmark_training/scripts/benchmarks/benchmark_speed_mem.py` | `results/speed_mem.csv` |
| DINOv3 representation comparison | `exploratory/benchmark_dinov3_comparison_v2.py` | `results/dinov3_comparison.csv`, `results/dinov3_comparison_v2.csv` |

---

## 6. Measured results index

CSVs render as interactive tables on GitHub.

### 6.1 `results/full_bench_a500.csv` — full method set on the A500

Data: [full_bench_a500.csv](results/full_bench_a500.csv).

Legacy schema (`method,N,time_ms,memory_mb,error`; names like `mask-KNN_K=16`). sparse_mask fits
the A500 at N=8192 (26.1 ms / 532 MB at K=16).

### 6.2 `results/benchmark_sparse_results.csv` — dense vs sparse sweep, incl. NSA

Data: [benchmark_sparse_results.csv](results/benchmark_sparse_results.csv).

Legacy schema (`method,L,N,K,reorder,time_s,mem_mb,status`; methods `dense`, `sparse`,
`sparse_v2`, `nsa`). NSA `K` = `num_selected_blocks` (not KNN-K): L=1 N=512 sel=16 is OK
(0.0197 s / 546.8 MB); L=4 N=512 sel≥16 and N≥2048 sel∈{16,64} OOM on the A500.

### 6.3 `results/cached_dist_results.csv` — CachedDistAttention per-layer & L=12

Data: [cached_dist_results.csv](results/cached_dist_results.csv).

Speedup is ~1.7–1.9× at N ≤ 256, ~1.05× at N=512–2048, 1.22× at N=4096. In the on-disk CSV
`dense_masked`@8192 fits (190.0 ms / 1487 MB) while `cached_dist`@8192 OOMs.

### 6.4 `results/gather_v3_results.csv` — gather SDPA/Fused/Matmul

Data: [gather_v3_results.csv](results/gather_v3_results.csv).

Legacy V1/V2/V3 naming (V1=SDPA, V2=Fused, V3=Matmul). sparse_gather_matmul is up to 5× faster than
sparse_gather_sdpa at N ≥ 1024.

### 6.5 Backward pass at N=8192

Data: [sparse_backward_results_8192.csv](../deprecated/benchmark_backward/sparse_backward_results_8192.csv).

All methods fit with no OOM (d=320, nhead=8, B=1, fp16); fastest is `sparse_softmax` K4
(4.6 ms fwd / 10.8 ms bwd / 81 MB).

### 6.6 `results/speed_mem.csv` — full-model speed/memory

Data: [speed_mem.csv](results/speed_mem.csv).

Full-model fp32 fwd+bwd+AdamW over K {0,4,8,16,32,64} × N {128,256,512}. Headline:
K=64, N=512 = 194 ms / 1604 MB (fits the A500).

### 6.7 `results/full_bench_h100.csv` — H100 full attention benchmark

Data: [full_bench_h100.csv](results/full_bench_h100.csv).

169 rows: 9 methods × 7 N values × up to 4 K values, single-layer (L=1), fp16
on H100 (80 GB), with KNN index computation included in timing
(`--with-knn` flag, job `3920627`). **All configurations completed with zero
OOMs.**

**Two benchmark bugs were fixed** (see §4 for details):
1. `dense_masked` used wrong class (per-layer cdist) → fixed to `CachedDistAttention`
2. KNN index computation excluded from timing → fixed with `--with-knn` flag

**Corrected results at N=8192:**

| Method | N=8192 time | N=8192 memory | Notes |
|--------|-------------|---------------|-------|
| dense_flash | 0.351 ms | 25 MB | **Not realistic** — no mask, FlashAttention-2 |
| dense_masked | 5.113 ms | 2255 MB | Realistic dense baseline (spatial cutoff mask) |
| sparse_mask K=4 | 2.914 ms | 1050 MB | **1.8× faster** than dense_masked at N=8192 |
| sparse_gather_sdpa K=4 | 2.268 ms | 269 MB | **2.3× faster** than dense_masked at N=8192 |
| nsa | 5.861 ms | 1714 MB | Near-constant ~2.5 ms up to N=4096 |
| minimax | 294.9 ms | 44053 MB | Largest single-layer footprint; 55 % of the 80 GB GPU |

**Crossover analysis (dense_masked vs sparse_mask):**

| N | dense_masked (ms) | sparse_mask K=4 (ms) | Winner |
|------|-------------------|-------------------|--------|
| 128 | 0.199 | 0.335 | dense_masked |
| 2048 | 0.344 | 0.396 | dense_masked |
| 4096 | 1.311 | 0.895 | sparse_mask |
| 8192 | 5.113 | 2.914 | sparse_mask |

Crossover at ~N=4000. Vanvliet training regime (N≈140) is well below this
threshold — sparse attention is NOT faster at cell-tracking scale.

---

## 7. Early-stopping guidance

Only relevant to training runs (e.g. a multi-seed K-sweep), not to the single-shot attention
benchmarks in this directory. For training: never run to 500 epochs once `val_loss` plateaus —
patience 83 already stops near-optimal; `--epochs 500` is only an upper bound.

---

## 8. Known discrepancies / notes

1. **Legacy superset CSV.** `results/benchmark_sparse_results.csv` was produced by the superset
   sweep (N=128..8192, NSA sel_blocks={2,4,8,16,64}). Reproduce with the full flags in §2.1
   (`--Ns 128,256,512,1024,2048,4096,8192 --Ks 4,16,64 --layers 1,4`; NSA `sel_blocks` is not a
   CLI knob — the class default `num_selected_blocks=4` applies); a smaller sweep overwrites the
   superset data.

2. **FlexAttention verification on Capella H100 (SPEC 0024 T1).** The flex environment
   verification script (`exploratory/verify_flex_env.py`) was run on the cluster (job 4344663,
   partition `capella`, 1× H100, fp16, seed 42) and produced `docs/FLEX_ENV_REPORT.md`.
   The exact cluster commands used (from the login node):

   ```bash
   # Copy script to cluster
   scp benchmark_attn/exploratory/verify_flex_env.py capella:/data/cat/ws/lest161c-ssl_cell_tracking/bench-transformer-cell-tracking/benchmark_attn/exploratory/verify_flex_env.py

   # Run on cluster (login node → srun to GPU node)
   ssh capella
   cd /data/cat/ws/lest161c-ssl_cell_tracking/bench-transformer-cell-tracking/benchmark_attn
   srun -N 1 --partition=capella --gres=gpu:1 --cpus-per-task=8 --mem=32G --time=00:15:00 \
       bash -c "cd /data/cat/ws/lest161c-ssl_cell_tracking/bench-transformer-cell-tracking/benchmark_attn && .venv/bin/python exploratory/verify_flex_env.py"
   ```

   Output (abridged, from srun job 4344663 on c-nice-h100):

   ```
   SECTION 1: ENVIRONMENT
   torch   : 2.14.0+cu130
   cuda    : 13.0
   python  : 3.14.5
   GPU     : NVIDIA H100
   SECTION 2: FLEX_ATTENTION IMPORT
   flex_attention import: OK
   SECTION 3: SDPA BACKEND ENUMERATION
   backends found: ['FLASH_ATTENTION', 'EFFICIENT_ATTENTION', 'MATH', 'CUDNN_ATTENTION']
   SECTION 4: THE DISPATCH QUESTION — SDPA WITH EXPLICIT MASK
   masked SDPA kernel names: ['Memset (Device)', 'cudnn_generated_forte_native_sdpa_sm90_flash_fprop_wgmma_f16_knob_1_64x128x64_4x1x1_cga1x1x1_kernel0_0']
   unmasked SDPA kernel names: ['Memset (Device)', 'cudnn_generated_forte_native_sdpa_sm90_flash_fprop_wgmma_f16_knob_1_64x128x64_4x1x1_cga1x1x1_kernel0_0']
   SECTION 5: FLEX PATH
   create_block_mask: OK
   SECTION 6: NUMERICAL EQUIVALENCE
     forward max|Δ| = 0.000488  (tol = 2e-3)
     backward q max|Δ| = 0.000977  (tol = 1e-2)
     backward k max|Δ| = 0.000977  (tol = 1e-2)
     backward v max|Δ| = 0.000977  (tol = 1e-2)
     equivalence: PASS
   SECTION 7: TIMING SANITY
     dense flash: 0.036 ms
     dense masked: 0.066 ms
     flex (compiled): 0.083 ms
     flex/flash: 2.35x, flex/masked: 1.27x
   ```

   Full report: `docs/FLEX_ENV_REPORT.md` (H100 session body + A500 appendix).


## 9. Full attention benchmark grid v2 (SPEC 0022)

Runner: `slurm/run_full_bench_v2.slurm` (new file, this spec). Submits the full
grid — all 10 registered methods (incl. `flex_attn`), N ∈ {128…8192},
K ∈ {2…128}, L=1, `--repeats 3`, fp16 (default on CUDA), seed 42 — in both
distance-cache regimes, writing two separate CSVs:
`results/full_bench_v2_h100_cache_on.csv` (dist-cache on) and
`results/full_bench_v2_h100_cache_off.csv` (dist-cache off).

Submission command (from `benchmark_attn/` root):

```bash
sbatch slurm/run_full_bench_v2.slurm
```

Env provenance: torch/CUDA/Python/GPU versions are echoed into the slurm log
header by the runner itself (tiny `python -c` probe before the sweeps); the
authoritative environment report is `docs/FLEX_ENV_REPORT.md` (SPEC 0024
verification, H100 session body + A500 appendix).

Resumability: each distance-cache section is guarded by a skip-if-output-exists
check on its target CSV — a partially completed grid can be re-submitted and
only the missing sections will run.

Forward-only deviation: this runner times the FORWARD pass only (SPEC 0022
grid). Backward-pass timing is NOT covered here — it belongs to SPEC 0023
(owner decision D3 split) and is measured by
`exploratory/benchmark_backward.py`.
