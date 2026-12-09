# KNN Methods Benchmark

**File:** `scripts/benchmarks/benchmark_sweep.py`
**Goal:** Compare sparse_gather_sdpa, sparse_mask, minimax, and dense_flash at realistic cell-tracking scale.

## Methods

| Method | Mechanism | Complexity |
|--------|-----------|------------|
| sparse_gather_sdpa | Advanced indexing K/V → SDPA on (B*N, nH, 1/K, Dh) | O(N·K·d) |
| sparse_mask (scatter) | KNN → scatter into N×N boolean mask → masked SDPA | O(N²·d) |
| minimax | Block-level index → top-k blocks → matmul on selected KV | O(N·k·Bk·d) |
| dense_flash | Pure FlashAttention (no mask, no spatial cutoff) | O(N²·d) |

## Confounders Excluded
- No ROPE, no positional bias (mode="none")
- No QKV/output projection timing (same synthetic input)
- GPU warmup + sync before each measurement

**Updated 2026-08-17:** the KNN `cdist + topk` index computation is now
**included** in timing for the KNN-based methods (`needs_knn` in the method
registry), matching training behavior, where `TrackingTransformer.forward()`
recomputes indices every pass.

## Usage

```bash
# Method comparison (KNN cost included automatically for KNN methods):
python scripts/benchmarks/benchmark_sweep.py \
    --methods sparse_gather_sdpa,sparse_mask,minimax,dense_flash,dense_masked \
    --Ns 128,256,512,1024,2048,4096,8192 --Ks 4,16,64 \
    --mode none --out results/knn_methods_results.csv
```

## Output
- `knn_methods_results.csv` — time (ms) and memory (MiB) per (method, N, K)
- `knn_methods_comparison.png` — time vs N, gather vs mask bar chart
- `speedup_heatmap_gather-KNN.png` — speedup vs dense_flash heatmap
- `speedup_heatmap_mask-KNN.png` — speedup vs dense_flash heatmap
- `knn_crossover_analysis.png` — where gather overtakes mask

## Key Findings — Corrected H100 benchmark (job 3920627, KNN cost included)

Corrected measurements on NVIDIA H100 (fp16, L=1, KNN cost included in timing):

| N | dense_masked (ms) | sparse_mask K=4 (ms) | Winner |
|---|-------------------|-------------------|--------|
| 128 | 0.199 | 0.335 | dense_masked |
| 2048 | 0.344 | 0.396 | dense_masked |
| 4096 | 1.311 | 0.895 | sparse_mask |
| 8192 | 5.113 | 2.914 | sparse_mask |

- **`dense_flash` is NOT a realistic baseline** — it uses no mask and gets the
  FlashAttention-2 kernel, but real training always enforces the spatial cutoff
  mask → EfficientAttention. It is an upper bound on speed, not a reachable
  training configuration.
- **Realistic comparison: `dense_masked` vs `sparse_mask`** — both use
  EfficientAttention. At N≤2048, `dense_masked` is **faster** than `sparse_mask`
  (0.344 vs 0.396 ms at N=2048). At N≥4096, `sparse_mask` is **faster** (2.914 vs
  5.113 ms at N=8192). Crossover at ~N=4000.
- **Two benchmark bugs were fixed (2026-08-17):** `dense_masked` was previously
  mapped to `RelativePositionalAttention` (per-layer cdist) instead of
  `CachedDistAttention`; KNN index computation was previously excluded from
  `sparse_mask` timing.
- **Vanvliet training regime (N≈140) is well below the crossover** — sparse
  attention is NOT faster at cell-tracking scale.
