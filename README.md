# Bench Transformer Cell Tracking

[![Python 3.12+](https://img.shields.io/badge/python-3.12+-blue.svg)](https://www.python.org/downloads/)
[![ECCV 2024](https://img.shields.io/badge/ECCV-2024-4b44ce.svg)](https://github.com/weigertlab/trackastra)
[![arXiv](https://img.shields.io/badge/arXiv-2405.15700-b31b1b.svg)](https://arxiv.org/abs/2405.15700)

A benchmark suite for efficient attention and feature-injection methods in transformer-based cell tracking, built on [Trackastra](https://github.com/weigertlab/trackastra) (ECCV 2024). It evaluates sparse attention architectures (dense, gather-/mask-KNN, FlashAttention, NSA) and CNN feature encoders across tracking accuracy, convergence, and throughput.

---

## Benchmark Code

| Directory | Description |
|---|---|
| `benchmark_attn/` | Standalone sparse attention micro-benchmarks (dense vs gather vs mask-KNN vs spatial-flash) |
| `benchmark_ssl/` | SSL pretraining analysis, signal tests, edge probing, cross-dataset downstream evaluation |
| `benchmark_training/` | End-to-end training benchmarks, convergence experiments, K-sweep harness, multi-seed configs |
| `configs/` | YAML configs for all training runs (baseline, CNN variants, lambda-schedule) |

---

## Canonical Configuration Names

Use exactly one name per attention configuration: the CamelCase class name in
`benchmark_attn/src/attention_modules.py`. The snake_case keys in
`benchmark_attn/src/bench/registry.py` are CLI/CSV identifiers only and map
1:1 to those classes. Do not mix the two systems or invent prose synonyms;
on first use, add a plain description after the canonical name.

| Canonical name | CLI/CSV key | Description |
|---|---|---|
| `RelativePositionalAttention` | — | Stock Trackastra baseline: dense masked SDPA, per-layer distances |
| `CachedDistAttention` | `dense_masked` | Dense masked SDPA, distances shared across layers |
| `DenseFlashAttention` | `dense_flash` | Unmasked dense SDPA, FlashAttention-2 backend |
| `SparseGatherRelativePositionalAttention` | `sparse_gather_relpos` | Dense masked SDPA over K nearest neighbours, relative-position bias |
| `SparseGatherAttention` | `sparse_gather_sdpa` | Gathered K/V rows, SDPA on 1×K tensors |
| `SparseGatherFusedAttention` | `sparse_gather_fused` | SparseGather, fused-kernel backend |
| `SparseGatherMatmulAttention` | `sparse_gather_matmul` | SparseGather, explicit matmul backend |
| `SparseMaskAttention` | `sparse_mask` | Scatter-built KNN mask, single masked SDPA call |
| `SparseSoftmaxAttention` | `sparse_softmax` | Softmax over K gathered neighbours (backward benchmark only) |
| `MiniMaxSparseAttention` | `minimax` | Block index → top-k blocks → matmul on selected KV |
| `NSASparseAttention` | `nsa` | Native Sparse Attention port |
| `FlexAttentionModule` | `flex_attn` | PyTorch FlexAttention with a compiled block mask |

Vendor/product names — **FlashAttention**, **FlashAttention-2**,
**FlexAttention**, **Native Sparse Attention (NSA)** and
**EfficientAttention** — keep their official spelling and are not aliases
for our configurations.

---

## Results

Detailed results are kept in the per-experiment documentation next to the code:

| Area | Where results live |
|---|---|
| Sparse attention micro-benchmarks (DenseFlashAttention vs SparseGatherAttention vs SparseMaskAttention, CachedDistAttention, backward, speed/memory) | `benchmark_attn/REPRODUCTION.md` |
| Full-model inference grid (full Trackastra chain, B=1/B=64, timing-only) | `benchmark_attn/REPRODUCTION.md` §2.8 |
| CNN feature injection, edge probing, DeepCell cross-dataset | `benchmark_ssl/REPRODUCTION.md` |
| Clean K-sweep training (convergence, TRA/AOGM) | `benchmark_training/REPRODUCTION.md` |

---

## Archiving / external inputs

This repository is **not self-contained** for figure regeneration. An archive
must carry or document the following inputs:

- **`betterplots/`** — untracked local clone of the plotting style library.
  Both figure generators (`curated/generate_report.py` and
  `results/generate_plots.py`) insert `<repo_root>/betterplots` on `sys.path`
  and import `betterplots.palette` / `set_style`; without it they fail at
  import time. It is a build dependency, not part of the tracked tree.
- **Cluster-produced data under `results/`** — `.gitignore`d CSVs/JSON (and
  the `benchmark_attn/results/*.csv` inputs) are the data sources for every
  panel. They are produced on the cluster and are not in the archive; see
  `REPRODUCIBILITY.md` for the job → artifact → figure map.

With `betterplots/` present and the source CSVs mirrored into place, regenerate
the figures from the repository root (Python 3.12+ with matplotlib, seaborn,
pandas and numpy — see Installation; no LaTeX needed because both generators
use `set_style(usetex=False)`):

```bash
python curated/generate_report.py   # curated/figures/*.pdf|svg + .meta.json
python results/generate_plots.py    # results/figures/*.pdf|svg + .meta.json
```

---

## Installation

```bash
git clone https://github.com/lest161c/bench-transformer-cell-tracking.git
cd bench-transformer-cell-tracking
```

**Dependencies:**

```bash
pip install torch>=2.5.0 torchvision>=0.20.0
pip install seaborn matplotlib pandas numpy scipy scikit-learn tifffile
pip install wandb pyyaml einops lightning
```

---

## AI Disclosure

This report was created with substantial assistance from the opencode agent
(https://opencode.ai), using DeepSeek-V4 (`deepseek/deepseek-v4-flash`)
accessed via OpenRouter and GLM-5.2 (`scads/zai-org/GLM-5.2-FP8`) and GLM-5.3
(`scads/zai-org/GLM-5.3-Flash`) hosted on the SCADS.AI server. All AI-generated
output was reviewed and verified by the authors, who take full responsibility
for the code, results, and text.

## Citation

If you use Trackastra in your research, cite the original work:

```bibtex
@inproceedings{gallusser2024trackastra,
  title={Trackastra: Transformer-based cell tracking for live-cell microscopy},
  author={Gallusser, Benjamin and Weigert, Martin},
  booktitle={European Conference on Computer Vision (ECCV)},
  year={2024}
}
```

Key references for this project:

- **Trackastra** — Gallusser & Weigert, ECCV 2024 ([arXiv:2405.15700](https://arxiv.org/abs/2405.15700))
- **DINOv2** — Oquab et al., TMLR 2024 ([arXiv:2304.07193](https://arxiv.org/abs/2304.07193))
- **HOCT** — Bragantini et al., arXiv 2026 ([2607.11754](https://arxiv.org/abs/2607.11754), higher-order cell tracking transformer)
- **NSA** — Native Sparse Attention (deep learning sparse attention kernel)
- **flash-attention** — Dao et al., 2022 (fast attention with IO awareness)

```bibtex
@article{oquab2024dinov2,
  title={DINOv2: Learning Robust Visual Features without Supervision},
  author={Oquab, Maxime and others},
  journal={Transactions on Machine Learning Research (TMLR)},
  year={2024},
  note={arXiv:2304.07193}
}
```

## License
The benchmark code in this repository is provided for research purposes. Trackastra itself is
BSD-3-Clause licensed by its authors (weigertlab/trackastra).
