# FlexAttention in the full-model inference grid (v2 rerun) — 2026-11-09

## Context

SPEC 0068 set out to measure `flex_attn` (`TrackastraFlexAttention`) in the
SPEC 0062 full-model inference grid, which until then had only the four
trackastra-model variants (`relative_pos`, `cached_dist`, `sparse_mask_k16`,
`sparse_gather_k16`). The flex plumbing (registry entry, script defaults,
summarizer, v2 rerun runner) already existed; local validation was added
first: flex's `torch.compile` path turns out to work on CPU under
torch ≥ 2.12, so the stale "Triton path cannot run on CPU" claim was
corrected and the CPU smoke now exercises all five variants (commit
`9bdd2e6`).

## Finding — first submission was a no-op, second exposed an import bug

1. The first `sbatch` (job `4558286`) finished instantly: the v2 CSVs already
   existed on the cluster from a 2026-11-06 run that had never been pulled
   locally.
2. Inspecting those CSVs showed the 2026-11-06 flex rows had **all** failed
   with `err: No module named 'native_sparse_attention_pytorch'` while the
   four trackastra-model variants succeeded. Cause: a module-level
   `from native_sparse_attention_pytorch import SparseAttention` in
   `src/attention_modules.py`. `TrackastraFlexAttention` lives in the same
   module, so the absent NSA package poisoned flex too, even though flex
   needs nothing from it.
3. Fix (commit `1d7a612`): guard the import with an `_NSA_AVAILABLE` flag and
   raise a loud `RuntimeError` from `NSASparseAttention.__init__` — the same
   pattern the file already used for the conditional flex import (owner rule:
   no silent fallbacks). Verified with a simulated missing package (module
   imports, NSA raises clearly, flex importable), CPU smoke 5/5 `ok`, and the
   grid test suite (27 passed).
4. The failed 2026-11-06 CSVs were archived on the cluster as
   `results/*_failed-nsa-import-20261106.bak` (they also came from a
   git-dirty tree, so the clean rerun improves provenance anyway).

## Result — job 4558334 (H100, commit `47a079f`, ~68 min)

B=1 grid: 105/105 rows `ok` (5 variants × N∈{512…32768} × 3 repeats). B=64
grid (N≤8192): sparse variants + flex 15/15 `ok`; `relative_pos` and
`cached_dist` OOM at `N=8192` (recorded, matching the job-4525463 pattern).
Artifacts pulled locally; summaries regenerated
(`full_model_inference_grid_v2_summary.csv`, 35 rows;
`full_model_inference_grid_b64_v2_summary.csv`, 25 rows).

Headline numbers (timing-only, synthetic data, no accuracy claim):

- **B=1, N=1024:** flex is the best total variant (1.127× vs `relative_pos`;
  forward 1.41×). All variants share the ~430 ms linker/normalize cost, so
  the attention win is heavily diluted in the total.
- **B=1, large N:** under the corrected v2 linker protocol the run is
  ~99.6% linker/normalize at `N=32768` — no variant wins end-to-end
  (gather/mask 0.95×, flex 0.90× — flex additionally pays per-shape
  `torch.compile`). Forward-only, gather stays the large-N winner (7.56×),
  mask 3.60×, flex 1.66×.
- **B=64 flips the picture:** at `N=2048` mask (1.745×) and flex (1.564×)
  deliver real end-to-end wins while gather is 0.902× (batched small-`k`
  gather overhead). At `N=8192` the dense baselines OOM and only the sparse
  variants run (forward: mask 853 ms < gather 1055 ms < flex 1543 ms).

## Decision / caveat

- v2 totals are **not comparable** with the job-`4522664`/`4525463` numbers
  (different linker code path: build_graph hot-loop fix + paper 0.05 edge
  threshold); compare only within v2. The doc record is committed as
  `290e16e`; the NSA fix as `1d7a612`.
- Flex does not replace gather for large-N forward throughput, but it is the
  strongest variant at small N (B=1) and competitive at B=64 mid-N — a
  batch-size-dependent regime split, not a single ranking.

## Changes

- `benchmark_attn/src/attention_modules.py`: guarded NSA import (`1d7a612`).
- `benchmark_attn/tests/test_full_model_inference_grid.py`,
  `scripts/benchmarks/benchmark_full_model_inference_grid.py`,
  `docs/FULL_MODEL_INFERENCE_GRID.md`: CPU smoke includes flex; rerun-v2
  record (`9bdd2e6`, `290e16e`).
- v2 analysis figures regenerated (this entry): `*_v2_all_metrics.png`,
  `*_v2_parts_{time_fractions,forward_time,memory}.png`,
  `*_v2_component_ratios.png` for B=1 and B=64.
- Report + presentation rerendered with the v2 figures (`8fdd6f0`):
  `curated/generate_report.py` sources the v2 summaries, and the five used
  grid figures were copied into `report-shorten/figs/`.

## Gotcha: the figs copy step is manual

`curated/generate_report.py` writes to `curated/figures/` only; the report
includes figures from `report-shorten/figs/`, which is populated by a
**manual copy** of the used PDFs (+ sidecars) after rendering
(`docs/figure_provenance.md` §3). Skipping that copy silently leaves the
report and the deck on stale figures — the first rerender embedded old
four-variant figures under new v2 text until the copy was done and both
PDFs were rebuilt (report: `latexmk -pdf`, deck: `latexmk -lualatex`;
`latexmk -g` alone did not trigger a rebuild, `touch main.tex` did).

## Evidence

- `benchmark_attn/results/full_model_inference_grid_v2{.csv,_env.json,_summary.csv}`
- `benchmark_attn/results/full_model_inference_grid_b64_v2{.csv,_env.json,_summary.csv}`
- Cluster: Slurm job `4558334`, logs
  `benchmark_attn/logs/full_model_inference_grid_v2_4558334.{out,err}`
- Failed-run backup: `results/*_failed-nsa-import-20261106.bak` (cluster)
- SPEC: `docs/agent-state/specs/0068-flex-inference-grid-rerun/SPEC.md`
