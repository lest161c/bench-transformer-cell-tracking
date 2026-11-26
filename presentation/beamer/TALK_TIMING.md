# TALK_TIMING: SPEC 0070

Speaker timing for the current 23-frame main deck. Seconds follow the
`Speaker:` block budgets in `TALK_SCRIPT.md`; the renderer announces each
slide ("Slide N. Title.", about 4 to 6 s each) and inserts 0.7 s gaps, so
the rendered audio is expected near 29 minutes at scale 1.0. Measure the
natural duration first, then rescale (0.8 to 1.2, docstring workflow) so the
total lands inside the 30-minute slot with at least one minute of buffer.
B1-B17 and the reference page are untimed Q&A material.

Note: the 2026-11-09 closure of the talk-script pass is REOPENED by owner
directive (SPEC 0070); this file and `TALK_SCRIPT.md` now match the
23-frame deck.

## Main deck

| # | Frame title | Seconds | Cumulative |
|---:|---|---:|---|
| 1 | Title | 20 | 0:20 |
| 2 | Agenda | 45 | 1:05 |
| 3 | Part I: Sparse attention at scale | 10 | 1:15 |
| 4 | Isolated kernels: the fastest kernel flips with N | 105 | 3:00 |
| 5 | At high N, memory is the cliff, not time | 75 | 4:15 |
| 6 | The mask cost is caller-side; caching does not remove it | 95 | 5:50 |
| 7 | Removing the cutoff is worse in 12/12 fold-seed cells | 90 | 7:20 |
| 8 | The cutoff buys link quality and track continuity, not divisions | 70 | 8:30 |
| 9 | K=16 is the safe default; K=8 fails held-out | 80 | 9:50 |
| 10 | Full model: at B=64, SparseMask is 2x faster at N=4096 | 90 | 11:20 |
| 11 | At N=8192, memory decides: dense runs out, sparse fits | 60 | 12:20 |
| 12 | Real sequences: prediction dominates; linker 14% | 85 | 13:45 |
| 13 | Training: attention is not the bottleneck | 105 | 15:30 |
| 14 | Recommend by regime, not by kernel benchmark | 90 | 17:00 |
| 15 | Part II: What carries association signal? | 10 | 17:10 |
| 16 | Probe: handcrafted lead frame-CV; ScaledCNN leads LOCO | 100 | 18:50 |
| 17 | Can augmented pairs pretrain the association head? | 80 | 20:10 |
| 18 | All arms at 0.500; the fix already learns | 100 | 21:50 |
| 19 | Injection: competitive with SAM2.1, not state of the art | 95 | 23:25 |
| 20 | The proposal's questions, answered by measurement | 105 | 25:10 |
| 21 | What I would do next | 65 | 26:15 |
| 22 | What these results do not license | 65 | 27:20 |
| 23 | Thank you | 15 | 27:35 |

**Blocks total: 27:35 (1,655 s).** Section totals: opening 1:15; Part I
15:45; Part II 6:15; synthesis + close 4:20.

## Speaker process cues

Sentences that carry the process, not the result; the slide already shows
the number.

- **Frame 4:** "Kernel names were verified per row, not trusted from
  labels" and "at B equals 1 every configuration is launch-bound, which is
  why the production batch matters."
- **Frame 6:** "The cost is caller-side: 4.41 ms to construct the mask,
  14x the kernel call, plus 1032 MB when a bool mask is materialized."
- **Frame 7:** "A two-seed bound, not a significance claim: the 12
  fold-seed cells share training data."
- **Frame 9:** "K=8 covers the in-sample receptive field but not the
  held-out one; 16 is the smallest safe count."
- **Frame 10:** "Timing only: the checkpoint was trained at 50 to 200
  cells per window, so no accuracy claim at high N."
- **Frame 12:** "The synthetic B=1 grid starves the GPU stages; real
  per-frame density reverses the attribution."
- **Frame 13:** "The Amdahl trap: a 1.75x kernel speedup predicts 1.044
  end-to-end because attention is 10 per cent; the norm chain is 38.7 per
  cent and host-side, 240 synchronizations per step."
- **Frame 16:** "Coordinates pick the candidates, features rank them; the
  learned margin over the nearest-centroid rule is 0.015."
- **Frame 18:** "We ruled out a bug before accepting the null: loss at the
  entropy floor, targets match the true correspondence, escape is chance."
- **Frame 19:** "The honest comparator is Original Trackastra at 11.9,
  greedy with GT detections; our remaining DeepCell gap is detection."
- **Frame 22:** "This is the boundary: no large-N accuracy, no SOTA, no
  association-head pretraining, no low-label gain, no significance test."

## Backup slides (untimed)

| # | Frame title | Timing |
|---|---|---|
| B1 | Full speed detail | Q&A |
| B2 | Full mask decomposition | Q&A |
| B3 | Cutoff occupancy | Q&A |
| B4 | Kernel verification and equivalence | Q&A |
| B5 | K-sweep and K=16 | Q&A |
| B6 | Probe table | Q&A |
| B7 | Injection table | Q&A |
| B8 | Pretext and coordinate solvability | Q&A |
| B9 | Amdahl and complexity | Q&A |
| B10 | Feature-use and cosine controls | Q&A |
| B11 | NVIDIA docs: cuDNN SDPA with masks | Q&A |
| B12 | Black-box memory scaling | Q&A |
| B14 | Full-model inference detail, B=64 | Q&A |
| B15 | Synthetic B=1 stress test (v2 rerun) | Q&A |
| B16 | Discarded candidates | Q&A |
| B17 | Distance-cache effect (appendix) | Q&A |
| — | References | Q&A |

Backups sit after frame 23 and are not counted in the totals.
