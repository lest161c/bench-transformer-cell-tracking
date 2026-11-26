# TALK SCRIPT: full spoken presentation (SPEC 0070, 23-frame deck)

**Purpose:** Complete speaker script for the current 23-frame main deck
(SPEC 0069 state, including the 17:00 v2-rerun merge). Everything meant to
be said is written out; slide headers are navigation for the speaker and are
NOT spoken.

**Contract:** Frame order, titles, and seconds follow `TALK_TIMING.md`
(23 frames, 1,650 s of block budget; the text is 3,308 words ≈ 23.0 min of
speech at 2.4 words/s, so the rendered audio is expected near 25 min at
scale 1.0 including announcements and gaps). Per the renderer docstring,
measure the natural duration at 1.0 first, then rescale (0.8 to 1.2;
recommended ≈ 1.10) so the talk lands at ≈ 27.5 minutes, inside the
30-minute slot with buffer. The renderer announces each slide ("Slide N.
Title.") so the audio can be followed against the deck; these announcements
are not written in the blocks.

**Sources:** every number is from the slide or from
`report-shorten/evaluation.tex` and `report-shorten/appendix.tex`; v2-rerun
numbers (FlexAttention and SparseGather memory at N equals 8192, the B equals
1 linker share) match the deck's 17:00 integration.

**TTS:** the spoken audio is `presentation/beamer/talk_script.mp3`. The
renderer is `scripts/render_talk_audio.py` (docstring documents the one-time
environment: IMS-Toucan clone + uv venv with its requirements). The
environment is currently MISSING (the /tmp clone and venv are gone); to
rebuild and render:

    git clone https://github.com/DigitalPhonetics/IMS-Toucan /tmp/IMS-Toucan
    uv venv /tmp/tts-venv -p 3.10
    # project deps: repo requirements minus gradio, wandb, pyqt5, pyqtgraph,
    # pynput, PyAutoGUI, datasets; plus "pip" and "setuptools<81"; uv sync
    cd /tmp/IMS-Toucan
    IMS_TOUCAN_REPO=/tmp/IMS-Toucan /tmp/tts-venv/bin/python \
        "$REPO"/scripts/render_talk_audio.py "$REPO"/presentation/beamer/TALK_SCRIPT.md \
        /tmp/talk.wav 1.0
    ffmpeg -i /tmp/talk.wav -codec:a libmp3lame -b:a 96k \
        "$REPO"/presentation/beamer/talk_script.mp3

Measure the natural duration at 1.0 first, then rescale (0.8 to 1.2) so the
talk lands inside its window; the script text is drafted slightly under
budget for that knob.

---

## Slide 1 (20 s) — Title: efficient sparse attention and learned features for transformer-based cell tracking

Speaker:

Good morning. I am Leonard Starke, and this is my research assignment, done
in the Trackastra lab: efficient sparse attention and learned features for
transformer-based cell tracking. In the next thirty minutes I will go
through what the semester's measurements changed, and what I recommend for
Trackastra.

## Slide 2 (45 s) — Agenda

Speaker:

The talk has two parts and a close, and it hangs on two scaling questions.
Trackastra scores every pair of detections in its temporal window, so cost
and memory grow with the square of the cells per frame; and every token
carries only shallow shape statistics, so the features are untested
headroom. Part one is attention at scale: four comparisons, isolated
kernels, the full model at production batch, real sequences, and training.
Part two asks what carries the association signal: the feature probe, the
warp pretext, and the frozen injection. The close maps the answers back to
the proposal's questions, lists what I would do next, and states what the
results do not license. The backup slides carry the full tables for the
discussion, and every number in the talk is in the written report.

## Slide 3 (10 s) — Part I: sparse attention at scale

Speaker:

Part one, sparse attention at scale. Four comparisons, four answers:
isolated kernels, the full model at B equals 64, real sequences, and
training.

## Slide 4 (105 s) — Isolated kernels: the fastest kernel flips with N

Speaker:

First comparison: isolated attention kernels. Seven configurations on one
H100, torch 2.14, head dimension 64, fp16, sequence lengths from 128 to
32768, at B equals 64, the production batch. Kernel names were verified per
row, not trusted from labels. In inference mode, DenseFlash, the unmasked
flash path, is the speed leader up to N equals 16384. At 32768 SparseGather
overtakes it, 266.8 milliseconds against 319.6, because SparseGather runs
SDPA on N times K gathered subproblems instead of an N by N matrix.
SparseMask is the fastest mask-capable variant below that. For context, at B
equals 1 every practical configuration sits between 0.15 and 0.32
milliseconds per forward, launch-bound, which is exactly why the production
batch matters. Three outside candidates were benchmarked and rejected:
Native Sparse Attention is 11.7 times slower than the dense baseline at
small N; the MiniMax block-sparse kernel sits off the frontier at every N;
and token reordering, an explicit proposal task, changes time by 0.992 to
1.023 times and was discarded. One mode caveat: in training-forward mode
SparseGather runs out of memory at 32768, because autograd keeps the
gathered key and value tensors, so its large-N advantage is an inference-mode
property. These are per-layer kernel measurements; the full model comes in
two slides.

## Slide 5 (75 s) — At high N, memory is the cliff, not time

Speaker:

Second comparison: memory, in the same isolated setting. Time alone hides
the deployment cliff. At B equals 64, CachedDistAttention, the dense masked
baseline, measures 36.3 gigabytes at N equals 4096 and runs out of memory at
8192, consistent with the quadratic projection of about 145 gigabytes; one
batch-by-head fp16 mask plane alone is already 68.7 gigabytes. SparseMask
reaches 8192 at 67.1 gigabytes and runs out at 16384. SparseGather is
linear, 50.9 gigabytes at 32768, but its training-forward run still runs out
of memory there. DenseFlash and FlexAttention fit at 6.4 gigabytes, with
FlexAttention's one-time compile setup transiently peaking at 16.4.
Remember that at B equals 64 every masked working set grows by the batch
factor, which is why the production batch is the regime to measure. The
curves simply end where the measurements ended, so the out-of-memory points
are written into the figure. At high N, memory, not time, decides the
architecture.

## Slide 6 (90 s) — The mask cost is caller-side; caching does not remove it

Speaker:

Where does the dense mask cost live? A decomposition separates the kernel
from the caller. The number to remember is 4.41 milliseconds to construct
the additive mask at N equals 8192, which is fourteen times the kernel call
it feeds. Carrying an already-built float mask adds a factor of 2.1 over the
unmasked call, and a boolean mask materialized into a float bias costs 1.97
milliseconds and 1032 megabytes at the same shape. From N equals 4096
upward, mask construction alone is 92 to 95 per cent of the
masked-versus-unmasked difference, so the cost is caller-side, not the
kernel. One word on the figure's two arms: caching the distance matrix
makes the build about four times cheaper below N equals 1024, but from
2048 the quadratic mask build dominates and the two regimes converge, so
caching does not remove the cost where it matters; per epoch it is worth
only about two to four per cent. This also corrects the proposal's premise,
and I want to be precise
about it. Masked FlashAttention 2 does refuse an additive mask, but masked
SDPA does reach a fused cuDNN kernel, which NVIDIA documents as a
flash-class operation with mask support. The dispatch fact stands; what the
fused label does not buy is flash memory, because the dense additive mask
keeps the working set quadratic. The kernel is proprietary, so the evidence
stays black-box: forced-backend arms, per-row kernel names, and measured
memory scaling. The vendor documentation and the memory points are in the
backup.

## Slide 7 (90 s) — Removing the cutoff is worse in twelve of twelve fold-seed cells

Speaker:

Next question: is the cutoff accuracy-neutral? To our knowledge this is the
first ablation of Trackastra's spatial cutoff, which the paper fixes at 256
pixels and never varies. The design is six-fold leave-one-condition-out
cross-validation on vanvliet, DenseFlash, cutoff removed, against
CachedDistAttention, cutoff retained, 500 epochs, seeds 42 and 43. The
result is one-signed: DenseFlash is worse on the held-out condition in
twelve of twelve fold-seed comparisons, for AOGM and for TRA. The pooled
paired penalty is plus 47.5 AOGM errors out of 191.3, with a 95 per cent
confidence interval from plus 32.1 to plus 62.0, and a TRA difference of
minus 0.0022. Two honesty notes. First, the effect is small relative to the
across-condition spread, whose standard deviation is about 240, and recA,
the hardest condition, dominates the absolute numbers, which is why only the
paired difference is interpreted. Second, this is a two-seed bound: the
comparisons share training data, so we claim direction, not significance. I
keep the cutoff.

## Slide 8 (70 s) — The cutoff buys link quality and track continuity, not divisions

Speaker:

What does the cutoff actually buy? The paired decomposition attributes the
plus 47.5 to plus 32.0 association errors, AOGM-A, and plus 15.5 detection
errors, AOGM-D, exclusively dropped detections, while the missed-division
count is unchanged in every fold-seed cell. So the cutoff buys link quality
and track continuity, not division handling. How restrictive is it? At the
default 256 pixels, a cell is cut off from 42.7 per cent of its frame-mates
on average, pair-weighted, with a median of 23.2 per cent. The cutoff is
therefore not vacuous, and in 13.6 per cent of frames every same-frame
candidate lies beyond the cutoff. The mechanism makes sense: soft attention
is relative mixing, so suppressing distant frame-mates without a mask
requires learned logit gaps whose calibration depends on condition
statistics, while the mask transfers by construction. The per-frame
distribution is in the backup.

## Slide 9 (80 s) — K sixteen is the safe default; K eight fails held-out

Speaker:

If the cutoff stays, how many neighbours does the sparse variant need? We
trained the full Trackastra model at K from 2 to 64, three seeds, five
training conditions, trp L held out. In-sample, K equals 16 matches the
dense baseline: 201.8 against 200.8 AOGM, TRA within six times ten to the
minus five. K equals 8 also matches in-sample, but fails the held-out
condition, 73.0 AOGM against 43.3 for dense. K equals 16 sits at 51.0
held-out and K equals 32 at 43.9, so sixteen is the smallest safe neighbour
count, and thirty-two is the accuracy-first alternative. Cross-dataset, the
sparse configurations transfer cleanly: on the twelve held-out DeepCell test
videos, every measured sparse K matches dense within seed variance. For the
deployment decision this means the neighbour budget, not the architecture,
is the accuracy knob at vanvliet scale. The sweep comes with a stratified
cluster-bootstrap interval in the backup.

## Slide 10 (90 s) — Full model: at B 64, SparseMask is two times faster at N 4096

Speaker:

Fourth comparison: the full model at production batch. The whole Trackastra
chain, embedding, encoder, decoder, association head, output normalization,
with the four attention variants swapped in, B equals 64, linker skipped,
synthetic uniform layout, three repeats. One caveat up front: this is timing
only, because the checkpoint was trained at roughly 50 to 200 cells per
window, so no accuracy claim is made at high N. At N equals 4096, attention
is 94 per cent of the dense forward, so the kernel ranking carries over.
SparseMask is 2.019 times faster on the total and 3.082 times on the forward
against the dense baseline; SparseGather reaches 1.356 and 1.523. SparseMask
is the fastest mask-capable configuration at every measured B equals 64
sequence length. Two structural notes: SparseMask spends 51.4 per cent of
its total in output normalization, the same host-side chain we will meet in
training, and the dense baselines run out of memory at 8192, which is the
next slide. The component shares are tabulated in the written report.

## Slide 11 (60 s) — At N 8192, memory decides: dense runs out, sparse fits

Speaker:

At N equals 8192, memory decides. Both dense variants run out of memory in
all three repeats. SparseMask completes in 1885 milliseconds with 85,638
megabytes reserved; SparseGather needs 2118.8 milliseconds. The v2 rerun
with FlexAttention included puts FlexAttention at 50,054 megabytes and
SparseGather at 56,966, job 4558334. So above the crossover, the sparse
variants are not just faster, they are the only ones that fit, which is why
the large-N recommendation is inference-driven. Peak reserved is the caching
allocator's total, including model weights, and the dense projection at
32768 was 2.25 terabytes. The grid detail is backup B 14.

## Slide 12 (85 s) — Real sequences: prediction dominates; linker fourteen per cent

Speaker:

How much of this matters end to end? We ran Trackastra's actual inference
path over real vanvliet sequence prefixes totalling 32,768 detections:
thirteen sequences, 666 frames, about 49 cells per frame, with the default
dense attention, RelativePositionalAttention, and the greedy linker
included in the measurement. Compute time is 22
seconds, 29.1 including input and output. Prediction takes 60.8 per cent,
feature extraction 18.8, build graph 12.0, normalization 6.3, and the greedy
linker 1.8, so the linker share is 13.8 per cent of compute, and throughput
is about 1500 detections per second. The contrast is the insight: the
synthetic B equals 1 stress test, a fixed ten-frame grid at 32768 cells per
frame, put the linker at 99 per cent of the total in the v2 rerun, because
the synthetic layout starves the GPU stages. Real per-frame density reverses
the attribution: prediction and features dominate, the linker is small. One
protocol note: the real-sequence pipeline stays single-variant, so this
aggregate is the dense baseline path. So when you profile Trackastra,
profile on real prefixes, not on synthetic grids. The stress-test detail is
backup B 15.

## Slide 13 (105 s) — Training: attention is not the bottleneck at vanvliet scale

Speaker:

Last comparison: training. An instrumented production loop on five exclusive
H100 nodes puts the batch phase at 97.7 per cent of the epoch, the
dataloader at 0.5, validation at 1.1. GPU kernels occupy about 48 per cent
of the step wall. The attention modules are 10.05 per cent of the step, so
the Amdahl share s is about 0.098. With the deployable SparseMask kernel
speedup k of about 2.3 at B equals 64 and N equals 512, the end-to-end
prediction is 1.06; the B=1 reference gives a lower 1.024 but is not the
production regime. DenseFlash's earlier k of 1.75 is not the deployable input
because DenseFlash drops the cutoff. The
measured per-epoch difference between dense and DenseFlash is 2.9 per cent,
inside the roughly six per cent three-seed spread, and per-epoch time is flat
across K: 198 to 205 seconds for the sparse configurations, 212 to 216 for
dense. So attention is not the
training bottleneck at vanvliet scale. Where is the bottleneck? The
block-wise normalization chain: 38.7 per cent of the step, 75 of 194
milliseconds. Its cost is host-side: a per-element Python loop forces 240
device synchronizations per step, while its GPU kernels are only 1.6 to 2.1
per cent of the step wall. In forward-only inference the same modules hold
about 60 per cent of GPU kernel time, of which the attention kernel itself
is 2.4 per cent. Attention-side work is first-order for inference and
marginal for training; the synchronization-free normalization is the
training-side target.

## Slide 14 (90 s) — Recommend by regime, not by kernel benchmark

Speaker:

Four comparisons, four answers, and no global winner, so the recommendation
is by regime, constrained by four functional requirements: spatial locality
within the cutoff, cell counts at vanvliet scale, bidirectional attention in
the encoder-decoder, and fp16 flash-class kernel compatibility. Training at
vanvliet scale: keep the cutoff, it is
accuracy-bearing; set K to 16, it is accuracy-neutral; do not optimize
attention, it is ten per cent of the step; target the normalization chain
instead. Inference at B equals 64: SparseMask through N equals 8192, where
it fits and the dense variants do not; SparseGather beyond, if the memory
budget allows, since it is the faster but heavier option at 32768; and
FlexAttention is the memory-safe mask-capable default. Real sequences:
measure on real prefixes before optimizing anything, because the linker
share that dominates synthetic grids is 13.8 per cent on real data. And the
diagonal check: DenseFlash is the fastest configuration in isolation and in
training, but the cutoff ablation prices it at plus 47.5 AOGM, so its speed
advantage carries a measured accuracy cost. That is Part one.

## Slide 15 (10 s) — Part II: what carries association signal?

Speaker:

Part two: what carries the association signal? Feature ablations first,
then the warp pretext, then the frozen injection.

## Slide 16 (100 s) — Probe: handcrafted features lead frame cross-validation; ScaledCNN leads leave-one-condition-out

Speaker:

Which information is available to the association machinery, independently
of end-to-end training? The probe: for each anchor cell in frame t, the
candidates are the eight nearest cells in frame t plus one by centroid
distance. Coordinates only, so no feature can select its own shortlist, and
the eight candidates cover 99.3 per cent of the true matches. A shared
two-layer MLP scores each pair, softmax over the eight, three probe seeds,
evaluated with frame cross-validation and leave-one-condition-out. Results.
In-distribution, handcrafted geometry leads: Regionprops 13-dimensional at
0.8694 top-1, Hu moments at 0.8679. Under the condition shift, the frozen
ScaledCNN trained with the DynaCLR recipe transfers best, 0.8259, ahead of
Regionprops 13D at 0.8183. The baseline to beat is the nearest-centroid
rule, no features at all, at 0.811, so the learned margin under shift is
0.015. The large frozen foundation models do not help: SAM 2.1 at 0.7256,
DINO v two at 0.6433, and the earlier NT-Xent encoder at 0.5634, below the
geometry rule. A linear control stays near chance for every feature, so the
signal needs the pairwise scorer. The reading: explicit position and coarse
geometry carry the within-experiment association signal; feature
dimensionality does not. One condition deserves its own sentence: recA is
the hardest shift for every feature, where the ScaledCNN still reaches
0.594 while the other rows span 0.264 to 0.635.

## Slide 17 (80 s) — Can augmented pairs pretrain the association head?

Speaker:

Second question, the proposal's data-efficiency idea: can a warp manufacture
association labels without annotations? Take a single segmented frame,
apply a random warp T, and the synthetic next frame carries the
ground-truth association for free: cell i maps to T of i. The distinction
that matters is the supervision source, not the warp type. Trackastra's
augmentations already include affine and temporal warps, but they perturb
windows whose links come from real tracking labels. Here the warp is the
supervision source, so no tracking annotations are required, which targets
datasets that only have segmentations. Identity is the label, modulo the
dropped and occluded cells that the dropout part of the warp simulates;
photometric distortions were left aside because the tokens carry no image
content. The pilot protocol was low-label on
purpose: pretrain on unlabeled frames of the held-out condition trp L,
fine-tune on five labeled pairs, against a random initialization and a
compute-matched control, with the success rule fixed before the run.

## Slide 18 (100 s) — All arms at 0.5; the fix already learns

Speaker:

The rule was not met: all three arms sit at exactly 0.5 validation balanced
accuracy. Before accepting a null we audited it. The pretext loss is 0.161,
which is the entropy floor of a non-discriminative all-negative predictor at
the pool's positive rate: with about one positive per row of the N by N
matrix, the all-negative solution is a stationary point of the BCE
objective. The input audit is clean: pretraining targets match the true
survivor correspondence and the second view is correctly warped, so it is
not an implementation artifact. Escape from that basin is chance, not a
property of the pool: the identical script escaped once on another
condition's pool, final loss about 0.10 against a 0.188 floor, and collapsed
on it in reruns with the same seed. The fix removes the degenerate optimum
by construction: a per-anchor reformulation, row-wise cross-entropy with one
positive per row, learns on both pools within 100 steps, with true-identity
argmax at 1.0. So the tested objective failed, not the augmentation family.
The pretext is deprioritized, not disproven, and the corrected objective at
full scale under the low-label protocol is the open next step.

## Slide 19 (95 s) — Injection: competitive with SAM two, not state of the art

Speaker:

What was actually delivered instead is a frozen feature encoder inside the
tracker, under Achard's reference protocol. A projection head, a linear
layer and a LayerNorm, embeds the features, and they are concatenated with
the positional encodings and the shallow regionprops during token
construction; the association head is trained on annotations, the encoder
stays frozen, and end-to-end fine-tuning is left open. The encoder is a
ScaledCNN with 1.47 million parameters, 128-dimensional, trained with the
DynaCLR contrastive recipe on tracking-derived pairs; the frozen SAM 2.1
checkpoint has 80.8 million. On the Bacteria benchmark our encoder reaches
8.81 AOGM against SAM 2.1's 7.00, both far ahead of the shallow-feature
baseline at 49.58: competitive, not state of the art. On the held-out
DeepCell test split, with the reference's 91/27 head split, we are at 19.35
against SAM 2.1's 19.93, which is parity, not a win, and behind Original
Trackastra's greedy 11.9, though that row uses ground-truth detections; our
remaining gap is the detection term. The controls say the features are
consumed but weakly favoured: shuffling them worsens AOGM only from 8.81 to
9.75, while zeroing them breaks the model at 150.6.

## Slide 20 (105 s) — The proposal's questions, answered by measurement

Speaker:

Closing the loop with the proposal's questions. First, gather-based sparse
attention over the cutoff graph, and token reordering. Answer: it is a
regime decision. 2.02 times at B equals 64 and N equals 4096, and it fits N
equals 8192 where the dense variants do not; K equals 16 is accuracy-neutral;
reordering is nil. The measurements: the full-model grid, flat epoch times
across K, and the cutoff ablation pricing DenseFlash at plus 47.5. Second,
SSL association labels from geometric distortion. Answer: the tested
objective collapses to an all-negative optimum, and the per-anchor
reformulation learns within 100 steps; the evidence is the three arms at
0.5 and the loss at the entropy floor. Third, which distortion families are
most transferable? Not swept: one encoder, one crop protocol; that is open
work. Fourth, does SSL help more in the low-label regime? Not answered,
because the pre-registered rule failed before any low-label comparison could
run. Fifth, the optional feature ablation, which became a central result:
position and coarse geometry carry the signal, learned features add 0.015,
and the 1.47-million-parameter frozen encoder is competitive with an
80-million-parameter foundation model. The measurements: the probe at 0.826
against 0.811, and injection parity on held-out DeepCell.

## Slide 21 (65 s) — What I would do next

Speaker:

What I would do next, ordered by expected value. One, the corrected SSL
objective at full scale under the low-label protocol; it is a small change
with a large scope effect. Two, the distortion-family sweep, which is a
proposal sub-question still open. Three, separate the decay prior from the
cutoff mask in a clean ablation. Four, cheap hyperparameter optimization
beyond the fixed baseline configuration. Five, encoder variants: the
end-to-end unfrozen path and different frozen encoder configurations. Six,
the linker ablation, separating association-head quality from linker effect,
greedy against ILP. Seven, the large-N accuracy study: whether the cutoff
and K equals 16 hold at thousands of cells per frame, on a dataset that
exists; it was out of scope for this semester. The first two stay on the SSL
thread; the rest remove attribution bounds.

## Slide 22 (65 s) — What these results do not license

Speaker:

And what these results do not license. No large-N accuracy claim: the
full-model grid is timing-only on synthetic data, and the checkpoint was
trained at 50 to 200 cells per window. No state-of-the-art claim: Bacteria
8.81 against SAM 2.1's 7.00, and held-out DeepCell 19.35 against Original
Trackastra's 11.9, which is greedy with ground-truth detections. No
association-head pretraining: what shipped is a frozen encoder, and the warp
pretext is deprioritized, not disproven. No low-label gain: all arms at 0.5,
the rule was not met. And no significance test: the cutoff ablation rests on
two seeds whose fold-seed cells share data. One encoder and one crop
protocol were tested; the distortion families were not swept, and the crop
semantics remain uncontrolled: our injected features use a single 64 by 64
centroid crop rather than the reference's mask-averaged grid.

## Slide 23 (15 s) — Thank you

Speaker:

Thank you. The written report has every number, and the backup slides carry
the full tables, the kernel evidence, and the stress tests. I am happy to
take questions.
