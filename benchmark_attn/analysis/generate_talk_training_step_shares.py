#!/usr/bin/env python3
"""Generate the slide-18 training-step share bar with the "Other" resolved.

Owner critique 4 of ``rework_pres_13_11.md`` (SPEC 0072): the former bar
carried attention 10.05%, normalization chain 38.7%, and an unexplained
"other" (51.2%). This generator resolves "other" into a non-overlapping
partition of the production training-step wall clock, using only values
recorded in ``results/epoch_profile/trace_aggregation.json`` (SPEC 0041
profile leg, SPEC 0042 re-derivation) and its named production step wall.

Partition of the 194.5 ms production step wall (all values from
``trace_aggregation.json``):

    normalization chain  75.2 ms -> 38.7%  (identity-ablation delta,
                         job 4425243 vs 4425288; includes the chain's own
                         3.6 ms of correlated GPU kernels)
    attention kernels    22.7 ms -> 11.7%  (``attention_flash_sdpa`` kernel
                         family; the attention-module span attribution is
                         10.05% and stays the basis of the Amdahl bound
                         s ~= 0.098)
    other GPU kernels    67.5 ms -> 34.7%  (93.8 ms total busy incl. memcpy,
                         minus the attention family, minus the chain's
                         correlated kernels)
    host-side remainder  29.1 ms -> 15.0%  (optimizer, dispatch, Python)

The kernel-family detail (elementwise 34.5 ms, scatter/gather/index 11.2 ms,
reduction 9.5 ms, GEMM 4.4 ms, other 8.9 ms, memcpy 2.6 ms) is written to the
``.meta.json`` sidecar as shares of the same 194.5 ms wall so the slide
footnote can quote it; the family sums include the chain's kernels, which the
bar attributes to the chain segment.

Usage (from the repository root)::

    python3 benchmark_attn/analysis/generate_talk_training_step_shares.py
    python3 benchmark_attn/analysis/generate_talk_training_step_shares.py \
        --out-dir presentation/beamer/assets

Writes ``talk_training_step_shares.pdf`` and a ``.meta.json`` sidecar into
``--out-dir`` (default: ``presentation/beamer/assets``).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
DEFAULT_OUT_DIR = REPO / "presentation" / "beamer" / "assets"

#: Production step wall (ms), c76 normal ablation leg per trace_aggregation.json.
STEP_WALL_MS = 194.5

#: Recorded values (ms per step) from results/epoch_profile/trace_aggregation.json.
CHAIN_MS = 75.2
ATTENTION_KERNELS_MS = 22.7
TOTAL_BUSY_INCL_MEMCPY_MS = 93.8
CHAIN_CORRELATED_KERNELS_MS = 3.6

#: Kernel families (ms per step), recorded; quoted in the slide footnote.
FAMILIES_MS = (
    ("elementwise", 34.5),
    ("attention (flash/SDPA)", 22.7),
    ("scatter/gather/index", 11.2),
    ("reduction", 9.5),
    ("GEMM", 4.4),
    ("other kernels", 8.9),
    ("memcpy", 2.6),
)

#: Non-overlapping bar segments: (label, share, color). Blue/green reuse the
#: component colours of ``plot_real_sequence_pipeline.py`` (slide 17);
#: orange is the deck's talkorange; gray is the former "other".
SEGMENTS = (
    ("normalization chain", CHAIN_MS / STEP_WALL_MS, "#2ca02c"),
    ("attention kernels", ATTENTION_KERNELS_MS / STEP_WALL_MS, "#1f77b4"),
    ("other GPU kernels", (TOTAL_BUSY_INCL_MEMCPY_MS - ATTENTION_KERNELS_MS - CHAIN_CORRELATED_KERNELS_MS) / STEP_WALL_MS, "#7f7f7f"),
    ("host-side (optimizer, dispatch)", (STEP_WALL_MS - CHAIN_MS - ATTENTION_KERNELS_MS - (TOTAL_BUSY_INCL_MEMCPY_MS - ATTENTION_KERNELS_MS - CHAIN_CORRELATED_KERNELS_MS)) / STEP_WALL_MS, "#D97706"),
)


def plot_stage_shares(
    stages: tuple[tuple[str, float, str], ...], out_prefix: Path
) -> None:
    """Draw the one-row stacked share bar exactly like slide 17's figure.

    Args:
        stages: ``(label, share, color)`` tuples whose shares sum to 1.
        out_prefix: Output path; ``.pdf`` and ``.meta.json`` are written.
    """
    fig, ax = plt.subplots(figsize=(8.6, 1.15), layout="constrained")
    left = 0.0
    for label, share, color in stages:
        ax.barh(
            [0],
            [share],
            left=left,
            color=color,
            edgecolor="white",
            linewidth=0.6,
            height=0.55,
            label=label,
        )
        if share >= 0.035:
            ax.text(
                left + share / 2,
                0,
                f"{share * 100:.1f}%",
                ha="center",
                va="center",
                color="white",
                fontsize=9.5,
                fontweight="bold",
            )
        left += share

    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(-0.55, 0.55)
    ax.set_yticks([])
    ax.set_xticks([])
    ax.grid(False)
    for spine in ("top", "right", "left"):
        ax.spines[spine].set_visible(False)
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.32),
        ncol=4,
        frameon=False,
        fontsize=8.5,
        handlelength=1.2,
        columnspacing=1.0,
    )

    out_prefix.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_prefix.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)

    meta = {
        "figure": out_prefix.name,
        "sources": [
            "results/epoch_profile/trace_aggregation.json (SPEC 0041 profile leg, SPEC 0042 re-derivation)",
            "report-shorten/evaluation.tex (sec:eval_amdahl)",
        ],
        "step_wall_ms": STEP_WALL_MS,
        "segments_ms": {
            "normalization_chain": CHAIN_MS,
            "attention_kernels": ATTENTION_KERNELS_MS,
            "other_gpu_kernels": TOTAL_BUSY_INCL_MEMCPY_MS - ATTENTION_KERNELS_MS - CHAIN_CORRELATED_KERNELS_MS,
            "host_side_remainder": STEP_WALL_MS - CHAIN_MS - ATTENTION_KERNELS_MS - (TOTAL_BUSY_INCL_MEMCPY_MS - ATTENTION_KERNELS_MS - CHAIN_CORRELATED_KERNELS_MS),
        },
        "derivation": (
            "non-overlapping partition of the 194.5 ms production step wall: "
            "chain = identity-ablation delta incl. its 3.6 ms correlated kernels; "
            "attention = attention_flash_sdpa kernel family (22.7 ms; the "
            "attention-module span attribution 10.05% remains the Amdahl basis, "
            "s ~= 0.098); other GPU kernels = total busy incl. memcpy 93.8 ms "
            "minus attention family minus chain kernels; host-side = remainder"
        ),
        "kernel_family_shares_of_step_wall_pct": {
            name: round(value / STEP_WALL_MS * 100.0, 1)
            for name, value in FAMILIES_MS
        },
        "note": (
            "family sums include the chain's kernels, which the bar attributes "
            "to the chain segment; generator reuses the drawing code of "
            "benchmark_attn/analysis/plot_real_sequence_pipeline.py (slide 17) "
            "with training-step data; no accuracy claim"
        ),
    }
    out_prefix.with_suffix(".meta.json").write_text(json.dumps(meta, indent=2))


def main() -> int:
    """Generate the slide-18 share bar and its meta sidecar."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=DEFAULT_OUT_DIR,
        help="Directory receiving the PDF and meta sidecar "
             "(default: presentation/beamer/assets).",
    )
    arguments = parser.parse_args()
    out_prefix = arguments.out_dir / "talk_training_step_shares"
    plot_stage_shares(SEGMENTS, out_prefix)
    print(f"wrote {out_prefix.with_suffix('.pdf')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
