#!/usr/bin/env python3
"""Generate the slide-18 line chart: full-model total-time ratio vs N (B=64).

Plots the total-time ratio ``variant / RelativePositionalAttention`` against
the sequence length N for the three non-baseline variants of the B=64
full-model inference grid, as one line per variant. This restores the
line-style ratio presentation of the superseded ``assets/talk_crossover.pdf``
on current data: the old figure plotted the A500-era attention-only campaign
(crossover N~4000, NSA included), which contradicts the current H100 results.

Inputs (read-only):
    benchmark_attn/results/full_model_inference_grid_b64_summary.csv
        (H100 job 4525463, 2026-11-04 memory-cleanup rerun; synthetic inputs,
        seed 42; three repeats per cell; timing only, no accuracy claim)

Outputs (in ``--out-dir``):
    talk_component_ratio_b64.pdf          the figure
    talk_component_ratio_b64.source.txt   provenance note

Run from the repository root:
    python3 benchmark_attn/analysis/generate_talk_component_ratio_b64.py
    python3 benchmark_attn/analysis/generate_talk_component_ratio_b64.py \
        --out-dir presentation/beamer/assets

The chart style mirrors the report figures (Okabe-Ito variant colours,
log2 sequence-length axis, linear decimal-tick ratio axis, dashed 1.0
reference) so it reads as part of the same figure family as the
``full_model_inference_grid_b64_*`` panels.
"""
import argparse
from pathlib import Path

import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[2]
SUMMARY_CSV = (
    REPO_ROOT
    / "benchmark_attn/results/full_model_inference_grid_b64_summary.csv"
)
DEFAULT_OUT_DIR = REPO_ROOT / "presentation" / "beamer" / "assets"
GENERATOR_PATH = "benchmark_attn/analysis/generate_talk_component_ratio_b64.py"

BASELINE_VARIANT = "relative_pos"
#: Okabe-Ito colours, identical to the deck's other B=64 full-model figures
#: (``benchmark_attn/analysis/summarize_full_model_inference_grid.py``,
#: ``PARTS_VARIANT_COLORS``), so slides 14, 15, and 18 share one colour code.
VARIANT_COLORS = {
    "cached_dist": ("CachedDistAttention", "#D55E00"),
    "sparse_mask_k16": ("SparseMask (K=16)", "#56B4E9"),
    "sparse_gather_k16": ("SparseGather (K=16)", "#E69F00"),
}
X_TICKS = [512, 1024, 2048, 4096]


def total_time_ratios(summary: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Compute the per-variant total-time ratio against the baseline.

    Args:
        summary: One row per (variant, N) cell of the B=64 grid; the
            ``total_ms_mean`` column carries the three-repeat mean.

    Returns:
        Mapping from variant name to a frame with columns ``N`` and
        ``ratio``, restricted to sequence lengths where the baseline
        completed (the dense baselines OOM at N=8192, so ratios are
        defined through N=4096 only).
    """
    baseline = summary.loc[summary["variant"] == BASELINE_VARIANT].set_index("N")
    completed_lengths = baseline.index[baseline["n_oom"] == 0]
    ratios: dict[str, pd.DataFrame] = {}
    for variant_name in VARIANT_COLORS:
        variant_rows = summary.loc[summary["variant"] == variant_name].set_index("N")
        shared_lengths = completed_lengths.intersection(variant_rows.index)
        ratios[variant_name] = pd.DataFrame(
            {
                "N": shared_lengths.astype(int),
                "ratio": (
                    variant_rows.loc[shared_lengths, "total_ms_mean"]
                    / baseline.loc[shared_lengths, "total_ms_mean"]
                ).to_numpy(),
            }
        )
    return ratios


def draw_ratio_chart(
    ratios: dict[str, pd.DataFrame], output_pdf: Path
) -> None:
    """Draw the single-panel ratio line chart and write the PDF asset.

    Args:
        ratios: Per-variant ratio frames as produced by
            :func:`total_time_ratios`.
        output_pdf: Destination PDF path.
    """
    _, axis = plt.subplots(figsize=(6.4, 2.9))
    axis.axhline(
        1.0,
        color="#000000",
        lw=1.0,
        linestyle="--",
        zorder=2,
        label="RelativePositionalAttention (1.0)",
    )
    for variant_name, (variant_label, variant_color) in VARIANT_COLORS.items():
        points = ratios[variant_name]
        axis.plot(
            points["N"],
            points["ratio"],
            "o-",
            ms=4,
            lw=1.8,
            color=variant_color,
            zorder=3,
            label=variant_label,
        )
    axis.set_xscale("log", base=2)
    axis.set_xlim(430, 5600)
    axis.set_ylim(0.4, 1.65)
    axis.set_xticks(X_TICKS)
    axis.get_xaxis().set_major_formatter(
        matplotlib.ticker.ScalarFormatter()
    )
    axis.get_xaxis().set_minor_formatter(matplotlib.ticker.NullFormatter())
    axis.set_yticks([0.5, 0.75, 1.0, 1.25, 1.5])
    axis.tick_params(labelsize=7)
    axis.set_xlabel("Sequence length $N$", fontsize=8)
    axis.set_ylabel("Total time ratio", fontsize=8)
    axis.set_title(
        "Total time ratio vs RelativePositionalAttention (B=64, three repeats)",
        fontsize=8.5,
    )
    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)
    axis.grid(axis="y", which="major", color="#cccccc", linewidth=0.5)
    axis.set_axisbelow(True)
    axis.legend(frameon=False, fontsize=7, loc="upper right")
    output_pdf.parent.mkdir(parents=True, exist_ok=True)
    axis.figure.tight_layout()
    axis.figure.savefig(output_pdf)
    plt.close(axis.figure)


def write_source_note(output_source: Path) -> None:
    """Write the provenance note next to the generated PDF asset."""
    output_source.write_text(
        "talk_component_ratio_b64.pdf\n"
        f"Generated by {GENERATOR_PATH} from\n"
        f"{SUMMARY_CSV} (H100 job 4525463, 2026-11-04 memory-cleanup rerun;\n"
        "synthetic inputs, seed 42; three repeats per cell; timing only, no\n"
        "accuracy claim). Total-time ratio variant / relative_pos; ratios are\n"
        "defined through N=4096 because the dense baselines OOM at N=8192.\n"
    )


def main() -> None:
    """Generate the PDF asset and its provenance note."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=DEFAULT_OUT_DIR,
        help="Directory receiving the PDF and provenance note "
             "(default: presentation/beamer/assets).",
    )
    arguments = parser.parse_args()
    output_pdf = arguments.out_dir / "talk_component_ratio_b64.pdf"
    output_source = output_pdf.with_suffix(".source.txt")

    summary = pd.read_csv(SUMMARY_CSV)
    draw_ratio_chart(total_time_ratios(summary), output_pdf)
    write_source_note(output_source)
    print(f"wrote {output_pdf}")


if __name__ == "__main__":
    main()
