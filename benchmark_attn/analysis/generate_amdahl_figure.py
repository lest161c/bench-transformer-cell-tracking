r"""Generate the Amdahl's Law figure for the report.

This script creates ``15_amdahl_law.pdf`` (and the SVG source) in the
report's ``report-shorten/figs/`` directory.  The figure shows the
training-time speedup predicted by Amdahl's Law as a function of the
attention share of step time, for the measured SparseMask
per-layer-forward speedups.

The formula is::

    training_speedup = 1 / ((1 - s) + s / k)

where *s* is the attention share of total step time and *k* is the
isolated attention speedup.  The curves use the measured SparseMask
ratios against CachedDistAttention at ``B=64, N=512``: ``k=2.30``
(K=16, the vanvliet-scale safe default) and ``k=2.17`` (K=32, the
accuracy-first held-out optimum).  The operating point is the measured
vanvliet attention share ``s=0.098``.

Colours follow the Okabe–Ito scientific palette
(``docs/vis_guidelines.md``); the best measured configuration
(K=16) uses vermilion (``palette.VERMILION``).

Run::

    python benchmark_attn/analysis/generate_amdahl_figure.py
    python benchmark_attn/analysis/generate_amdahl_figure.py --variant sparse-mask

Data sources are documented in the generated ``.meta.json`` sidecar.
"""

import argparse
import json
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_REPO_ROOT / "betterplots"))
from betterplots import palette, set_style
set_style(usetex=False, colors="okabe-ito", despine=True,
          font_size=8.5, label_size=8.5, tick_size=7.5, legend_font_size=7.5)

import matplotlib.pyplot as plt
import numpy as np


def amdahl_speedup(attention_share: np.ndarray, isolated_speedup: float) -> np.ndarray:
    """Return Amdahl's Law training speedup.

    Parameters
    ----------
    attention_share : np.ndarray
        Fraction of step time spent in attention (0 to 1).
    isolated_speedup : float
        Speedup of the attention kernel in isolation.

    Returns
    -------
    np.ndarray
        Predicted overall training speedup.
    """
    return 1.0 / ((1.0 - attention_share) + attention_share / isolated_speedup)


def generate_report() -> None:
    """Generate and save the measured SparseMask Amdahl figure.

    Writes ``15_amdahl_law.{svg,pdf}`` plus a ``.meta.json`` sidecar into the
    report figure directory (default: ``report-shorten/figs``).

    The earlier version plotted arbitrary isolated speedups (including
    ``k=5x`` and ``k=10x``).  Those are replaced by the measured SparseMask
    per-layer forward ratios against CachedDistAttention at ``B=64, N=512``:
    ``K=16`` (``2.30x``, the vanvliet-scale safe default) and ``K=32``
    (``2.17x``, the accuracy-first held-out optimum).  The vertical line
    marks the measured vanvliet attention share ``s=0.098`` and the dotted
    line the measured per-epoch difference (``+2.9 %``, i.e. ``1.029x``).
    """
    # Sample on a fine grid so curves are smooth at the zoomed scale.
    attention_share = np.linspace(0.0, 0.15, 500)

    measured_curves = [
        (2.30, "SparseMask $K{=}16$ (vanvliet best)",
         palette.VERMILION, "-", 2.4),
        (2.17, "SparseMask $K{=}32$ (accuracy-first)",
         palette.BLUE, "--", 1.6),
    ]
    operating_share = 0.098
    measured_end_to_end = 1.029

    fig, ax = plt.subplots(figsize=(7, 4.5))
    for isolated_speedup, label, color, linestyle, linewidth in measured_curves:
        ax.plot(
            attention_share,
            amdahl_speedup(attention_share, isolated_speedup),
            color=color,
            linestyle=linestyle,
            linewidth=linewidth,
            label=label,
        )

    predicted = float(amdahl_speedup(np.array([operating_share]), 2.30)[0])
    ax.axvline(
        x=operating_share,
        color=palette.BLACK,
        linestyle="--",
        linewidth=1.0,
        label=f"Measured vanvliet share ($s={operating_share:.3f}$)",
        zorder=4,
    )
    ax.axhline(
        y=measured_end_to_end,
        color=palette.BLACK,
        linestyle=":",
        linewidth=1.0,
        label="Measured per-epoch difference ($+2.9\\%$)",
        zorder=4,
    )
    ax.plot(
        [operating_share],
        [predicted],
        "o",
        color=palette.VERMILION,
        markersize=7,
        zorder=6,
    )
    ax.annotate(
        f"$s={operating_share:.3f},\\; k=2.30\\times$\n"
        f"$\\rightarrow$ {predicted:.3f} "
        f"($+{(predicted - 1) * 100:.1f}\\%$)",
        xy=(operating_share, predicted),
        xytext=(0.057, 1.076),
        arrowprops=dict(arrowstyle="->", color=palette.VERMILION, lw=1.2),
        color=palette.VERMILION,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="white",
                  edgecolor=palette.VERMILION, linewidth=0.6),
        zorder=8,
    )

    ax.set_xlabel("Attention share of step time ($s$)")
    ax.set_ylabel("Training speedup ($1 / ((1-s) + s/k)$)")
    # No internal title: the frame title carries the message.
    ax.set_xlim(0, 0.15)
    ax.set_ylim(1.0, 1.10)
    ax.axhline(y=1, color="#999999", linewidth=0.5, linestyle="-")
    # Legend above the axes: cannot collide with curves or annotations.
    ax.legend(loc="lower left", bbox_to_anchor=(0.0, 1.01), ncols=3,
              frameon=False, columnspacing=1.0,
              handlelength=1.5)
    ax.grid(True)

    fig.tight_layout()

    output_dir = Path(_REPO_ROOT) / "report-shorten" / "figs"
    output_dir.mkdir(parents=True, exist_ok=True)

    svg_path = output_dir / "15_amdahl_law.svg"
    pdf_path = output_dir / "15_amdahl_law.pdf"
    meta_path = output_dir / "15_amdahl_law.meta.json"

    fig.savefig(svg_path, format="svg", bbox_inches="tight")
    fig.savefig(pdf_path, format="pdf", bbox_inches="tight")
    plt.close(fig)

    meta_path.write_text(json.dumps({
        "figure": "15_amdahl_law",
        "generator": "benchmark_attn/analysis/generate_amdahl_figure.py",
        "sources": [
            "benchmark_attn/results/full_bench_b64_h100_cache_on.csv",
            "results/epoch_profile/trace_aggregation.json",
            "report-shorten/evaluation.tex sec:eval_amdahl",
        ],
        "parameters": {
            "attention_share_s": operating_share,
            "sparsemask_part_speedup_k_k16": 2.30,
            "sparsemask_part_speedup_k_k32": 2.17,
            "measured_per_epoch_speedup": measured_end_to_end,
            "predicted_e2e_at_s_0_098_k_2_30": predicted,
        },
        "note": (
            "SparseMask k values are B=64, N=512 per-layer forward ratios "
            "against CachedDistAttention. K=16 is the vanvliet-scale safe "
            "default; K=32 is the accuracy-first held-out optimum. Slower "
            "larger-K measurements are omitted."
        ),
    }, indent=2))

    print(f"Generated: {svg_path}")
    print(f"Generated: {pdf_path}")
    print(f"Generated: {meta_path}")


def generate_sparse_mask() -> None:
    """Generate the deployable SparseMask Amdahl figure (deck S40).

    Parameters are documented, not inferred at runtime:
    * ``s = 0.098``: attention module share of the 194.5 ms step wall
      (``results/epoch_profile/trace_aggregation.json``);
    * ``k = 2.30``: SparseMask K=16 vs CachedDistAttention per-layer
      forward ratio at B=64, N=512 (best K at vanvliet scale);
    * ``k = 1.83``: SparseMask K=64, the highest K in the training sweep;
    * ``k = 1.63``: SparseMask K=128, the highest K measured in the
      kernel benchmark (not trained).

    Output: ``report-shorten/figs/amdahl_sparsemask.{svg,pdf}``.
    """
    attention_share = np.linspace(0.0, 0.15, 500)
    reference_speedups = [2.3, 1.83, 1.63]
    colors = [palette.VERMILION, palette.NEUTRAL, palette.NEUTRAL]
    linestyles = ["-", "--", ":"]
    labels = [
        "$k = 2.30\\times$ SparseMask $K{=}16$ (best)",
        "$k = 1.83\\times$ SparseMask $K{=}64$ (highest trained)",
        "$k = 1.63\\times$ SparseMask $K{=}128$ (highest measured)",
    ]

    fig, ax = plt.subplots(figsize=(5.4, 3.1), layout="constrained")
    for isolated_speedup, color, linestyle, label in zip(
        reference_speedups, colors, linestyles, labels
    ):
        ax.plot(
            attention_share,
            amdahl_speedup(attention_share, isolated_speedup),
            linestyle,
            color=color,
            linewidth=1.4 if isolated_speedup == 2.3 else 0.9,
            label=label,
        )

    operating_share = 0.098
    predicted = float(amdahl_speedup(
        np.array([operating_share]), 2.3
    )[0])
    ax.axvline(operating_share, color=palette.BLACK, lw=0.8, linestyle="--")
    ax.plot([operating_share], [predicted], "o", ms=4.5,
            color=palette.VERMILION, zorder=4)
    ax.annotate(
        f"SparseMask: $s{{=}}{operating_share:.3f}$, $k{{=}}2.3$\n"
        f"$\\rightarrow$ {predicted:.3f} ($+{(predicted - 1) * 100:.1f}\\%$)",
        xy=(operating_share, predicted),
        xytext=(operating_share - 0.048, predicted + 0.028),
        fontsize=7.0,
        arrowprops={"arrowstyle": "-", "lw": 0.6, "color": palette.BLACK},
    )
    ax.set_xlim(0.0, 0.15)
    ax.set_ylim(0.995, 1.12)
    ax.set_xlabel("Attention share of step time $s$")
    ax.set_ylabel("Training speedup $1/((1-s)+s/k)$")
    ax.grid(axis="y", color="#cccccc", linewidth=0.5)
    ax.set_axisbelow(True)
    ax.legend(loc="upper left", frameon=False)

    output_dir = Path(_REPO_ROOT) / "report-shorten" / "figs"
    output_dir.mkdir(parents=True, exist_ok=True)
    for suffix in (".svg", ".pdf"):
        fig.savefig(output_dir / f"amdahl_sparsemask{suffix}", bbox_inches="tight")
    plt.close(fig)
    (output_dir / "amdahl_sparsemask.meta.json").write_text(json.dumps({
        "figure": "amdahl_sparsemask",
        "generator": (
            "benchmark_attn/analysis/generate_amdahl_figure.py "
            "--variant sparse-mask"
        ),
        "sources": [
            "report-shorten/evaluation.tex sec:eval_amdahl",
            "benchmark_attn/results/full_bench_b64_h100_cache_on.csv",
        ],
        "parameters": {
            "attention_share_s": operating_share,
            "sparse_mask_part_speedup_k_k16": 2.3,
            "sparse_mask_part_speedup_k_k64": 1.83,
            "sparse_mask_part_speedup_k_k128": 1.63,
        },
        "note": (
            "SparseMask k values are B=64, N=512 per-layer forward ratios "
            "against CachedDistAttention. K=16 is the vanvliet-scale "
            "recommendation; K=64 is the highest trained K; K=128 is the "
            "highest K measured in the kernel benchmark (not trained)."
        ),
    }, indent=2))
    print(f"Generated: {output_dir / 'amdahl_sparsemask.pdf'}")


def main() -> None:
    """CLI entry point: report figure (default) or SparseMask deck variant."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--variant",
        choices=["report", "sparse-mask"],
        default="report",
        help="report: 15_amdahl_law; sparse-mask: deck S40 operating point.",
    )
    args = parser.parse_args()
    if args.variant == "sparse-mask":
        generate_sparse_mask()
    else:
        generate_report()


if __name__ == "__main__":
    main()
