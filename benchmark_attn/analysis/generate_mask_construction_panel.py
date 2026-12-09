#!/usr/bin/env python3
"""Regenerate the slide-6 mask-construction panel (cache contrast only).

The slide-6 panel (``assets/mask_construction_panel.png``) was previously a
crop of the report figure ``report-shorten/figs/20_mask_decomposition.pdf``
(panel (a)). Its legend carried the benchmark's internal arm names --
"v0/v1 decay, cache on/off" -- which are undefined in the report prose and
unreadable at slide distance.

This script re-plots the same data (stage ``C_mask_build_isolated``) from
the CSV with report-grounded labels. It plots only the two ``v1`` arms --
the report's headline configuration (the quoted 4.41 ms at N=8192 and
0.054 ms at N=512 are exactly the v1 + cache-on arm) -- because the decay
mode switch (``v0``/``v1``, two distance-decay implementations) is
referenced nowhere in the report or proposal; the full four-arm view stays
in the report figure (backup B2). Labels follow the report's own
dist-cache wording (CachedDistAttention "computes the NxN pairwise distance
matrix once per forward pass and shares it across all L layers";
RelativePositionalAttention recomputes per layer):

- "distance cached" = v1 decay with ``dist_cache on`` (vermilion, as in the
  report figure),
- "distance recomputed per layer" = v1 decay with ``dist_cache off``
  (black, as in the report figure).

The report figure is NOT modified; this produces a deck-only asset. The
rendered assets are expected to live in the separate presentation checkout
(``presentation/beamer/assets`` by default).

Inputs (read-only):
    benchmark_attn/results/cudnn_vs_fa2_mask_decomposition.csv
    (stage ``C_mask_build_isolated``, d_head=40, dist_mode v1,
    dist_cache in {on,off})

Outputs (overwritten in ``--out-dir``):
    mask_construction_panel.png
    mask_construction_panel.source.txt

Run from the repository root:
    python3 benchmark_attn/analysis/generate_mask_construction_panel.py
    python3 benchmark_attn/analysis/generate_mask_construction_panel.py \
        --out-dir presentation/beamer/assets
"""
import argparse
import csv
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "betterplots"))
sys.path.insert(0, str(REPO))

from betterplots import palette, set_style  # noqa: E402  (repo-root library)

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# House style: the report's own Okabe-Ito setup (curated/generate_report.py),
# with larger fonts for slide legibility.
set_style(usetex=False, colors="okabe-ito", despine=True,
          font_size=11, label_size=11, tick_size=10, legend_font_size=10)

CSV = REPO / "benchmark_attn/results/cudnn_vs_fa2_mask_decomposition.csv"
DEFAULT_OUT_DIR = REPO / "presentation" / "beamer" / "assets"
GENERATOR_PATH = "benchmark_attn/analysis/generate_mask_construction_panel.py"

# Series styling: the report's own Okabe-Ito assignments for the two v1
# arms (curated/generate_report.py); v0 arms are omitted (undefined in the
# report; full four-arm view lives in the report figure, backup B2).
SERIES = [
    ("v1", "on", "distance cached", palette.VERMILION, "-", 2.2),
    ("v1", "off", "distance recomputed per layer", palette.BLACK, "-", 1.6),
]


def load_series():
    """Return {(dist_mode, dist_cache): {N: time_ms}} for stage C rows."""
    arms = {}
    with open(CSV, encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if row["stage"] != "C_mask_build_isolated":
                continue
            key = (row["dist_mode"], row["dist_cache"])
            arms.setdefault(key, {})[int(row["N"])] = float(row["time_ms"])
    return arms


def main():
    """Plot the two v1 cache arms and write PNG + provenance."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=DEFAULT_OUT_DIR,
        help="Directory receiving the PNG and provenance note "
             "(default: presentation/beamer/assets).",
    )
    arguments = parser.parse_args()
    out_png = arguments.out_dir / "mask_construction_panel.png"
    out_src = arguments.out_dir / "mask_construction_panel.source.txt"

    arms = load_series()
    for mode, cache, *_ in SERIES:
        if (mode, cache) not in arms:
            raise SystemExit(f"missing arm in CSV: {(mode, cache)}")

    fig, ax = plt.subplots(figsize=(5.6, 4.4), dpi=200)
    for mode, cache, label, color, linestyle, linewidth in SERIES:
        points = sorted(arms[(mode, cache)].items())
        ns = [n for n, _ in points]
        times = [t for _, t in points]
        ax.plot(ns, times, color=color, linestyle=linestyle,
                linewidth=linewidth, marker="o", markersize=4.5, label=label)

    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xticks([128, 256, 512, 1024, 2048, 4096, 8192])
    ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax.set_xlabel("Sequence length N", fontsize=11)
    ax.set_ylabel("Mask build time (ms)", fontsize=11)
    ax.tick_params(labelsize=9)
    ax.grid(True, which="both", linewidth=0.4, alpha=0.5)
    ax.legend(fontsize=9, loc="upper left", framealpha=0.95)
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png)
    plt.close(fig)

    out_src.write_text(
        "source: benchmark_attn/results/cudnn_vs_fa2_mask_decomposition.csv\n"
        "stage: C_mask_build_isolated (d_head=40; dist_mode v1; dist_cache on/off)\n"
        f"generator: {GENERATOR_PATH}\n"
        "date: 2026-11-09\n"
        "note: re-plotted from the decomposition CSV with report-grounded labels\n"
        "(only the v1 arms, the report's headline configuration: 4.406 ms at\n"
        "N=8192 = the report's 4.41 ms; the v0 arms are omitted because the\n"
        "dist_mode switch is referenced nowhere in the report or proposal -\n"
        "the full four-arm view remains in report fig 20_mask_decomposition,\n"
        "backup B2; house Okabe-Ito colors per curated/generate_report.py)\n",
        encoding="utf-8")
    print(f"wrote {out_png}")


if __name__ == "__main__":
    main()
