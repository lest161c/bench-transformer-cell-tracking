#!/usr/bin/env python3
"""Generate the learned-feature comparison figures (report + provenance deck).

Two variants share one documented data table:

* ``report`` (default): the report's two-panel AOGM bar chart
  (``report-shorten/figs/18_feature_injection_comparison.pdf``);
* ``provenance``: the deck variant with ours as mean+/-std (3 seeds) and
  reference rows grey/hatched (Achard Tables 3.4/3.5), so the provenance is
  visible rather than only in the caption
  (``report-shorten/figs/feature_injection_provenance.pdf``).

The intermediate table is written to
``benchmark_ssl/results/feature_injection_provenance.csv`` with columns
``dataset,method,mean,std,provenance,source``. Ours values are the corrected
mean-across-test-videos aggregation (Bacteria 8.81 +/- 2.11, DeepCell
19.35 +/- 0.76; see labbook 2026-10-15, not the superseded 48.67 artifact).
Reference rows are Achard Tables 3.4/3.5 point estimates with the published
spread where reported (General-2D has none); they are not multiseed runs. The
deck provenance variant keeps Original Trackastra (greedy/ILP, GT detections)
as a separate context footer, not as same-series bars (Achard italic-row
convention); the report figure omits it entirely.

Run from the repository root::

    python benchmark_ssl/src/analysis/generate_feature_injection_figure.py
    python benchmark_ssl/src/analysis/generate_feature_injection_figure.py \
        --variant provenance
"""

from __future__ import annotations

import argparse
import csv
import json
from datetime import datetime, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
REPORT = REPO_ROOT / "report-shorten"
REPORT_OUT = REPORT / "figs" / "18_feature_injection_comparison.pdf"
PROVENANCE_OUT = REPORT / "figs" / "feature_injection_provenance.pdf"
PROVENANCE_CSV = (
    REPO_ROOT / "benchmark_ssl" / "results" / "feature_injection_provenance.csv"
)

OKABE = {"black": "#000000", "orange": "#E69F00", "skyblue": "#56B4E9",
         "green": "#009E73", "blue": "#0072B2", "vermilion": "#D55E00",
         "neutral": "#999999"}

OURS_SOURCE = (
    "labbook/2026-10-15_etultra_aggregation_artifact.md "
    "(corrected mean across test videos; 3 seeds)"
)
DEEPCLL_SOURCE = (
    "docs/agent-state/research/24-etultra-deepcell-fullsplit-eval.md "
    "(ours 91/27 head split)"
)
REFERENCE_SOURCE = "papers/cyril_thesis.txt (Achard Tables 3.4/3.5)"
GT_SOURCE = "Trackastra paper [34] (greedy, GT detections)"

# (dataset, method, mean, std-or-None, provenance, source)
# Like-for-like bars only: same predicted-detection pipeline and protocol.
PROVENANCE_ROWS = [
    ("bacteria", "ours", 8.81, 2.11, "ours", OURS_SOURCE),
    ("bacteria", "SAM2.1", 7.00, 2.14, "reference", REFERENCE_SOURCE),
    ("bacteria", "WRFEAT-DO", 11.25, 3.67, "reference", REFERENCE_SOURCE),
    ("bacteria", "CoTracker3", 20.81, 5.41, "reference", REFERENCE_SOURCE),
    ("bacteria", "General-2D", 49.58, None, "reference", REFERENCE_SOURCE),
    ("deepcell", "ours", 19.35, 0.76, "ours", DEEPCLL_SOURCE),
    ("deepcell", "SAM2.1", 19.93, 1.15, "reference", REFERENCE_SOURCE),
    ("deepcell", "WRFEAT-DO", 19.31, 0.55, "reference", REFERENCE_SOURCE),
    ("deepcell", "CoTracker3", 18.62, 0.99, "reference", REFERENCE_SOURCE),
    ("deepcell", "General-2D", 23.04, None, "reference", REFERENCE_SOURCE),
]

# Achard keeps the Original Trackastra rows as italic comparison rows, not as
# same-series data. The deck does the same with a separate context footer.
CONTEXT_ROWS = [
    ("deepcell", "Orig. Trackastra (greedy)", 11.9, None, "context-gt", GT_SOURCE),
    ("deepcell", "Orig. Trackastra (ILP)", 7.9, None, "context-gt", GT_SOURCE),
]
CONTEXT_NOTE = (
    "Context (not like-for-like): Orig. Trackastra greedy 11.9, GT detections; "
    "ILP 7.9."
)


def _write_provenance_csv() -> None:
    """Write the documented long-format table used by both variants."""
    PROVENANCE_CSV.parent.mkdir(parents=True, exist_ok=True)
    with PROVENANCE_CSV.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["dataset", "method", "mean", "std",
                         "provenance", "source"])
        for dataset, method, mean, std, provenance, source in (
            PROVENANCE_ROWS + CONTEXT_ROWS
        ):
            writer.writerow([dataset, method, mean,
                             "" if std is None else std, provenance, source])


def _rows_for(dataset: str) -> list[tuple]:
    """Return the like-for-like (label, mean, std, provenance) rows."""
    return [
        (method, mean, std, provenance)
        for row_dataset, method, mean, std, provenance, _ in PROVENANCE_ROWS
        if row_dataset == dataset
    ]


def _panel(ax, rows, title: str, show_provenance: bool) -> None:
    """Draw one AOGM panel; optionally distinguish ours vs reference."""
    labels = [row[0] for row in rows]
    values = [row[1] for row in rows]
    provenance = [row[3] for row in rows]
    stds = [row[2] if row[2] is not None else 0.0 for row in rows]

    if show_provenance:
        colors = []
        hatches = []
        for row in rows:
            if row[3] == "ours":
                colors.append(OKABE["vermilion"])
                hatches.append(None)
            else:
                colors.append(OKABE["neutral"])
                hatches.append("//")
    else:
        colors = [OKABE["vermilion"] if row[3] == "ours"
                  else OKABE["blue"] for row in rows]
        hatches = [None] * len(rows)

    x = np.arange(len(rows))
    bars = ax.bar(
        x, values, color=colors, width=0.62,
        yerr=stds if show_provenance else None,
        capsize=2.0 if show_provenance else 0,
        error_kw={"elinewidth": 0.8, "ecolor": OKABE["black"]},
    )
    for bar, hatch, row_provenance in zip(bars, hatches, provenance):
        if hatch:
            bar.set_hatch(hatch)
            bar.set_edgecolor(OKABE["black"])
            bar.set_linewidth(0.4)
        elif show_provenance and row_provenance == "ours":
            bar.set_edgecolor(OKABE["black"])
            bar.set_linewidth(0.4)

    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=30, ha="right", fontsize=6.4)
    ax.set_ylabel("AOGM")
    ax.set_title(title, fontsize=9, pad=8)
    y_top = (
        max(value + std for value, std in zip(values, stds))
        if show_provenance else max(values)
    )
    ax.set_ylim(0, y_top * 1.15)
    for xi, value, std, row_provenance in zip(x, values, stds, provenance):
        text_top = value + (std if show_provenance else 0.0)
        offset = 0.5 if show_provenance else 0.0
        label_text = f"{value:g}"
        if show_provenance and row_provenance == "reference-gt":
            label_text += " GT"
        ax.text(xi, text_top + offset, label_text,
                ha="center", va="bottom", fontsize=7)
    ax.spines[["top", "right"]].set_visible(False)


def _save(fig, out_path: Path, note: str) -> None:
    """Save a variant and its provenance sidecar."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    meta = {
        "figure": out_path.stem,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "generator": "benchmark_ssl/src/analysis/generate_feature_injection_figure.py",
        "summary": str(PROVENANCE_CSV),
        "sources": [
            "papers/cyril_thesis.txt (Tables 3.4/3.5 reference rows)",
            "labbook/2026-10-15_etultra_aggregation_artifact.md (ours corrected)",
            "docs/agent-state/research/24-etultra-deepcell-fullsplit-eval.md (DeepCell 91/27)",
        ],
        "values": [
            {
                "dataset": dataset,
                "method": method,
                "mean": mean,
                "std": std,
                "provenance": provenance,
            }
            for dataset, method, mean, std, provenance, _ in (
                PROVENANCE_ROWS + CONTEXT_ROWS
            )
        ],
        "note": note,
    }
    out_path.with_suffix(".meta.json").write_text(json.dumps(meta, indent=2))


def render_report() -> None:
    """Render the report figure (point estimates, canonical colours)."""
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.2))
    _panel(axes[0], _rows_for("bacteria"), "Bacteria (in-domain)", False)
    _panel(axes[1], _rows_for("deepcell"), "DeepCell (held out)", False)
    fig.tight_layout()
    fig.subplots_adjust(bottom=0.27)
    _save(
        fig, REPORT_OUT,
        "AOGM per model, mean across test videos; ours = DynaCLR "
        "ScaledCNN+BN, 3 seeds. Reference rows from Achard Tables 3.4/3.5.",
    )
    print(f"Wrote {REPORT_OUT} and sidecar")


def render_provenance() -> None:
    """Render the deck variant: ours +/- std, reference grey/hatched."""
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.2))
    _panel(axes[0], _rows_for("bacteria"), "Bacteria (in-domain)", True)
    _panel(axes[1], _rows_for("deepcell"), "DeepCell (held out)", True)
    fig.tight_layout()
    fig.subplots_adjust(bottom=0.30)
    fig.text(0.5, 0.015, CONTEXT_NOTE, ha="center", va="bottom",
             fontsize=6.4, color=OKABE["black"])
    _save(
        fig, PROVENANCE_OUT,
        "Ours = 3-seed mean+/-std; reference rows grey/hatched from Achard "
        "Tables 3.4/3.5 with the published spread where reported (General-2D none). "
        "Original Trackastra GT rows are a separate context footer, not bars.",
    )
    print(f"Wrote {PROVENANCE_OUT} and sidecar")


def main() -> int:
    """Write the summary CSV and render the requested variant."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--variant",
        choices=["report", "provenance"],
        default="report",
        help="report: point-estimate report figure; provenance: deck variant.",
    )
    args = parser.parse_args()
    _write_provenance_csv()
    print(f"Wrote {PROVENANCE_CSV}")
    if args.variant == "provenance":
        render_provenance()
    else:
        render_report()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
