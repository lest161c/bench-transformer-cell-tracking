#!/usr/bin/env python3
"""Plot the caller-side mask-cost decomposition (time and memory vs N).

Purpose
-------
The report's mask-overhead story separates three caller-side costs that the
raw decomposition CSV records in different stages:

* stage C, ``cached_dist_mask_build`` -- isolated mask construction;
* stage E, ``cudnn_bool_prebuilt`` -- bool->float materialization plus the
  masked kernel;
* stage D, ``cudnn_masked_prebuilt`` -- mask carriage with a prebuilt float
  mask;
* stage B, ``cudnn_nomask`` -- the unmasked kernel.

This script aggregates those stages into
``results/mask_cost_summary.csv`` and plots two measured panels:

(a) time vs N for build / bool->float path / masked kernel / unmasked kernel;
(b) incremental peak memory vs N for the stored float bias and the kernel
    working set.

The report headline values are 4.41 ms mask build and 1032 MB stored bias
at N=8192 (stage C uses the v1 + cache-on arm; see the decomposition
benchmark section in ``REPRODUCTION.md``).

Inputs
------
``results/cudnn_vs_fa2_mask_decomposition.csv`` (raw benchmark output;
schema in ``REPRODUCTION.md`` §4).

Outputs
-------
``results/mask_cost_summary.csv``
    Long-format aggregate: ``series,stage,method,N,time_ms,mem_mb,
    n_repeats,source_csv``.
``results/mask_cost_summary.meta.json``
    Provenance sidecar for the summary CSV.
``report-shorten/figs/mask_cost_scaling.{pdf,svg,meta.json}``
    Figure and provenance sidecar used by the report/deck.

Run (from the repository root)::

    python benchmark_attn/analysis/plot_mask_cost.py

Optional overrides::

    python benchmark_attn/analysis/plot_mask_cost.py \
        --csv benchmark_attn/results/cudnn_vs_fa2_mask_decomposition.csv \
        --summary benchmark_attn/results/mask_cost_summary.csv \
        --out-prefix report-shorten/figs/mask_cost_scaling
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "betterplots"))

from betterplots import palette, set_style  # noqa: E402

set_style(usetex=False, colors="okabe-ito", despine=True, font_size=9.5,
          label_size=9.5, tick_size=8.5, legend_font_size=8.0)

DEFAULT_CSV = (
    REPO_ROOT
    / "benchmark_attn"
    / "results"
    / "cudnn_vs_fa2_mask_decomposition.csv"
)
DEFAULT_SUMMARY = (
    REPO_ROOT / "benchmark_attn" / "results" / "mask_cost_summary.csv"
)
DEFAULT_OUT_PREFIX = REPO_ROOT / "report-shorten" / "figs" / "mask_cost_scaling"
SEQUENCE_LENGTHS = [128, 256, 512, 1024, 2048, 4096, 8192]

# (series, stage, method, v1_cache_on_only)
SERIES_SPECS = (
    ("mask_build", "C_mask_build_isolated", "cached_dist_mask_build", True),
    ("bool_to_float", "E_causal_vs_mask_dtype", "cudnn_bool_prebuilt", False),
    ("masked_kernel", "D_mask_carriage", "cudnn_masked_prebuilt", False),
    ("unmasked_kernel", "B_kernel_intrinsic_nomask", "cudnn_nomask", False),
    ("stored_bias", "E_causal_vs_mask_dtype", "cudnn_bool_prebuilt", False),
    ("kernel_working_set", "E_causal_vs_mask_dtype", "cudnn_causal_procedural", False),
)


def _mean(
    rows: list[dict],
    stage: str,
    method: str,
    field: str,
    sequence_length: int,
    v1_cache_on_only: bool,
) -> float:
    """Mean of one stage/method/N cell over successful repeats."""
    values = []
    for row in rows:
        if (
            row["stage"] == stage
            and row["method"] == method
            and int(row["N"]) == sequence_length
            and not row["error"]
        ):
            if v1_cache_on_only and not (
                row["dist_mode"] == "v1" and row["dist_cache"] == "on"
            ):
                continue
            values.append(float(row[field]))
    if not values:
        raise ValueError(
            f"no rows for {stage}/{method}/N={sequence_length}/{field}"
        )
    return statistics.mean(values)


def _build_summary(rows: list[dict], csv_path: Path) -> list[dict]:
    """Aggregate the raw decomposition rows into the pinned long format."""
    summary = []
    for series, stage, method, v1_cache_on_only in SERIES_SPECS:
        for length in SEQUENCE_LENGTHS:
            time_ms = _mean(
                rows, stage, method, "time_ms", length, v1_cache_on_only
            )
            mem_mb = _mean(
                rows, stage, method, "mem_mb", length, v1_cache_on_only
            )
            summary.append({
                "series": series,
                "stage": stage,
                "method": method,
                "N": length,
                "time_ms": time_ms,
                "mem_mb": mem_mb,
                "n_repeats": sum(
                    1
                    for row in rows
                    if row["stage"] == stage
                    and row["method"] == method
                    and int(row["N"]) == length
                    and not row["error"]
                    and (
                        not v1_cache_on_only
                        or (row["dist_mode"] == "v1"
                            and row["dist_cache"] == "on")
                    )
                ),
                "source_csv": str(csv_path),
            })
    return summary


def _write_summary(summary: list[dict], path: Path) -> None:
    """Write the long-format summary CSV and its provenance sidecar."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "series", "stage", "method", "N", "time_ms", "mem_mb",
        "n_repeats", "source_csv",
    ]
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(summary)
    path.with_suffix(".meta.json").write_text(json.dumps({
        "summary": path.name,
        "generator": "benchmark_attn/analysis/plot_mask_cost.py",
        "source_csv": str(DEFAULT_CSV),
        "aggregation": (
            "mean over successful repeats per (series, N); stage C uses "
            "the v1 + cache-on arm (report headline configuration)."
        ),
        "columns": fieldnames,
        "note": (
            "bool_to_float is stage E cudnn_bool_prebuilt (includes the "
            "kernel); the 1.97 ms/1032 MB headline is that path at N=8192. "
            "kernel_working_set is stage E cudnn_causal_procedural."
        ),
    }, indent=2))


def _plot(summary: list[dict], out_prefix: Path) -> None:
    """Render the two-panel time/memory figure and its meta sidecar."""
    def values(series: str, field: str) -> list[float]:
        return [
            float(row[field])
            for row in summary
            if row["series"] == series
        ]

    mask_build_time = values("mask_build", "time_ms")
    float_path_time = values("bool_to_float", "time_ms")
    masked_kernel_time = values("masked_kernel", "time_ms")
    unmasked_kernel_time = values("unmasked_kernel", "time_ms")
    stored_bias_memory = values("stored_bias", "mem_mb")
    kernel_memory = values("kernel_working_set", "mem_mb")

    figure, axes = plt.subplots(
        1, 2, figsize=(7.4, 2.9), layout="constrained",
        gridspec_kw={"wspace": 0.28},
    )
    time_axis, memory_axis = axes

    time_axis.plot(SEQUENCE_LENGTHS, mask_build_time, "o-", ms=3.2, lw=1.1,
                   color=palette.VERMILION, label="mask build")
    time_axis.plot(SEQUENCE_LENGTHS, float_path_time, "s-", ms=3.0, lw=1.1,
                   color=palette.ORANGE, label="bool$\\to$float path")
    time_axis.plot(SEQUENCE_LENGTHS, masked_kernel_time, "^-", ms=3.0, lw=1.0,
                   color=palette.SKYBLUE, label="masked kernel (prebuilt)")
    time_axis.plot(SEQUENCE_LENGTHS, unmasked_kernel_time, "d-", ms=3.0, lw=1.0,
                   color=palette.BLACK, label="unmasked kernel")
    time_axis.set_xscale("log", base=2)
    time_axis.set_yscale("log")
    time_axis.set_xticks(SEQUENCE_LENGTHS)
    time_axis.get_xaxis().set_major_formatter(plt.ScalarFormatter())
    time_axis.get_xaxis().set_minor_formatter(plt.NullFormatter())
    time_axis.set_xlabel("Sequence length $N$")
    time_axis.set_ylabel("Time (ms)")
    time_axis.set_title("(a) Caller-side build vs kernel", fontsize=8.0)
    time_axis.grid(axis="y", color="#cccccc", linewidth=0.5)
    time_axis.set_axisbelow(True)
    time_axis.legend(loc="upper left", frameon=False)

    memory_axis.plot(SEQUENCE_LENGTHS, stored_bias_memory, "o-", ms=3.2, lw=1.1,
                     color=palette.VERMILION, label="stored float bias")
    memory_axis.plot(SEQUENCE_LENGTHS, kernel_memory, "d-", ms=3.0, lw=1.0,
                     color=palette.BLACK, label="kernel working set")
    memory_axis.set_xscale("log", base=2)
    memory_axis.set_yscale("log")
    memory_axis.set_xticks(SEQUENCE_LENGTHS)
    memory_axis.get_xaxis().set_major_formatter(plt.ScalarFormatter())
    memory_axis.get_xaxis().set_minor_formatter(plt.NullFormatter())
    memory_axis.set_xlabel("Sequence length $N$")
    memory_axis.set_ylabel("Incremental peak memory (MB)")
    memory_axis.set_title("(b) Stored mask vs kernel memory", fontsize=8.0)
    memory_axis.grid(axis="y", color="#cccccc", linewidth=0.5)
    memory_axis.set_axisbelow(True)
    memory_axis.legend(loc="upper left", frameon=False)

    out_prefix.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(out_prefix.with_suffix(".pdf"), bbox_inches="tight")
    figure.savefig(out_prefix.with_suffix(".svg"), bbox_inches="tight")
    plt.close(figure)

    out_prefix.with_suffix(".meta.json").write_text(json.dumps({
        "figure": out_prefix.name,
        "generator": "benchmark_attn/analysis/plot_mask_cost.py",
        "sources": [str(DEFAULT_CSV)],
        "summary": str(DEFAULT_SUMMARY),
        "values": {
            "N": SEQUENCE_LENGTHS,
            "mask_build_time_ms": mask_build_time,
            "bool_to_float_path_time_ms": float_path_time,
            "masked_kernel_time_ms": masked_kernel_time,
            "unmasked_kernel_time_ms": unmasked_kernel_time,
            "stored_bias_memory_mb": stored_bias_memory,
            "kernel_memory_mb": kernel_memory,
        },
        "note": (
            "Stage C v1 + cache-on; stage E bool-prebuilt is the "
            "bool->float path including the kernel; stage E causal is the "
            "no-mask kernel working set. Measured points only."
        ),
    }, indent=2))


def main() -> int:
    """Aggregate the decomposition CSV and render the mask-cost figure."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, default=DEFAULT_CSV)
    parser.add_argument("--summary", type=Path, default=DEFAULT_SUMMARY)
    parser.add_argument("--out-prefix", type=Path, default=DEFAULT_OUT_PREFIX)
    args = parser.parse_args()

    rows = list(csv.DictReader(args.csv.open()))
    summary = _build_summary(rows, args.csv)
    _write_summary(summary, args.summary)
    _plot(summary, args.out_prefix)
    print(f"wrote {args.summary}")
    print(f"wrote {args.out_prefix.with_suffix('.pdf')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
