"""Render a per-rep GFLOP/s distribution figure from a CELL_CSV_COLUMNS CSV (TASK G2.005).

Shows the run-to-run spread (histogram + median/IQR band) — the evidence that the measurement is
stable enough to report median+IQR. For the pipeline-validation smoke this is a single-tile cell
(NOT peak throughput); the title says so explicitly.

Usage: python -m rigel_analysis.plot_timing <run-dir>   (expects cells.csv; writes timing_dist.png)
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from .timing import summarize_csv  # noqa: E402


def _gflops(csv_path: Path) -> list[float]:
    with csv_path.open(newline="") as fh:
        return [float(r["gflops"]) for r in csv.DictReader(fh)]


def plot_distribution(csv_path: Path, out: Path) -> None:
    vals = _gflops(csv_path)
    summary = summarize_csv(csv_path, min_reps=1)[0]
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    ax.hist(vals, bins=min(20, max(5, len(vals) // 3)), color="#1f77b4", alpha=0.8, edgecolor="white")
    ax.axvline(summary.median_gflops, color="#d62728", lw=1.6, label=f"median {summary.median_gflops:.2f}")
    ax.axvspan(summary.p25_gflops, summary.p75_gflops, color="#d62728", alpha=0.12,
               label=f"IQR {summary.iqr_gflops:.3f}")
    ax.set_xlabel("GFLOP/s per rep")
    ax.set_ylabel("count")
    ax.set_title(f"Run-to-run GFLOP/s ({summary.reps} reps) — {summary.label}\n"
                 f"SINGLE-TILE pipeline-validation cell (not peak throughput)")
    ax.legend(loc="upper right", fontsize=9)
    ax.grid(True, axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(out, dpi=140)
    plt.close(fig)


def render_all(run_dir: Path) -> list[Path]:
    out = run_dir / "timing_dist.png"
    plot_distribution(run_dir / "cells.csv", out)
    return [out]


def main(argv: list[str]) -> int:
    if len(argv) != 2:
        print(__doc__)
        return 2
    run_dir = Path(argv[1])
    if not run_dir.is_dir():
        print(f"RIGEL: not a directory: {run_dir}", file=sys.stderr)
        return 2
    for p in render_all(run_dir):
        print(f"wrote {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
