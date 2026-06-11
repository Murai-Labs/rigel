"""Render the GPU GEMM shootout figure (RQ5/H-6): naive vs simdgroup_matrix vs MPP fp16 vs MPP fp8.

Reads four run dirs (each with cells_<D>.csv) and plots median GFLOP/s vs size for all paths, so the
H-6 (§6.8 "abandon simdgroup_matrix") and H-1 (MPP vs simdgroup ≈ same datapath?) questions are visible.

Usage: python -m rigel_analysis.plot_shootout <out.png> <label1=run_dir1> <label2=run_dir2> ...
  e.g. ... shootout.png naive=runs/phase1-baseline-B-naive-001 simdgroup_matrix=runs/...C... \
              MPP_fp16=runs/phase1-tiled-half-001 MPP_fp8=runs/phase1-tiled-fp8-001
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from .timing import summarize_csv  # noqa: E402

STYLES = {  # label-substring -> (color, marker)
    "naive": ("#7f7f7f", "v"),
    "simdgroup": ("#ff7f0e", "s"),
    "fp16": ("#1f77b4", "o"),
    "fp8": ("#d62728", "^"),
}


def _style(label: str) -> tuple[str, str]:
    for key, st in STYLES.items():
        if key in label.lower():
            return st
    return ("#2ca02c", "D")


def _medians(run_dir: Path) -> list[tuple[int, float]]:
    out = []
    for csv in run_dir.glob("cells_*.csv"):
        m = re.search(r"cells_(\d+)\.csv$", csv.name)
        if m:
            out.append((int(m.group(1)), summarize_csv(csv, min_reps=1)[0].median_gflops))
    return sorted(out)


def plot_shootout(series: dict[str, Path], out: Path) -> None:
    fig, ax = plt.subplots(figsize=(7.6, 4.8))
    for label, run_dir in series.items():
        data = _medians(run_dir)
        if not data:
            continue
        sizes = [d for d, _ in data]
        tflops = [g / 1000.0 for _, g in data]
        color, marker = _style(label)
        ax.plot(sizes, tflops, marker=marker, lw=1.8, color=color, label=label)
    ax.set_xscale("log", base=2)
    all_sizes = sorted({d for rd in series.values() for d, _ in _medians(rd)})
    ax.set_xticks(all_sizes); ax.set_xticklabels([str(s) for s in all_sizes])
    ax.set_xlabel("square matrix size D")
    ax.set_ylabel("TFLOP/s (median)")
    ax.set_title("M4 Max GEMM shootout (half→float): MPP vs simdgroup_matrix vs naive (+ MPP fp8)\n"
                 "MPP beats naive ~5.5×; beats simdgroup_matrix only 1.05–1.21× (H-6); fp8 ≤ fp16 (H-4)")
    ax.legend(loc="upper left", fontsize=9)
    ax.grid(True, which="both", alpha=0.25)
    fig.tight_layout()
    fig.savefig(out, dpi=140)
    plt.close(fig)


def main(argv: list[str]) -> int:
    if len(argv) < 3:
        print(__doc__)
        return 2
    out = Path(argv[1])
    series: dict[str, Path] = {}
    for spec in argv[2:]:
        label, _, rd = spec.partition("=")
        series[label] = Path(rd)
    plot_shootout(series, out)
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
