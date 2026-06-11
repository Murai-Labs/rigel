"""Render the tiled-GEMM throughput figure (GFLOP/s vs matrix size) from per-size cells_*.csv.

Reads runs/<run-dir>/cells_<D>.csv (CELL_CSV_COLUMNS) for each size, summarizes via timing.summarize_csv
(median + IQR), and plots median GFLOP/s vs D with IQR whiskers against the rough theoretical fp16 peak.

Usage: python -m rigel_analysis.plot_throughput <run-dir>
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from .timing import summarize_csv  # noqa: E402

# Rough theoretical fp16 peak from peak-math.md (40 cores × ALU × clock; an ESTIMATE, not measured).
FP16_PEAK_TFLOPS = 32.3


def _collect(run_dir: Path) -> list[tuple[int, float, float, float]]:
    """Return [(D, median_gflops, p25, p75), ...] sorted by D, from cells_<D>.csv files."""
    out: list[tuple[int, float, float, float]] = []
    for csv in sorted(run_dir.glob("cells_*.csv")):
        m = re.search(r"cells_(\d+)\.csv$", csv.name)
        if not m:
            continue
        s = summarize_csv(csv, min_reps=1)[0]
        out.append((int(m.group(1)), s.median_gflops, s.p25_gflops, s.p75_gflops))
    out.sort(key=lambda t: t[0])
    return out


def plot_throughput(run_dir: Path, out: Path) -> None:
    data = _collect(run_dir)
    if not data:
        raise FileNotFoundError(f"no cells_<D>.csv in {run_dir}")
    sizes = [d for d, *_ in data]
    med = [g / 1000.0 for _, g, _, _ in data]                       # -> TFLOP/s
    lo = [(g - p25) / 1000.0 for _, g, p25, _ in data]
    hi = [(p75 - g) / 1000.0 for _, g, _, p75 in data]

    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    ax.errorbar(sizes, med, yerr=[lo, hi], marker="o", capsize=4, lw=1.6, color="#1f77b4",
                label="MPP matmul2d fp16 (nt, 64×64 tile, 4 SIMD-groups)")
    ax.axhline(FP16_PEAK_TFLOPS, color="#888", ls="--", lw=1.0)
    ax.text(sizes[0], FP16_PEAK_TFLOPS, f" ~{FP16_PEAK_TFLOPS:.0f} TFLOP/s rough fp16 peak (estimate)",
            va="bottom", fontsize=8, color="#555")
    for d, g in zip(sizes, med):
        ax.annotate(f"{g:.1f}", (d, g), textcoords="offset points", xytext=(0, 8), fontsize=8.5, ha="center")
    ax.set_xscale("log", base=2)
    ax.set_xticks(sizes)
    ax.set_xticklabels([str(s) for s in sizes])
    ax.set_xlabel("square matrix size D (M=N=K)")
    ax.set_ylabel("TFLOP/s (median, IQR whiskers)")
    ax.set_ylim(0, FP16_PEAK_TFLOPS * 1.1)
    ax.set_title("M4 Max tiled matmul2d fp16 throughput vs size (real multi-TG GEMM, checksum-verified)")
    ax.legend(loc="lower right", fontsize=8.5)
    ax.grid(True, which="both", alpha=0.25)
    fig.tight_layout()
    fig.savefig(out, dpi=140)
    plt.close(fig)


def render_all(run_dir: Path) -> list[Path]:
    out = run_dir / "tiled_throughput_vs_size.png"
    plot_throughput(run_dir, out)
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
