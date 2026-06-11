"""Render the H-5 clock-bimodality figure from per-rep tiled GEMM CSVs (tiled_<D>.csv).

Each tiled_<D>.csv holds one row per rep (the CELL_CSV_COLUMNS schema) with a ``gflops`` column.
Panel A: median fp16 throughput vs matrix size with bootstrapped 95% CI error bars (the per-cell CI
reporting the contract requires). Panel B: the per-rep throughput histogram per size, exposing the
bimodal clock-state behaviour at small/cache-resident sizes (H-5) that the CIs quantify.

Usage: python -m rigel_analysis.plot_h5 <run-dir>
"""
from __future__ import annotations

import csv
import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from .timing import bootstrap_ci_median  # noqa: E402

COLORS = {512: "#d62728", 1024: "#ff7f0e", 2048: "#2ca02c"}


def _load(run_dir: Path) -> dict[int, list[float]]:
    out: dict[int, list[float]] = {}
    for fn in sorted(run_dir.glob("tiled_*.csv")):
        m = re.search(r"tiled_(\d+)\.csv$", fn.name)
        if m:
            out[int(m.group(1))] = [float(r["gflops"]) for r in csv.DictReader(fn.open())]
    return out


def plot_h5(run_dir: Path, out: Path) -> dict[int, tuple[float, float, float]]:
    data = _load(run_dir)
    sizes = sorted(data)
    cis = {s: bootstrap_ci_median(data[s]) for s in sizes}

    fig, (axA, axB) = plt.subplots(1, 2, figsize=(11, 4.4))

    # Panel A: median TFLOP/s vs size with bootstrapped 95% CI bars
    xs = list(range(len(sizes)))
    meds = [cis[s][0] / 1000 for s in sizes]
    lo = [(cis[s][0] - cis[s][1]) / 1000 for s in sizes]
    hi = [(cis[s][2] - cis[s][0]) / 1000 for s in sizes]
    axA.errorbar(xs, meds, yerr=[lo, hi], fmt="o-", lw=1.8, capsize=6, color="#1f77b4")
    for x, s in zip(xs, sizes):
        lo_t, hi_t = cis[s][1] / 1000, cis[s][2] / 1000
        axA.annotate(f"95% CI\n[{lo_t:.1f}, {hi_t:.1f}]", (x, meds[xs.index(x)]),
                     textcoords="offset points", xytext=(8, -4), fontsize=7.5, va="top")
    axA.set_xticks(xs); axA.set_xticklabels([f"{s}³" for s in sizes])
    axA.set_xlabel("square matrix size D"); axA.set_ylabel("median fp16 throughput (TFLOP/s)")
    axA.set_title("Per-cell throughput with bootstrapped 95% CI\n(R=300; CI widens where the clock is bimodal)")
    axA.grid(True, alpha=0.25)

    # Panel B: per-rep histogram per size -> the bimodality
    for s in sizes:
        vals = [v / 1000 for v in data[s]]
        axB.hist(vals, bins=40, alpha=0.55, color=COLORS.get(s, "#777"), label=f"D={s} (n={len(vals)})")
    axB.set_xlabel("per-rep throughput (TFLOP/s)"); axB.set_ylabel("rep count")
    axB.set_title("Per-rep distribution (H-5): D=512 is bimodal\n(two clock states); larger D runs at a stable clock")
    axB.legend(fontsize=8); axB.grid(True, alpha=0.25)

    fig.tight_layout()
    fig.savefig(out, dpi=140)
    plt.close(fig)
    return cis


def render_all(run_dir: Path) -> list[Path]:
    out = run_dir / "h5_clock_bimodality.png"
    plot_h5(run_dir, out)
    return [out]


def main(argv: list[str]) -> int:
    if len(argv) != 2:
        print(__doc__)
        return 2
    run_dir = Path(argv[1])
    if not run_dir.is_dir():
        print(f"RIGEL: not a directory: {run_dir}", file=sys.stderr)
        return 2
    cis = plot_h5(run_dir, run_dir / "h5_clock_bimodality.png")
    for s, (med, lo, hi) in sorted(cis.items()):
        print(f"D={s}: median {med:.0f} GFLOP/s, 95% CI [{lo:.0f}, {hi:.0f}]")
    print(f"wrote {run_dir / 'h5_clock_bimodality.png'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
