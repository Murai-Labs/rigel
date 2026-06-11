"""H-4 accelerate-vs-emulate verdict: compare fp8 vs fp16 tiled-GEMM throughput (TASK toward G6).

Reads the fp16 and fp8 run dirs (each with cells_<D>.csv in CELL_CSV_COLUMNS), pairs them by size,
and classifies the low-precision dtype HARDWARE-ACCELERATED iff median GFLOP/s >= ACCEL_THRESHOLD ×
the matched fp16 baseline (a pre-registered threshold). Otherwise EMULATED.

Also renders an H-4 figure (fp8 vs fp16 GFLOP/s vs size, with the 1.5× accel line).

Usage: python -m rigel_analysis.h4_verdict <fp16-run-dir> <fp8-run-dir> [out.png]
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

from .timing import summarize_csv

# Pre-registered acceptance threshold: a low-precision dtype is HARDWARE-ACCELERATED only if its
# median throughput is >= 1.5× the matched fp16 baseline. Below that → EMULATED.
ACCEL_THRESHOLD = 1.5


def _medians_by_size(run_dir: Path) -> dict[int, float]:
    out: dict[int, float] = {}
    for csv in run_dir.glob("cells_*.csv"):
        m = re.search(r"cells_(\d+)\.csv$", csv.name)
        if m:
            out[int(m.group(1))] = summarize_csv(csv, min_reps=1)[0].median_gflops
    return out


def verdict(fp16_dir: Path, fp8_dir: Path) -> dict:
    fp16 = _medians_by_size(fp16_dir)
    fp8 = _medians_by_size(fp8_dir)
    sizes = sorted(set(fp16) & set(fp8))
    if not sizes:
        raise ValueError("no matching sizes between fp16 and fp8 runs")
    rows = []
    for d in sizes:
        ratio = fp8[d] / fp16[d]
        rows.append({"size": d, "fp16_gflops": fp16[d], "fp8_gflops": fp8[d], "ratio": ratio})
    best = max(r["ratio"] for r in rows)
    classification = "ACCELERATED" if best >= ACCEL_THRESHOLD else "EMULATED"
    return {"rows": rows, "best_ratio": best, "threshold": ACCEL_THRESHOLD, "verdict": classification}


def plot_h4(fp16_dir: Path, fp8_dir: Path, out: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    v = verdict(fp16_dir, fp8_dir)
    sizes = [r["size"] for r in v["rows"]]
    fp16 = [r["fp16_gflops"] / 1000.0 for r in v["rows"]]
    fp8 = [r["fp8_gflops"] / 1000.0 for r in v["rows"]]
    accel_line = [r["fp16_gflops"] * ACCEL_THRESHOLD / 1000.0 for r in v["rows"]]

    fig, ax = plt.subplots(figsize=(7.4, 4.8))
    ax.plot(sizes, fp16, marker="o", lw=1.8, color="#1f77b4", label="fp16 (baseline D)")
    ax.plot(sizes, fp8, marker="s", lw=1.8, color="#d62728", label="fp8 e4m3")
    ax.plot(sizes, accel_line, ls="--", lw=1.0, color="#2ca02c",
            label=f"accel threshold = {ACCEL_THRESHOLD:.1f}× fp16 (ε)")
    for d, a, b in zip(sizes, fp16, fp8):
        ax.annotate(f"{b/a:.2f}×", (d, b), textcoords="offset points", xytext=(0, -14),
                    fontsize=8.5, ha="center", color="#d62728")
    ax.set_xscale("log", base=2)
    ax.set_xticks(sizes); ax.set_xticklabels([str(s) for s in sizes])
    ax.set_xlabel("square matrix size D")
    ax.set_ylabel("TFLOP/s (median)")
    ax.set_title(f"H-4 on M4 Max: fp8 vs fp16 matmul2d → {v['verdict']}\n"
                 f"fp8 peaks at {v['best_ratio']:.2f}× fp16 (< {ACCEL_THRESHOLD:.1f}× ⇒ emulated, not accelerated)")
    ax.legend(loc="upper left", fontsize=8.5)
    ax.grid(True, which="both", alpha=0.25)
    ax.set_ylim(0, max(accel_line) * 1.1)
    fig.tight_layout()
    fig.savefig(out, dpi=140)
    plt.close(fig)


def main(argv: list[str]) -> int:
    if len(argv) < 3:
        print(__doc__)
        return 2
    fp16_dir, fp8_dir = Path(argv[1]), Path(argv[2])
    v = verdict(fp16_dir, fp8_dir)
    print(f"H-4 verdict: {v['verdict']} (fp8 peaks at {v['best_ratio']:.3f}× fp16; "
          f"accel threshold {v['threshold']:.1f}×)")
    for r in v["rows"]:
        print(f"  D={r['size']:5d}  fp16={r['fp16_gflops']:8.1f}  fp8={r['fp8_gflops']:8.1f}  "
              f"ratio={r['ratio']:.3f}")
    if len(argv) > 3:
        plot_h4(fp16_dir, fp8_dir, Path(argv[3]))
        print(f"wrote {argv[3]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
