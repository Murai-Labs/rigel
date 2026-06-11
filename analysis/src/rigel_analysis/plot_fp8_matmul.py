"""Render the fp8 matmul2d accumulator-width figure (H-2) from accumulator.csv.

Input (from harness/probe/fp8_matmul.mm):
  accumulator.csv : cell,ref_max,gpu_rel_err,fp16_sequential_rel_err,gpu_ms,checksum

Output:
  fp8_matmul_accumulator.png : on the stress cell, the recovered value for the GPU fp8->float path
  vs the true fp64 sum vs what a sequential-fp16 accumulator would yield. The GPU matching the true
  sum (while fp16 falls ~1.7% short) is the H-2 signal: the fp8 accumulator is wider than fp16.

Usage:
  python -m rigel_analysis.plot_fp8_matmul <run-dir>
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def _read(path: Path) -> dict[str, dict[str, float]]:
    out: dict[str, dict[str, float]] = {}
    with path.open(newline="") as fh:
        for r in csv.DictReader(fh):
            out[r["cell"]] = {
                "ref_max": float(r["ref_max"]),
                "gpu_rel_err": float(r["gpu_rel_err"]),
                "fp16_seq_rel_err": float(r["fp16_sequential_rel_err"]),
            }
    return out


def plot_accumulator(rows: dict[str, dict[str, float]], out: Path) -> None:
    s = rows["accum-stress"]
    true_sum = s["ref_max"]
    gpu_val = true_sum * (1.0 - s["gpu_rel_err"])
    fp16_val = true_sum * (1.0 - s["fp16_seq_rel_err"])

    labels = ["True sum\n(fp64)", "GPU\nfp8→float", "fp16 sequential\n(hypothetical)"]
    values = [true_sum, gpu_val, fp16_val]
    colors = ["#444444", "#1f77b4", "#d62728"]

    fig, ax = plt.subplots(figsize=(6.4, 4.6))
    bars = ax.bar(labels, values, color=colors, width=0.6)
    ax.set_ylim(min(values) * 0.985, true_sum * 1.004)  # zoom to make the ~1.7% gap visible
    ax.set_ylabel("recovered value of the stressed output element")
    ax.set_title(
        "M4 Max fp8 matmul2d accumulator (H-2)\n"
        "stress row = [448, 0.0625×127] · B = 1 · true = 455.9375"
    )
    for b, v in zip(bars, values):
        ax.text(b.get_x() + b.get_width() / 2, v, f"{v:.4f}", ha="center", va="bottom", fontsize=9)
    gap = true_sum - fp16_val
    ax.annotate(
        f"fp16 would lose {gap:.3f} ({s['fp16_seq_rel_err']*100:.2f}%)\nGPU loses 0 → accumulates ≥ float32",
        xy=(2, fp16_val + gap * 0.04), xytext=(0.55, true_sum - gap * 0.35),
        fontsize=8.5, color="#d62728", ha="center",
        bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#d62728", alpha=0.9),
        arrowprops=dict(arrowstyle="->", color="#d62728", lw=0.9),
    )
    ax.grid(True, axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(out, dpi=140)
    plt.close(fig)


def render_all(run_dir: Path) -> list[Path]:
    rows = _read(run_dir / "accumulator.csv")
    out = run_dir / "fp8_matmul_accumulator.png"
    plot_accumulator(rows, out)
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
