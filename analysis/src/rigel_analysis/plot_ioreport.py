"""Render the IOReport GPU/ANE energy-attribution figure from summary.csv (H-1, direct method).

summary.csv columns: condition,gpu_W,ane_W. Shows median GPU vs ANE power (IOReport "Energy Model"
group, root-free) across idle / MPP matmul2d / CoreML loads. matmul2d lights the GPU rail (~48 W) and
not the ANE; the ANE rail stays 0 in all conditions (no workload reached the ANE on this macOS 27.0
beta — CPU fallback + ANECompile failure, C-014), so it is shown but flagged unvalidated.

Usage: python -m rigel_analysis.plot_ioreport <run-dir>
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def _read(p: Path) -> list[tuple[str, float, float]]:
    with (p / "summary.csv").open(newline="") as fh:
        return [(r["condition"], float(r["gpu_W"]), float(r["ane_W"])) for r in csv.DictReader(fh)]


def plot_ioreport(run_dir: Path, out: Path) -> None:
    rows = _read(run_dir)
    labels = [r[0] for r in rows]
    gpu = [r[1] for r in rows]
    ane = [r[2] for r in rows]
    x = range(len(labels))
    w = 0.38
    fig, ax = plt.subplots(figsize=(8.4, 4.6))
    ax.bar([i - w / 2 for i in x], gpu, w, color="#1f77b4", label="GPU rail (IOReport)")
    ax.bar([i + w / 2 for i in x], ane, w, color="#d62728", label="ANE rail (unvalidated on this beta)")
    for i, v in zip(x, gpu):
        ax.text(i - w / 2, v, f"{v:.1f}", ha="center", va="bottom", fontsize=9, color="#1f77b4")
    ax.set_xticks(list(x))
    ax.set_xticklabels(labels, fontsize=8.5, rotation=12)
    ax.set_ylabel("power (W, median over deltas)")
    ax.set_title("H-1 direct energy attribution (IOReport, root-free): MPP matmul2d → GPU only\n"
                 "GPU rail responds (0.3→47.6 W under matmul); ANE rail 0 everywhere (no workload reached\n"
                 "the ANE on macOS 27.0 beta — CPU fallback + ANECompile failure, C-014)")
    ax.legend(loc="upper right", fontsize=8.5)
    ax.grid(True, axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(out, dpi=140)
    plt.close(fig)


def render_all(run_dir: Path) -> list[Path]:
    out = run_dir / "ioreport_attribution.png"
    plot_ioreport(run_dir, out)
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
