"""Render the H-1 GPU-execution figure from power.csv (RQ1/§7, signal 3).

power.csv columns: condition(idle|load),metric(gpu_power|gpu_residency|ane_power),sample,value,unit.
Leads with the RELIABLE signals — GPU HW active residency and GPU power, idle vs under MPP matmul2d
load — which show the matmul saturates the GPU. The ANE rail is shown but flagged NOT-METERED: on this
M4 Max / macOS 27, powermetrics reports CPU/ANE power as a constant 0 mW even under load (C-014), so the
ANE-exclusion half of H-1a rests on the indirect MPP≈simdgroup_matrix argument, not on this rail.

Usage: python -m rigel_analysis.plot_h1_power <run-dir>
"""
from __future__ import annotations

import csv
import statistics
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def medians(csv_path: Path) -> dict[tuple[str, str], float]:
    groups: dict[tuple[str, str], list[float]] = {}
    with csv_path.open(newline="") as fh:
        for r in csv.DictReader(fh):
            groups.setdefault((r["condition"], r["metric"]), []).append(float(r["value"]))
    return {k: statistics.median(v) for k, v in groups.items() if v}


def plot_power(run_dir: Path, out: Path) -> None:
    m = medians(run_dir / "power.csv")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.2, 4.4))

    # Panel 1: GPU HW active residency (%) — the cleanest signal.
    res = [m.get(("idle", "gpu_residency"), 0.0), m.get(("load", "gpu_residency"), 0.0)]
    ax1.bar(["idle", "MPP\nmatmul2d"], res, color=["#aaaaaa", "#1f77b4"], width=0.6)
    for i, v in enumerate(res):
        ax1.text(i, v, f"{v:.0f}%", ha="center", va="bottom", fontsize=10)
    ax1.set_ylim(0, 110); ax1.set_ylabel("GPU HW active residency (%)")
    ax1.set_title("GPU saturates under matmul2d")

    # Panel 2: GPU power (W) + the not-metered ANE rail.
    gpu_w = [m.get(("idle", "gpu_power"), 0.0) / 1000.0, m.get(("load", "gpu_power"), 0.0) / 1000.0]
    ane_w = [m.get(("idle", "ane_power"), 0.0) / 1000.0, m.get(("load", "ane_power"), 0.0) / 1000.0]
    x = [0, 1]; w = 0.36
    ax2.bar([i - w / 2 for i in x], gpu_w, w, color="#1f77b4", label="GPU rail")
    ax2.bar([i + w / 2 for i in x], ane_w, w, color="#d62728", label="ANE rail (not metered)")
    ax2.text(1 - w / 2, gpu_w[1], f"{gpu_w[1]:.1f} W", ha="center", va="bottom", fontsize=9, color="#1f77b4")
    ax2.set_xticks(x); ax2.set_xticklabels(["idle", "MPP\nmatmul2d"])
    ax2.set_ylabel("rail power (W, median)"); ax2.set_title("GPU rail draws ~42 W")
    ax2.legend(loc="upper left", fontsize=8)
    ax2.annotate("ANE/CPU power read 0 mW even under load on this\nM4 Max (powermetrics limitation, C-014) —\nANE-exclusion is indirect (MPP≈simdgroup)",
                 xy=(1 + w / 2, 0), xytext=(0.02, max(gpu_w) * 0.45), fontsize=7.5, color="#d62728",
                 arrowprops=dict(arrowstyle="->", color="#d62728", lw=0.8))

    fig.suptitle("H-1 signal 3 on M4 Max: MPP matmul2d saturates the GPU (residency 100%, ~42 W) ⇒ GPU-executed",
                 fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(out, dpi=140)
    plt.close(fig)


def render_all(run_dir: Path) -> list[Path]:
    out = run_dir / "h1_power_attribution.png"
    plot_power(run_dir, out)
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
