"""Render the RQ4(b) figure from coop_<D>.csv: cooperative_tensor vs host-bound, fused vs decomposed.

Each coop_<D>.csv has rows variant{coop,inline,fused_coop_bias,decomposed_gemm+bias},median_ms,
median_gflops. Left panel: GFLOP/s of the 4 variants per size (coop≈inline; fused<inline by the bias
cost; decomposed lowest). Right panel: the fused-vs-decomposed speedup (%) vs size — the RQ4(b) win.

Usage: python -m rigel_analysis.plot_rq4b <run-dir>
"""
from __future__ import annotations

import csv
import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

VARIANTS = ["inline", "coop", "fused_coop_bias", "decomposed_gemm+bias"]
COLORS = {"inline": "#1f77b4", "coop": "#17becf", "fused_coop_bias": "#2ca02c", "decomposed_gemm+bias": "#d62728"}
LABELS = {"inline": "inline (host-bound)", "coop": "coop dest", "fused_coop_bias": "fused coop+bias",
          "decomposed_gemm+bias": "decomposed GEMM+bias"}


def _load(run_dir: Path) -> dict[int, dict[str, dict[str, float]]]:
    out: dict[int, dict[str, dict[str, float]]] = {}
    for fn in sorted(run_dir.glob("coop_*.csv")):
        m = re.search(r"coop_(\d+)\.csv$", fn.name)
        if not m:
            continue
        rows = {r["variant"]: {"ms": float(r["median_ms"]), "gflops": float(r["median_gflops"])}
                for r in csv.DictReader(fn.open())}
        out[int(m.group(1))] = rows
    return out


def plot_rq4b(run_dir: Path, out: Path) -> None:
    data = _load(run_dir)
    sizes = sorted(data)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.6))

    w = 0.2
    for vi, v in enumerate(VARIANTS):
        ys = [data[d][v]["gflops"] / 1000.0 for d in sizes]
        xs = [i + (vi - 1.5) * w for i in range(len(sizes))]
        ax1.bar(xs, ys, w, color=COLORS[v], label=LABELS[v])
    ax1.set_xticks(range(len(sizes))); ax1.set_xticklabels([str(s) for s in sizes])
    ax1.set_xlabel("square matrix size D"); ax1.set_ylabel("TFLOP/s (median; GEMM flops)")
    ax1.set_title("RQ4(b): coop ≈ inline (no GEMM win); fused < inline by the bias cost")
    ax1.legend(fontsize=7.5, loc="upper left"); ax1.grid(True, axis="y", alpha=0.25)

    speedup = [(data[d]["decomposed_gemm+bias"]["ms"] / data[d]["fused_coop_bias"]["ms"] - 1) * 100 for d in sizes]
    ax2.plot(sizes, speedup, marker="o", lw=1.8, color="#2ca02c")
    for d, s in zip(sizes, speedup):
        ax2.annotate(f"+{s:.1f}%", (d, s), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=9)
    ax2.axhline(0, color="#888", lw=0.8)
    ax2.set_xscale("log", base=2); ax2.set_xticks(sizes); ax2.set_xticklabels([str(s) for s in sizes])
    ax2.set_xlabel("square matrix size D"); ax2.set_ylabel("fused speedup over decomposed (%)")
    ax2.set_title("RQ4(b) WIN: fusing bias via cooperative_tensor\nbeats GEMM+separate-bias (largest at small D)")
    ax2.grid(True, alpha=0.25); ax2.set_ylim(0, max(speedup) * 1.3)
    fig.tight_layout()
    fig.savefig(out, dpi=140)
    plt.close(fig)


def render_all(run_dir: Path) -> list[Path]:
    out = run_dir / "rq4b_coop_vs_hostbound.png"
    plot_rq4b(run_dir, out)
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
