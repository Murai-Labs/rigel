"""Render the RQ11 attention figure from attn_<S>.csv: scalar flash vs decomposed (+ gemms-only).

attn_<S>.csv rows: variant{flash_fused, decomposed_attn, gemms_only}, median_ms. Shows that the naive
scalar flash is ~9× SLOWER (it abandons the matrix units), and how much of decomposed attention is the
softmax pass + S×S round-trip (gemms_only vs decomposed). Log-y because flash is ~9× the others.

Usage: python -m rigel_analysis.plot_attention <run-dir>
"""
from __future__ import annotations

import csv
import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

VARIANTS = ["decomposed_attn", "flash_splitk", "flash_mma", "flash_fused"]
COLORS = {"decomposed_attn": "#2ca02c", "flash_splitk": "#9467bd", "flash_mma": "#ff7f0e", "flash_fused": "#d62728"}
LABELS = {"decomposed_attn": "decomposed (GEMM+softmax+GEMM)", "flash_splitk": "split-K flash (flash-decoding)",
          "flash_mma": "matrix-unit flash", "flash_fused": "scalar flash"}


def _load(run_dir: Path) -> dict[int, dict[str, float]]:
    out: dict[int, dict[str, float]] = {}
    for fn in sorted(run_dir.glob("attn_*.csv")):
        m = re.search(r"attn_(\d+)\.csv$", fn.name)
        if m:
            out[int(m.group(1))] = {r["variant"]: float(r["median_ms"]) for r in csv.DictReader(fn.open())}
    return out


def plot_attention(run_dir: Path, out: Path) -> None:
    data = _load(run_dir)
    sizes = sorted(data)
    fig, ax = plt.subplots(figsize=(8.2, 4.8))
    w = 0.2
    for vi, v in enumerate(VARIANTS):
        ys = [data[s].get(v, float("nan")) for s in sizes]
        xs = [i + (vi - 1.5) * w for i in range(len(sizes))]
        ax.bar(xs, ys, w, color=COLORS[v], label=LABELS[v])
    ax.set_yscale("log")
    ax.set_xticks(range(len(sizes))); ax.set_xticklabels([str(s) for s in sizes])
    ax.set_xlabel("sequence length S (head dim d=64)"); ax.set_ylabel("median ms (log)")
    ax.set_title("RQ11 attention (M4 Max): scalar → matrix-unit → split-K flash each improves, but all lose to\n"
                 "decomposed — the flash kernels are overhead-bound (tiny tiles/barriers); S×S is cheap on M4 ≤8192")
    ax.legend(fontsize=8, loc="upper left")
    ax.grid(True, axis="y", which="both", alpha=0.25)
    for i, s in enumerate(sizes):
        if "flash_splitk" in data[s] and "decomposed_attn" in data[s]:
            ratio = data[s]["flash_splitk"] / data[s]["decomposed_attn"]
            ax.annotate(f"{ratio:.0f}×", (i - 0.5 * w, data[s]["flash_splitk"]), textcoords="offset points",
                        xytext=(0, 3), ha="center", fontsize=8, color="#9467bd")
    fig.tight_layout()
    fig.savefig(out, dpi=140)
    plt.close(fig)


def render_all(run_dir: Path) -> list[Path]:
    out = run_dir / "rq11_attention.png"
    plot_attention(run_dir, out)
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
