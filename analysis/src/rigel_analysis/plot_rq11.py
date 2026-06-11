"""Render the RQ11 fused-epilogue figure: fused speedup vs decomposed, by fusion depth and size.

Reads RQ11 mlp_<D>.csv (variant fused_gemm_bias_gelu | decomposed_gemm+bias+gelu, median_ms) and the
RQ4(b) coop_<D>.csv (fused_coop_bias | decomposed_gemm+bias) to compare 1-op (bias) vs 2-op (bias+GELU)
fusion. Shows the cooperative_tensor fusion win growing with the number of fused epilogue ops and the
pre-registered 1.10× (10%) ship threshold.

Usage: python -m rigel_analysis.plot_rq11 <rq11-run-dir> <rq4b-run-dir>
"""
from __future__ import annotations

import csv
import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def _speedups(run_dir: Path, pattern: str, fused_key: str, decomp_key: str) -> dict[int, float]:
    out: dict[int, float] = {}
    for fn in run_dir.glob(pattern):
        m = re.search(r"_(\d+)\.csv$", fn.name)
        if not m:
            continue
        rows = {r["variant"]: float(r["median_ms"]) for r in csv.DictReader(fn.open())}
        if fused_key in rows and decomp_key in rows:
            out[int(m.group(1))] = (rows[decomp_key] / rows[fused_key] - 1) * 100
    return out


def plot_rq11(rq11_dir: Path, rq4b_dir: Path, out: Path) -> None:
    two = _speedups(rq11_dir, "mlp_*.csv", "fused_gemm_bias_gelu", "decomposed_gemm+bias+gelu")
    one = _speedups(rq4b_dir, "coop_*.csv", "fused_coop_bias", "decomposed_gemm+bias")
    sizes = sorted(set(two) | set(one))

    fig, ax = plt.subplots(figsize=(7.6, 4.8))
    ax.plot(sizes, [one.get(s, float("nan")) for s in sizes], marker="s", lw=1.8, color="#2ca02c",
            label="1 fused op: GEMM+bias (RQ4b/C-016)")
    ax.plot(sizes, [two.get(s, float("nan")) for s in sizes], marker="o", lw=2.0, color="#d62728",
            label="2 fused ops: GEMM+bias+GELU (RQ11)")
    ax.axhline(10, ls="--", lw=1.0, color="#888")
    ax.text(sizes[0], 10, " ship bar: 1.10× (+10%)", va="bottom", fontsize=8, color="#555")
    for s in sizes:
        if s in two:
            ax.annotate(f"+{two[s]:.1f}%", (s, two[s]), textcoords="offset points", xytext=(0, 8),
                        ha="center", fontsize=8.5, color="#d62728")
    ax.set_xscale("log", base=2)
    ax.set_xticks(sizes); ax.set_xticklabels([str(s) for s in sizes])
    ax.set_xlabel("square matrix size D")
    ax.set_ylabel("fused speedup over decomposed (%)")
    ax.set_title("RQ11: cooperative_tensor epilogue fusion on M4 Max\n"
                 "more fused ops ⇒ bigger win; clears the ship bar at D≤1024 (D=512 cache-variance-prone)")
    ax.legend(loc="upper right", fontsize=8.5)
    ax.grid(True, alpha=0.25)
    ax.set_ylim(0, max([v for v in list(two.values()) + list(one.values())] + [12]) * 1.25)
    fig.tight_layout()
    fig.savefig(out, dpi=140)
    plt.close(fig)


def render_all(rq11_dir: Path, rq4b_dir: Path) -> list[Path]:
    out = rq11_dir / "rq11_fusion_win.png"
    plot_rq11(rq11_dir, rq4b_dir, out)
    return [out]


def main(argv: list[str]) -> int:
    if len(argv) != 3:
        print(__doc__)
        return 2
    for p in render_all(Path(argv[1]), Path(argv[2])):
        print(f"wrote {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
