"""Render the cooperative_tensor fragment-layout heatmap from a coop_*.csv (RQ4 / H-3).

CSV columns: thread,slot,row,col. Plots the MxN output tile colored by the OWNING thread (lane) — the
reconstructed M4 Max matmul2d fragment layout the v4.1 PDF calls "opaque/device-specific". Annotates
each cell with its owner-thread id so the swizzle is legible.

Usage: python -m rigel_analysis.plot_coop_layout <csv> <out.png> [title]
"""
from __future__ import annotations

import csv as csvmod
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402


def load_owner_grid(csv_path: Path) -> np.ndarray:
    rows = []
    with csv_path.open(newline="") as fh:
        for r in csvmod.DictReader(fh):
            rows.append((int(r["thread"]), int(r["row"]), int(r["col"])))
    M = max(r[1] for r in rows) + 1
    N = max(r[2] for r in rows) + 1
    grid = np.full((M, N), -1, dtype=int)
    for t, i, j in rows:
        grid[i, j] = t
    return grid


def plot_layout(csv_path: Path, out: Path, title: str | None = None) -> None:
    grid = load_owner_grid(csv_path)
    M, N = grid.shape
    fig, ax = plt.subplots(figsize=(max(5, N * 0.32), max(4.5, M * 0.32)))
    # color by owner thread (mod for a repeating palette so the swizzle reads visually)
    im = ax.imshow(grid % 32, cmap="tab20", interpolation="nearest", aspect="equal")
    if M <= 32 and N <= 32:
        for i in range(M):
            for j in range(N):
                ax.text(j, i, str(grid[i, j]), ha="center", va="center", fontsize=6, color="black")
    ax.set_xlabel("output col (N)")
    ax.set_ylabel("output row (M)")
    ax.set_title(title or f"matmul2d cooperative_tensor fragment layout — owner lane per cell ({M}×{N})")
    # gridlines at 8-cell boundaries (the base fragment)
    ax.set_xticks(np.arange(-0.5, N, 8), minor=False)
    ax.set_yticks(np.arange(-0.5, M, 8), minor=False)
    ax.grid(which="major", color="white", linewidth=1.2)
    ax.set_xticklabels([]); ax.set_yticklabels([])
    fig.colorbar(im, ax=ax, label="owner lane (mod 32)", fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def main(argv: list[str]) -> int:
    if len(argv) < 3:
        print(__doc__)
        return 2
    plot_layout(Path(argv[1]), Path(argv[2]), argv[3] if len(argv) > 3 else None)
    print(f"wrote {argv[2]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
