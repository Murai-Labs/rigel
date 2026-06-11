"""Smoke test for the GEMM shootout figure (skips without matplotlib or the run CSVs)."""

from __future__ import annotations

from pathlib import Path

import pytest

pytest.importorskip("matplotlib", reason="plot extra (matplotlib) not installed")

from rigel_analysis import plot_shootout  # noqa: E402

RUNS = Path(__file__).resolve().parents[2] / "runs"
SERIES = {
    "naive": RUNS / "phase1-baseline-B-naive-001",
    "simdgroup_matrix": RUNS / "phase1-baseline-C-simdgroup-001",
    "MPP_fp16": RUNS / "phase1-tiled-half-001",
    "MPP_fp8": RUNS / "phase1-tiled-fp8-001",
}


@pytest.mark.skipif(
    not all(d.exists() and list(d.glob("cells_*.csv")) for d in SERIES.values()),
    reason="shootout run CSVs not present",
)
def test_shootout_figure(tmp_path: Path) -> None:
    out = tmp_path / "shootout.png"
    plot_shootout.plot_shootout(SERIES, out)
    assert out.exists() and out.stat().st_size > 0
