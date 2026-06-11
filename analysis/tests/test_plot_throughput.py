"""Smoke test for the tiled-GEMM throughput figure (skips without matplotlib or the run CSVs)."""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest

pytest.importorskip("matplotlib", reason="plot extra (matplotlib) not installed")

from rigel_analysis import plot_throughput  # noqa: E402

RUN_DIR = Path(__file__).resolve().parents[2] / "runs" / "phase1-tiled-half-001"


@pytest.mark.skipif(
    not list(RUN_DIR.glob("cells_*.csv")) if RUN_DIR.exists() else True,
    reason="tiled-throughput CSVs not present",
)
def test_throughput_figure(tmp_path: Path) -> None:
    for csv in RUN_DIR.glob("cells_*.csv"):
        shutil.copy(csv, tmp_path / csv.name)
    outputs = plot_throughput.render_all(tmp_path)
    assert len(outputs) == 1 and outputs[0].exists() and outputs[0].stat().st_size > 0


@pytest.mark.skipif(not RUN_DIR.exists(), reason="run dir absent")
def test_collect_sizes_increasing() -> None:
    data = plot_throughput._collect(RUN_DIR)
    sizes = [d for d, *_ in data]
    assert sizes == sorted(sizes) and len(sizes) >= 1
