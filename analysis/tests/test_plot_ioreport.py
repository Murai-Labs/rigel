"""Smoke test for the IOReport attribution figure (skips without matplotlib or summary.csv)."""
from __future__ import annotations
from pathlib import Path
import pytest
pytest.importorskip("matplotlib", reason="plot extra not installed")
from rigel_analysis import plot_ioreport  # noqa: E402
RUN = Path(__file__).resolve().parents[2] / "runs" / "phase1-h1-ioreport-001"


@pytest.mark.skipif(not (RUN / "summary.csv").exists(), reason="summary.csv not present")
def test_ioreport_figure(tmp_path: Path) -> None:
    import shutil
    shutil.copy(RUN / "summary.csv", tmp_path / "summary.csv")
    out = plot_ioreport.render_all(tmp_path)
    assert out[0].exists() and out[0].stat().st_size > 0


@pytest.mark.skipif(not (RUN / "summary.csv").exists(), reason="summary.csv not present")
def test_matmul_gpu_spikes_ane_flat() -> None:
    rows = {c: (g, a) for c, g, a in plot_ioreport._read(RUN)}
    assert rows["MPP matmul2d"][0] > 30.0     # GPU spikes under matmul
    assert all(a == 0.0 for _, a in rows.values())  # ANE flat (unvalidated on this beta)
