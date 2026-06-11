"""Smoke test for the RQ4(b) figure (skips without matplotlib or the coop CSVs)."""
from __future__ import annotations
from pathlib import Path
import pytest
pytest.importorskip("matplotlib", reason="plot extra not installed")
from rigel_analysis import plot_rq4b  # noqa: E402
RUN = Path(__file__).resolve().parents[2] / "runs" / "phase3-coop-gemm-001"


@pytest.mark.skipif(not list(RUN.glob("coop_*.csv")) if RUN.exists() else True, reason="coop CSVs absent")
def test_rq4b_figure(tmp_path: Path) -> None:
    import shutil
    for f in RUN.glob("coop_*.csv"): shutil.copy(f, tmp_path / f.name)
    out = plot_rq4b.render_all(tmp_path)
    assert out[0].exists() and out[0].stat().st_size > 0


@pytest.mark.skipif(not (RUN / "coop_2048.csv").exists(), reason="coop CSV absent")
def test_fused_beats_decomposed() -> None:
    data = plot_rq4b._load(RUN)
    for d, rows in data.items():
        assert rows["fused_coop_bias"]["ms"] < rows["decomposed_gemm+bias"]["ms"]   # fusion wins
