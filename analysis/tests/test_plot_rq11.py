"""Smoke test for the RQ11 fusion figure (skips without matplotlib or the CSVs)."""
from __future__ import annotations
from pathlib import Path
import pytest
pytest.importorskip("matplotlib", reason="plot extra not installed")
from rigel_analysis import plot_rq11  # noqa: E402
RQ11 = Path(__file__).resolve().parents[2] / "runs" / "phase3-fused-mlp-001"
RQ4B = Path(__file__).resolve().parents[2] / "runs" / "phase3-coop-gemm-001"


@pytest.mark.skipif(not (list(RQ11.glob("mlp_*.csv")) if RQ11.exists() else []), reason="mlp CSVs absent")
def test_rq11_figure(tmp_path: Path) -> None:
    plot_rq11.plot_rq11(RQ11, RQ4B, tmp_path / "rq11.png")
    assert (tmp_path / "rq11.png").exists()


@pytest.mark.skipif(not (RQ11 / "mlp_1024.csv").exists(), reason="mlp_1024 absent")
def test_fused_beats_decomposed_at_1024() -> None:
    two = plot_rq11._speedups(RQ11, "mlp_*.csv", "fused_gemm_bias_gelu", "decomposed_gemm+bias+gelu")
    assert two.get(1024, 0) > 10.0    # clears the ship bar at 1024
