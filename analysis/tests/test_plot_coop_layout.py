"""Smoke test for the cooperative_tensor fragment-layout figure (skips without matplotlib/numpy or CSV)."""
from __future__ import annotations
from pathlib import Path
import pytest
pytest.importorskip("matplotlib", reason="plot extra not installed")
pytest.importorskip("numpy", reason="numpy not installed")
from rigel_analysis import plot_coop_layout  # noqa: E402
CSV = Path(__file__).resolve().parents[2] / "runs" / "phase3-coop-layout-001" / "coop_32x32_sg1.csv"


@pytest.mark.skipif(not CSV.exists(), reason="coop CSV not present")
def test_owner_grid_exact_tiling() -> None:
    g = plot_coop_layout.load_owner_grid(CSV)
    assert g.shape == (32, 32)
    assert (g >= 0).all()           # every cell owned (exact tiling)
    assert len(set(g.flatten().tolist())) == 32   # all 32 lanes participate


@pytest.mark.skipif(not CSV.exists(), reason="coop CSV not present")
def test_figure_renders(tmp_path: Path) -> None:
    out = tmp_path / "coop.png"
    plot_coop_layout.plot_layout(CSV, out)
    assert out.exists() and out.stat().st_size > 0
