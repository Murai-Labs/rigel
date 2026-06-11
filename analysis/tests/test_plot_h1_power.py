"""Smoke test for the H-1 GPU-execution figure (skips without matplotlib or power.csv)."""
from __future__ import annotations
from pathlib import Path
import pytest
pytest.importorskip("matplotlib", reason="plot extra not installed")
from rigel_analysis import plot_h1_power  # noqa: E402
RUN = Path(__file__).resolve().parents[2] / "runs" / "phase1-h1-power-001"


@pytest.mark.skipif(not (RUN / "power.csv").exists(), reason="power.csv not present")
def test_power_figure(tmp_path: Path) -> None:
    import shutil
    shutil.copy(RUN / "power.csv", tmp_path / "power.csv")
    out = plot_h1_power.render_all(tmp_path)
    assert out[0].exists() and out[0].stat().st_size > 0


@pytest.mark.skipif(not (RUN / "power.csv").exists(), reason="power.csv not present")
def test_gpu_saturates_under_load() -> None:
    m = plot_h1_power.medians(RUN / "power.csv")
    assert m[("load", "gpu_residency")] >= 95.0    # GPU saturated under matmul2d
    assert m[("idle", "gpu_residency")] <= 5.0
    assert m[("load", "gpu_power")] > 30000.0       # ~42 W
