"""Tests for bootstrap_ci_median and the H-5 figure."""
from __future__ import annotations
from pathlib import Path
import pytest
from rigel_analysis.timing import bootstrap_ci_median, TimingError

RUN = Path(__file__).resolve().parents[2] / "runs" / "phase1-h5-bimodal-001"


def test_bootstrap_brackets_median_and_is_deterministic() -> None:
    xs = [float(x) for x in range(100)]
    med, lo, hi = bootstrap_ci_median(xs, n_boot=2000, seed=7)
    assert lo <= med <= hi
    assert (med, lo, hi) == bootstrap_ci_median(xs, n_boot=2000, seed=7)   # seed-stable


def test_bootstrap_rejects_too_few_reps() -> None:
    with pytest.raises(TimingError):
        bootstrap_ci_median([1.0, 2.0, 3.0])


def test_bimodal_ci_is_wider_than_stable() -> None:
    bimodal = [4650.0] * 145 + [6500.0] * 155          # the D=512 shape
    stable = [14800.0 + (i % 5) for i in range(300)]    # the D=2048 shape
    _, blo, bhi = bootstrap_ci_median(bimodal, n_boot=2000)
    _, slo, shi = bootstrap_ci_median(stable, n_boot=2000)
    assert (bhi - blo) > (shi - slo)                    # bimodality widens the CI


@pytest.mark.skipif(not (list(RUN.glob("tiled_*.csv")) if RUN.exists() else []), reason="H-5 CSVs absent")
def test_h5_figure(tmp_path: Path) -> None:
    pytest.importorskip("matplotlib")
    import shutil
    from rigel_analysis import plot_h5
    for f in RUN.glob("tiled_*.csv"): shutil.copy(f, tmp_path / f.name)
    out = plot_h5.render_all(tmp_path)
    assert out[0].exists()
