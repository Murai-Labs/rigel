"""Smoke test for the fp8 figure pipeline. Skips cleanly when matplotlib (the `plot` extra) is absent."""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest

pytest.importorskip("matplotlib", reason="plot extra (matplotlib) not installed")

from rigel_analysis import plot_fp8  # noqa: E402

RUN_DIR = Path(__file__).resolve().parents[2] / "runs" / "phase0-fp8-semantics-001"


@pytest.mark.skipif(
    not (RUN_DIR / "fp8-decode.csv").exists(),
    reason="fp8 semantics CSVs not present (run harness/probe/fp8_semantics first)",
)
def test_render_all_produces_three_pngs(tmp_path: Path) -> None:
    for name in ("fp8-decode.csv", "fp8-saturation.csv"):
        shutil.copy(RUN_DIR / name, tmp_path / name)
    outputs = plot_fp8.render_all(tmp_path)
    assert len(outputs) == 3
    for p in outputs:
        assert p.exists() and p.stat().st_size > 0


def test_ocp_decode_known_maxima() -> None:
    # e4m3 max normal = 448 (S.1111.110); e5m2 max normal = 57344 (S.11110.11).
    assert plot_fp8._read_decode  # module wiring sanity
    # The OCP reference is in the host; here we assert the documented maxima used for annotation.
    assert plot_fp8.E4M3_MAX == 448.0
    assert plot_fp8.E5M2_MAX == 57344.0
