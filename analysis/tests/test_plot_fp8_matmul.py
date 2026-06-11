"""Smoke test for the fp8 matmul accumulator figure. Skips when matplotlib or the CSV is absent."""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest

pytest.importorskip("matplotlib", reason="plot extra (matplotlib) not installed")

from rigel_analysis import plot_fp8_matmul  # noqa: E402

RUN_DIR = Path(__file__).resolve().parents[2] / "runs" / "phase0-fp8-matmul-001"


@pytest.mark.skipif(
    not (RUN_DIR / "accumulator.csv").exists(),
    reason="accumulator.csv not present (run harness/probe/fp8_matmul first)",
)
def test_accumulator_figure(tmp_path: Path) -> None:
    shutil.copy(RUN_DIR / "accumulator.csv", tmp_path / "accumulator.csv")
    outputs = plot_fp8_matmul.render_all(tmp_path)
    assert len(outputs) == 1 and outputs[0].exists() and outputs[0].stat().st_size > 0


def test_stress_cell_present_and_gpu_beats_fp16() -> None:
    rows = plot_fp8_matmul._read(RUN_DIR / "accumulator.csv")
    assert "accum-stress" in rows
    s = rows["accum-stress"]
    # The whole point: GPU rel err is far below the fp16-sequential prediction.
    assert s["gpu_rel_err"] < s["fp16_seq_rel_err"]
