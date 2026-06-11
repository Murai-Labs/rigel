"""Tests for the H-4 accelerate-vs-emulate verdict logic (TASK toward G6)."""

from __future__ import annotations

from pathlib import Path

import pytest

from rigel_analysis import h4_verdict

RUNS = Path(__file__).resolve().parents[2] / "runs"
FP16 = RUNS / "phase1-tiled-half-001"
FP8 = RUNS / "phase1-tiled-fp8-001"

HEADER = "path,dtype_combo,M,N,K,scope,layout,epilogue,run,gflops,gpu_ms,max_rel_err,checksum"


def _write(path: Path, dtype: str, D: int, gflops: float, reps: int = 30) -> None:
    lines = [HEADER]
    for r in range(reps):
        lines.append(f"mpp-host-bound,{dtype},{D},{D},{D},execution_simdgroups<4>,nt,none,{r},{gflops},1.0,0,PASS")
    path.write_text("\n".join(lines) + "\n")


def test_emulated_when_below_threshold(tmp_path: Path) -> None:
    d16, d8 = tmp_path / "fp16", tmp_path / "fp8"
    d16.mkdir(); d8.mkdir()
    _write(d16 / "cells_1024.csv", "half*half->float", 1024, 12000.0)
    _write(d8 / "cells_1024.csv", "e4m3*e4m3->float", 1024, 11000.0)   # 0.92×
    v = h4_verdict.verdict(d16, d8)
    assert v["verdict"] == "EMULATED"
    assert v["best_ratio"] == pytest.approx(11000.0 / 12000.0)


def test_accelerated_when_at_or_above_threshold(tmp_path: Path) -> None:
    d16, d8 = tmp_path / "fp16", tmp_path / "fp8"
    d16.mkdir(); d8.mkdir()
    _write(d16 / "cells_2048.csv", "half*half->float", 2048, 10000.0)
    _write(d8 / "cells_2048.csv", "e4m3*e4m3->float", 2048, 16000.0)   # 1.6× ≥ 1.5×
    v = h4_verdict.verdict(d16, d8)
    assert v["verdict"] == "ACCELERATED"


@pytest.mark.skipif(not (FP16.exists() and FP8.exists()), reason="real H-4 runs not present")
def test_real_h4_is_emulated() -> None:
    v = h4_verdict.verdict(FP16, FP8)
    # The recorded on-M4 result: fp8 peaks ~0.94× fp16 -> EMULATED.
    assert v["verdict"] == "EMULATED"
    assert v["best_ratio"] < 1.0
