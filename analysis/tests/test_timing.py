"""Tests for the per-cell timing summary (TASK G2.005)."""

from __future__ import annotations

from pathlib import Path

import pytest

from rigel_analysis import timing

RUN_CSV = Path(__file__).resolve().parents[2] / "runs" / "phase1-pipeline-smoke-001" / "cells.csv"

HEADER = "path,dtype_combo,M,N,K,scope,layout,epilogue,run,gflops,gpu_ms,max_rel_err,checksum"


def _row(run: int, gflops: float, ms: float) -> str:
    return f"mpp-host-bound,half*half->float,64,64,64,execution_simdgroups<1>,nn,none,{run},{gflops},{ms},1e-7,PASS"


def test_summarize_synthetic(tmp_path: Path) -> None:
    csv_path = tmp_path / "cells.csv"
    rows = [_row(i, 10.0 + i, 1.0) for i in range(30)]   # gflops 10..39
    csv_path.write_text(HEADER + "\n" + "\n".join(rows) + "\n")
    [s] = timing.summarize_csv(csv_path)
    assert s.reps == 30
    assert 24.0 <= s.median_gflops <= 25.0
    assert s.iqr_gflops > 0
    assert s.all_checksums_pass is True


def test_too_few_reps_rejected(tmp_path: Path) -> None:
    csv_path = tmp_path / "cells.csv"
    csv_path.write_text(HEADER + "\n" + "\n".join(_row(i, 10.0, 1.0) for i in range(5)) + "\n")
    with pytest.raises(timing.TimingError, match="R>=30"):
        timing.summarize_csv(csv_path)


def test_missing_columns_rejected(tmp_path: Path) -> None:
    bad = tmp_path / "bad.csv"
    bad.write_text("path,gflops\nmpp-host-bound,10\n")
    with pytest.raises(timing.TimingError, match="missing columns"):
        timing.summarize_csv(bad)


@pytest.mark.skipif(not RUN_CSV.exists(), reason="pipeline-smoke CSV not present")
def test_real_smoke_csv_summarizes() -> None:
    [s] = timing.summarize_csv(RUN_CSV)
    assert s.reps >= 30
    assert s.median_gflops > 0
    assert s.all_checksums_pass is True
