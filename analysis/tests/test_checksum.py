"""Tests for the float64-reference checksum gate, Python side (TASK G2.004)."""

from __future__ import annotations

from pathlib import Path

import pytest

from rigel_analysis import checksum
from rigel_analysis.sweep_config import DtypeTolerances

CONFIGS = Path(__file__).resolve().parents[2] / "configs"


@pytest.fixture
def tolerances() -> DtypeTolerances:
    return DtypeTolerances.from_toml(CONFIGS / "dtype-tolerances.toml")


def test_classify_basic() -> None:
    assert checksum.classify(1e-6, 1e-5) == checksum.PASS
    assert checksum.classify(1e-4, 1e-5) == checksum.GARBAGE
    assert checksum.classify(float("nan"), 1e-1) == checksum.GARBAGE
    assert checksum.classify(float("inf"), 1e-1) == checksum.GARBAGE


def test_classify_rejects_negative_tolerance() -> None:
    with pytest.raises(checksum.ChecksumError):
        checksum.classify(0.0, -1.0)


def test_gate_cell_uses_dtype_policy(tolerances: DtypeTolerances) -> None:
    # float tolerance is 1e-5; 1e-4 error fails for float but passes for fp4 (1e-2).
    assert checksum.gate_cell(1e-4, "float*float->float", tolerances) == checksum.GARBAGE
    assert checksum.gate_cell(1e-4, "fp4_e2m1*fp4_e2m1->float", tolerances) == checksum.PASS


def _write_csv(path: Path, rows: list[tuple[str, str, str]]) -> None:
    lines = ["dtype_combo,max_rel_err,checksum"]
    lines += [",".join(r) for r in rows]
    path.write_text("\n".join(lines) + "\n")


def test_gate_csv_counts_and_garbage_rows(tolerances: DtypeTolerances, tmp_path: Path) -> None:
    csv_path = tmp_path / "cells.csv"
    _write_csv(csv_path, [
        ("float*float->float", "1e-6", "PASS"),      # pass
        ("float*float->float", "1e-3", "GARBAGE"),   # garbage (>1e-5), harness agrees
        ("e4m3*e4m3->float", "5e-4", "PASS"),        # pass (<=1e-3)
    ])
    rep = checksum.gate_csv(csv_path, tolerances)
    assert rep.total == 3
    assert rep.passed == 2
    assert rep.garbage == 1
    assert rep.garbage_rows == (2,)
    assert rep.mismatches == 0
    assert rep.all_pass is False


def test_gate_csv_detects_harness_policy_mismatch(tolerances: DtypeTolerances, tmp_path: Path) -> None:
    csv_path = tmp_path / "cells.csv"
    # Harness said PASS but 1e-3 exceeds float's 1e-5 tolerance -> policy says GARBAGE -> mismatch.
    _write_csv(csv_path, [("float*float->float", "1e-3", "PASS")])
    rep = checksum.gate_csv(csv_path, tolerances)
    assert rep.mismatches == 1
    assert rep.all_pass is False


def test_gate_csv_missing_column_raises(tolerances: DtypeTolerances, tmp_path: Path) -> None:
    bad = tmp_path / "bad.csv"
    bad.write_text("dtype_combo,gflops\nfloat*float->float,100\n")
    with pytest.raises(checksum.ChecksumError, match="max_rel_err"):
        checksum.gate_csv(bad, tolerances)
