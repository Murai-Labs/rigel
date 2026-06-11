"""Float64-reference checksum gate (TASK G2.004), Python side.

The in-host C++ harness computes each cell's max relative error vs a float64 reference and records it
in the per-cell CSV (`max_rel_err` column). This module is the auditable checksum gate: it
re-derives PASS/GARBAGE from the recorded error and the per-dtype tolerance policy
(`DtypeTolerances`), so a reviewer can re-verify the checksum verdict offline from the committed CSV —
no GPU needed. A cell flagged GARBAGE must never enter an averaged metric.

It also cross-checks the harness's own `checksum` column against the recomputed verdict: a mismatch
means the harness used a different tolerance than the committed policy (a provenance bug), and is
surfaced loudly rather than silently trusted.
"""
from __future__ import annotations

import csv
import dataclasses
import math
from pathlib import Path

from .sweep_config import DtypeTolerances

PASS = "PASS"
GARBAGE = "GARBAGE"


class ChecksumError(Exception):
    """Raised when a CSV is malformed or the harness verdict disagrees with the policy verdict."""


def classify(max_rel_err: float, tolerance: float) -> str:
    """PASS iff the error is finite and within tolerance; GARBAGE otherwise (NaN/Inf -> GARBAGE)."""
    if tolerance < 0:
        raise ChecksumError(f"tolerance must be non-negative, got {tolerance}")
    if not math.isfinite(max_rel_err):
        return GARBAGE
    return PASS if max_rel_err <= tolerance else GARBAGE


def gate_cell(max_rel_err: float, dtype_combo: str, tolerances: DtypeTolerances) -> str:
    return classify(max_rel_err, tolerances.tolerance_for(dtype_combo))


@dataclasses.dataclass(frozen=True)
class GateReport:
    total: int
    passed: int
    garbage: int
    mismatches: int           # rows where the harness `checksum` disagreed with the recomputed verdict
    garbage_rows: tuple[int, ...]   # 1-based CSV data-row indices flagged GARBAGE

    @property
    def all_pass(self) -> bool:
        return self.garbage == 0 and self.mismatches == 0


def gate_csv(csv_path: str | Path, tolerances: DtypeTolerances) -> GateReport:
    """Re-verify every row of a per-cell CSV against the tolerance policy.

    Requires the columns `dtype_combo`, `max_rel_err`, and (if present) `checksum`. Raises
    ChecksumError when required columns are missing or a numeric field is unparseable.
    """
    path = Path(csv_path)
    if not path.is_file():
        raise ChecksumError(f"CSV not found: {path}")
    passed = garbage = mismatches = 0
    garbage_rows: list[int] = []
    with path.open(newline="") as fh:
        reader = csv.DictReader(fh)
        for required in ("dtype_combo", "max_rel_err"):
            if required not in (reader.fieldnames or []):
                raise ChecksumError(f"{path} missing required column {required!r}")
        has_checksum = "checksum" in (reader.fieldnames or [])
        total = 0
        for i, row in enumerate(reader, start=1):
            total += 1
            try:
                err = float(row["max_rel_err"])
            except ValueError as exc:
                raise ChecksumError(f"{path} row {i}: max_rel_err not a float: {row['max_rel_err']!r}") from exc
            verdict = gate_cell(err, row["dtype_combo"], tolerances)
            if verdict == GARBAGE:
                garbage += 1
                garbage_rows.append(i)
            else:
                passed += 1
            if has_checksum and row["checksum"].strip() and row["checksum"].strip() != verdict:
                mismatches += 1
    return GateReport(total=total, passed=passed, garbage=garbage,
                      mismatches=mismatches, garbage_rows=tuple(garbage_rows))
