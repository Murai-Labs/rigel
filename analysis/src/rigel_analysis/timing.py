"""Per-cell timing summary from a CELL_CSV_COLUMNS CSV (TASK G2.005).

Reports median + IQR (the contract's required reporting form: R>=30, median + IQR, never mean) and
the cell identity, grouping rows by the (path, dtype_combo, M, N, K, scope, layout, epilogue) key.
Used by the figure pipeline and (later) the catalog. Pure-stdlib so it stays unit-testable.
"""
from __future__ import annotations

import csv
import dataclasses
import statistics
from pathlib import Path

from .sweep_config import CELL_CSV_COLUMNS

CELL_KEY = ("path", "dtype_combo", "M", "N", "K", "scope", "layout", "epilogue")


class TimingError(Exception):
    """Raised when a timing CSV is malformed or a cell has too few reps to summarize."""


@dataclasses.dataclass(frozen=True)
class CellSummary:
    key: tuple[str, ...]
    reps: int
    median_gflops: float
    iqr_gflops: float          # p75 - p25
    p25_gflops: float
    p75_gflops: float
    median_ms: float
    all_checksums_pass: bool

    @property
    def label(self) -> str:
        d = dict(zip(CELL_KEY, self.key))
        return f"{d['path']} {d['dtype_combo']} {d['M']}x{d['N']}x{d['K']} {d['scope']}"


def _percentile(sorted_vals: list[float], p: float) -> float:
    """Nearest-rank percentile on an ascending list (matches the harness's index rule)."""
    if not sorted_vals:
        raise TimingError("empty value list")
    idx = min(len(sorted_vals) - 1, int(p * len(sorted_vals)))
    return sorted_vals[idx]


def bootstrap_ci_median(
    samples: list[float], *, n_boot: int = 10_000, alpha: float = 0.05, seed: int = 1234
) -> tuple[float, float, float]:
    """Bootstrapped CI on the median (the contract's required reporting form alongside median+IQR).

    Resamples ``samples`` with replacement ``n_boot`` times, takes each resample's median, and returns
    ``(median, ci_lo, ci_hi)`` at the central ``1-alpha`` level. Deterministic given ``seed`` so figures
    regenerate bit-stably (no wall-clock/RNG entropy). Raises on too-few reps to keep the gate honest.
    """
    import random

    if len(samples) < 30:
        raise TimingError(f"bootstrap needs >=30 reps, got {len(samples)}")
    rng = random.Random(seed)
    n = len(samples)
    point = statistics.median(samples)
    boot_medians = sorted(
        statistics.median(rng.choices(samples, k=n)) for _ in range(n_boot)
    )
    lo = boot_medians[int((alpha / 2) * n_boot)]
    hi = boot_medians[min(n_boot - 1, int((1 - alpha / 2) * n_boot))]
    return point, lo, hi


def summarize_csv(csv_path: str | Path, *, min_reps: int = 30) -> list[CellSummary]:
    """Group a CELL_CSV_COLUMNS CSV by cell key and summarize each cell's GFLOP/s distribution."""
    path = Path(csv_path)
    if not path.is_file():
        raise TimingError(f"CSV not found: {path}")
    groups: dict[tuple[str, ...], list[tuple[float, float, str]]] = {}
    with path.open(newline="") as fh:
        reader = csv.DictReader(fh)
        missing = [c for c in CELL_CSV_COLUMNS if c not in (reader.fieldnames or [])]
        if missing:
            raise TimingError(f"{path} missing columns: {missing}")
        for row in reader:
            key = tuple(row[k] for k in CELL_KEY)
            groups.setdefault(key, []).append(
                (float(row["gflops"]), float(row["gpu_ms"]), row["checksum"].strip())
            )

    summaries: list[CellSummary] = []
    for key, rows in groups.items():
        if len(rows) < min_reps:
            raise TimingError(
                f"cell {key} has {len(rows)} reps (< min_reps={min_reps}); not citable per the R>=30 rule"
            )
        g = sorted(r[0] for r in rows)
        ms = sorted(r[1] for r in rows)
        p25, p75 = _percentile(g, 0.25), _percentile(g, 0.75)
        summaries.append(CellSummary(
            key=key, reps=len(rows),
            median_gflops=statistics.median(g), iqr_gflops=p75 - p25,
            p25_gflops=p25, p75_gflops=p75, median_ms=statistics.median(ms),
            all_checksums_pass=all(c == "PASS" for r in rows for c in (r[2],)),
        ))
    return summaries
