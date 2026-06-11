"""Sweep-config schema + per-dtype checksum-tolerance policy (TASK G2.003).

Two responsibilities, both in the testable analysis layer:

1. `SweepConfig` / `SweepCell` — the canonical description of a RIGEL throughput sweep. A config
   enumerates the axes (path × dtype_combo × shape × scope × layout × epilogue) and the measurement
   policy (warmups W, reps R). `cells()` expands the cartesian product into `SweepCell`s, the unit
   the harness measures and the per-cell CSV row schema (`CELL_CSV_COLUMNS`).

2. `DtypeTolerances` — the SINGLE source of per-dtype checksum tolerance (kept central so
   tolerances are not scattered across code). Loaded from `configs/dtype-tolerances.toml` via stdlib
   `tomllib` (no third-party dep; the analysis layer stays dependency-free).

Validation encodes the C-007 finding as a guardrail: fp8/fp4 cells whose inner (contracted/free)
dims are not aligned to the 128-byte host-bound `tensor_inline` stride are rejected at config time,
not discovered at compile time.
"""
from __future__ import annotations

import dataclasses
import math
import tomllib
from pathlib import Path
from typing import Any, Iterator, Mapping

# --- dtype model -----------------------------------------------------------------------------

# Byte width per element of each operand dtype RIGEL can sweep. fp4/int4b are sub-byte (0.5).
DTYPE_BYTES: dict[str, float] = {
    "float": 4.0,
    "half": 2.0,
    "bfloat": 2.0,
    "e4m3": 1.0,
    "e5m2": 1.0,
    "int8": 1.0,
    "int4b": 0.5,
    "uint4b": 0.5,
    "fp4_e2m1": 0.5,
}

# Host-bound tensor_inline inner-stride alignment, in BYTES (C-007, HIDDEN, phase0-fp8-matmul-001).
TENSOR_INLINE_STRIDE_BYTES = 128

# The MPP/legacy compute paths the sweep compares (the cheap baselines + the MPP candidates).
KNOWN_PATHS = (
    "scalar-alu-roofline",     # baseline A
    "naive-tiled",             # baseline B
    "simdgroup-matrix",        # baseline C (legacy 8x8)
    "mpp-host-bound",          # baseline D + the stock MPP candidate (tensor_inline)
    "mpp-cooperative-tensor",  # MPP candidate (cooperative_tensor destination)
    "ane-direct",              # Orion ANE path (RQ5 four-way shootout)
)
KNOWN_SCOPES = ("execution_simdgroups<1>", "execution_simdgroups<2>",
                "execution_simdgroups<4>", "execution_simdgroups<max>",
                # non-MPP baseline scopes (RQ5/H-6 shootout): the hand-written and legacy paths.
                "threadgroup_tiled", "simdgroup_matrix")
KNOWN_LAYOUTS = ("nn", "tn", "nt", "tt")          # transpose state of (A, B): n=no-transpose, t=transpose
KNOWN_EPILOGUES = ("none", "relu", "bias", "bias_relu")

# Canonical per-cell CSV column order — the highest-leverage schema.
# The harness writes these columns; analysis reads them. A column with no reader is an orphan.
CELL_CSV_COLUMNS = (
    "path", "dtype_combo", "M", "N", "K", "scope", "layout", "epilogue",
    "run", "gflops", "gpu_ms", "max_rel_err", "checksum",
)

MIN_MEASURED_REPS = 30          # R >= 30 for any cited throughput cell.


class SweepConfigError(Exception):
    """Raised when a sweep config or dtype-tolerance file is malformed or violates a guardrail."""


def operand_dtype(dtype_combo: str) -> str:
    """Extract the A/B operand dtype from a combo like 'e4m3*e4m3->float' (-> 'e4m3').

    Only the input operand width governs the C-007 inner-stride alignment; the accumulator/output
    dtype (after '->') does not. Mixed-operand combos ('e4m3*half->float') use the WIDER-alignment
    (smaller-byte) operand, since both buffers must satisfy their own stride.
    """
    if "->" not in dtype_combo or "*" not in dtype_combo:
        raise SweepConfigError(f"dtype_combo must look like 'A*B->C', got {dtype_combo!r}")
    lhs = dtype_combo.split("->", 1)[0]
    a, b = (s.strip() for s in lhs.split("*", 1))
    for d in (a, b):
        if d not in DTYPE_BYTES:
            raise SweepConfigError(f"unknown operand dtype {d!r} in {dtype_combo!r}")
    # Smaller byte width => larger element-alignment requirement => the binding operand.
    return a if DTYPE_BYTES[a] <= DTYPE_BYTES[b] else b


def inner_alignment_elems(dtype: str) -> int:
    """Inner-dim element multiple required for host-bound tensor_inline (C-007).

    128 bytes / element-bytes: float->32, half/bfloat->64, fp8->128, fp4/int4b->256.
    """
    if dtype not in DTYPE_BYTES:
        raise SweepConfigError(f"unknown dtype {dtype!r}")
    return math.ceil(TENSOR_INLINE_STRIDE_BYTES / DTYPE_BYTES[dtype])


# --- sweep cell / config ---------------------------------------------------------------------

@dataclasses.dataclass(frozen=True)
class SweepCell:
    """One measured cell: a single (path, dtype, shape, scope, layout, epilogue) point."""

    path: str
    dtype_combo: str
    M: int
    N: int
    K: int
    scope: str
    layout: str
    epilogue: str

    def __post_init__(self) -> None:
        if self.path not in KNOWN_PATHS:
            raise SweepConfigError(f"unknown path {self.path!r} (known: {KNOWN_PATHS})")
        if self.scope not in KNOWN_SCOPES:
            raise SweepConfigError(f"unknown scope {self.scope!r}")
        if self.layout not in KNOWN_LAYOUTS:
            raise SweepConfigError(f"unknown layout {self.layout!r}")
        if self.epilogue not in KNOWN_EPILOGUES:
            raise SweepConfigError(f"unknown epilogue {self.epilogue!r}")
        for dim_name in ("M", "N", "K"):
            if getattr(self, dim_name) <= 0:
                raise SweepConfigError(f"{dim_name} must be positive, got {getattr(self, dim_name)}")
        operand_dtype(self.dtype_combo)  # validates the combo

        # C-007 guardrail: host-bound MPP paths need 128-byte-aligned inner strides. K is the inner
        # extent of A and N is the inner extent of B; both row strides must be aligned.
        if self.path in ("mpp-host-bound", "mpp-cooperative-tensor"):
            align = inner_alignment_elems(operand_dtype(self.dtype_combo))
            for dim_name in ("K", "N"):
                v = getattr(self, dim_name)
                if v % align != 0:
                    raise SweepConfigError(
                        f"C-007: {self.dtype_combo} on {self.path} requires {dim_name} a multiple of "
                        f"{align} (128-byte inner stride); got {dim_name}={v}"
                    )

    def csv_prefix(self) -> dict[str, Any]:
        """The cell's identifying columns (everything in CELL_CSV_COLUMNS before per-run metrics)."""
        return {
            "path": self.path, "dtype_combo": self.dtype_combo,
            "M": self.M, "N": self.N, "K": self.K,
            "scope": self.scope, "layout": self.layout, "epilogue": self.epilogue,
        }


@dataclasses.dataclass(frozen=True)
class SweepConfig:
    """A full sweep: the axes plus the measurement policy. `smoke=True` relaxes the R>=30 floor."""

    name: str
    description: str
    paths: tuple[str, ...]
    dtype_combos: tuple[str, ...]
    shapes: tuple[tuple[int, int, int], ...]   # (M, N, K)
    scopes: tuple[str, ...]
    layouts: tuple[str, ...]
    epilogues: tuple[str, ...]
    warmups: int
    reps: int
    seed: int
    input_spec: str
    smoke: bool = False

    def __post_init__(self) -> None:
        if not self.name:
            raise SweepConfigError("SweepConfig.name must be non-empty")
        for axis_name in ("paths", "dtype_combos", "shapes", "scopes", "layouts", "epilogues"):
            if not getattr(self, axis_name):
                raise SweepConfigError(f"SweepConfig.{axis_name} must be non-empty")
        if self.warmups < 1:
            raise SweepConfigError(f"warmups must be >= 1 (discard warmups), got {self.warmups}")
        if not self.smoke and self.reps < MIN_MEASURED_REPS:
            raise SweepConfigError(
                f"reps must be >= {MIN_MEASURED_REPS} for a measured sweep (got {self.reps}); "
                f"set smoke=True only for a liveness run"
            )
        if self.reps < 1:
            raise SweepConfigError(f"reps must be >= 1, got {self.reps}")
        if not self.input_spec:
            raise SweepConfigError("input_spec must be non-empty (pins the data hash)")
        for shape in self.shapes:
            if len(shape) != 3:
                raise SweepConfigError(f"each shape must be (M, N, K), got {shape!r}")
        # Validate every expanded cell eagerly so a bad axis combination fails at load, not mid-sweep.
        for _ in self.cells():
            pass

    def cells(self) -> Iterator[SweepCell]:
        """Expand the cartesian product of all axes into SweepCells (validated on construction)."""
        for path in self.paths:
            for dtype_combo in self.dtype_combos:
                for (M, N, K) in self.shapes:
                    for scope in self.scopes:
                        for layout in self.layouts:
                            for epilogue in self.epilogues:
                                yield SweepCell(path, dtype_combo, M, N, K, scope, layout, epilogue)

    def num_cells(self) -> int:
        return (len(self.paths) * len(self.dtype_combos) * len(self.shapes)
                * len(self.scopes) * len(self.layouts) * len(self.epilogues))

    def to_dict(self) -> dict[str, Any]:
        """Stable dict for config hashing (provenance.compute_config_hash)."""
        d = dataclasses.asdict(self)
        d["shapes"] = [list(s) for s in self.shapes]  # tuples -> lists for canonical JSON
        return d


# --- per-dtype tolerance policy --------------------------------------------------------------

@dataclasses.dataclass(frozen=True)
class DtypeTolerances:
    """Per-dtype checksum tolerance (max relative error vs the float64 reference) + a default."""

    default: float
    by_dtype: Mapping[str, float]

    def tolerance_for(self, dtype_combo: str) -> float:
        """Tolerance keyed by the OPERAND dtype, else the output dtype, else default.

        Operand-first: the lowest-precision operand sets how much accumulation/rounding headroom a
        cell needs, and it is the conservative choice (fp8 keeps its wider tolerance even though the
        output is 'float'). The output dtype is only a fallback for operand dtypes not listed.
        """
        op = operand_dtype(dtype_combo)
        if op in self.by_dtype:
            return self.by_dtype[op]
        out = dtype_combo.split("->", 1)[1].strip() if "->" in dtype_combo else ""
        return self.by_dtype.get(out, self.default)

    @classmethod
    def from_toml(cls, path: str | Path) -> "DtypeTolerances":
        path = Path(path)
        if not path.is_file():
            raise SweepConfigError(f"dtype-tolerance file not found: {path}")
        with path.open("rb") as fh:
            data = tomllib.load(fh)
        if "default" not in data:
            raise SweepConfigError(f"{path} must define a top-level 'default' tolerance key")
        by_dtype = {k: float(v) for k, v in data.items() if k != "default"}
        for dtype in by_dtype:
            if dtype not in DTYPE_BYTES:
                raise SweepConfigError(f"{path}: unknown dtype key {dtype!r} (known: {sorted(DTYPE_BYTES)})")
        return cls(default=float(data["default"]), by_dtype=by_dtype)
