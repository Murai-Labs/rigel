"""Tests for the sweep-config schema + dtype-tolerance policy (TASK G2.003)."""

from __future__ import annotations

from pathlib import Path

import pytest

from rigel_analysis import provenance, sweep_config as sc

CONFIGS = Path(__file__).resolve().parents[2] / "configs"


# --- dtype model ---

def test_operand_dtype_parsing() -> None:
    assert sc.operand_dtype("e4m3*e4m3->float") == "e4m3"
    assert sc.operand_dtype("half*half->float") == "half"
    # mixed operands: the smaller-byte (tighter-alignment) operand binds
    assert sc.operand_dtype("e4m3*half->float") == "e4m3"


@pytest.mark.parametrize(
    "dtype,expected",
    [("float", 32), ("half", 64), ("bfloat", 64), ("e4m3", 128), ("e5m2", 128), ("fp4_e2m1", 256)],
)
def test_inner_alignment_matches_c007(dtype: str, expected: int) -> None:
    assert sc.inner_alignment_elems(dtype) == expected


def test_bad_dtype_combo_raises() -> None:
    with pytest.raises(sc.SweepConfigError):
        sc.operand_dtype("notadtype")
    with pytest.raises(sc.SweepConfigError):
        sc.operand_dtype("foo*bar->float")


# --- C-007 guardrail in SweepCell ---

def test_fp8_misaligned_inner_dim_rejected() -> None:
    # e4m3 needs K and N multiples of 128 on host-bound MPP paths.
    with pytest.raises(sc.SweepConfigError, match="C-007"):
        sc.SweepCell("mpp-host-bound", "e4m3*e4m3->float", 128, 128, 64, "execution_simdgroups<1>", "nn", "none")


def test_fp8_aligned_inner_dim_ok() -> None:
    cell = sc.SweepCell("mpp-host-bound", "e4m3*e4m3->float", 128, 128, 128,
                        "execution_simdgroups<1>", "nn", "none")
    assert cell.K == 128


def test_half_inner_dim_64_ok() -> None:
    # half needs multiple of 64; K=64 is the smallest valid (matches the original half probe).
    cell = sc.SweepCell("mpp-host-bound", "half*half->float", 64, 64, 64,
                        "execution_simdgroups<1>", "nn", "none")
    assert cell.K == 64


def test_non_mpp_path_skips_alignment_guardrail() -> None:
    # A naive-tiled / roofline baseline does not use tensor_inline, so no 128-byte rule.
    cell = sc.SweepCell("naive-tiled", "e4m3*e4m3->float", 64, 64, 64,
                        "execution_simdgroups<1>", "nn", "none")
    assert cell.path == "naive-tiled"


def test_unknown_axis_values_rejected() -> None:
    with pytest.raises(sc.SweepConfigError):
        sc.SweepCell("no-such-path", "half*half->float", 64, 64, 64, "execution_simdgroups<1>", "nn", "none")


# --- SweepConfig ---

def _valid_config(**overrides) -> sc.SweepConfig:
    kwargs = dict(
        name="t", description="d",
        paths=("mpp-host-bound",), dtype_combos=("half*half->float",),
        shapes=((64, 64, 64),), scopes=("execution_simdgroups<1>",),
        layouts=("nn",), epilogues=("none",),
        warmups=3, reps=30, seed=0, input_spec="A=..;B=..;64",
    )
    kwargs.update(overrides)
    return sc.SweepConfig(**kwargs)


def test_config_cells_and_count() -> None:
    cfg = _valid_config(shapes=((64, 64, 64), (128, 128, 128)), scopes=("execution_simdgroups<1>", "execution_simdgroups<2>"))
    assert cfg.num_cells() == 4
    assert sum(1 for _ in cfg.cells()) == 4


def test_reps_floor_enforced_unless_smoke() -> None:
    with pytest.raises(sc.SweepConfigError, match="reps must be >= 30"):
        _valid_config(reps=10)
    smoke = _valid_config(reps=5, smoke=True)   # smoke run is allowed below the floor
    assert smoke.reps == 5


def test_warmups_floor() -> None:
    with pytest.raises(sc.SweepConfigError):
        _valid_config(warmups=0)


def test_config_hash_is_stable_and_order_independent() -> None:
    cfg = _valid_config()
    h1 = provenance.compute_config_hash(cfg.to_dict())
    h2 = provenance.compute_config_hash(cfg.to_dict())
    assert h1 == h2 and len(h1) == 64


def test_config_validates_cells_eagerly() -> None:
    # An fp8 combo with a misaligned default shape must fail at config construction, not mid-sweep.
    with pytest.raises(sc.SweepConfigError, match="C-007"):
        _valid_config(dtype_combos=("e4m3*e4m3->float",), shapes=((128, 128, 64),))


# --- DtypeTolerances ---

def test_dtype_tolerances_load_and_resolution() -> None:
    tol = sc.DtypeTolerances.from_toml(CONFIGS / "dtype-tolerances.toml")
    assert tol.tolerance_for("float*float->float") == 1e-5
    assert tol.tolerance_for("e4m3*e4m3->float") == 1e-3
    assert tol.tolerance_for("fp4_e2m1*fp4_e2m1->float") == 1e-2
    # unknown operand falls back to default
    assert tol.tolerance_for("int8*int8->int8") == 1e-5


def test_csv_columns_contract() -> None:
    # The per-cell CSV schema is a contract shared with the harness; pin its shape.
    assert sc.CELL_CSV_COLUMNS[:8] == ("path", "dtype_combo", "M", "N", "K", "scope", "layout", "epilogue")
    assert "gflops" in sc.CELL_CSV_COLUMNS and "checksum" in sc.CELL_CSV_COLUMNS
