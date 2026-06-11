"""Render RIGEL fp8 precision-semantics figures from the probe CSVs.

Inputs (produced by harness/probe/fp8_semantics.mm):
  - fp8-decode.csv      : byte,format,gpu_value,ocp_ref,class,match  (512 rows = 256 x 2 formats)
  - fp8-saturation.csv  : input,e4m3_saturate,e5m2_none,e5m2_saturate

Outputs (PNG):
  - fp8_representable_set.png : positive representable grid (log scale), e4m3 vs e5m2 + max markers
  - fp8_decode_curve.png      : decoded value vs byte pattern (signed, symlog), both formats
  - fp8_saturation_h7.png     : H-7 overflow behavior (input vs output, 3 saturation configs)

Usage:
  python -m rigel_analysis.plot_fp8 <run-dir>
  (expects fp8-decode.csv and fp8-saturation.csv in <run-dir>; writes PNGs there)
"""

from __future__ import annotations

import csv
import math
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless: no display on the research box
import matplotlib.pyplot as plt  # noqa: E402

# OCP fp8 reference maxima — used only to annotate; the GPU values are the source of truth.
E4M3_MAX = 448.0
E5M2_MAX = 57344.0


def _read_decode(path: Path) -> dict[str, list[tuple[int, float]]]:
    """Return {format: [(byte, gpu_value), ...]} from fp8-decode.csv (NaN/Inf preserved as floats)."""
    rows: dict[str, list[tuple[int, float]]] = {"e4m3": [], "e5m2": []}
    with path.open(newline="") as fh:
        for r in csv.DictReader(fh):
            rows[r["format"]].append((int(r["byte"]), float(r["gpu_value"])))
    for fmt in rows:
        rows[fmt].sort(key=lambda t: t[0])
    return rows


def _read_saturation(path: Path) -> list[dict[str, float]]:
    with path.open(newline="") as fh:
        return [{k: float(v) for k, v in r.items()} for r in csv.DictReader(fh)]


def plot_representable_set(decode: dict[str, list[tuple[int, float]]], out: Path) -> None:
    """Positive finite representable values on a log axis — shows grid density and dynamic range."""
    fig, ax = plt.subplots(figsize=(9, 3.2))
    for fmt, y, color in (("e4m3", 1.0, "#1f77b4"), ("e5m2", 0.0, "#d62728")):
        pos = sorted({v for _, v in decode[fmt] if math.isfinite(v) and v > 0.0})
        ax.scatter(pos, [y] * len(pos), s=10, color=color, label=f"{fmt}  ({len(pos)} positive values)")
    ax.axvline(E4M3_MAX, color="#1f77b4", ls="--", lw=0.8, alpha=0.7)
    ax.axvline(E5M2_MAX, color="#d62728", ls="--", lw=0.8, alpha=0.7)
    ax.text(E4M3_MAX, 1.18, "e4m3 max 448", color="#1f77b4", ha="center", fontsize=8)
    ax.text(E5M2_MAX, 0.18, "e5m2 max 57344", color="#d62728", ha="center", fontsize=8)
    ax.set_xscale("log")
    ax.set_yticks([0.0, 1.0])
    ax.set_yticklabels(["e5m2", "e4m3"])
    ax.set_ylim(-0.4, 1.5)
    ax.set_xlabel("representable value (log scale)")
    ax.set_title("M4 Max fp8 positive representable set (measured via metal::unpack) — OCP-conformant")
    ax.legend(loc="lower left", fontsize=8, framealpha=0.9)
    ax.grid(True, axis="x", which="both", alpha=0.25)
    fig.tight_layout()
    fig.savefig(out, dpi=140)
    plt.close(fig)


def plot_decode_curve(decode: dict[str, list[tuple[int, float]]], out: Path) -> None:
    """Decoded value vs raw byte pattern (symlog y) — exposes sign/exponent/mantissa structure."""
    fig, ax = plt.subplots(figsize=(9, 4.0))
    for fmt, color in (("e4m3", "#1f77b4"), ("e5m2", "#d62728")):
        bs = [b for b, v in decode[fmt] if math.isfinite(v)]
        vs = [v for _, v in decode[fmt] if math.isfinite(v)]
        ax.plot(bs, vs, ".", ms=4, color=color, label=fmt)
        # Mark non-finite encodings (NaN/Inf) as ticks along the top.
        nonfin = [b for b, v in decode[fmt] if not math.isfinite(v)]
        ax.scatter(nonfin, [0] * len(nonfin), marker="|", s=120, color=color, alpha=0.5)
    ax.set_yscale("symlog", linthresh=1e-3)
    ax.set_xlabel("byte pattern (0–255)")
    ax.set_ylabel("decoded value (symlog)")
    ax.set_title("M4 Max fp8 decode: value vs byte pattern (| marks = NaN/Inf encodings)")
    ax.legend(loc="upper left", fontsize=9)
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(out, dpi=140)
    plt.close(fig)


def plot_saturation_h7(rows: list[dict[str, float]], out: Path) -> None:
    """H-7: input vs output for the three (format, saturation_mode) configs, finite inputs only."""
    finite = [r for r in rows if math.isfinite(r["input"])]
    xs = [r["input"] for r in finite]
    series = (
        ("e4m3_saturate", "#1f77b4", "o", "e4m3 [saturate] — no Inf, clamps to ±448"),
        ("e5m2_none", "#2ca02c", "s", "e5m2 [none] — overflows to ±Inf (H-7)"),
        ("e5m2_saturate", "#d62728", "^", "e5m2 [saturate] — clamps to ±57344"),
    )
    fig, ax = plt.subplots(figsize=(8.5, 5.0))
    cap = E5M2_MAX * 1.6  # plot Inf just above the e5m2 ceiling so it is visible
    for key, color, marker, label in series:
        ys = []
        for r in finite:
            v = r[key]
            ys.append(math.copysign(cap, v) if math.isinf(v) else v)
        ax.plot(xs, ys, marker=marker, color=color, label=label, lw=1.2, ms=7)
    ax.axhline(cap, color="#2ca02c", ls=":", lw=0.8, alpha=0.6)
    ax.text(xs[0], cap, "±Inf (drawn above ceiling)", color="#2ca02c", fontsize=8, va="bottom")
    ax.set_xscale("symlog", linthresh=1.0)
    ax.set_yscale("symlog", linthresh=1.0)
    ax.set_xlabel("packed input value (symlog)")
    ax.set_ylabel("unpacked output value (symlog)")
    ax.set_title("M4 Max fp8 saturation (H-7): e5m2/none overflows to Inf; e4m3 forced to saturate")
    ax.legend(loc="lower right", fontsize=8.5)
    ax.grid(True, which="both", alpha=0.25)
    fig.tight_layout()
    fig.savefig(out, dpi=140)
    plt.close(fig)


def render_all(run_dir: Path) -> list[Path]:
    decode = _read_decode(run_dir / "fp8-decode.csv")
    sat = _read_saturation(run_dir / "fp8-saturation.csv")
    outputs = [
        run_dir / "fp8_representable_set.png",
        run_dir / "fp8_decode_curve.png",
        run_dir / "fp8_saturation_h7.png",
    ]
    plot_representable_set(decode, outputs[0])
    plot_decode_curve(decode, outputs[1])
    plot_saturation_h7(sat, outputs[2])
    return outputs


def main(argv: list[str]) -> int:
    if len(argv) != 2:
        print(__doc__)
        return 2
    run_dir = Path(argv[1])
    if not run_dir.is_dir():
        print(f"RIGEL: not a directory: {run_dir}", file=sys.stderr)
        return 2
    for p in render_all(run_dir):
        print(f"wrote {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
