# RIGEL reproducibility + verification targets (TASK G2.006).
# `make reproduce` regenerates every committed figure from its committed CSV and re-runs the
# float64 checksum gate — all from committed data + fixed seeds, NO GPU required. This is the
# Reproducibility: every figure regenerates from a committed CSV (no GPU needed).
#
# GPU-touching targets (build/run the harness) are deliberately separate and need the Metal
# toolchain; `reproduce` does not.

PY := analysis/.venv/bin/python
DEV ?= /Users/murai-labs/Downloads/Xcode-beta.app/Contents/Developer

.PHONY: reproduce figures gate test help

help:
	@echo "RIGEL targets:"
	@echo "  make reproduce  - regenerate all figures from committed CSVs + run the checksum gate (no GPU)"
	@echo "  make figures    - regenerate figures only"
	@echo "  make gate       - re-verify the per-cell checksum CSVs against the tolerance policy"
	@echo "  make test       - run the analysis test suite"

reproduce: figures gate
	@echo "OK: figures regenerated and checksum gate passed from committed data."

figures:
	$(PY) -m rigel_analysis.plot_fp8 runs/phase0-fp8-semantics-001
	$(PY) -m rigel_analysis.plot_fp8_matmul runs/phase0-fp8-matmul-001
	$(PY) -m rigel_analysis.plot_timing runs/phase1-pipeline-smoke-001
	$(PY) -m rigel_analysis.plot_throughput runs/phase1-tiled-half-001
	$(PY) -m rigel_analysis.h4_verdict runs/phase1-tiled-half-001 runs/phase1-tiled-fp8-001 runs/phase1-tiled-fp8-001/h4_fp8_vs_fp16.png
	$(PY) -m rigel_analysis.plot_shootout runs/phase1-shootout-001/gemm_shootout.png naive=runs/phase1-baseline-B-naive-001 simdgroup_matrix=runs/phase1-baseline-C-simdgroup-001 MPP_fp16=runs/phase1-tiled-half-001 MPP_fp8=runs/phase1-tiled-fp8-001
	$(PY) -m rigel_analysis.plot_h1_power runs/phase1-h1-power-001
	$(PY) -m rigel_analysis.plot_ioreport runs/phase1-h1-ioreport-001
	$(PY) -m rigel_analysis.plot_coop_layout runs/phase3-coop-layout-001/coop_32x32_sg1.csv runs/phase3-coop-layout-001/coop_layout_32x32.png
	$(PY) -m rigel_analysis.plot_rq4b runs/phase3-coop-gemm-001
	$(PY) -m rigel_analysis.plot_rq11 runs/phase3-fused-mlp-001 runs/phase3-coop-gemm-001
	$(PY) -m rigel_analysis.plot_attention runs/phase3-attention-001
	$(PY) -m rigel_analysis.plot_h5 runs/phase1-h5-bimodal-001

gate:
	$(PY) -c "from rigel_analysis.sweep_config import DtypeTolerances; \
from rigel_analysis.checksum import gate_csv; \
import sys; \
tol = DtypeTolerances.from_toml('configs/dtype-tolerances.toml'); \
rep = gate_csv('runs/phase1-pipeline-smoke-001/cells.csv', tol); \
print('checksum gate:', rep); \
sys.exit(0 if rep.all_pass else 1)"

test:
	cd analysis && .venv/bin/python -m pytest -q
