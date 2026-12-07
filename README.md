# RIGEL

[![arXiv](https://img.shields.io/badge/arXiv-2606.12765-b31b1b.svg)](https://arxiv.org/abs/2606.12765)

**Characterizing and optimizing the Metal 4.1 tensor compute path on Apple Silicon GPUs.**

Apple's Metal 4.1 exposes a tensor compute path — the Metal Performance Primitives `matmul2d` operation
over `cooperative_tensor` fragments — whose *interface* is documented but whose *hardware behavior is
hidden*: the specification never says whether a data-type row is accelerated, where the operation
executes, what its accumulator width is, or how it partitions matrix fragments across threads. RIGEL
recovers those facts empirically on an Apple M4 Max, and turns them into a faster hand-tuned kernel.

This repository accompanies the paper (`paper/`) and contains everything needed to reproduce it.

## Headline findings (on Apple M4 Max)

- **fp8 (E4M3) `matmul2d` is emulated, not accelerated** — it sustains 0.94x the throughput of fp16
  despite reading half the operand bytes, so on M4 it is a memory-footprint feature, not a speed feature.
- **`matmul2d` runs on the GPU shader cores** with no dedicated matrix datapath (a three-signal result:
  throughput ceiling, comparison vs `simdgroup_matrix`, and per-rail power).
- **The accumulator is at least fp32**, and the opaque 8x8 `cooperative_tensor` fragment layout is
  reconstructed.
- **A fused GEMM + bias + GELU kernel beats the decomposed path by +6.5% to +12.9%** in the
  cache-resident regime (see `rigel-kernels/`).

## What's here

| Path | What it is |
|------|------------|
| `paper/` | The paper (LaTeX source + figures). Build with `tectonic main.tex`. |
| `rigel-kernels/` | MIT-licensed hand-tuned Metal kernels — the fused MLP block. `make bench`. |
| `kernels/`, `harness/` | The microbenchmark suite (Metal kernels + Objective-C++ hosts). |
| `analysis/` | The Python analysis layer (checksum gate, provenance, plotting). |
| `runs/` | Per-cell CSVs, provenance manifests, and the figures — the citable results. |
| `CONSTRAINTS.md` | The constraint catalog: every hidden/contradicted finding with its class and evidence. |
| `Makefile` | `make reproduce` regenerates every figure from a committed CSV (no GPU needed). |

## Requirements

- **Xcode 27 + macOS 27.0** (Metal 4.1) to compile and run the kernels. A Metal 4.1 binary will not load
  on earlier macOS. Measured on an Apple M4 Max (40 GPU cores).
- Python 3.11+ for the analysis layer (`analysis/`).

## Reproduce

```bash
# Regenerate every figure from the committed CSVs (no GPU):
make reproduce

# Build + benchmark the fused kernel (needs Xcode 27):
cd rigel-kernels && make bench DEVELOPER_DIR=/path/to/Xcode.app/Contents/Developer
```

## Citation

```bibtex
@misc{kumaresan2026rigel,
  title         = {Rigel: Reverse-Engineering the Metal 4.1 Tensor Compute Path on the Apple M4 Max GPU},
  author        = {Kumaresan, Ramchand},
  year          = {2026},
  eprint        = {2606.12765},
  archivePrefix = {arXiv},
  url           = {https://arxiv.org/abs/2606.12765}
}
```

## License

MIT — see [`LICENSE`](LICENSE).
