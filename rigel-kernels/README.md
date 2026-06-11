# rigel-kernels

Hand-tuned [Metal 4.1](https://developer.apple.com/metal/) tensor-path kernels for Apple Silicon GPUs,
built on the characterization in the [RIGEL paper](../paper/). MIT-licensed.

## What's here

A **fused MLP block** — `O = GELU(A · Bᵀ + bias)` — computed in a **single GPU dispatch**. The kernel runs
the matrix multiply through a Metal 4.1 `cooperative_tensor` and applies the bias and GELU activation
**in-register on that fragment**, storing the result to device memory exactly once. The conventional
("decomposed") way runs three dispatches — a GEMM, then a bias-add, then a GELU pass — and round-trips the
intermediate tile through device memory twice.

On an **Apple M4 Max**, fusing the epilogue this way beats the decomposed path by **+6.5% to +12.9%** in
the cache-resident regime, clearing a pre-registered 1.10× win bar at `D ≤ 1024` (the size range that
matters for LLM inference, where the matmul is small enough that the saved `O(n²)` activation round-trips
are a meaningful fraction of the work). The win shrinks as `O(n³)` GEMM compute comes to dominate at large
`D`. See §5 of the paper for the full measurement and the cheap-baseline gate behind the claim.

## Requirements

- **Xcode 27 + macOS 27.0** (Metal 4.1). A Metal 4.1 binary will not load on macOS 26.5; this is the
  version gate documented in the paper. Earlier Xcode toolchains emit Metal 4.0 and cannot compile these
  kernels.
- An Apple Silicon GPU. Measured on M4 Max (40 GPU cores); the win is reported on that chip only.

## Build and benchmark

```bash
# If Xcode 27 is the active developer dir:
make bench

# Otherwise point at it explicitly:
make bench DEVELOPER_DIR=/path/to/Xcode.app/Contents/Developer

# Sweep sizes (the win is largest small, shrinks large):
make bench D=512    # cache-resident, variance-prone (GPU clock is bimodal here; see paper §3)
make bench D=1024   # default; clears the 1.10x bar
make bench D=2048   # win shrinks as compute dominates
```

The benchmark builds the same MLP block both ways, checks **both** bit-for-bit against a float64 CPU
reference before timing, then reports the median over `REPS` runs and the fused speedup. Example output:

```
rigel-kernels fused MLP — device=Apple M4 Max  D=1024  reps=100
  fused       median 0.1752 ms   checksum PASS (rel_err=0)
  decomposed  median 0.1978 ms   checksum PASS (rel_err=0)
  => fused is +12.9% vs decomposed  (clears the 1.10x ship bar)
```

## Using the kernel

The kernel (`kernels/fused_mlp.metal`, function `rigel_fused_mlp`) uses the **nt contiguous-tile layout**
that lets `tensor_inline` tile a GEMM without the host-bound `MTLTensor`/MTL4 stack:

- `A` — `M×K` row-major (activations).
- `Bt` — `N×K` row-major, i.e. the weights **pre-transposed** once on the host.
- `bias` — length-`N` float, one value per output column.
- `Ctiles` — output, written tile-contiguous as `(M/TM)·(N/TN)` tiles of `TM×TN` float (`TM = TN = 64`);
  scatter the tiles back to a dense matrix on the host if you need row-major `O`.
- `dim` — the square dimension `D = M = N = K`, a multiple of 64.

Dispatch `(D/64, D/64)` threadgroups of 4 SIMD-groups each. `bench/bench.mm` is a complete, copyable
example of the host side, including the decomposed reference path.

## How it works

Routing a *bare* GEMM through a `cooperative_tensor` destination is no faster than a host-bound GEMM —
the single `matmul2d` call already keeps the result in registers, so there is no per-contraction round
trip to skip. The win comes from the **epilogue**: because the GEMM result is already a register fragment,
adding the bias and applying GELU in place (indexing the fragment via the recovered `cooperative_tensor`
layout, paper §7) and storing once avoids the two extra device read/write passes the decomposed path
pays. Each avoided pass is `O(n²)` of memory traffic, which is why the win is largest for small matrices.

The same idea does **not** carry over to attention: fusing softmax forces the matmuls off the matrix units
onto scalar code and loses. Cooperative-tensor fusion pays off for cheap epilogues that keep the matrix
units busy, not for fusions that replace them (paper §8).

## Reproducibility & citation

Every number here is reproduced by the benchmark above from committed code. The kernel and result come
from the RIGEL characterization paper (`../paper/`); please cite it if you use these kernels.

## License

MIT — see [`LICENSE`](LICENSE).
