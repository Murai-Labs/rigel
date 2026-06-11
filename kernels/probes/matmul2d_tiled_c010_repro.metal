// RIGEL tiled multi-threadgroup matmul2d (Metal 4.1/4.0) — the real device-throughput GEMM.
// Each threadgroup computes a TM×TN output tile with 4 SIMD-groups; matmul2d_descriptor's k =
// dynamic_extent makes the op loop over the full K internally (mode::multiply, so C = A*B and C
// need not be pre-zeroed). Square M=N=K=dim (dim a multiple of TM and TN). Operands are built as
// tensor_inline over device buffers (C-004) and sliced per tile.
//
// Dispatch (host): grid = MTLSize(dim/TM, dim/TN, 1); threadsPerThreadgroup = (execWidth*4, 1, 1).
// Slicing derived from first principles for NN row-major (A: M×K, B: K×N, C: M×N) and VERIFIED by
// the float64 checksum in harness/sweep/matmul2d_tiled.mm.
#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

constant constexpr int TM = 64;   // output tile rows (M)
constant constexpr int TN = 64;   // output tile cols (N) — symmetric 64×64 tile, 4 simdgroups

kernel void mm_tiled_half(device half*  A   [[buffer(0)]],
                          device half*  B   [[buffer(1)]],
                          device float* C   [[buffer(2)]],
                          constant uint& dim [[buffer(3)]],
                          uint2 tgid [[threadgroup_position_in_grid]]) {
  const int D = (int)dim;
  tensor<device half,  dextents<int32_t, 2>, tensor_inline> tA(A, dextents<int32_t, 2>(D, D));
  tensor<device half,  dextents<int32_t, 2>, tensor_inline> tB(B, dextents<int32_t, 2>(D, D));
  tensor<device float, dextents<int32_t, 2>, tensor_inline> tC(C, dextents<int32_t, 2>(D, D));

  constexpr auto desc = matmul2d_descriptor(TM, TN, static_cast<int>(dynamic_extent));
  matmul2d<desc, execution_simdgroups<4>> op;

  // NEGATIVE RESULT (C-010): dynamic slice() on a tensor_inline does NOT offset the op's READS — only
  // the (0,0) tile computes correctly; every offset tile reads the same wrong region. tensor_inline
  // also has NO static_slice member (the doc's high-perf tiling example uses static_slice on HOST-BOUND
  // tensors). => MPP matmul2d tiling requires host-bound MTLTensors; this kernel is kept as the
  // C-010 reproducer, not a working tiled GEMM.
  auto mA = tA.slice(tgid.x * TM, 0);
  auto mB = tB.slice(0, tgid.y * TN);
  auto mC = tC.slice(tgid.x * TM, tgid.y * TN);
  op.run(mA, mB, mC);
}
