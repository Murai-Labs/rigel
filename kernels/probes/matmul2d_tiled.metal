// RIGEL tiled multi-threadgroup matmul2d — contiguous-tile layout that tensor_inline CAN express,
// sidestepping the host-bound-MTLTensor/MTL4 requirement of C-010.
//
// C-010 showed tensor_inline can't tile because B's column-tile and C's output-tile are STRIDED.
// Fix: choose a layout where every per-threadgroup tile is a CONTIGUOUS block:
//   - A : M×K row-major. A-tile = TM full rows  -> contiguous at A + im*TM*K.
//   - B : provided PRE-TRANSPOSED as N×K (Bt[n][k] = B[k][n]); the N-tile = TN full rows of Bt
//         -> contiguous at Bt + in*TN*K. The op uses transpose_right=true to contract over K.
//   - C : written tile-contiguous to Ctiles[tileIdx] (TM×TN per slot), scattered/checksummed off-GPU.
// Each tile is then a plain tensor_inline over an offset pointer (no slice()). Correctness is the
// arbiter — verified by the float64 checksum in harness/sweep/matmul2d_tiled.mm.
#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

constant constexpr int TM = 64;   // output tile rows (M)
constant constexpr int TN = 64;   // output tile cols (N)

kernel void mm_tiled_half(device half*  A      [[buffer(0)]],   // M×K row-major
                          device half*  Bt     [[buffer(1)]],   // N×K row-major (= B transposed)
                          device float* Ctiles [[buffer(2)]],   // (M/TM)*(N/TN) tiles, each TM×TN row-major
                          constant uint& dim    [[buffer(3)]],
                          uint2 tgid [[threadgroup_position_in_grid]]) {
  const int D = (int)dim;
  const int im = (int)tgid.x;                 // M-tile index
  const int in = (int)tgid.y;                 // N-tile index
  const int tilesN = D / TN;

  device half*  Aoff = A  + (size_t)im * TM * D;
  device half*  Boff = Bt + (size_t)in * TN * D;
  device float* Coff = Ctiles + ((size_t)im * tilesN + in) * TM * TN;

  // tensor_inline(ptr, extents): dim0 contiguous (stride 1), dim1 stride = extent0.
  tensor<device half,  dextents<int32_t, 2>, tensor_inline> tA(Aoff, dextents<int32_t, 2>(D, TM));
  tensor<device half,  dextents<int32_t, 2>, tensor_inline> tB(Boff, dextents<int32_t, 2>(D, TN));
  tensor<device float, dextents<int32_t, 2>, tensor_inline> tC(Coff, dextents<int32_t, 2>(TN, TM));

  // transpose_left=false, transpose_right=true (B supplied as N×K). k = dynamic_extent -> internal K loop.
  constexpr auto desc = matmul2d_descriptor(TM, TN, static_cast<int>(dynamic_extent), false, true);
  matmul2d<desc, execution_simdgroups<4>> op;
  op.run(tA, tB, tC);
}
