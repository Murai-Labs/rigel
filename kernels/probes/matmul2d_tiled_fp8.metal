// RIGEL fp8 (e4m3) tiled multi-threadgroup matmul2d — same contiguous-tile nt layout as the half
// version (kernels/probes/matmul2d_tiled.metal), for the H-4 fp8-vs-fp16 throughput comparison.
// Operands are e4m3 over `device uchar*` (C-004/C-007); inner dim (= D) must be a multiple of 128
// bytes (C-007). B is pre-transposed to N×K (transpose_right); C is written tile-contiguous as float.
//
//   pack_e4m3      : float buffer -> packed e4m3 bytes (4 floats/thread), so A and B^T can be
//                    quantized on-GPU and the host can reconstruct exact references from the bytes.
//   mm_tiled_fp8   : the tiled GEMM. Same grid/tiling as the half kernel; only the operand dtype +
//                    pointer type (uchar*) differ.
#include <metal_stdlib>
#include <metal_packed_numeric>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

constant constexpr int TM = 64, TN = 64;

kernel void pack_e4m3(device const float* in [[buffer(0)]],
                      device uchar* out       [[buffer(1)]],
                      constant uint& count    [[buffer(2)]],
                      uint t [[thread_position_in_grid]]) {
  const uint base = 4u * t;
  if (base + 3u >= count) return;
  const float4 v = float4(in[base], in[base + 1u], in[base + 2u], in[base + 3u]);
  const auto p = pack<metal_fp8_e4m3_format,
                      rounding_mode::to_nearest_even, saturation_mode::saturate>(v);
  const packed_vec<uchar, 4> s = p.as_storage_type();
  out[base] = s[0]; out[base + 1u] = s[1]; out[base + 2u] = s[2]; out[base + 3u] = s[3];
}

kernel void mm_tiled_fp8(device uchar* A      [[buffer(0)]],   // M×K e4m3 bytes
                         device uchar* Bt     [[buffer(1)]],   // N×K e4m3 bytes (= B transposed)
                         device float* Ctiles [[buffer(2)]],   // (M/TM)*(N/TN) tiles, TM×TN float each
                         constant uint& dim    [[buffer(3)]],
                         uint2 tgid [[threadgroup_position_in_grid]]) {
  const int D = (int)dim;
  const int im = (int)tgid.x, in = (int)tgid.y, tilesN = D / TN;
  device uchar* Aoff = A  + (size_t)im * TM * D;
  device uchar* Boff = Bt + (size_t)in * TN * D;
  device float* Coff = Ctiles + ((size_t)im * tilesN + in) * TM * TN;

  tensor<device metal_fp8_e4m3_format, dextents<int32_t, 2>, tensor_inline> tA(Aoff, dextents<int32_t, 2>(D, TM));
  tensor<device metal_fp8_e4m3_format, dextents<int32_t, 2>, tensor_inline> tB(Boff, dextents<int32_t, 2>(D, TN));
  tensor<device float, dextents<int32_t, 2>, tensor_inline> tC(Coff, dextents<int32_t, 2>(TN, TM));

  constexpr auto desc = matmul2d_descriptor(TM, TN, static_cast<int>(dynamic_extent), false, true);
  matmul2d<desc, execution_simdgroups<4>> op;
  op.run(tA, tB, tC);
}
