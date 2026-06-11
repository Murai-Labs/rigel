// RIGEL fp8 matmul2d correctness + accumulator probe (Metal 4.1, macOS 27).
// e4m3 x e4m3 -> float MPP matmul2d at M=N=K=128 on M4 Max. Two kernels:
//
//   pack_e4m3   : convert a device float buffer to packed e4m3 bytes (4 floats/thread via
//                 metal::pack). Lets the host generate fp8 inputs whose EXACT decoded values it
//                 can reconstruct (via the OCP decode it already verified), so the float64 GEMM
//                 reference uses identical fp8 operands and the checksum isolates ACCUMULATION
//                 correctness (H-2: does the fp8 path accumulate in >= float precision?).
//
//   matmul2d_fp8_128 : the fp8 GEMM. Inner dim K=128 satisfies the hidden 128-byte stride alignment
//                 that fp8 host-bound tensor_inline requires (1 byte/elem -> inner extent mult of 128;
//                 half needs 64, float needs 32). Operand pointers are device uchar* (the fp8
//                 tensor_inline data_handle_type), NOT device metal_fp8_e4m3_format*.
#include <metal_stdlib>
#include <metal_packed_numeric>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

constant constexpr int FP8_MM_DIM = 128;  // M = N = K; 128 fp8 bytes/row = 128-byte aligned stride.

// Pack `count` floats (count multiple of 4) into e4m3 bytes. One thread per 4 elements.
kernel void pack_e4m3(device const float* in [[buffer(0)]],
                      device uchar* out       [[buffer(1)]],
                      constant uint& count    [[buffer(2)]],
                      uint t [[thread_position_in_grid]]) {
  const uint base = 4u * t;
  if (base + 3u >= count) return;
  const float4 v = float4(in[base + 0u], in[base + 1u], in[base + 2u], in[base + 3u]);
  const auto p = pack<metal_fp8_e4m3_format,
                      rounding_mode::to_nearest_even, saturation_mode::saturate>(v);
  const packed_vec<uchar, 4> s = p.as_storage_type();
  out[base + 0u] = s[0]; out[base + 1u] = s[1]; out[base + 2u] = s[2]; out[base + 3u] = s[3];
}

kernel void matmul2d_fp8_128(device uchar* A [[buffer(0)]],
                             device uchar* B [[buffer(1)]],
                             device float* C [[buffer(2)]]) {
  constexpr int M = FP8_MM_DIM, N = FP8_MM_DIM, K = FP8_MM_DIM;
  tensor<device metal_fp8_e4m3_format, extents<int32_t, M, K>, tensor_inline> tA(A, extents<int32_t, M, K>());
  tensor<device metal_fp8_e4m3_format, extents<int32_t, K, N>, tensor_inline> tB(B, extents<int32_t, K, N>());
  tensor<device float, extents<int32_t, M, N>, tensor_inline> tC(C, extents<int32_t, M, N>());
  constexpr auto desc = matmul2d_descriptor(M, N, K);
  matmul2d<desc, execution_simdgroups<1>> op;
  op.run(tA, tB, tC);
}
