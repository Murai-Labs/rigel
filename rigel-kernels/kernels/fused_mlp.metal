// rigel-kernels — fused MLP block for the Metal 4.1 tensor path on Apple Silicon GPUs.
// MIT-licensed. Requires Xcode 27 + macOS 27.0 (Metal 4.1); compile with -std=metal4.1.
//
// Computes one transformer MLP up-projection block, O = GELU(A · Bᵀ + bias), in a SINGLE dispatch.
// The fused kernel runs the GEMM through a Metal 4.1 cooperative_tensor and applies the bias and GELU
// in-register on that fragment before the single device store, so it never round-trips the activation
// through device memory. On an Apple M4 Max this beats the decomposed GEMM→bias→GELU path by +6.5% to
// +12.9% in the cache-resident regime (largest at small/mid sizes; see ../README.md and the RIGEL paper).
//
// CALLING CONVENTION (the nt contiguous-tile layout that tensor_inline can express without MTL4):
//   A      : M×K row-major  (the activations).
//   Bt     : N×K row-major  = B transposed (the weights, pre-transposed once on the host).
//   bias   : length-N float (one value per output column).
//   Ctiles : output, written tile-contiguous as (M/TM)·(N/TN) tiles of TM×TN row-major float; the host
//            scatters tiles back to a dense O if needed (the benchmark checksums in tile order).
//   dim    : the square dimension D = M = N = K. (D must be a multiple of TM = TN = 64.)
// Grid: (D/TM, D/TN) threadgroups, 4 SIMD-groups each.
#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

constant constexpr int TM = 64;   // output tile rows (M)
constant constexpr int TN = 64;   // output tile cols (N)

// GELU, tanh approximation (the standard transformer activation).
static inline float rigel_gelu(float x) {
  const float k = 0.7978845608f;   // sqrt(2/pi)
  return 0.5f * x * (1.0f + precise::tanh(k * (x + 0.044715f * x * x * x)));
}

// ===== The headline kernel: fused GEMM + bias + GELU, one dispatch, one device store =====
kernel void rigel_fused_mlp(device half* A [[buffer(0)]], device half* Bt [[buffer(1)]],
                            device float* Ctiles [[buffer(2)]], constant uint& dim [[buffer(3)]],
                            device const float* bias [[buffer(4)]],
                            uint2 tgid [[threadgroup_position_in_grid]]) {
  const int D = (int)dim;
  const int im = (int)tgid.x, in = (int)tgid.y, tilesN = D / TN;
  device half* Aoff = A + (size_t)im * TM * D;
  device half* Boff = Bt + (size_t)in * TN * D;
  device float* Coff = Ctiles + ((size_t)im * tilesN + in) * TM * TN;
  tensor<device half, dextents<int32_t, 2>, tensor_inline> tA(Aoff, dextents<int32_t, 2>(D, TM));
  tensor<device half, dextents<int32_t, 2>, tensor_inline> tB(Boff, dextents<int32_t, 2>(D, TN));
  tensor<device float, dextents<int32_t, 2>, tensor_inline> tC(Coff, dextents<int32_t, 2>(TN, TM));
  constexpr auto desc = matmul2d_descriptor(TM, TN, static_cast<int>(dynamic_extent), false, true);
  matmul2d<desc, execution_simdgroups<4>> op;
  auto cT = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(tA)>,
                                                           metal::remove_addrspace_t<decltype(tB)>, float>();
  op.run(tA, tB, cT);                                  // C-tile = A·Bᵀ, kept in registers
  const uint cap = (uint)cT.get_capacity();
  for (uint i = 0; i < cap; ++i) {                     // bias + GELU applied in-register on the fragment
    if (cT.is_valid_element(i)) {
      auto mi = cT.get_multidimensional_index(i);      // mi[0] = N-column in this nt/transpose_right config
      cT[i] = rigel_gelu(cT[i] + bias[in * TN + (int)mi[0]]);
    }
  }
  cT.store(tC);                                        // single device write
}

// ===== Reference decomposed path (for the benchmark comparison): GEMM, then bias, then GELU =====
// Stage 1: the bare tiled GEMM C-tile = A·Bᵀ (same nt layout, no epilogue).
kernel void rigel_gemm_nt(device half* A [[buffer(0)]], device half* Bt [[buffer(1)]],
                          device float* Ctiles [[buffer(2)]], constant uint& dim [[buffer(3)]],
                          uint2 tgid [[threadgroup_position_in_grid]]) {
  const int D = (int)dim;
  const int im = (int)tgid.x, in = (int)tgid.y, tilesN = D / TN;
  device half* Aoff = A + (size_t)im * TM * D;
  device half* Boff = Bt + (size_t)in * TN * D;
  device float* Coff = Ctiles + ((size_t)im * tilesN + in) * TM * TN;
  tensor<device half, dextents<int32_t, 2>, tensor_inline> tA(Aoff, dextents<int32_t, 2>(D, TM));
  tensor<device half, dextents<int32_t, 2>, tensor_inline> tB(Boff, dextents<int32_t, 2>(D, TN));
  tensor<device float, dextents<int32_t, 2>, tensor_inline> tC(Coff, dextents<int32_t, 2>(TN, TM));
  constexpr auto desc = matmul2d_descriptor(TM, TN, static_cast<int>(dynamic_extent), false, true);
  matmul2d<desc, execution_simdgroups<4>> op;
  op.run(tA, tB, tC);
}

// Stage 2: add the per-column bias over the tile-contiguous C (a device read + write).
kernel void rigel_bias_add(device float* Ctiles [[buffer(0)]], constant uint& dim [[buffer(1)]],
                           device const float* bias [[buffer(2)]], uint2 gid [[thread_position_in_grid]]) {
  const int D = (int)dim, r = (int)gid.y, c = (int)gid.x;
  if (r >= D || c >= D) return;
  const int im = r / TM, in = c / TN, lr = r % TM, lc = c % TN, tilesN = D / TN;
  device float* p = Ctiles + ((size_t)im * tilesN + in) * TM * TN + (size_t)lr * TN + lc;
  *p += bias[c];
}

// Stage 3: apply GELU in place over the tile-contiguous C (another device read + write).
kernel void rigel_gelu_inplace(device float* Ctiles [[buffer(0)]], constant uint& dim [[buffer(1)]],
                               uint2 gid [[thread_position_in_grid]]) {
  const int D = (int)dim, r = (int)gid.y, c = (int)gid.x;
  if (r >= D || c >= D) return;
  const int im = r / TM, in = c / TN, lr = r % TM, lc = c % TN, tilesN = D / TN;
  device float* p = Ctiles + ((size_t)im * tilesN + in) * TM * TN + (size_t)lr * TN + lc;
  *p = rigel_gelu(*p);
}
