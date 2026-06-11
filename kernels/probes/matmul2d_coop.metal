// RIGEL cooperative_tensor-destination GEMM (RQ4b) — compares routing the matmul2d result through a
// cooperative_tensor (in-register, fuse epilogue, single device store) vs the host-bound device-tensor
// path, and a fused GEMM+bias vs the decomposed (GEMM then separate bias-add) path. Same contiguous-tile
// nt layout as kernels/probes/matmul2d_tiled.metal (B pre-transposed N×K, C written tile-contiguous).
#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

constant constexpr int TM = 64, TN = 64;

// --- pure coop-destination GEMM: op.run into a cooperative_tensor, then store once to device ---
kernel void mm_coop(device half* A [[buffer(0)]], device half* Bt [[buffer(1)]],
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
  auto cT = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(tA)>,
                                                           metal::remove_addrspace_t<decltype(tB)>, float>();
  op.run(tA, tB, cT);     // mode::multiply overwrites — no zero-init needed
  cT.store(tC);
}

// --- fused coop GEMM + bias (epilogue in-register, single device store) ---
//     bias is per output column (length N); applied via the recovered fragment layout (H-3).
kernel void mm_coop_bias(device half* A [[buffer(0)]], device half* Bt [[buffer(1)]],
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
  op.run(tA, tB, cT);
  const uint cap = (uint)cT.get_capacity();
  for (uint i = 0; i < cap; ++i) {
    if (cT.is_valid_element(i)) {
      auto mi = cT.get_multidimensional_index(i);   // for this nt config, mi[0] = N-col, mi[1] = M-row
      const int globalCol = in * TN + (int)mi[0];
      cT[i] += bias[globalCol];                       // fuse: add bias in-register before the store
    }
  }
  cT.store(tC);
}

// --- decomposed baseline: separate bias-add over a tile-contiguous C (reads + writes device C) ---
kernel void bias_add_tiles(device float* Ctiles [[buffer(0)]], constant uint& dim [[buffer(1)]],
                           device const float* bias [[buffer(2)]],
                           uint2 gid [[thread_position_in_grid]]) {
  const int D = (int)dim;
  const int r = (int)gid.y, c = (int)gid.x;           // global (row, col)
  if (r >= D || c >= D) return;
  const int im = r / TM, in = c / TN, lr = r % TM, lc = c % TN, tilesN = D / TN;
  device float* p = Ctiles + ((size_t)im * tilesN + in) * TM * TN + (size_t)lr * TN + lc;
  *p += bias[c];
}

// --- RQ11: GELU (tanh approximation, the transformer FFN activation) ---
static inline float gelu(float x) {
  const float k = 0.7978845608f;   // sqrt(2/pi)
  return 0.5f * x * (1.0f + precise::tanh(k * (x + 0.044715f * x * x * x)));
}

// FUSED MLP block: coop GEMM + bias + GELU in-register, a SINGLE device store (no round-trips).
kernel void mm_coop_bias_gelu(device half* A [[buffer(0)]], device half* Bt [[buffer(1)]],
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
  op.run(tA, tB, cT);
  const uint cap = (uint)cT.get_capacity();
  for (uint i = 0; i < cap; ++i) {
    if (cT.is_valid_element(i)) {
      auto mi = cT.get_multidimensional_index(i);     // mi[0] = N-col in this nt config
      cT[i] = gelu(cT[i] + bias[in * TN + (int)mi[0]]);
    }
  }
  cT.store(tC);
}

// decomposed activation pass: GELU in-place over tile-contiguous C (another device read+write).
kernel void gelu_tiles(device float* Ctiles [[buffer(0)]], constant uint& dim [[buffer(1)]],
                       uint2 gid [[thread_position_in_grid]]) {
  const int D = (int)dim;
  const int r = (int)gid.y, c = (int)gid.x;
  if (r >= D || c >= D) return;
  const int im = r / TM, in = c / TN, lr = r % TM, lc = c % TN, tilesN = D / TN;
  device float* p = Ctiles + ((size_t)im * tilesN + in) * TM * TN + (size_t)lr * TN + lc;
  *p = gelu(*p);
}
