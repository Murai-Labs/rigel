// RIGEL dispatch smoke kernel: C(MxN) = A(MxK) . B(KxN), half x half -> float, 64^3,
// single simdgroup. Builds tensor_inline views over host-bound device buffers.
#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

kernel void matmul2d_64(device half*  A [[buffer(0)]],
                        device half*  B [[buffer(1)]],
                        device float* C [[buffer(2)]]) {
  constexpr int M = 64, N = 64, K = 64;
  tensor<device half,  extents<int32_t, M, K>, tensor_inline> tA(A, extents<int32_t, M, K>());
  tensor<device half,  extents<int32_t, K, N>, tensor_inline> tB(B, extents<int32_t, K, N>());
  tensor<device float, extents<int32_t, M, N>, tensor_inline> tC(C, extents<int32_t, M, N>());
  constexpr auto desc = matmul2d_descriptor(M, N, K);
  matmul2d<desc, execution_simdgroups<1>> op;
  op.run(tA, tB, tC);
}
