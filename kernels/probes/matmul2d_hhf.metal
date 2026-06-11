#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;
kernel void matmul_hhf(tensor<device half,  dextents<int32_t,2>> A,
                       tensor<device half,  dextents<int32_t,2>> B,
                       tensor<device float, dextents<int32_t,2>> C,
                       uint2 tgid [[threadgroup_position_in_grid]]) {
  constexpr auto desc = matmul2d_descriptor(64, 64, 64);
  matmul2d<desc, execution_simdgroups<1>> op;
  auto tA = A.slice(0, tgid.y*64);
  auto tB = B.slice(tgid.x*64, 0);
  auto tC = C.slice(tgid.x*64, tgid.y*64);
  op.run(tA, tB, tC);
}
