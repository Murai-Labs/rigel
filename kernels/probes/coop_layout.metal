// RIGEL cooperative_tensor fragment-layout dump (RQ4 / H-3) — recovers the OPAQUE partition of a
// matmul2d destination cooperative_tensor across threads, which the v4.1 PDF refuses to specify
// (§2.22.3.1 "opaque", "device specific"). For each thread in the op's execution scope, dumps its
// per-thread slot capacity and, for every valid slot, the (row,col) of the output tile it owns —
// via get_capacity() + is_valid_element() + get_multidimensional_index(). No GEMM is run; this is a
// pure layout query. Host (harness/probe/coop_layout.mm) reconstructs the (thread,slot)->(i,j) map.
//
// Output buffer per thread t (stride = 1 + 2*MAXSLOTS ints): [0]=capacity, then (row,col) pairs.
#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

constant constexpr int MAXSLOTS = 64;
constant constexpr int STRIDE = 1 + 2 * MAXSLOTS;

// Dump one (m x n) tile under execution_simdgroups<SG>. A/B are dummy buffers (types only).
template <int M, int N, int SG>
static void dump(device half* A, device half* B, device int* out, uint tid) {
  tensor<device half, dextents<int32_t, 2>, tensor_inline> tA(A, dextents<int32_t, 2>(M, M));
  tensor<device half, dextents<int32_t, 2>, tensor_inline> tB(B, dextents<int32_t, 2>(M, N));
  constexpr auto desc = matmul2d_descriptor(M, N, static_cast<int>(dynamic_extent));
  matmul2d<desc, execution_simdgroups<SG>> op;
  auto cT = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(tA)>,
                                                           metal::remove_addrspace_t<decltype(tB)>, float>();
  const uint cap = (uint)cT.get_capacity();
  out[tid * STRIDE + 0] = (int)cap;
  for (uint i = 0; i < cap && i < (uint)MAXSLOTS; ++i) {
    int row = -1, col = -1;
    if (cT.is_valid_element(i)) {
      auto mi = cT.get_multidimensional_index(i);
      row = (int)mi[0];
      col = (int)mi[1];
    }
    out[tid * STRIDE + 1 + i * 2 + 0] = row;
    out[tid * STRIDE + 1 + i * 2 + 1] = col;
  }
}

kernel void coop_32x32_sg1(device half* A [[buffer(0)]], device half* B [[buffer(1)]],
                           device int* out [[buffer(2)]], uint tid [[thread_index_in_threadgroup]]) {
  dump<32, 32, 1>(A, B, out, tid);
}

// --- RQ9 lever: dump the INPUT (left/right operand) fragment layouts — how MPP wants A/B partitioned ---
template <typename CT>
static void dump_ct(thread CT& cT, device int* out, uint tid) {
  const uint cap = (uint)cT.get_capacity();
  out[tid * STRIDE + 0] = (int)cap;
  for (uint i = 0; i < cap && i < (uint)MAXSLOTS; ++i) {
    int row = -1, col = -1;
    if (cT.is_valid_element(i)) {
      auto mi = cT.get_multidimensional_index(i);
      row = (int)mi[0]; col = (int)mi[1];
    }
    out[tid * STRIDE + 1 + i * 2 + 0] = row;
    out[tid * STRIDE + 1 + i * 2 + 1] = col;
  }
}
template <int M, int N, int SG>
static void dump_left(device half* A, device half* B, device int* out, uint tid) {
  tensor<device half, dextents<int32_t, 2>, tensor_inline> tA(A, dextents<int32_t, 2>(M, M));
  tensor<device half, dextents<int32_t, 2>, tensor_inline> tB(B, dextents<int32_t, 2>(M, N));
  constexpr auto desc = matmul2d_descriptor(M, N, 8);   // concrete K-tile (8) so the input fragment is sized
  matmul2d<desc, execution_simdgroups<SG>> op;
  auto cT = op.template get_left_input_cooperative_tensor<half, half, float>();
  dump_ct(cT, out, tid);
}
template <int M, int N, int SG>
static void dump_right(device half* A, device half* B, device int* out, uint tid) {
  tensor<device half, dextents<int32_t, 2>, tensor_inline> tA(A, dextents<int32_t, 2>(M, M));
  tensor<device half, dextents<int32_t, 2>, tensor_inline> tB(B, dextents<int32_t, 2>(M, N));
  constexpr auto desc = matmul2d_descriptor(M, N, 8);   // concrete K-tile (8) so the input fragment is sized
  matmul2d<desc, execution_simdgroups<SG>> op;
  auto cT = op.template get_right_input_cooperative_tensor<half, half, float>();
  dump_ct(cT, out, tid);
}
kernel void coop_left_32x32_sg1(device half* A [[buffer(0)]], device half* B [[buffer(1)]],
                                device int* out [[buffer(2)]], uint tid [[thread_index_in_threadgroup]]) {
  dump_left<32, 32, 1>(A, B, out, tid);
}
kernel void coop_right_32x32_sg1(device half* A [[buffer(0)]], device half* B [[buffer(1)]],
                                 device int* out [[buffer(2)]], uint tid [[thread_index_in_threadgroup]]) {
  dump_right<32, 32, 1>(A, B, out, tid);
}
kernel void coop_64x32_sg4(device half* A [[buffer(0)]], device half* B [[buffer(1)]],
                           device int* out [[buffer(2)]], uint tid [[thread_index_in_threadgroup]]) {
  dump<64, 32, 4>(A, B, out, tid);
}
kernel void coop_16x16_sg1(device half* A [[buffer(0)]], device half* B [[buffer(1)]],
                           device int* out [[buffer(2)]], uint tid [[thread_index_in_threadgroup]]) {
  dump<16, 16, 1>(A, B, out, tid);
}
