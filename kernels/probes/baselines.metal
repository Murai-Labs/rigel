// RIGEL cheap baselines B and C — non-MPP GEMM paths for the simdgroup_matrix-vs-MPP shootout (Metal spec §6.8) and the
// cheap-baseline-falsification gate. Both compute C = A·B for half×half→float, nn layout (A is M×K,
// B is K×N, C is M×N, all row-major), square M=N=K=dim (a multiple of 32).
//
//   mm_naive_tiled : baseline B — hand-written threadgroup-memory-tiled GEMM, NO MPP, NO
//                    simdgroup_matrix. Null for "the speedup is a better loop, not the primitive."
//   mm_simdgroup   : baseline C — the legacy `simdgroup_matrix` 8×8 path (§6.8 deprecated). Null for
//                    H-6: if it ties/beats MPP, Apple's steering to tensors+MPP is aspirational.
#include <metal_stdlib>
using namespace metal;

constant constexpr int TILE = 32;

// --- Baseline B: naive shared-memory tiled GEMM (1024-thread TG, 32×32 output tile) ---
kernel void mm_naive_tiled(device const half* A [[buffer(0)]],
                           device const half* B [[buffer(1)]],
                           device float* C       [[buffer(2)]],
                           constant uint& dim     [[buffer(3)]],
                           uint2 tid  [[thread_position_in_threadgroup]],
                           uint2 tgid [[threadgroup_position_in_grid]]) {
  const int D = (int)dim;
  threadgroup half As[TILE][TILE];
  threadgroup half Bs[TILE][TILE];
  const int row = tgid.y * TILE + tid.y;     // M
  const int col = tgid.x * TILE + tid.x;     // N
  float acc = 0.0f;
  for (int k0 = 0; k0 < D; k0 += TILE) {
    As[tid.y][tid.x] = A[(size_t)row * D + (k0 + tid.x)];
    Bs[tid.y][tid.x] = B[(size_t)(k0 + tid.y) * D + col];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int i = 0; i < TILE; ++i) acc += (float)As[tid.y][i] * (float)Bs[i][tid.x];
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  C[(size_t)row * D + col] = acc;
}

// --- Baseline C: legacy simdgroup_matrix path (1 simdgroup/TG, 32×32 tile = 4×4 of 8×8 fragments) ---
kernel void mm_simdgroup(device const half* A [[buffer(0)]],
                         device const half* B [[buffer(1)]],
                         device float* C       [[buffer(2)]],
                         constant uint& dim     [[buffer(3)]],
                         uint2 tgid [[threadgroup_position_in_grid]]) {
  const int D = (int)dim;
  const int rowBase = tgid.y * 32, colBase = tgid.x * 32;
  simdgroup_matrix<float, 8, 8> acc[4][4];
  for (int i = 0; i < 4; ++i)
    for (int j = 0; j < 4; ++j) acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

  for (int k = 0; k < D; k += 8) {
    simdgroup_matrix<half, 8, 8> a[4], b[4];
    for (int i = 0; i < 4; ++i) simdgroup_load(a[i], A + (size_t)(rowBase + i * 8) * D + k, D);
    for (int j = 0; j < 4; ++j) simdgroup_load(b[j], B + (size_t)k * D + (colBase + j * 8), D);
    for (int i = 0; i < 4; ++i)
      for (int j = 0; j < 4; ++j) simdgroup_multiply_accumulate(acc[i][j], a[i], b[j], acc[i][j]);
  }
  for (int i = 0; i < 4; ++i)
    for (int j = 0; j < 4; ++j)
      simdgroup_store(acc[i][j], C + (size_t)(rowBase + i * 8) * D + (colBase + j * 8), D);
}
