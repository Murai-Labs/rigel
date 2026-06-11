// RIGEL RQ11 fused attention block — FlashAttention-style fusion (Q·Kᵀ → scale → softmax → ·V) that
// never materializes the S×S scores to device, vs the decomposed path (scores GEMM → device S×S →
// softmax → device → output GEMM). Single head, head dim d=64. Row-major throughout (so softmax is
// natural; sidesteps the tile-contiguous nt layout). GEMMs use simdgroup_matrix (row-major output).
#include <metal_stdlib>
using namespace metal;

constant constexpr int HEAD_D = 64;     // head dimension
constant constexpr float SCALE = 0.125f; // 1/sqrt(64)

// --- rectangular row-major GEMM via simdgroup_matrix: C(MxN) = A(MxK) . B(KxN), half->float ---
// 1 simdgroup/threadgroup computes a 32x32 tile (4x4 of 8x8 fragments). M,N multiples of 32; K of 8.
kernel void mm_sg_rect(device const half* A [[buffer(0)]], device const half* B [[buffer(1)]],
                       device float* C [[buffer(2)]], constant uint3& mnk [[buffer(3)]],
                       uint2 tgid [[threadgroup_position_in_grid]]) {
  const int M = (int)mnk.x, N = (int)mnk.y, K = (int)mnk.z;
  const int rowBase = tgid.y * 32, colBase = tgid.x * 32;
  simdgroup_matrix<float, 8, 8> acc[4][4];
  for (int i = 0; i < 4; ++i) for (int j = 0; j < 4; ++j) acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  for (int k = 0; k < K; k += 8) {
    simdgroup_matrix<half, 8, 8> a[4], b[4];
    for (int i = 0; i < 4; ++i) simdgroup_load(a[i], A + (size_t)(rowBase + i * 8) * K + k, K);
    for (int j = 0; j < 4; ++j) simdgroup_load(b[j], B + (size_t)k * N + (colBase + j * 8), N);
    for (int i = 0; i < 4; ++i) for (int j = 0; j < 4; ++j) simdgroup_multiply_accumulate(acc[i][j], a[i], b[j], acc[i][j]);
  }
  for (int i = 0; i < 4; ++i) for (int j = 0; j < 4; ++j)
    simdgroup_store(acc[i][j], C + (size_t)(rowBase + i * 8) * N + (colBase + j * 8), N);
}

// --- decomposed softmax: row-wise softmax(scale * scores) over an S x S row-major matrix; writes half P ---
kernel void softmax_rows(device const float* scores [[buffer(0)]], device half* P [[buffer(1)]],
                         constant uint& S [[buffer(2)]], uint i [[thread_position_in_grid]]) {
  if (i >= S) return;
  device const float* row = scores + (size_t)i * S;
  float m = -INFINITY;
  for (uint j = 0; j < S; ++j) m = max(m, row[j] * SCALE);
  float l = 0.0f;
  for (uint j = 0; j < S; ++j) l += precise::exp(row[j] * SCALE - m);
  device half* pr = P + (size_t)i * S;
  const float inv = 1.0f / l;
  for (uint j = 0; j < S; ++j) pr[j] = (half)(precise::exp(row[j] * SCALE - m) * inv);
}

// --- MATRIX-UNIT FlashAttention: tiled flash that KEEPS simdgroup_matrix for the per-block Q·Kᵀ and
//     P·V GEMMs, with online softmax in threadgroup memory. One simdgroup / 32-query block; 32-key
//     blocks; d=64. Never materializes the S×S scores. This is the real fused-attention win (vs the
//     scalar flash, which abandons the matrix units). ---
kernel void flash_attn_mma(device const half* Q [[buffer(0)]], device const half* K [[buffer(1)]],
                           device const half* V [[buffer(2)]], device float* O [[buffer(3)]],
                           constant uint& S [[buffer(4)]],
                           uint qb [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]]) {
  constexpr int BR = 32, BC = 32, BD = HEAD_D;   // 64
  threadgroup half  sQ[BR * BD];                 // Q block (32x64)
  threadgroup half  sK[BC * BD];                 // K block (32x64)
  threadgroup half  sV[BC * BD];                 // V block (32x64)
  threadgroup float sS[BR * BC];                 // scores Q·Kᵀ (32x32)
  threadgroup half  sP[BR * BC];                 // probs (32x32, half for the P·V GEMM)
  threadgroup float sO[BR * BD];                 // O accumulator (32x64)
  threadgroup float sm[BR], sl[BR];              // running max / sum per query row

  // load Q block (rows qb*32..+32, all d) — contiguous in row-major S×64
  for (uint i = lane; i < BR * BD; i += 32) sQ[i] = Q[(size_t)qb * BR * BD + i];
  // init accumulator + stats (lane = row)
  for (int n = 0; n < BD; ++n) sO[lane * BD + n] = 0.0f;
  sm[lane] = -INFINITY; sl[lane] = 0.0f;
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const int nKB = (int)S / BC;
  for (int kb = 0; kb < nKB; ++kb) {
    for (uint i = lane; i < BC * BD; i += 32) { sK[i] = K[(size_t)kb*BC*BD + i]; sV[i] = V[(size_t)kb*BC*BD + i]; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // S = sQ · sKᵀ  (32x32, contract d=64) via simdgroup_matrix (load K transposed)
    simdgroup_matrix<float, 8, 8> sc[4][4];
    for (int i = 0; i < 4; ++i) for (int j = 0; j < 4; ++j) sc[i][j] = make_filled_simdgroup_matrix<float,8,8>(0.0f);
    for (int k = 0; k < BD; k += 8) {
      simdgroup_matrix<half,8,8> a[4], b[4];
      for (int i = 0; i < 4; ++i) simdgroup_load(a[i], sQ + (i*8)*BD + k, BD);
      for (int j = 0; j < 4; ++j) simdgroup_load(b[j], sK + (j*8)*BD + k, BD, 0, true);  // transposed -> Kᵀ
      for (int i = 0; i < 4; ++i) for (int j = 0; j < 4; ++j) simdgroup_multiply_accumulate(sc[i][j], a[i], b[j], sc[i][j]);
    }
    for (int i = 0; i < 4; ++i) for (int j = 0; j < 4; ++j) simdgroup_store(sc[i][j], sS + (i*8)*BC + j*8, BC);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // online softmax over this key block (lane = row r)
    const int r = (int)lane;
    float rmax = -INFINITY;
    for (int c = 0; c < BC; ++c) rmax = max(rmax, sS[r*BC + c] * SCALE);
    const float m_new = max(sm[r], rmax);
    const float corr = precise::exp(sm[r] - m_new);
    float rsum = 0.0f;
    for (int c = 0; c < BC; ++c) { float p = precise::exp(sS[r*BC + c]*SCALE - m_new); sP[r*BC + c] = (half)p; rsum += p; }
    sl[r] = sl[r] * corr + rsum;
    for (int n = 0; n < BD; ++n) sO[r*BD + n] *= corr;      // rescale running O
    sm[r] = m_new;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // O += sP · sV  (32x64, contract c=32) — accumulate onto the (corrected) sO via simdgroup_matrix
    simdgroup_matrix<float,8,8> o[4][8];
    for (int i = 0; i < 4; ++i) for (int jn = 0; jn < 8; ++jn) simdgroup_load(o[i][jn], sO + (i*8)*BD + jn*8, BD);
    for (int k = 0; k < BC; k += 8) {
      simdgroup_matrix<half,8,8> a[4], b[8];
      for (int i = 0; i < 4; ++i) simdgroup_load(a[i], sP + (i*8)*BC + k, BC);
      for (int jn = 0; jn < 8; ++jn) simdgroup_load(b[jn], sV + k*BD + jn*8, BD);
      for (int i = 0; i < 4; ++i) for (int jn = 0; jn < 8; ++jn) simdgroup_multiply_accumulate(o[i][jn], a[i], b[jn], o[i][jn]);
    }
    for (int i = 0; i < 4; ++i) for (int jn = 0; jn < 8; ++jn) simdgroup_store(o[i][jn], sO + (i*8)*BD + jn*8, BD);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  // normalize and store (lane = row r)
  const int r = (int)lane;
  const float inv = 1.0f / sl[r];
  for (int n = 0; n < BD; ++n) O[((size_t)qb*BR + r)*BD + n] = sO[r*BD + n] * inv;
}

// --- SPLIT-K (flash-decoding) FlashAttention: split the keys across G threadgroups per query block so
//     occupancy is (S/32)·G (vs S/32 for flash_attn_mma). Each (qb,g) threadgroup computes an
//     UN-NORMALIZED partial (O_g, m_g, l_g) over its key range; flash_combine merges the G partials. ---
kernel void flash_attn_splitk(device const half* Q [[buffer(0)]], device const half* K [[buffer(1)]],
                              device const half* V [[buffer(2)]], device float* Opart [[buffer(3)]],
                              device float* mpart [[buffer(4)]], device float* lpart [[buffer(5)]],
                              constant uint& S [[buffer(6)]], constant uint& kps [[buffer(7)]],
                              constant uint& G [[buffer(8)]],
                              uint2 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]]) {
  constexpr int BR = 32, BC = 32, BD = HEAD_D;
  const uint qb = tg.x, g = tg.y;
  threadgroup half  sQ[BR*BD]; threadgroup half sK[BC*BD]; threadgroup half sV[BC*BD];
  threadgroup float sS[BR*BC]; threadgroup half sP[BR*BC]; threadgroup float sO[BR*BD];
  threadgroup float sm[BR], sl[BR];

  for (uint i = lane; i < BR*BD; i += 32) sQ[i] = Q[(size_t)qb*BR*BD + i];
  for (int n = 0; n < BD; ++n) sO[lane*BD + n] = 0.0f;
  sm[lane] = -INFINITY; sl[lane] = 0.0f;
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const int kbStart = (int)(g*kps)/BC, kbEnd = kbStart + (int)kps/BC;
  for (int kb = kbStart; kb < kbEnd; ++kb) {
    for (uint i = lane; i < BC*BD; i += 32) { sK[i] = K[(size_t)kb*BC*BD + i]; sV[i] = V[(size_t)kb*BC*BD + i]; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_matrix<float,8,8> sc[4][4];
    for (int i=0;i<4;++i) for (int j=0;j<4;++j) sc[i][j]=make_filled_simdgroup_matrix<float,8,8>(0.0f);
    for (int k=0;k<BD;k+=8) {
      simdgroup_matrix<half,8,8> a[4], b[4];
      for (int i=0;i<4;++i) simdgroup_load(a[i], sQ + (i*8)*BD + k, BD);
      for (int j=0;j<4;++j) simdgroup_load(b[j], sK + (j*8)*BD + k, BD, 0, true);
      for (int i=0;i<4;++i) for (int j=0;j<4;++j) simdgroup_multiply_accumulate(sc[i][j], a[i], b[j], sc[i][j]);
    }
    for (int i=0;i<4;++i) for (int j=0;j<4;++j) simdgroup_store(sc[i][j], sS + (i*8)*BC + j*8, BC);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const int r = (int)lane;
    float rmax = -INFINITY; for (int c=0;c<BC;++c) rmax=max(rmax, sS[r*BC+c]*SCALE);
    const float m_new=max(sm[r], rmax), corr=precise::exp(sm[r]-m_new);
    float rsum=0.0f; for (int c=0;c<BC;++c){ float p=precise::exp(sS[r*BC+c]*SCALE-m_new); sP[r*BC+c]=(half)p; rsum+=p; }
    sl[r]=sl[r]*corr+rsum; for (int n=0;n<BD;++n) sO[r*BD+n]*=corr; sm[r]=m_new;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_matrix<float,8,8> o[4][8];
    for (int i=0;i<4;++i) for (int jn=0;jn<8;++jn) simdgroup_load(o[i][jn], sO + (i*8)*BD + jn*8, BD);
    for (int k=0;k<BC;k+=8) {
      simdgroup_matrix<half,8,8> a[4], b[8];
      for (int i=0;i<4;++i) simdgroup_load(a[i], sP + (i*8)*BC + k, BC);
      for (int jn=0;jn<8;++jn) simdgroup_load(b[jn], sV + k*BD + jn*8, BD);
      for (int i=0;i<4;++i) for (int jn=0;jn<8;++jn) simdgroup_multiply_accumulate(o[i][jn], a[i], b[jn], o[i][jn]);
    }
    for (int i=0;i<4;++i) for (int jn=0;jn<8;++jn) simdgroup_store(o[i][jn], sO + (i*8)*BD + jn*8, BD);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  // store UN-NORMALIZED partials for this (query block, split): O_g, m_g, l_g (lane = row r)
  const int r = (int)lane;
  const size_t gr = (size_t)qb*BR + r;
  mpart[gr*G + g] = sm[r];
  lpart[gr*G + g] = sl[r];
  for (int n=0;n<BD;++n) Opart[(gr*G + g)*BD + n] = sO[r*BD + n];
}

// combine the G un-normalized partials per query row into the final O (flash rescaling across splits).
kernel void flash_combine(device const float* Opart [[buffer(0)]], device const float* mpart [[buffer(1)]],
                          device const float* lpart [[buffer(2)]], device float* O [[buffer(3)]],
                          constant uint& S [[buffer(4)]], constant uint& G [[buffer(5)]],
                          uint gr [[thread_position_in_grid]]) {
  if (gr >= S) return;
  const uint Gv = G;
  float M = -INFINITY; for (uint g=0; g<Gv; ++g) M = max(M, mpart[(size_t)gr*Gv + g]);
  float denom = 0.0f; for (uint g=0; g<Gv; ++g) denom += precise::exp(mpart[(size_t)gr*Gv+g]-M) * lpart[(size_t)gr*Gv+g];
  const float inv = 1.0f / denom;
  for (int n=0; n<HEAD_D; ++n) {
    float acc = 0.0f;
    for (uint g=0; g<Gv; ++g) acc += precise::exp(mpart[(size_t)gr*Gv+g]-M) * Opart[((size_t)gr*Gv+g)*HEAD_D + n];
    O[(size_t)gr*HEAD_D + n] = acc * inv;
  }
}

// --- FUSED flash attention: one thread per query row; online softmax over keys; O = softmax(QKᵀ)·V.
//     Never materializes S x S — Q row in registers, stream K/V, keep running (max, sum, acc[d]). ---
kernel void flash_attn(device const half* Q [[buffer(0)]], device const half* K [[buffer(1)]],
                       device const half* V [[buffer(2)]], device float* O [[buffer(3)]],
                       constant uint& S [[buffer(4)]], uint i [[thread_position_in_grid]]) {
  if (i >= S) return;
  float q[HEAD_D];
  for (int d = 0; d < HEAD_D; ++d) q[d] = (float)Q[(size_t)i * HEAD_D + d];
  float m = -INFINITY, l = 0.0f, acc[HEAD_D];
  for (int d = 0; d < HEAD_D; ++d) acc[d] = 0.0f;
  for (uint j = 0; j < S; ++j) {
    float s = 0.0f;
    device const half* kr = K + (size_t)j * HEAD_D;
    for (int d = 0; d < HEAD_D; ++d) s += q[d] * (float)kr[d];
    s *= SCALE;
    const float m_new = max(m, s);
    const float corr = precise::exp(m - m_new);
    const float p = precise::exp(s - m_new);
    l = l * corr + p;
    device const half* vr = V + (size_t)j * HEAD_D;
    for (int d = 0; d < HEAD_D; ++d) acc[d] = acc[d] * corr + p * (float)vr[d];
    m = m_new;
  }
  const float inv = 1.0f / l;
  for (int d = 0; d < HEAD_D; ++d) O[(size_t)i * HEAD_D + d] = acc[d] * inv;
}
