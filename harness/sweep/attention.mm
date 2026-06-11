// RIGEL RQ11 attention host — fused flash attention (1 dispatch, no S×S materialization) vs decomposed
// (scores GEMM → softmax → output GEMM, 3 dispatches with S×S device round-trips). Single head, d=64.
// Both checksum vs a float64 reference (first 128 query rows — fast even at S=2048), then timed.
//
// Build: clang++ -std=c++17 -fobjc-arc -O2 -framework Metal -framework Foundation \
//   harness/sweep/attention.mm -o build/attention
// Run:   build/attention <metallib> <S> <reps> <warmups> [out.csv]   (S a multiple of 32)
#import <Metal/Metal.h>
#import <Foundation/Foundation.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace {
constexpr int D = 64;
constexpr float SCALE = 0.125f;
_Float16 qVal(int i, int d) { return (_Float16)(((i + d) % 4) * 0.25f); }
_Float16 kVal(int j, int d) { return (_Float16)(((j + d) % 3) * 0.5f); }
_Float16 vVal(int j, int d) { return (_Float16)(((j * 2 + d) % 5) * 0.25f); }
double pct(std::vector<double>& v, double p) { std::sort(v.begin(), v.end()); return v[std::min(v.size()-1,(size_t)(p*v.size()))]; }
id<MTLComputePipelineState> pipe(id<MTLDevice> dev, id<MTLLibrary> l, NSString* n) {
  NSError* e = nil; id<MTLFunction> f = [l newFunctionWithName:n];
  if (!f) { std::fprintf(stderr, "RIGEL: fn %s missing\n", n.UTF8String); return nil; }
  return [dev newComputePipelineStateWithFunction:f error:&e];
}

// float64 reference attention for the first `rows` query rows -> max rel err of O.
double checksum(const float* O, const std::vector<_Float16>& Q, const std::vector<_Float16>& K,
                const std::vector<_Float16>& V, int S, int rows) {
  double maxRel = 0.0;
  std::vector<double> sc(S);
  for (int i = 0; i < rows; ++i) {
    double m = -INFINITY;
    for (int j = 0; j < S; ++j) {
      double s = 0.0;
      for (int d = 0; d < D; ++d) s += (double)Q[(size_t)i*D+d] * (double)K[(size_t)j*D+d];
      sc[j] = s * SCALE; if (sc[j] > m) m = sc[j];
    }
    double l = 0.0; for (int j = 0; j < S; ++j) { sc[j] = std::exp(sc[j]-m); l += sc[j]; }
    for (int d = 0; d < D; ++d) {
      double o = 0.0; for (int j = 0; j < S; ++j) o += (sc[j]/l) * (double)V[(size_t)j*D+d];
      const double got = (double)O[(size_t)i*D+d];
      const double re = (o != 0.0) ? std::fabs(got-o)/std::fabs(o) : std::fabs(got-o);
      if (re > maxRel) maxRel = re;
    }
  }
  return maxRel;
}
}  // namespace

int main(int argc, const char* argv[]) {
  @autoreleasepool {
    if (argc < 5) { std::fprintf(stderr, "usage: %s <metallib> <S> <reps> <warmups> [csv]\n", argv[0]); return 2; }
    const int S = std::atoi(argv[2]), reps = std::atoi(argv[3]), warmups = std::atoi(argv[4]);
    const char* csvPath = (argc > 5) ? argv[5] : nullptr;
    if (S % 32 != 0) { std::fprintf(stderr, "RIGEL: S must be a multiple of 32\n"); return 2; }

    id<MTLDevice> dev = MTLCreateSystemDefaultDevice(); NSError* e = nil;
    id<MTLLibrary> lib = [dev newLibraryWithURL:[NSURL fileURLWithPath:[NSString stringWithUTF8String:argv[1]]] error:&e];
    if (!lib) { std::fprintf(stderr, "RIGEL: load metallib failed\n"); return 2; }
    id<MTLComputePipelineState> psoGemm = pipe(dev, lib, @"mm_sg_rect");
    id<MTLComputePipelineState> psoSoftmax = pipe(dev, lib, @"softmax_rows");
    id<MTLComputePipelineState> psoFlash = pipe(dev, lib, @"flash_attn");
    id<MTLComputePipelineState> psoFlashMMA = pipe(dev, lib, @"flash_attn_mma");
    id<MTLComputePipelineState> psoSplitK = pipe(dev, lib, @"flash_attn_splitk");
    id<MTLComputePipelineState> psoCombine = pipe(dev, lib, @"flash_combine");
    if (!psoGemm || !psoSoftmax || !psoFlash || !psoFlashMMA || !psoSplitK || !psoCombine) { std::fprintf(stderr, "RIGEL: pso missing\n"); return 2; }
    // split-K config: G splits (each >= one 32-key block), G*kps = S.
    const uint32_t G = (uint32_t)std::min(S / 32, 32);
    const uint32_t kps = (uint32_t)S / G;

    std::vector<_Float16> Q((size_t)S*D), K((size_t)S*D), V((size_t)S*D), Kt((size_t)D*S);
    for (int i = 0; i < S; ++i) for (int d = 0; d < D; ++d) Q[(size_t)i*D+d] = qVal(i,d);
    for (int j = 0; j < S; ++j) for (int d = 0; d < D; ++d) { K[(size_t)j*D+d] = kVal(j,d); V[(size_t)j*D+d] = vVal(j,d); }
    for (int j = 0; j < S; ++j) for (int d = 0; d < D; ++d) Kt[(size_t)d*S+j] = kVal(j,d);   // K^T (d x S)

    id<MTLBuffer> bQ=[dev newBufferWithBytes:Q.data() length:Q.size()*2 options:MTLResourceStorageModeShared];
    id<MTLBuffer> bK=[dev newBufferWithBytes:K.data() length:K.size()*2 options:MTLResourceStorageModeShared];
    id<MTLBuffer> bV=[dev newBufferWithBytes:V.data() length:V.size()*2 options:MTLResourceStorageModeShared];
    id<MTLBuffer> bKt=[dev newBufferWithBytes:Kt.data() length:Kt.size()*2 options:MTLResourceStorageModeShared];
    id<MTLBuffer> bScores=[dev newBufferWithLength:(size_t)S*S*4 options:MTLResourceStorageModeShared];   // S x S float
    id<MTLBuffer> bP=[dev newBufferWithLength:(size_t)S*S*2 options:MTLResourceStorageModeShared];        // S x S half
    id<MTLBuffer> bO=[dev newBufferWithLength:(size_t)S*D*4 options:MTLResourceStorageModeShared];        // S x d float
    uint32_t mnk_scores[3]={(uint32_t)S,(uint32_t)S,(uint32_t)D};   // scores = Q(SxD) . Kt(DxS)
    uint32_t mnk_out[3]={(uint32_t)S,(uint32_t)D,(uint32_t)S};      // O = P(SxS) . V(SxD)
    id<MTLBuffer> bMNKs=[dev newBufferWithBytes:mnk_scores length:12 options:MTLResourceStorageModeShared];
    id<MTLBuffer> bMNKo=[dev newBufferWithBytes:mnk_out length:12 options:MTLResourceStorageModeShared];
    uint32_t s32=(uint32_t)S; id<MTLBuffer> bS=[dev newBufferWithBytes:&s32 length:4 options:MTLResourceStorageModeShared];
    // split-K partials: Opart (S*G*d float), mpart/lpart (S*G float)
    id<MTLBuffer> bOpart=[dev newBufferWithLength:(size_t)S*G*D*4 options:MTLResourceStorageModeShared];
    id<MTLBuffer> bMpart=[dev newBufferWithLength:(size_t)S*G*4 options:MTLResourceStorageModeShared];
    id<MTLBuffer> bLpart=[dev newBufferWithLength:(size_t)S*G*4 options:MTLResourceStorageModeShared];
    id<MTLBuffer> bKps=[dev newBufferWithBytes:&kps length:4 options:MTLResourceStorageModeShared];
    id<MTLBuffer> bG=[dev newBufferWithBytes:&G length:4 options:MTLResourceStorageModeShared];

    id<MTLCommandQueue> q=[dev newCommandQueue];
    const MTLSize gScores=MTLSizeMake(S/32,S/32,1), gOut=MTLSizeMake(D/32,S/32,1), sgTptg=MTLSizeMake(32,1,1);
    const MTLSize rowGrid=MTLSizeMake((S+63)/64,1,1), rowTptg=MTLSizeMake(64,1,1);

    const MTLSize mmaGrid=MTLSizeMake(S/32,1,1), mmaTptg=MTLSizeMake(32,1,1);
    const MTLSize skGrid=MTLSizeMake(S/32,G,1), combGrid=MTLSizeMake((S+63)/64,1,1);
    auto run = [&](int mode) -> double {   // 0 decomposed, 1 scalar flash, 2 gemms-only, 3 MMA flash, 4 split-K
      id<MTLCommandBuffer> cmd=[q commandBuffer]; id<MTLComputeCommandEncoder> enc=[cmd computeCommandEncoder];
      if (mode == 4) {
        [enc setComputePipelineState:psoSplitK];
        [enc setBuffer:bQ offset:0 atIndex:0]; [enc setBuffer:bK offset:0 atIndex:1]; [enc setBuffer:bV offset:0 atIndex:2];
        [enc setBuffer:bOpart offset:0 atIndex:3]; [enc setBuffer:bMpart offset:0 atIndex:4]; [enc setBuffer:bLpart offset:0 atIndex:5];
        [enc setBuffer:bS offset:0 atIndex:6]; [enc setBuffer:bKps offset:0 atIndex:7]; [enc setBuffer:bG offset:0 atIndex:8];
        [enc dispatchThreadgroups:skGrid threadsPerThreadgroup:mmaTptg];
        [enc setComputePipelineState:psoCombine];
        [enc setBuffer:bOpart offset:0 atIndex:0]; [enc setBuffer:bMpart offset:0 atIndex:1]; [enc setBuffer:bLpart offset:0 atIndex:2];
        [enc setBuffer:bO offset:0 atIndex:3]; [enc setBuffer:bS offset:0 atIndex:4]; [enc setBuffer:bG offset:0 atIndex:5];
        [enc dispatchThreadgroups:combGrid threadsPerThreadgroup:rowTptg];
      } else if (mode == 3) {
        [enc setComputePipelineState:psoFlashMMA];
        [enc setBuffer:bQ offset:0 atIndex:0]; [enc setBuffer:bK offset:0 atIndex:1]; [enc setBuffer:bV offset:0 atIndex:2];
        [enc setBuffer:bO offset:0 atIndex:3]; [enc setBuffer:bS offset:0 atIndex:4];
        [enc dispatchThreadgroups:mmaGrid threadsPerThreadgroup:mmaTptg];
      } else if (mode == 1) {
        [enc setComputePipelineState:psoFlash];
        [enc setBuffer:bQ offset:0 atIndex:0]; [enc setBuffer:bK offset:0 atIndex:1]; [enc setBuffer:bV offset:0 atIndex:2];
        [enc setBuffer:bO offset:0 atIndex:3]; [enc setBuffer:bS offset:0 atIndex:4];
        [enc dispatchThreadgroups:rowGrid threadsPerThreadgroup:rowTptg];
      } else {
        [enc setComputePipelineState:psoGemm];                 // scores = Q . Kt
        [enc setBuffer:bQ offset:0 atIndex:0]; [enc setBuffer:bKt offset:0 atIndex:1]; [enc setBuffer:bScores offset:0 atIndex:2]; [enc setBuffer:bMNKs offset:0 atIndex:3];
        [enc dispatchThreadgroups:gScores threadsPerThreadgroup:sgTptg];
        if (mode == 0) {                                       // mode 2 (gemms-only) skips softmax
          [enc setComputePipelineState:psoSoftmax];            // P = softmax(scale*scores)
          [enc setBuffer:bScores offset:0 atIndex:0]; [enc setBuffer:bP offset:0 atIndex:1]; [enc setBuffer:bS offset:0 atIndex:2];
          [enc dispatchThreadgroups:rowGrid threadsPerThreadgroup:rowTptg];
        }
        [enc setComputePipelineState:psoGemm];                 // O = P . V (mode 2: V . V, timing only)
        [enc setBuffer:bP offset:0 atIndex:0]; [enc setBuffer:bV offset:0 atIndex:1]; [enc setBuffer:bO offset:0 atIndex:2]; [enc setBuffer:bMNKo offset:0 atIndex:3];
        [enc dispatchThreadgroups:gOut threadsPerThreadgroup:sgTptg];
      }
      [enc endEncoding]; [cmd commit]; [cmd waitUntilCompleted];
      if (cmd.status != MTLCommandBufferStatusCompleted) { std::fprintf(stderr,"RIGEL: cmd failed\n"); return -1; }
      return (cmd.GPUEndTime - cmd.GPUStartTime)*1e3;
    };

    const int rows = std::min(S, 128);
    FILE* csv = csvPath ? std::fopen(csvPath, "w") : nullptr;
    if (csv) std::fprintf(csv, "variant,S,median_ms,max_rel_err,checksum\n");
    std::printf("device=%s  S=%d d=%d reps=%d (RQ11 fused attention)\n", dev.name.UTF8String, S, D, reps);
    double medMMA = 0.0, medSK = 0.0;
    {   // SPLIT-K flash (the headline) — checksum then time
      if (run(4) < 0) return 3;
      const double mre = checksum((const float*)bO.contents, Q, K, V, S, rows);
      if (mre > 2e-2) { std::printf("  flash_splitk       CHECKSUM=GARBAGE rel_err=%.4g\n", mre); return 1; }
      for (int i=0;i<warmups;++i) run(4);
      std::vector<double> ms(reps); for (int r=0;r<reps;++r) ms[r]=run(4);
      medSK = pct(ms,0.50);
      std::printf("  flash_splitk (G=%u) median_ms=%.4f  checksum=PASS (rel_err=%.2g)\n", G, medSK, mre);
      if (csv) std::fprintf(csv, "flash_splitk,%d,%.4f,%.3g,PASS\n", S, medSK, mre);
    }
    {   // matrix-unit flash (no split-K) — checksum then time
      if (run(3) < 0) return 3;
      const double mre = checksum((const float*)bO.contents, Q, K, V, S, rows);
      if (mre > 2e-2) { std::printf("  flash_mma          CHECKSUM=GARBAGE rel_err=%.4g\n", mre); return 1; }
      for (int i=0;i<warmups;++i) run(3);
      std::vector<double> ms(reps); for (int r=0;r<reps;++r) ms[r]=run(3);
      medMMA = pct(ms,0.50);
      std::printf("  flash_mma          median_ms=%.4f  checksum=PASS (rel_err=%.2g)\n", medMMA, mre);
      if (csv) std::fprintf(csv, "flash_mma,%d,%.4f,%.3g,PASS\n", S, medMMA, mre);
    }
    double med[2];
    const char* nm[2]={"flash_fused","decomposed_attn"};
    for (int vf = 1; vf >= 0; --vf) {
      const int mode = vf;                       // 1 flash, 0 decomposed
      if (run(mode) < 0) return 3;
      const double mre = checksum((const float*)bO.contents, Q, K, V, S, rows);
      if (mre > 2e-2) { std::printf("  %-18s CHECKSUM=GARBAGE rel_err=%.4g\n", nm[mode?0:1], mre); return 1; }
      for (int i=0;i<warmups;++i) run(mode);
      std::vector<double> ms(reps); for (int r=0;r<reps;++r) ms[r]=run(mode);
      med[mode?0:1]=pct(ms,0.50);
      std::printf("  %-18s median_ms=%.4f  checksum=PASS (rel_err=%.2g)\n", nm[mode?0:1], med[mode?0:1], mre);
      if (csv) std::fprintf(csv, "%s,%d,%.4f,%.3g,PASS\n", nm[mode?0:1], S, med[mode?0:1], mre);
    }
    // Opportunity sizing: 2 GEMMs without softmax -> the softmax+S×S round-trip is the fusion ceiling.
    for (int i=0;i<warmups;++i) run(2);
    std::vector<double> msg(reps); for (int r=0;r<reps;++r) msg[r]=run(2);
    const double gemmsOnly = pct(msg,0.50);
    const double opp = (med[1]-gemmsOnly)/med[1]*100.0;
    std::printf("  gemms_only(no softmax)=%.4f ms -> softmax+S×S round-trip = %.1f%% of decomposed (FUSION CEILING)\n", gemmsOnly, opp);
    std::printf("  => vs decomposed: split-K flash %+.1f%%  | MMA flash %+.1f%%  | scalar flash %+.1f%% (positive = faster)\n",
                (med[1]/medSK-1)*100, (med[1]/medMMA-1)*100, (med[1]/med[0]-1)*100);
    if (csv) std::fprintf(csv, "gemms_only,%d,%.4f,0,PASS\n", S, gemmsOnly);
    if (csv) std::fclose(csv);
    return 0;
  }
}
