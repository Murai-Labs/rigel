// RIGEL RQ4b host — cooperative_tensor-destination GEMM vs host-bound device-tensor GEMM, and fused
// GEMM+bias (coop, 1 dispatch) vs decomposed (inline GEMM then separate bias-add, 2 dispatches = a
// device round-trip). Same contiguous-tile nt layout (B pre-transposed). All variants checksum-gated
// vs float64 then timed (W warmups + R reps, median GFLOP/s + ms). Inline GEMM = mm_tiled_half from
// build/matmul2d_tiled.metallib; coop/bias kernels from build/matmul2d_coop.metallib.
//
// Build: clang++ -std=c++17 -fobjc-arc -O2 -framework Metal -framework Foundation \
//   harness/sweep/matmul2d_coop.mm -o build/matmul2d_coop
// Run:   build/matmul2d_coop <coop.metallib> <tiled.metallib> <dim> <reps> <warmups> [out.csv]
#import <Metal/Metal.h>
#import <Foundation/Foundation.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace {
constexpr int TM = 64, TN = 64;
_Float16 aVal(int m, int k) { return (_Float16)(((m + k) % 4) * 0.25f); }
_Float16 bVal(int k, int j) { return (_Float16)(((k + j) % 3) * 0.5f); }
float biasVal(int c) { return (float)((c % 5) * 0.5f); }
double pct(std::vector<double>& v, double p) { std::sort(v.begin(), v.end()); return v[std::min(v.size()-1,(size_t)(p*v.size()))]; }

id<MTLComputePipelineState> pipe(id<MTLDevice> d, id<MTLLibrary> l, NSString* n) {
  NSError* e = nil; id<MTLFunction> f = [l newFunctionWithName:n];
  if (!f) { std::fprintf(stderr, "RIGEL: fn %s missing\n", n.UTF8String); return nil; }
  id<MTLComputePipelineState> p = [d newComputePipelineStateWithFunction:f error:&e];
  if (!p) std::fprintf(stderr, "RIGEL: pso %s: %s\n", n.UTF8String, e.localizedDescription.UTF8String);
  return p;
}

// tile-order checksum vs ref(m,j)=sum_k A[m][k]*Bt[j][k] (+ bias[j] if withBias). Returns max_rel_err.
double checksum(const float* C, const std::vector<_Float16>& A, const std::vector<_Float16>& Bt,
                const std::vector<float>& bias, int D, bool withBias) {
  const int tilesN = D / TN, tilesM = D / TM;
  double maxRel = 0.0;
  for (int im = 0; im < tilesM; ++im) for (int in = 0; in < tilesN; ++in)
    for (int r = 0; r < TM; ++r) for (int c = 0; c < TN; ++c) {
      const int m = im*TM+r, j = in*TN+c;
      double ref = withBias ? (double)bias[j] : 0.0;
      for (int k = 0; k < D; ++k) ref += (double)A[(size_t)m*D+k]*(double)Bt[(size_t)j*D+k];
      const double got = (double)C[((size_t)im*tilesN+in)*TM*TN + (size_t)r*TN + c];
      const double re = (ref != 0.0) ? std::fabs(got-ref)/std::fabs(ref) : std::fabs(got-ref);
      if (re > maxRel) maxRel = re;
    }
  return maxRel;
}
}  // namespace

int main(int argc, const char* argv[]) {
  @autoreleasepool {
    if (argc < 6) { std::fprintf(stderr, "usage: %s <coop.lib> <tiled.lib> <dim> <reps> <warmups> [csv]\n", argv[0]); return 2; }
    const int D = std::atoi(argv[3]), reps = std::atoi(argv[4]), warmups = std::atoi(argv[5]);
    const char* csvPath = (argc > 6) ? argv[6] : nullptr;
    if (D % TM != 0) { std::fprintf(stderr, "RIGEL: dim must be mult of %d\n", TM); return 2; }

    id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
    NSError* e = nil;
    id<MTLLibrary> coopLib = [dev newLibraryWithURL:[NSURL fileURLWithPath:[NSString stringWithUTF8String:argv[1]]] error:&e];
    id<MTLLibrary> tiledLib = [dev newLibraryWithURL:[NSURL fileURLWithPath:[NSString stringWithUTF8String:argv[2]]] error:&e];
    if (!coopLib || !tiledLib) { std::fprintf(stderr, "RIGEL: load metallib failed\n"); return 2; }
    id<MTLComputePipelineState> psoCoop = pipe(dev, coopLib, @"mm_coop");
    id<MTLComputePipelineState> psoCoopBias = pipe(dev, coopLib, @"mm_coop_bias");
    id<MTLComputePipelineState> psoBiasAdd = pipe(dev, coopLib, @"bias_add_tiles");
    id<MTLComputePipelineState> psoInline = pipe(dev, tiledLib, @"mm_tiled_half");
    if (!psoCoop || !psoCoopBias || !psoBiasAdd || !psoInline) return 2;

    const size_t n = (size_t)D * D;
    std::vector<_Float16> A(n), Bt(n); std::vector<float> bias(D);
    for (int m = 0; m < D; ++m) for (int k = 0; k < D; ++k) A[(size_t)m*D+k] = aVal(m,k);
    for (int j = 0; j < D; ++j) for (int k = 0; k < D; ++k) Bt[(size_t)j*D+k] = bVal(k,j);
    for (int c = 0; c < D; ++c) bias[c] = biasVal(c);
    id<MTLBuffer> bA = [dev newBufferWithBytes:A.data() length:n*2 options:MTLResourceStorageModeShared];
    id<MTLBuffer> bB = [dev newBufferWithBytes:Bt.data() length:n*2 options:MTLResourceStorageModeShared];
    id<MTLBuffer> bC = [dev newBufferWithLength:n*4 options:MTLResourceStorageModeShared];
    id<MTLBuffer> bBias = [dev newBufferWithBytes:bias.data() length:D*4 options:MTLResourceStorageModeShared];
    uint32_t dim = (uint32_t)D;
    id<MTLBuffer> bDim = [dev newBufferWithBytes:&dim length:4 options:MTLResourceStorageModeShared];

    id<MTLCommandQueue> q = [dev newCommandQueue];
    const NSUInteger w = psoInline.threadExecutionWidth;
    const MTLSize grid = MTLSizeMake(D/TM, D/TN, 1), tptg = MTLSizeMake(w*4, 1, 1);
    const MTLSize biasGrid = MTLSizeMake((D+15)/16, (D+15)/16, 1), biasTptg = MTLSizeMake(16,16,1);

    auto encGemm = [&](id<MTLComputeCommandEncoder> enc, id<MTLComputePipelineState> pso, bool bias) {
      [enc setComputePipelineState:pso];
      [enc setBuffer:bA offset:0 atIndex:0]; [enc setBuffer:bB offset:0 atIndex:1];
      [enc setBuffer:bC offset:0 atIndex:2]; [enc setBuffer:bDim offset:0 atIndex:3];
      if (bias) [enc setBuffer:bBias offset:0 atIndex:4];
      [enc dispatchThreadgroups:grid threadsPerThreadgroup:tptg];
    };
    // returns GPU ms for one invocation of a named variant
    auto runVariant = [&](int variant) -> double {   // 0 coop, 1 inline, 2 coop+bias(fused), 3 decomposed
      id<MTLCommandBuffer> cmd = [q commandBuffer];
      id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
      if (variant == 0) encGemm(enc, psoCoop, false);
      else if (variant == 1) encGemm(enc, psoInline, false);
      else if (variant == 2) encGemm(enc, psoCoopBias, true);
      else { // 3 decomposed: inline GEMM then bias_add (same cmd buffer => round-trip via device C)
        encGemm(enc, psoInline, false);
        [enc setComputePipelineState:psoBiasAdd];
        [enc setBuffer:bC offset:0 atIndex:0]; [enc setBuffer:bDim offset:0 atIndex:1]; [enc setBuffer:bBias offset:0 atIndex:2];
        [enc dispatchThreadgroups:biasGrid threadsPerThreadgroup:biasTptg];
      }
      [enc endEncoding]; [cmd commit]; [cmd waitUntilCompleted];
      if (cmd.status != MTLCommandBufferStatusCompleted) { std::fprintf(stderr, "RIGEL: variant %d failed\n", variant); return -1; }
      return (cmd.GPUEndTime - cmd.GPUStartTime) * 1e3;
    };

    const char* names[4] = {"coop", "inline", "fused_coop_bias", "decomposed_gemm+bias"};
    const bool withBias[4] = {false, false, true, true};
    const double kFlop = 2.0*(double)D*D*D;
    FILE* csv = csvPath ? std::fopen(csvPath, "w") : nullptr;
    if (csv) std::fprintf(csv, "variant,dim,median_ms,median_gflops,max_rel_err,checksum\n");
    std::printf("device=%s  dim=%d  reps=%d (RQ4b)\n", dev.name.UTF8String, D, reps);

    for (int v = 0; v < 4; ++v) {
      if (runVariant(v) < 0) return 3;
      const double mre = checksum((const float*)bC.contents, A, Bt, bias, D, withBias[v]);
      const bool pass = mre <= 1e-3;
      if (!pass) { std::printf("  %-22s CHECKSUM=GARBAGE max_rel_err=%.4g\n", names[v], mre); continue; }
      for (int i = 0; i < warmups; ++i) runVariant(v);
      std::vector<double> ms(reps);
      for (int r = 0; r < reps; ++r) ms[r] = runVariant(v);
      const double medMs = pct(ms, 0.50), medG = kFlop/(medMs*1e6);
      std::printf("  %-22s median_ms=%.4f  median_gflops=%.1f  checksum=PASS (rel_err=%.2g)\n",
                  names[v], medMs, medG, mre);
      if (csv) std::fprintf(csv, "%s,%d,%.4f,%.1f,%.3g,PASS\n", names[v], D, medMs, medG, mre);
    }
    if (csv) std::fclose(csv);
    return 0;
  }
}
