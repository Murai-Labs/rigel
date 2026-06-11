// RIGEL RQ11 host — fused GEMM+bias+GELU (a transformer MLP up-projection block) via a cooperative_tensor
// destination in ONE dispatch, vs the decomposed path (GEMM -> bias-add -> GELU = 3 dispatches, 2 extra
// device round-trips). Fusing two epilogue ops should beat decomposed by MORE than the bias-only case
// (C-016). Same contiguous-tile nt layout. Both variants checksum-gated vs gelu(A·Bt + bias), then timed.
//
// Build: clang++ -std=c++17 -fobjc-arc -O2 -framework Metal -framework Foundation \
//   harness/sweep/fused_mlp.mm -o build/fused_mlp
// Run:   build/fused_mlp <coop.metallib> <tiled.metallib> <dim> <reps> <warmups> [out.csv]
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
double geluHost(double x) {                                   // tanh approx, matches the kernel
  const double k = 0.7978845608028654;
  return 0.5 * x * (1.0 + std::tanh(k * (x + 0.044715 * x * x * x)));
}
double pct(std::vector<double>& v, double p) { std::sort(v.begin(), v.end()); return v[std::min(v.size()-1,(size_t)(p*v.size()))]; }
id<MTLComputePipelineState> pipe(id<MTLDevice> d, id<MTLLibrary> l, NSString* n) {
  NSError* e = nil; id<MTLFunction> f = [l newFunctionWithName:n];
  if (!f) { std::fprintf(stderr, "RIGEL: fn %s missing\n", n.UTF8String); return nil; }
  return [d newComputePipelineStateWithFunction:f error:&e];
}
double checksum(const float* C, const std::vector<_Float16>& A, const std::vector<_Float16>& Bt,
                const std::vector<float>& bias, int D) {
  const int tilesN = D/TN, tilesM = D/TM; double maxRel = 0;
  for (int im=0; im<tilesM; ++im) for (int in=0; in<tilesN; ++in)
    for (int r=0; r<TM; ++r) for (int c=0; c<TN; ++c) {
      const int m=im*TM+r, j=in*TN+c; double s=bias[j];
      for (int k=0; k<D; ++k) s += (double)A[(size_t)m*D+k]*(double)Bt[(size_t)j*D+k];
      const double ref = geluHost(s);
      const double got = (double)C[((size_t)im*tilesN+in)*TM*TN + (size_t)r*TN + c];
      const double re = (ref!=0.0)? std::fabs(got-ref)/std::fabs(ref) : std::fabs(got-ref);
      if (re > maxRel) maxRel = re;
    }
  return maxRel;
}
}  // namespace

int main(int argc, const char* argv[]) {
  @autoreleasepool {
    if (argc < 6) { std::fprintf(stderr, "usage: %s <coop.lib> <tiled.lib> <dim> <reps> <warmups> [csv]\n", argv[0]); return 2; }
    const int D = std::atoi(argv[3]), reps = std::atoi(argv[4]), warmups = std::atoi(argv[5]);
    const char* csvPath = (argc>6)? argv[6] : nullptr;
    id<MTLDevice> dev = MTLCreateSystemDefaultDevice(); NSError* e = nil;
    id<MTLLibrary> coopLib = [dev newLibraryWithURL:[NSURL fileURLWithPath:[NSString stringWithUTF8String:argv[1]]] error:&e];
    id<MTLLibrary> tiledLib = [dev newLibraryWithURL:[NSURL fileURLWithPath:[NSString stringWithUTF8String:argv[2]]] error:&e];
    if (!coopLib || !tiledLib) { std::fprintf(stderr, "RIGEL: load metallib failed\n"); return 2; }
    id<MTLComputePipelineState> psoFused = pipe(dev, coopLib, @"mm_coop_bias_gelu");
    id<MTLComputePipelineState> psoGemm = pipe(dev, tiledLib, @"mm_tiled_half");
    id<MTLComputePipelineState> psoBias = pipe(dev, coopLib, @"bias_add_tiles");
    id<MTLComputePipelineState> psoGelu = pipe(dev, coopLib, @"gelu_tiles");
    if (!psoFused || !psoGemm || !psoBias || !psoGelu) { std::fprintf(stderr, "RIGEL: pso missing\n"); return 2; }

    const size_t n = (size_t)D*D;
    std::vector<_Float16> A(n), Bt(n); std::vector<float> bias(D);
    for (int m=0;m<D;++m) for (int k=0;k<D;++k) A[(size_t)m*D+k]=aVal(m,k);
    for (int j=0;j<D;++j) for (int k=0;k<D;++k) Bt[(size_t)j*D+k]=bVal(k,j);
    for (int c=0;c<D;++c) bias[c]=biasVal(c);
    id<MTLBuffer> bA=[dev newBufferWithBytes:A.data() length:n*2 options:MTLResourceStorageModeShared];
    id<MTLBuffer> bB=[dev newBufferWithBytes:Bt.data() length:n*2 options:MTLResourceStorageModeShared];
    id<MTLBuffer> bC=[dev newBufferWithLength:n*4 options:MTLResourceStorageModeShared];
    id<MTLBuffer> bBias=[dev newBufferWithBytes:bias.data() length:D*4 options:MTLResourceStorageModeShared];
    uint32_t dim=(uint32_t)D; id<MTLBuffer> bDim=[dev newBufferWithBytes:&dim length:4 options:MTLResourceStorageModeShared];

    id<MTLCommandQueue> q=[dev newCommandQueue];
    const NSUInteger w = psoGemm.threadExecutionWidth;
    const MTLSize grid=MTLSizeMake(D/TM,D/TN,1), tptg=MTLSizeMake(w*4,1,1);
    const MTLSize eGrid=MTLSizeMake((D+15)/16,(D+15)/16,1), eTptg=MTLSizeMake(16,16,1);

    auto run = [&](bool fused) -> double {
      id<MTLCommandBuffer> cmd=[q commandBuffer]; id<MTLComputeCommandEncoder> enc=[cmd computeCommandEncoder];
      if (fused) {
        [enc setComputePipelineState:psoFused];
        [enc setBuffer:bA offset:0 atIndex:0]; [enc setBuffer:bB offset:0 atIndex:1];
        [enc setBuffer:bC offset:0 atIndex:2]; [enc setBuffer:bDim offset:0 atIndex:3]; [enc setBuffer:bBias offset:0 atIndex:4];
        [enc dispatchThreadgroups:grid threadsPerThreadgroup:tptg];
      } else {  // decomposed: GEMM -> bias_add -> gelu (3 dispatches, device round-trips)
        [enc setComputePipelineState:psoGemm];
        [enc setBuffer:bA offset:0 atIndex:0]; [enc setBuffer:bB offset:0 atIndex:1];
        [enc setBuffer:bC offset:0 atIndex:2]; [enc setBuffer:bDim offset:0 atIndex:3];
        [enc dispatchThreadgroups:grid threadsPerThreadgroup:tptg];
        [enc setComputePipelineState:psoBias];
        [enc setBuffer:bC offset:0 atIndex:0]; [enc setBuffer:bDim offset:0 atIndex:1]; [enc setBuffer:bBias offset:0 atIndex:2];
        [enc dispatchThreadgroups:eGrid threadsPerThreadgroup:eTptg];
        [enc setComputePipelineState:psoGelu];
        [enc setBuffer:bC offset:0 atIndex:0]; [enc setBuffer:bDim offset:0 atIndex:1];
        [enc dispatchThreadgroups:eGrid threadsPerThreadgroup:eTptg];
      }
      [enc endEncoding]; [cmd commit]; [cmd waitUntilCompleted];
      if (cmd.status != MTLCommandBufferStatusCompleted) return -1;
      return (cmd.GPUEndTime - cmd.GPUStartTime)*1e3;
    };

    FILE* csv = csvPath ? std::fopen(csvPath, "w") : nullptr;
    if (csv) std::fprintf(csv, "variant,dim,median_ms,max_rel_err,checksum\n");
    std::printf("device=%s dim=%d reps=%d (RQ11 fused GEMM+bias+GELU)\n", dev.name.UTF8String, D, reps);
    double med[2];
    const char* nm[2] = {"fused_gemm_bias_gelu", "decomposed_gemm+bias+gelu"};
    for (int vf = 1; vf >= 0; --vf) {   // 1=fused, 0=decomposed
      const bool fused = vf;
      if (run(fused) < 0) { std::fprintf(stderr, "RIGEL: variant failed\n"); return 3; }
      const double mre = checksum((const float*)bC.contents, A, Bt, bias, D);
      if (mre > 1e-2) { std::printf("  %-28s CHECKSUM=GARBAGE rel_err=%.4g\n", nm[fused?0:1], mre); return 1; }
      for (int i=0;i<warmups;++i) run(fused);
      std::vector<double> ms(reps); for (int r=0;r<reps;++r) ms[r]=run(fused);
      med[fused?0:1] = pct(ms,0.50);
      std::printf("  %-28s median_ms=%.4f  checksum=PASS (rel_err=%.2g)\n", nm[fused?0:1], med[fused?0:1], mre);
      if (csv) std::fprintf(csv, "%s,%d,%.4f,%.3g,PASS\n", nm[fused?0:1], D, med[fused?0:1], mre);
    }
    std::printf("  => fused is %.1f%% faster than decomposed\n", (med[1]/med[0]-1)*100);
    if (csv) std::fclose(csv);
    return 0;
  }
}
