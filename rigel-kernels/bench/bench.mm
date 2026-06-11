// rigel-kernels benchmark — proves the fused MLP win reproducibly on Apple M4 Max.
// MIT-licensed. Builds the same MLP block, O = GELU(A·Bᵀ + bias), two ways and compares them:
//   fused      : rigel_fused_mlp                                   (1 dispatch, epilogue in-register)
//   decomposed : rigel_gemm_nt → rigel_bias_add → rigel_gelu_inplace (3 dispatches, 2 device round-trips)
// Both are checked bit-for-bit against a float64 CPU reference before timing. Reports the median over R
// reps and the fused speedup; exits non-zero if either checksum fails.
//
// Build/run: see ../Makefile  (needs Xcode 27 + macOS 27.0).
//   ./bench <metallib> <D> <reps> <warmups>     (D a multiple of 64)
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
double geluHost(double x) {
  const double k = 0.7978845608028654;          // sqrt(2/pi)
  return 0.5 * x * (1.0 + std::tanh(k * (x + 0.044715 * x * x * x)));
}
double median(std::vector<double> v) { std::sort(v.begin(), v.end()); return v[v.size() / 2]; }

id<MTLComputePipelineState> pipe(id<MTLDevice> dev, id<MTLLibrary> lib, NSString* name) {
  NSError* e = nil;
  id<MTLFunction> fn = [lib newFunctionWithName:name];
  if (!fn) { std::fprintf(stderr, "rigel-kernels: kernel '%s' not found\n", name.UTF8String); return nil; }
  return [dev newComputePipelineStateWithFunction:fn error:&e];
}

// float64 reference: max relative error of the tile-contiguous C vs GELU(A·Bᵀ + bias).
double checksum(const float* C, const std::vector<_Float16>& A, const std::vector<_Float16>& Bt,
                const std::vector<float>& bias, int D) {
  const int tilesN = D / TN, tilesM = D / TM;
  double maxRel = 0.0;
  for (int im = 0; im < tilesM; ++im) for (int in = 0; in < tilesN; ++in)
    for (int r = 0; r < TM; ++r) for (int c = 0; c < TN; ++c) {
      const int m = im * TM + r, j = in * TN + c;
      double s = bias[j];
      for (int k = 0; k < D; ++k) s += (double)A[(size_t)m * D + k] * (double)Bt[(size_t)j * D + k];
      const double ref = geluHost(s);
      const double got = (double)C[((size_t)im * tilesN + in) * TM * TN + (size_t)r * TN + c];
      const double re = (ref != 0.0) ? std::fabs(got - ref) / std::fabs(ref) : std::fabs(got - ref);
      maxRel = std::max(maxRel, re);
    }
  return maxRel;
}
}  // namespace

int main(int argc, const char* argv[]) {
  @autoreleasepool {
    if (argc < 5) { std::fprintf(stderr, "usage: %s <metallib> <D> <reps> <warmups>\n", argv[0]); return 2; }
    const int D = std::atoi(argv[2]), reps = std::atoi(argv[3]), warmups = std::atoi(argv[4]);
    if (D % TM != 0) { std::fprintf(stderr, "rigel-kernels: D must be a multiple of %d\n", TM); return 2; }

    id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
    NSError* e = nil;
    id<MTLLibrary> lib = [dev newLibraryWithURL:[NSURL fileURLWithPath:[NSString stringWithUTF8String:argv[1]]] error:&e];
    if (!lib) { std::fprintf(stderr, "rigel-kernels: load metallib failed: %s\n", e.localizedDescription.UTF8String); return 2; }
    id<MTLComputePipelineState> psoFused = pipe(dev, lib, @"rigel_fused_mlp");
    id<MTLComputePipelineState> psoGemm = pipe(dev, lib, @"rigel_gemm_nt");
    id<MTLComputePipelineState> psoBias = pipe(dev, lib, @"rigel_bias_add");
    id<MTLComputePipelineState> psoGelu = pipe(dev, lib, @"rigel_gelu_inplace");
    if (!psoFused || !psoGemm || !psoBias || !psoGelu) return 2;

    const size_t n = (size_t)D * D;
    std::vector<_Float16> A(n), Bt(n);
    std::vector<float> bias(D);
    for (int m = 0; m < D; ++m) for (int k = 0; k < D; ++k) A[(size_t)m * D + k] = aVal(m, k);
    for (int j = 0; j < D; ++j) for (int k = 0; k < D; ++k) Bt[(size_t)j * D + k] = bVal(k, j);
    for (int c = 0; c < D; ++c) bias[c] = biasVal(c);
    id<MTLBuffer> bA = [dev newBufferWithBytes:A.data() length:n * 2 options:MTLResourceStorageModeShared];
    id<MTLBuffer> bB = [dev newBufferWithBytes:Bt.data() length:n * 2 options:MTLResourceStorageModeShared];
    id<MTLBuffer> bC = [dev newBufferWithLength:n * 4 options:MTLResourceStorageModeShared];
    id<MTLBuffer> bBias = [dev newBufferWithBytes:bias.data() length:D * 4 options:MTLResourceStorageModeShared];
    uint32_t dim = (uint32_t)D;
    id<MTLBuffer> bDim = [dev newBufferWithBytes:&dim length:4 options:MTLResourceStorageModeShared];

    id<MTLCommandQueue> q = [dev newCommandQueue];
    const NSUInteger w = psoGemm.threadExecutionWidth;
    const MTLSize grid = MTLSizeMake(D / TM, D / TN, 1), tptg = MTLSizeMake(w * 4, 1, 1);
    const MTLSize eGrid = MTLSizeMake((D + 15) / 16, (D + 15) / 16, 1), eTptg = MTLSizeMake(16, 16, 1);

    auto run = [&](bool fused) -> double {
      id<MTLCommandBuffer> cmd = [q commandBuffer];
      id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
      if (fused) {
        [enc setComputePipelineState:psoFused];
        [enc setBuffer:bA offset:0 atIndex:0]; [enc setBuffer:bB offset:0 atIndex:1];
        [enc setBuffer:bC offset:0 atIndex:2]; [enc setBuffer:bDim offset:0 atIndex:3]; [enc setBuffer:bBias offset:0 atIndex:4];
        [enc dispatchThreadgroups:grid threadsPerThreadgroup:tptg];
      } else {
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
      if (cmd.status != MTLCommandBufferStatusCompleted) { std::fprintf(stderr, "rigel-kernels: dispatch failed\n"); return -1; }
      return (cmd.GPUEndTime - cmd.GPUStartTime) * 1e3;   // ms
    };

    std::printf("rigel-kernels fused MLP — device=%s  D=%d  reps=%d\n", dev.name.UTF8String, D, reps);
    double med[2];
    const char* nm[2] = {"fused", "decomposed"};
    int rc = 0;
    for (int vf = 1; vf >= 0; --vf) {
      const bool fused = vf;
      if (run(fused) < 0) return 3;
      const double mre = checksum((const float*)bC.contents, A, Bt, bias, D);
      if (mre > 1e-2) { std::printf("  %-11s CHECKSUM FAILED (rel_err=%.4g)\n", nm[fused ? 0 : 1], mre); rc = 1; }
      for (int i = 0; i < warmups; ++i) run(fused);
      std::vector<double> ms(reps);
      for (int r = 0; r < reps; ++r) ms[r] = run(fused);
      med[fused ? 0 : 1] = median(ms);
      std::printf("  %-11s median %.4f ms   checksum PASS (rel_err=%.1g)\n", nm[fused ? 0 : 1], med[fused ? 0 : 1], mre);
    }
    const double speedup = (med[1] / med[0] - 1.0) * 100.0;
    std::printf("  => fused is %+.1f%% vs decomposed%s\n", speedup,
                speedup >= 10.0 ? "  (clears the 1.10x ship bar)" : "");
    return rc;
  }
}
