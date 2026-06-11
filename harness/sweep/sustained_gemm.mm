// RIGEL sustained GEMM load generator (Objective-C++) — for the H-1 power-rail attribution (RQ1/§7).
// Loops the MPP matmul2d (mm_tiled_half, nt) back-to-back for <duration> seconds to saturate the GPU,
// while `powermetrics` samples the GPU vs ANE rails (scripts/h1_power_attribution.sh). No checksum and
// no per-rep storage — correctness is established elsewhere; this is a load generator only. Emits a
// heartbeat to stderr every ~1s (progress visibility): elapsed, reps, GFLOP/s.
//
// Build: clang++ -std=c++17 -fobjc-arc -O2 -framework Metal -framework Foundation \
//   harness/sweep/sustained_gemm.mm -o build/sustained_gemm
// Run:   build/sustained_gemm <metallib> <dim> <duration_s>
#import <Metal/Metal.h>
#import <Foundation/Foundation.h>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace {
constexpr int TM = 64, TN = 64;
_Float16 aVal(int m, int k) { return (_Float16)(((m + k) % 4) * 0.25f); }
_Float16 bVal(int k, int j) { return (_Float16)(((k + j) % 3) * 0.5f); }
}  // namespace

int main(int argc, const char* argv[]) {
  @autoreleasepool {
    const char* libPath = (argc > 1) ? argv[1] : "build/matmul2d_tiled.metallib";
    const int D = (argc > 2) ? std::atoi(argv[2]) : 2048;
    const double duration = (argc > 3) ? std::atof(argv[3]) : 25.0;
    if (D % TM != 0) { std::fprintf(stderr, "RIGEL: dim %d must be a multiple of %d\n", D, TM); return 2; }

    id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
    if (!dev) { std::fprintf(stderr, "RIGEL: no Metal device\n"); return 2; }
    NSError* err = nil;
    id<MTLLibrary> lib = [dev newLibraryWithURL:[NSURL fileURLWithPath:[NSString stringWithUTF8String:libPath]] error:&err];
    if (!lib) { std::fprintf(stderr, "RIGEL: load metallib: %s\n", err.localizedDescription.UTF8String); return 2; }
    id<MTLFunction> fn = [lib newFunctionWithName:@"mm_tiled_half"];
    id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:&err];
    if (!pso) { std::fprintf(stderr, "RIGEL: pso: %s\n", err.localizedDescription.UTF8String); return 2; }

    const size_t n = (size_t)D * D;
    std::vector<_Float16> A(n), Bt(n);
    for (int m = 0; m < D; ++m) for (int k = 0; k < D; ++k) A[(size_t)m * D + k] = aVal(m, k);
    for (int j = 0; j < D; ++j) for (int k = 0; k < D; ++k) Bt[(size_t)j * D + k] = bVal(k, j);
    id<MTLBuffer> bA = [dev newBufferWithBytes:A.data() length:n * sizeof(_Float16) options:MTLResourceStorageModeShared];
    id<MTLBuffer> bB = [dev newBufferWithBytes:Bt.data() length:n * sizeof(_Float16) options:MTLResourceStorageModeShared];
    id<MTLBuffer> bC = [dev newBufferWithLength:n * sizeof(float) options:MTLResourceStorageModeShared];
    uint32_t dim = (uint32_t)D;
    id<MTLBuffer> bDim = [dev newBufferWithBytes:&dim length:sizeof(dim) options:MTLResourceStorageModeShared];

    id<MTLCommandQueue> q = [dev newCommandQueue];
    const NSUInteger w = pso.threadExecutionWidth;
    const MTLSize grid = MTLSizeMake(D / TM, D / TN, 1);
    const MTLSize tptg = MTLSizeMake(w * 4, 1, 1);
    const double kFlop = 2.0 * (double)D * D * D;

    std::fprintf(stderr, "RIGEL sustained load: MPP matmul2d half %dx%dx%d (nt) for %.0fs — sample powermetrics now\n",
                 D, D, D, duration);
    const auto t0 = std::chrono::steady_clock::now();
    auto elapsed = [&]() { return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(); };

    long long reps = 0;
    int nextBeat = 1;
    // Batch several dispatches per command buffer to keep the GPU continuously busy.
    while (elapsed() < duration) {
      id<MTLCommandBuffer> cmd = [q commandBuffer];
      id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
      [enc setComputePipelineState:pso];
      for (int b = 0; b < 16; ++b) {
        [enc setBuffer:bA offset:0 atIndex:0];
        [enc setBuffer:bB offset:0 atIndex:1];
        [enc setBuffer:bC offset:0 atIndex:2];
        [enc setBuffer:bDim offset:0 atIndex:3];
        [enc dispatchThreadgroups:grid threadsPerThreadgroup:tptg];
      }
      [enc endEncoding]; [cmd commit]; [cmd waitUntilCompleted];
      if (cmd.status != MTLCommandBufferStatusCompleted) { std::fprintf(stderr, "RIGEL: cmd failed\n"); return 3; }
      reps += 16;
      const double e = elapsed();
      if (e >= nextBeat) {
        std::fprintf(stderr, "  t=%5.1fs  reps=%lld  ~%.1f TFLOP/s\n", e, reps, (reps * kFlop) / (e * 1e12));
        nextBeat = (int)e + 1;
      }
    }
    std::fprintf(stderr, "RIGEL sustained load done: %lld reps in %.1fs (~%.1f TFLOP/s avg)\n",
                 reps, elapsed(), (reps * kFlop) / (elapsed() * 1e12));
    return 0;
  }
}
