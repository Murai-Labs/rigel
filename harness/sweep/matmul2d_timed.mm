// RIGEL timed matmul2d cell (Objective-C++) — TASK G2.005 pipeline validation.
// Wraps the existing single-tile half×half→float matmul2d_64 kernel in W warmups + R timed reps,
// emits one CELL_CSV_COLUMNS row per rep, and reports median + IQR. Its PURPOSE is to validate the
// measurement pipeline end-to-end: timing loop -> CSV (the contract schema) -> Python checksum gate
// + timing summary. It is NOT a peak-throughput cell — execution_simdgroups<1> runs ONE threadgroup,
// so `gflops` here is single-tile, not device throughput (and must not be cited as such).
// A representative tiled multi-threadgroup GEMM is a separate task and gates behind G4.
//
// Build:
//   clang++ -std=c++17 -fobjc-arc -O2 -Iharness/include -framework Metal -framework Foundation \
//     harness/sweep/matmul2d_timed.mm -o build/matmul2d_timed
// Run: build/matmul2d_timed <metallib> <reps> <warmups> <out.csv>
#import <Metal/Metal.h>
#import <Foundation/Foundation.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <vector>
#include "rigel_checksum.h"

namespace {
constexpr int M = 64, N = 64, K = 64;
constexpr double kFlop = 2.0 * M * N * K;   // GEMM FLOP for one 64^3 tile

_Float16 aVal(int m, int k) { return (_Float16)(((m + k) % 7) * 0.1f); }
_Float16 bVal(int k, int n) { return (_Float16)(((k + n) % 5) * 0.1f); }
}  // namespace

int main(int argc, const char* argv[]) {
  @autoreleasepool {
    const char* libPath = (argc > 1) ? argv[1] : "build/matmul2d_dispatch.metallib";
    const int reps = (argc > 2) ? std::atoi(argv[2]) : 50;
    const int warmups = (argc > 3) ? std::atoi(argv[3]) : 5;
    const char* csvPath = (argc > 4) ? argv[4] : nullptr;
    if (reps < 1 || warmups < 1) { std::fprintf(stderr, "RIGEL: reps and warmups must be >= 1\n"); return 2; }

    id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
    if (!dev) { std::fprintf(stderr, "RIGEL: no Metal device\n"); return 2; }
    NSError* err = nil;
    id<MTLLibrary> lib = [dev newLibraryWithURL:[NSURL fileURLWithPath:[NSString stringWithUTF8String:libPath]]
                                          error:&err];
    if (!lib) { std::fprintf(stderr, "RIGEL: load metallib: %s\n", err.localizedDescription.UTF8String); return 2; }
    id<MTLFunction> fn = [lib newFunctionWithName:@"matmul2d_64"];
    id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:&err];
    if (!pso) { std::fprintf(stderr, "RIGEL: pso: %s\n", err.localizedDescription.UTF8String); return 2; }

    std::vector<_Float16> A((size_t)M * K), B((size_t)K * N);
    for (int m = 0; m < M; ++m) for (int k = 0; k < K; ++k) A[(size_t)m * K + k] = aVal(m, k);
    for (int k = 0; k < K; ++k) for (int n = 0; n < N; ++n) B[(size_t)k * N + n] = bVal(k, n);
    id<MTLBuffer> bufA = [dev newBufferWithBytes:A.data() length:A.size() * sizeof(_Float16) options:MTLResourceStorageModeShared];
    id<MTLBuffer> bufB = [dev newBufferWithBytes:B.data() length:B.size() * sizeof(_Float16) options:MTLResourceStorageModeShared];
    id<MTLBuffer> bufC = [dev newBufferWithLength:(size_t)M * N * sizeof(float) options:MTLResourceStorageModeShared];
    id<MTLCommandQueue> q = [dev newCommandQueue];
    const NSUInteger w = pso.threadExecutionWidth;

    auto dispatchOnce = [&]() -> double {
      id<MTLCommandBuffer> cmd = [q commandBuffer];
      id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
      [enc setComputePipelineState:pso];
      [enc setBuffer:bufA offset:0 atIndex:0];
      [enc setBuffer:bufB offset:0 atIndex:1];
      [enc setBuffer:bufC offset:0 atIndex:2];
      [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(w, 1, 1)];
      [enc endEncoding]; [cmd commit]; [cmd waitUntilCompleted];
      if (cmd.status != MTLCommandBufferStatusCompleted) return -1.0;
      return (cmd.GPUEndTime - cmd.GPUStartTime) * 1e3;   // ms
    };

    for (int i = 0; i < warmups; ++i) if (dispatchOnce() < 0) { std::fprintf(stderr, "RIGEL: warmup failed\n"); return 3; }

    // Checksum once (deterministic kernel; identical every rep) via the shared gate.
    const float* C = (const float*)bufC.contents;
    const rigel::ChecksumResult ck = rigel::checksum_mn(C, M, N, /*tol=*/1e-4, [&](int m, int n) {
      double ref = 0.0;
      for (int k = 0; k < K; ++k) ref += (double)A[(size_t)m * K + k] * (double)B[(size_t)k * N + n];
      return ref;
    });
    const char* verdict = ck.pass ? "PASS" : "GARBAGE";

    FILE* csv = csvPath ? std::fopen(csvPath, "w") : nullptr;
    if (csv) std::fprintf(csv, "path,dtype_combo,M,N,K,scope,layout,epilogue,run,gflops,gpu_ms,max_rel_err,checksum\n");

    std::vector<double> ms(reps), gflops(reps);
    const std::clock_t t0 = std::clock();
    for (int r = 0; r < reps; ++r) {
      const double t = dispatchOnce();
      if (t < 0) { std::fprintf(stderr, "RIGEL: rep %d failed\n", r); return 3; }
      ms[r] = t;
      gflops[r] = kFlop / (t * 1e6);   // FLOP / (ms*1e6) = GFLOP/s
      if (csv)
        std::fprintf(csv, "mpp-host-bound,half*half->float,%d,%d,%d,execution_simdgroups<1>,nn,none,%d,%.4f,%.6f,%.3g,%s\n",
                     M, N, K, r, gflops[r], ms[r], ck.max_rel_err, verdict);
      if ((r + 1) % 100 == 0 || r + 1 == reps) {
        const double elapsed = (double)(std::clock() - t0) / CLOCKS_PER_SEC;
        std::fprintf(stderr, "  rep %d/%d  elapsed=%.1fs\n", r + 1, reps, elapsed);
      }
    }
    if (csv) std::fclose(csv);

    std::sort(ms.begin(), ms.end());
    std::sort(gflops.begin(), gflops.end());
    auto pct = [](const std::vector<double>& v, double p) {
      return v[std::min(v.size() - 1, (size_t)(p * v.size()))];
    };
    const double medMs = pct(ms, 0.50), medG = pct(gflops, 0.50);
    const double iqrG = pct(gflops, 0.75) - pct(gflops, 0.25);

    std::printf("device=%s\n", dev.name.UTF8String);
    std::printf("cell=mpp-host-bound half*half->float %dx%dx%d execution_simdgroups<1> (SINGLE-TILE, not peak)\n", M, N, K);
    std::printf("reps=%d warmups=%d  checksum=%s (max_rel_err=%.3g)\n", reps, warmups, verdict, ck.max_rel_err);
    std::printf("median_gpu_ms=%.4f  median_gflops=%.3f  IQR_gflops=%.3f\n", medMs, medG, iqrG);
    if (csvPath) std::printf("csv=%s\n", csvPath);
    return ck.pass ? 0 : 1;
  }
}
