// RIGEL baseline GEMM host (Objective-C++) — drives the non-MPP baselines B (naive-tiled) and C
// (simdgroup_matrix), half×half→float, nn layout, square D. Checksum-gates vs float64 then times
// W warmups + R reps, emitting CELL_CSV_COLUMNS with the given path label so the numbers sit in the
// same schema as the MPP runs for the H-6 shootout / cheap-baseline gate.
//
// Build: clang++ -std=c++17 -fobjc-arc -O2 -Iharness/include -framework Metal -framework Foundation \
//   harness/sweep/baseline_gemm.mm -o build/baseline_gemm
// Run:   build/baseline_gemm <metallib> <fn> <path-label> <tile> <dim> <reps> <warmups> [out.csv]
//   <fn> = mm_naive_tiled | mm_simdgroup ; <tile> = threads-per-TG side (32 for naive, 32 for simdgroup
//   where the TG is one 32-thread simdgroup -> pass 32 and the host maps it to a 1-simdgroup dispatch).
#import <Metal/Metal.h>
#import <Foundation/Foundation.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include "rigel_checksum.h"

namespace {
_Float16 aVal(int m, int k) { return (_Float16)(((m + k) % 4) * 0.25f); }
_Float16 bVal(int k, int n) { return (_Float16)(((k + n) % 3) * 0.5f); }
double pct(const std::vector<double>& s, double p) { return s[std::min(s.size() - 1, (size_t)(p * s.size()))]; }
}  // namespace

int main(int argc, const char* argv[]) {
  @autoreleasepool {
    if (argc < 6) { std::fprintf(stderr, "usage: %s <metallib> <fn> <path-label> <dim> <reps> <warmups> [csv]\n", argv[0]); return 2; }
    const char* libPath = argv[1];
    NSString* fnName = [NSString stringWithUTF8String:argv[2]];
    const char* pathLabel = argv[3];
    const int D = std::atoi(argv[4]);
    const int reps = std::atoi(argv[5]);
    const int warmups = (argc > 6) ? std::atoi(argv[6]) : 10;
    const char* csvPath = (argc > 7) ? argv[7] : nullptr;
    if (D % 32 != 0) { std::fprintf(stderr, "RIGEL: dim %d must be a multiple of 32\n", D); return 2; }
    const bool isSimd = (std::strcmp(argv[2], "mm_simdgroup") == 0);

    id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
    if (!dev) { std::fprintf(stderr, "RIGEL: no Metal device\n"); return 2; }
    NSError* err = nil;
    id<MTLLibrary> lib = [dev newLibraryWithURL:[NSURL fileURLWithPath:[NSString stringWithUTF8String:libPath]] error:&err];
    if (!lib) { std::fprintf(stderr, "RIGEL: load metallib: %s\n", err.localizedDescription.UTF8String); return 2; }
    id<MTLFunction> fn = [lib newFunctionWithName:fnName];
    id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:&err];
    if (!pso) { std::fprintf(stderr, "RIGEL: pso %s: %s\n", argv[2], err.localizedDescription.UTF8String); return 2; }

    const size_t n = (size_t)D * D;
    std::vector<_Float16> A(n), B(n);
    for (int m = 0; m < D; ++m) for (int k = 0; k < D; ++k) A[(size_t)m * D + k] = aVal(m, k);
    for (int k = 0; k < D; ++k) for (int j = 0; j < D; ++j) B[(size_t)k * D + j] = bVal(k, j);
    id<MTLBuffer> bA = [dev newBufferWithBytes:A.data() length:n * sizeof(_Float16) options:MTLResourceStorageModeShared];
    id<MTLBuffer> bB = [dev newBufferWithBytes:B.data() length:n * sizeof(_Float16) options:MTLResourceStorageModeShared];
    id<MTLBuffer> bC = [dev newBufferWithLength:n * sizeof(float) options:MTLResourceStorageModeShared];
    uint32_t dim = (uint32_t)D;
    id<MTLBuffer> bDim = [dev newBufferWithBytes:&dim length:sizeof(dim) options:MTLResourceStorageModeShared];

    id<MTLCommandQueue> q = [dev newCommandQueue];
    // Naive: grid (D/32, D/32), TG (32,32,1)=1024 threads. simdgroup: grid (D/32,D/32), TG (32,1,1)=1 simdgroup.
    const MTLSize grid = MTLSizeMake(D / 32, D / 32, 1);
    const MTLSize tptg = isSimd ? MTLSizeMake(32, 1, 1) : MTLSizeMake(32, 32, 1);

    auto run = [&]() -> double {
      id<MTLCommandBuffer> cmd = [q commandBuffer];
      id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
      [enc setComputePipelineState:pso];
      [enc setBuffer:bA offset:0 atIndex:0];
      [enc setBuffer:bB offset:0 atIndex:1];
      [enc setBuffer:bC offset:0 atIndex:2];
      [enc setBuffer:bDim offset:0 atIndex:3];
      [enc dispatchThreadgroups:grid threadsPerThreadgroup:tptg];
      [enc endEncoding]; [cmd commit]; [cmd waitUntilCompleted];
      if (cmd.status != MTLCommandBufferStatusCompleted) {
        std::fprintf(stderr, "RIGEL: cmd status=%ld err=%s\n", (long)cmd.status,
                     cmd.error ? cmd.error.localizedDescription.UTF8String : "(none)");
        return -1.0;
      }
      return (cmd.GPUEndTime - cmd.GPUStartTime) * 1e3;
    };

    if (run() < 0) return 3;
    const float* C = (const float*)bC.contents;
    const rigel::ChecksumResult ck = rigel::checksum_mn(C, D, D, /*tol=*/1e-3, [&](int m, int j) {
      double ref = 0.0;
      for (int k = 0; k < D; ++k) ref += (double)A[(size_t)m * D + k] * (double)B[(size_t)k * D + j];
      return ref;
    });
    if (!ck.pass) {
      std::printf("path=%s op=%s %dx%dx%d  max_rel_err=%.6g refMax=%.1f CHECKSUM=GARBAGE\n",
                  pathLabel, argv[2], D, D, D, ck.max_rel_err, ck.ref_max);
      return 1;
    }

    for (int i = 0; i < warmups; ++i) if (run() < 0) return 3;
    const double kFlop = 2.0 * (double)D * D * D;
    FILE* csv = csvPath ? std::fopen(csvPath, "w") : nullptr;
    if (csv) std::fprintf(csv, "path,dtype_combo,M,N,K,scope,layout,epilogue,run,gflops,gpu_ms,max_rel_err,checksum\n");
    std::vector<double> ms(reps), gflops(reps);
    const char* scope = isSimd ? "simdgroup_matrix" : "threadgroup_tiled";
    for (int r = 0; r < reps; ++r) {
      const double t = run();
      if (t < 0) return 3;
      ms[r] = t; gflops[r] = kFlop / (t * 1e6);
      if (csv)
        std::fprintf(csv, "%s,half*half->float,%d,%d,%d,%s,nn,none,%d,%.3f,%.6f,%.3g,PASS\n",
                     pathLabel, D, D, D, scope, r, gflops[r], ms[r], ck.max_rel_err);
      if ((r + 1) % 100 == 0 || r + 1 == reps) std::fprintf(stderr, "  rep %d/%d\n", r + 1, reps);
    }
    if (csv) std::fclose(csv);
    std::sort(ms.begin(), ms.end());
    std::sort(gflops.begin(), gflops.end());
    std::printf("path=%s op=%s %dx%dx%d (nn)\n", pathLabel, argv[2], D, D, D);
    std::printf("checksum=PASS max_rel_err=%.3g (ref_max=%.1f)\n", ck.max_rel_err, ck.ref_max);
    std::printf("reps=%d warmups=%d  median_gpu_ms=%.4f  median_gflops=%.1f  IQR_gflops=%.1f\n",
                reps, warmups, pct(ms, 0.50), pct(gflops, 0.50), pct(gflops, 0.75) - pct(gflops, 0.25));
    if (csvPath) std::printf("csv=%s\n", csvPath);
    return 0;
  }
}
