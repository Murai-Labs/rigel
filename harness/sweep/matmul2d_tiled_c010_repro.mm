// RIGEL tiled GEMM — C-010 NEGATIVE-RESULT REPRODUCER (Objective-C++). Intended to be the real
// device-throughput matmul2d, but it DEMONSTRATES that tensor_inline cannot tile: the checksum +
// per-tile correctness map show only the (0,0) tile is correct (every offset tile reads the wrong
// region because tensor_inline's slice() does not offset the op's reads, and tensor_inline is
// contiguous-only so it cannot express B's strided column-tile or C's strided output-tile).
// A working tiled GEMM requires host-bound MTLTensors via the MTL4 argument-table path (see C-010).
// The timing path below is unreachable (checksum is GARBAGE) and kept only to document the intent.
//
// Build: clang++ -std=c++17 -fobjc-arc -O2 -Iharness/include -framework Metal -framework Foundation \
//   harness/sweep/matmul2d_tiled.mm -o build/matmul2d_tiled
// Run:   build/matmul2d_tiled <metallib> <dim> <reps> <warmups> [out.csv]
#import <Metal/Metal.h>
#import <Foundation/Foundation.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include "rigel_checksum.h"

namespace {
constexpr int TM = 64, TN = 64;   // must match the kernel's tile

_Float16 aVal(int m, int k) { return (_Float16)(((m + k) % 4) * 0.25f); }   // {0,.25,.5,.75} half-exact
_Float16 bVal(int k, int n) { return (_Float16)(((k + n) % 3) * 0.5f); }    // {0,.5,1.0}    half-exact
}  // namespace

int main(int argc, const char* argv[]) {
  @autoreleasepool {
    const char* libPath = (argc > 1) ? argv[1] : "build/matmul2d_tiled.metallib";
    const int D = (argc > 2) ? std::atoi(argv[2]) : 512;
    const int reps = (argc > 3) ? std::atoi(argv[3]) : 50;
    const int warmups = (argc > 4) ? std::atoi(argv[4]) : 5;
    const char* csvPath = (argc > 5) ? argv[5] : nullptr;
    if (D % TM != 0 || D % TN != 0) {
      std::fprintf(stderr, "RIGEL: dim %d must be a multiple of TM=%d and TN=%d\n", D, TM, TN); return 2;
    }

    id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
    if (!dev) { std::fprintf(stderr, "RIGEL: no Metal device\n"); return 2; }
    NSError* err = nil;
    id<MTLLibrary> lib = [dev newLibraryWithURL:[NSURL fileURLWithPath:[NSString stringWithUTF8String:libPath]] error:&err];
    if (!lib) { std::fprintf(stderr, "RIGEL: load metallib: %s\n", err.localizedDescription.UTF8String); return 2; }
    id<MTLFunction> fn = [lib newFunctionWithName:@"mm_tiled_half"];
    id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:&err];
    if (!pso) { std::fprintf(stderr, "RIGEL: pso: %s\n", err.localizedDescription.UTF8String); return 2; }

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
    const NSUInteger w = pso.threadExecutionWidth;                 // 32
    const MTLSize grid = MTLSizeMake(D / TM, D / TN, 1);
    const MTLSize tptg = MTLSizeMake(w * 4, 1, 1);                 // 4 SIMD-groups

    auto dispatchOnce = [&]() -> double {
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
      return (cmd.GPUEndTime - cmd.GPUStartTime) * 1e3;   // ms
    };

    if (dispatchOnce() < 0) return 3;

    // float64 reference from the exact half inputs.
    const float* C = (const float*)bC.contents;
    const rigel::ChecksumResult ck = rigel::checksum_mn(C, D, D, /*tol=*/1e-3, [&](int m, int j) {
      double ref = 0.0;
      for (int k = 0; k < D; ++k) ref += (double)A[(size_t)m * D + k] * (double)B[(size_t)k * D + j];
      return ref;
    });

    if (!ck.pass) {
      size_t nonzero = 0; for (size_t i = 0; i < n; ++i) if (C[i] != 0.0f) ++nonzero;
      double ref00 = 0.0; for (int k = 0; k < D; ++k) ref00 += (double)A[k] * (double)B[(size_t)k * D];
      std::printf("device=%s\n", dev.name.UTF8String);
      std::printf("op=tiled matmul2d half*half->float %dx%dx%d tile=%dx%d simdgroups=4\n", D, D, D, TM, TN);
      std::printf("ref_max=%.4f max_abs_err=%.6g max_rel_err=%.6g\n", ck.ref_max, ck.max_abs_err, ck.max_rel_err);
      std::printf("DEBUG nonzero=%zu/%zu  C[0,0]=%.4f C[0,1]=%.4f C[1,0]=%.4f  ref[0,0]=%.4f\n",
                  nonzero, n, C[0], C[1], C[(size_t)D], ref00);
      // Map which 64x64 tiles are correct (.) vs wrong (X), comparing tile-corner GPU vs ref.
      const int nb = D / 64;
      for (int br = 0; br < nb && br < 8; ++br) {
        char line[16]; int li = 0;
        for (int bc = 0; bc < nb && bc < 8; ++bc) {
          int m = br * 64, j = bc * 64;
          double ref = 0.0; for (int k = 0; k < D; ++k) ref += (double)A[(size_t)m*D+k]*(double)B[(size_t)k*D+j];
          double got = (double)C[(size_t)m*D + j];
          line[li++] = (std::fabs(got-ref) <= 1e-2*(1+std::fabs(ref))) ? '.' : 'X';
        }
        line[li] = 0;
        std::printf("  tile-row %d: %s\n", br, line);
      }
      std::printf("CHECKSUM=GARBAGE  (tiling/slicing wrong — not timing)\n");
      return 1;
    }

    for (int i = 0; i < warmups; ++i) if (dispatchOnce() < 0) return 3;

    const double kFlop = 2.0 * (double)D * D * D;
    FILE* csv = csvPath ? std::fopen(csvPath, "w") : nullptr;
    if (csv) std::fprintf(csv, "path,dtype_combo,M,N,K,scope,layout,epilogue,run,gflops,gpu_ms,max_rel_err,checksum\n");
    std::vector<double> ms(reps), gflops(reps);
    for (int r = 0; r < reps; ++r) {
      const double t = dispatchOnce();
      if (t < 0) return 3;
      ms[r] = t; gflops[r] = kFlop / (t * 1e6);
      if (csv)
        std::fprintf(csv, "mpp-host-bound,half*half->float,%d,%d,%d,execution_simdgroups<4>,nn,none,%d,%.4f,%.6f,%.3g,PASS\n",
                     D, D, D, r, gflops[r], ms[r], ck.max_rel_err);
      if ((r + 1) % 100 == 0 || r + 1 == reps)
        std::fprintf(stderr, "  rep %d/%d\n", r + 1, reps);
    }
    if (csv) std::fclose(csv);

    std::sort(ms.begin(), ms.end());
    std::sort(gflops.begin(), gflops.end());
    auto pct = [](const std::vector<double>& v, double p) { return v[std::min(v.size() - 1, (size_t)(p * v.size()))]; };

    std::printf("device=%s\n", dev.name.UTF8String);
    std::printf("op=tiled matmul2d half*half->float %dx%dx%d tile=%dx%d simdgroups=4 threadgroups=%lux%lu\n",
                D, D, D, TM, TN, (unsigned long)grid.width, (unsigned long)grid.height);
    std::printf("checksum=PASS max_rel_err=%.3g (ref_max=%.2f)\n", ck.max_rel_err, ck.ref_max);
    std::printf("reps=%d warmups=%d  median_gpu_ms=%.4f  median_gflops=%.2f  IQR_gflops=%.2f\n",
                reps, warmups, pct(ms, 0.50), pct(gflops, 0.50), pct(gflops, 0.75) - pct(gflops, 0.25));
    std::printf("NOTE: real tiled throughput, but a \"faster\" claim still needs the G3 baselines + locked epsilon.\n");
    if (csvPath) std::printf("csv=%s\n", csvPath);
    return 0;
  }
}
