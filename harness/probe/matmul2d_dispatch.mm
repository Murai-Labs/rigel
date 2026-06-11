// RIGEL dispatch host (Objective-C++) — G2.001 acceptance #2 / fills the G1 "runs?" column.
// Loads the compiled matmul2d_dispatch.metallib, binds three device buffers, dispatches the
// MPP matmul2d (half x half -> float, 64^3) on M4 Max, reads back C, and checksum-verifies
// against a float64 CPU reference computed from the SAME half inputs. This is the seed of the
// harness + checksum gate.
//
// Build:
//   clang++ -std=c++17 -fobjc-arc -O2 -framework Metal -framework Foundation \
//     harness/probe/matmul2d_dispatch.mm -o build/matmul2d_dispatch
// Run (expects the metallib path as argv[1], default build/matmul2d_dispatch.metallib):
//   build/matmul2d_dispatch build/matmul2d_dispatch.metallib
#import <Metal/Metal.h>
#import <Foundation/Foundation.h>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
#include "rigel_checksum.h"   // G2.004: shared float64-reference checksum (build with -Iharness/include)

static constexpr int M = 64, N = 64, K = 64;

// Deterministic, bounded half inputs (kept small so half quantization + K=64 accumulation
// stay well inside range). Returns the value as _Float16 so host reference and GPU see identical bits.
static _Float16 aVal(int m, int k) { return (_Float16)(((m + k) % 7) * 0.1f); }
static _Float16 bVal(int k, int n) { return (_Float16)(((k + n) % 5) * 0.1f); }

int main(int argc, const char* argv[]) {
  @autoreleasepool {
    const char* libPath = (argc > 1) ? argv[1] : "build/matmul2d_dispatch.metallib";

    id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
    if (!dev) { std::fprintf(stderr, "RIGEL: no Metal device\n"); return 2; }

    NSError* err = nil;
    NSURL* url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:libPath]];
    id<MTLLibrary> lib = [dev newLibraryWithURL:url error:&err];
    if (!lib) { std::fprintf(stderr, "RIGEL: load metallib failed: %s\n", err.localizedDescription.UTF8String); return 2; }
    id<MTLFunction> fn = [lib newFunctionWithName:@"matmul2d_64"];
    if (!fn) { std::fprintf(stderr, "RIGEL: function matmul2d_64 not found\n"); return 2; }
    id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:&err];
    if (!pso) { std::fprintf(stderr, "RIGEL: pipeline failed: %s\n", err.localizedDescription.UTF8String); return 2; }

    // Host inputs (row-major).
    std::vector<_Float16> A((size_t)M * K), B((size_t)K * N);
    for (int m = 0; m < M; ++m) for (int k = 0; k < K; ++k) A[(size_t)m * K + k] = aVal(m, k);
    for (int k = 0; k < K; ++k) for (int n = 0; n < N; ++n) B[(size_t)k * N + n] = bVal(k, n);

    id<MTLBuffer> bufA = [dev newBufferWithBytes:A.data() length:A.size() * sizeof(_Float16) options:MTLResourceStorageModeShared];
    id<MTLBuffer> bufB = [dev newBufferWithBytes:B.data() length:B.size() * sizeof(_Float16) options:MTLResourceStorageModeShared];
    id<MTLBuffer> bufC = [dev newBufferWithLength:(size_t)M * N * sizeof(float) options:MTLResourceStorageModeShared];

    id<MTLCommandQueue> q = [dev newCommandQueue];
    id<MTLCommandBuffer> cmd = [q commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
    [enc setComputePipelineState:pso];
    [enc setBuffer:bufA offset:0 atIndex:0];
    [enc setBuffer:bufB offset:0 atIndex:1];
    [enc setBuffer:bufC offset:0 atIndex:2];
    // execution_simdgroups<1> -> one simdgroup per threadgroup.
    NSUInteger w = pso.threadExecutionWidth;            // 32 on Apple GPUs
    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(w, 1, 1)];
    [enc endEncoding];
    [cmd commit];
    [cmd waitUntilCompleted];

    if (cmd.status != MTLCommandBufferStatusCompleted) {
      std::fprintf(stderr, "RIGEL: command buffer status=%ld error=%s\n",
                   (long)cmd.status, cmd.error ? cmd.error.localizedDescription.UTF8String : "(none)");
      return 3;
    }

    // float64 CPU reference from identical half inputs, via the shared checksum (G2.004).
    const float* C = (const float*)bufC.contents;
    const double tol = 1e-1;   // generous smoke tolerance (relative); centralized policy lives in
                               // configs/dtype-tolerances.toml for the real sweep.
    const rigel::ChecksumResult ck = rigel::checksum_mn(C, M, N, tol, [&](int m, int n) {
      double ref = 0.0;
      for (int k = 0; k < K; ++k) ref += (double)A[(size_t)m * K + k] * (double)B[(size_t)k * N + n];
      return ref;
    });
    double sumGpu = 0.0;
    for (int i = 0; i < M * N; ++i) sumGpu += (double)C[i];
    const double gpuMs = (cmd.GPUEndTime - cmd.GPUStartTime) * 1e3;

    std::printf("device=%s\n", dev.name.UTF8String);
    std::printf("shape=%dx%dx%d dtype=half*half->float scope=execution_simdgroups<1> threadsPerTG=%lu\n",
                M, N, K, (unsigned long)w);
    std::printf("checksum_sum_gpu=%.6f max_abs_err=%.6g max_rel_err=%.6g tol=%.3g\n",
                sumGpu, ck.max_abs_err, ck.max_rel_err, tol);
    std::printf("gpu_time_ms=%.4f\n", gpuMs);
    std::printf("CHECKSUM=%s\n", ck.pass ? "PASS" : "GARBAGE");
    return ck.pass ? 0 : 1;
  }
}
