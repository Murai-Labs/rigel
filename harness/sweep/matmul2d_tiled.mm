// RIGEL tiled multi-threadgroup GEMM host (Objective-C++) — REAL device-throughput matmul2d.
// Drives kernels/probes/matmul2d_tiled.metal (contiguous-tile / nt layout: B pre-transposed to N×K,
// C written tile-contiguous — the layout that lets tensor_inline tile, sidestepping C-010's
// host-bound-MTLTensor requirement). Pipeline: transpose B -> dispatch (D/TM × D/TN grid, 4 SIMD-
// groups) -> tile-order float64 checksum gate -> W warmups + R reps -> median GFLOP/s + IQR + CSV.
//
// Because the full matrix is tiled across the GPU, GFLOP/s here IS a device-throughput measurement
// (a "faster" claim still needs the G3 baselines + locked ε; this is the harness, not the verdict).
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

namespace {
constexpr int TM = 64, TN = 64;   // must match the kernel tile

_Float16 aVal(int m, int k) { return (_Float16)(((m + k) % 4) * 0.25f); }   // {0,.25,.5,.75} half-exact
_Float16 bVal(int k, int j) { return (_Float16)(((k + j) % 3) * 0.5f); }    // {0,.5,1.0}    half-exact

double pct(const std::vector<double>& sorted, double p) {
  return sorted[std::min(sorted.size() - 1, (size_t)(p * sorted.size()))];
}
}  // namespace

int main(int argc, const char* argv[]) {
  @autoreleasepool {
    const char* libPath = (argc > 1) ? argv[1] : "build/matmul2d_tiled.metallib";
    const int D = (argc > 2) ? std::atoi(argv[2]) : 1024;
    const int reps = (argc > 3) ? std::atoi(argv[3]) : 50;
    const int warmups = (argc > 4) ? std::atoi(argv[4]) : 10;
    const char* csvPath = (argc > 5) ? argv[5] : nullptr;
    if (D % TM != 0 || D % TN != 0) {
      std::fprintf(stderr, "RIGEL: dim %d must be a multiple of %d\n", D, TM); return 2;
    }

    id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
    if (!dev) { std::fprintf(stderr, "RIGEL: no Metal device\n"); return 2; }
    NSError* err = nil;
    id<MTLLibrary> lib = [dev newLibraryWithURL:[NSURL fileURLWithPath:[NSString stringWithUTF8String:libPath]] error:&err];
    if (!lib) { std::fprintf(stderr, "RIGEL: load metallib: %s\n", err.localizedDescription.UTF8String); return 2; }
    id<MTLFunction> fn = [lib newFunctionWithName:@"mm_tiled_half"];
    id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:&err];
    if (!pso) { std::fprintf(stderr, "RIGEL: pso: %s\n", err.localizedDescription.UTF8String); return 2; }

    const size_t nElem = (size_t)D * D;
    // A is M×K row-major; B is supplied PRE-TRANSPOSED as N×K (Bt[j][k] = B[k][j]).
    std::vector<_Float16> A(nElem), Bt(nElem);
    for (int m = 0; m < D; ++m) for (int k = 0; k < D; ++k) A[(size_t)m * D + k] = aVal(m, k);
    for (int j = 0; j < D; ++j) for (int k = 0; k < D; ++k) Bt[(size_t)j * D + k] = bVal(k, j);

    id<MTLBuffer> bA = [dev newBufferWithBytes:A.data() length:nElem * sizeof(_Float16) options:MTLResourceStorageModeShared];
    id<MTLBuffer> bB = [dev newBufferWithBytes:Bt.data() length:nElem * sizeof(_Float16) options:MTLResourceStorageModeShared];
    id<MTLBuffer> bC = [dev newBufferWithLength:nElem * sizeof(float) options:MTLResourceStorageModeShared];  // tile-ordered
    uint32_t dim = (uint32_t)D;
    id<MTLBuffer> bDim = [dev newBufferWithBytes:&dim length:sizeof(dim) options:MTLResourceStorageModeShared];

    id<MTLCommandQueue> q = [dev newCommandQueue];
    const NSUInteger w = pso.threadExecutionWidth;
    const MTLSize grid = MTLSizeMake(D / TM, D / TN, 1);
    const MTLSize tptg = MTLSizeMake(w * 4, 1, 1);              // 4 SIMD-groups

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
      return (cmd.GPUEndTime - cmd.GPUStartTime) * 1e3;        // ms
    };

    if (dispatchOnce() < 0) return 3;

    // Tile-order float64 checksum: Ctiles[(im*tilesN+in)*TM*TN + r*TN + c] vs ref(im*TM+r, in*TN+c).
    const float* C = (const float*)bC.contents;
    const int tilesN = D / TN, tilesM = D / TM;
    double maxRel = 0.0, maxAbs = 0.0, refMax = 0.0;
    for (int im = 0; im < tilesM; ++im) {
      for (int in = 0; in < tilesN; ++in) {
        for (int r = 0; r < TM; ++r) {
          for (int c = 0; c < TN; ++c) {
            const int m = im * TM + r, j = in * TN + c;
            double ref = 0.0;
            for (int k = 0; k < D; ++k) ref += (double)A[(size_t)m * D + k] * (double)Bt[(size_t)j * D + k];
            const double got = (double)C[((size_t)im * tilesN + in) * TM * TN + (size_t)r * TN + c];
            const double ae = std::fabs(got - ref);
            if (ae > maxAbs) maxAbs = ae;
            const double re = (ref != 0.0) ? ae / std::fabs(ref) : ae;
            if (re > maxRel) maxRel = re;
            if (std::fabs(ref) > refMax) refMax = std::fabs(ref);
          }
        }
      }
    }
    const double tol = 1e-3;
    if (maxRel > tol) {
      std::printf("device=%s\nop=tiled matmul2d half*half->float %dx%dx%d (nt) tile=%dx%d\n",
                  dev.name.UTF8String, D, D, D, TM, TN);
      std::printf("max_abs_err=%.6g max_rel_err=%.6g refMax=%.2f  CHECKSUM=GARBAGE\n", maxAbs, maxRel, refMax);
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
        std::fprintf(csv, "mpp-host-bound,half*half->float,%d,%d,%d,execution_simdgroups<4>,nt,none,%d,%.3f,%.6f,%.3g,PASS\n",
                     D, D, D, r, gflops[r], ms[r], maxRel);
      if ((r + 1) % 100 == 0 || r + 1 == reps) std::fprintf(stderr, "  rep %d/%d\n", r + 1, reps);
    }
    if (csv) std::fclose(csv);

    std::sort(ms.begin(), ms.end());
    std::sort(gflops.begin(), gflops.end());
    std::printf("device=%s\n", dev.name.UTF8String);
    std::printf("op=tiled matmul2d half*half->float %dx%dx%d (nt) tile=%dx%d simdgroups=4 threadgroups=%lux%lu\n",
                D, D, D, TM, TN, (unsigned long)grid.width, (unsigned long)grid.height);
    std::printf("checksum=PASS max_rel_err=%.3g (ref_max=%.1f)\n", maxRel, refMax);
    std::printf("reps=%d warmups=%d  median_gpu_ms=%.4f  median_gflops=%.1f  IQR_gflops=%.1f  (p25=%.1f p75=%.1f)\n",
                reps, warmups, pct(ms, 0.50), pct(gflops, 0.50), pct(gflops, 0.75) - pct(gflops, 0.25),
                pct(gflops, 0.25), pct(gflops, 0.75));
    std::printf("NOTE: real tiled throughput; a \"faster\" claim still needs the G3 baselines + locked epsilon.\n");
    if (csvPath) std::printf("csv=%s\n", csvPath);
    return 0;
  }
}
