// RIGEL fp8 (e4m3) tiled GEMM host — the H-4 throughput half (fp8 side), same nt layout as the fp16
// harness so the two are apples-to-apples. Pipeline: gen float A,Bt -> GPU pack to e4m3 -> tiled fp8
// matmul2d -> tile-order float64 checksum (reference from the EXACT fp8 bytes) -> time the GEMM only
// (packing excluded, like the half host excludes the transpose). Emits CELL_CSV_COLUMNS (e4m3,nt).
//
// Build: clang++ -std=c++17 -fobjc-arc -O2 -framework Metal -framework Foundation \
//   harness/sweep/matmul2d_tiled_fp8.mm -o build/matmul2d_tiled_fp8
// Run:   build/matmul2d_tiled_fp8 <metallib> <dim> <reps> <warmups> [out.csv]   (dim must be mult of 128)
#import <Metal/Metal.h>
#import <Foundation/Foundation.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace {
constexpr int TM = 64, TN = 64;

float aVal(int m, int k) { return (float)(((m + k) % 4) * 0.25f); }   // e4m3-exact
float bVal(int k, int j) { return (float)(((k + j) % 3) * 0.5f); }    // e4m3-exact

double e4m3Decode(uint8_t b) {
  const int sign = (b >> 7) & 1, exp = (b >> 3) & 0xF, man = b & 0x7;
  const double sgn = sign ? -1.0 : 1.0;
  if (exp == 0xF) return (man == 0x7) ? NAN : sgn * (1.0 + man / 8.0) * std::pow(2.0, exp - 7);
  if (exp == 0) return sgn * (man / 8.0) * std::pow(2.0, 1 - 7);
  return sgn * (1.0 + man / 8.0) * std::pow(2.0, exp - 7);
}

double pct(const std::vector<double>& s, double p) { return s[std::min(s.size() - 1, (size_t)(p * s.size()))]; }

id<MTLComputePipelineState> pipe(id<MTLDevice> dev, id<MTLLibrary> lib, NSString* n) {
  NSError* e = nil;
  id<MTLFunction> f = [lib newFunctionWithName:n];
  if (!f) { std::fprintf(stderr, "RIGEL: fn %s missing\n", n.UTF8String); return nil; }
  id<MTLComputePipelineState> p = [dev newComputePipelineStateWithFunction:f error:&e];
  if (!p) std::fprintf(stderr, "RIGEL: pso %s: %s\n", n.UTF8String, e.localizedDescription.UTF8String);
  return p;
}
}  // namespace

int main(int argc, const char* argv[]) {
  @autoreleasepool {
    const char* libPath = (argc > 1) ? argv[1] : "build/matmul2d_tiled_fp8.metallib";
    const int D = (argc > 2) ? std::atoi(argv[2]) : 1024;
    const int reps = (argc > 3) ? std::atoi(argv[3]) : 50;
    const int warmups = (argc > 4) ? std::atoi(argv[4]) : 10;
    const char* csvPath = (argc > 5) ? argv[5] : nullptr;
    if (D % 128 != 0) { std::fprintf(stderr, "RIGEL: fp8 dim %d must be a multiple of 128 (C-007)\n", D); return 2; }

    id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
    if (!dev) { std::fprintf(stderr, "RIGEL: no Metal device\n"); return 2; }
    NSError* err = nil;
    id<MTLLibrary> lib = [dev newLibraryWithURL:[NSURL fileURLWithPath:[NSString stringWithUTF8String:libPath]] error:&err];
    if (!lib) { std::fprintf(stderr, "RIGEL: load metallib: %s\n", err.localizedDescription.UTF8String); return 2; }
    id<MTLComputePipelineState> psoPack = pipe(dev, lib, @"pack_e4m3");
    id<MTLComputePipelineState> psoMM = pipe(dev, lib, @"mm_tiled_fp8");
    if (!psoPack || !psoMM) return 2;

    const size_t nElem = (size_t)D * D;
    std::vector<float> Af(nElem), Btf(nElem);
    for (int m = 0; m < D; ++m) for (int k = 0; k < D; ++k) Af[(size_t)m * D + k] = aVal(m, k);
    for (int j = 0; j < D; ++j) for (int k = 0; k < D; ++k) Btf[(size_t)j * D + k] = bVal(k, j);  // Bt[j][k]=B[k][j]

    id<MTLBuffer> bAf = [dev newBufferWithBytes:Af.data() length:nElem * sizeof(float) options:MTLResourceStorageModeShared];
    id<MTLBuffer> bBtf = [dev newBufferWithBytes:Btf.data() length:nElem * sizeof(float) options:MTLResourceStorageModeShared];
    id<MTLBuffer> bA8 = [dev newBufferWithLength:nElem options:MTLResourceStorageModeShared];   // uchar e4m3
    id<MTLBuffer> bBt8 = [dev newBufferWithLength:nElem options:MTLResourceStorageModeShared];
    id<MTLBuffer> bC = [dev newBufferWithLength:nElem * sizeof(float) options:MTLResourceStorageModeShared];
    uint32_t dim = (uint32_t)D, count = (uint32_t)nElem;
    id<MTLBuffer> bDim = [dev newBufferWithBytes:&dim length:sizeof(dim) options:MTLResourceStorageModeShared];
    id<MTLBuffer> bCount = [dev newBufferWithBytes:&count length:sizeof(count) options:MTLResourceStorageModeShared];

    id<MTLCommandQueue> q = [dev newCommandQueue];

    // ---- pack A and Bt to e4m3 (one-time setup; not timed) ----
    {
      id<MTLCommandBuffer> cmd = [q commandBuffer];
      id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
      const NSUInteger w = psoPack.threadExecutionWidth;
      const NSUInteger groups = ((nElem / 4) + w - 1) / w;
      for (NSArray* pr in @[@[bAf, bA8], @[bBtf, bBt8]]) {
        [enc setComputePipelineState:psoPack];
        [enc setBuffer:pr[0] offset:0 atIndex:0];
        [enc setBuffer:pr[1] offset:0 atIndex:1];
        [enc setBuffer:bCount offset:0 atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(groups, 1, 1) threadsPerThreadgroup:MTLSizeMake(w, 1, 1)];
      }
      [enc endEncoding]; [cmd commit]; [cmd waitUntilCompleted];
      if (cmd.status != MTLCommandBufferStatusCompleted) { std::fprintf(stderr, "RIGEL: pack failed\n"); return 3; }
    }

    const NSUInteger w = psoMM.threadExecutionWidth;
    const MTLSize grid = MTLSizeMake(D / TM, D / TN, 1);
    const MTLSize tptg = MTLSizeMake(w * 4, 1, 1);
    auto gemm = [&]() -> double {
      id<MTLCommandBuffer> cmd = [q commandBuffer];
      id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
      [enc setComputePipelineState:psoMM];
      [enc setBuffer:bA8 offset:0 atIndex:0];
      [enc setBuffer:bBt8 offset:0 atIndex:1];
      [enc setBuffer:bC offset:0 atIndex:2];
      [enc setBuffer:bDim offset:0 atIndex:3];
      [enc dispatchThreadgroups:grid threadsPerThreadgroup:tptg];
      [enc endEncoding]; [cmd commit]; [cmd waitUntilCompleted];
      if (cmd.status != MTLCommandBufferStatusCompleted) {
        std::fprintf(stderr, "RIGEL: gemm status=%ld\n", (long)cmd.status); return -1.0;
      }
      return (cmd.GPUEndTime - cmd.GPUStartTime) * 1e3;
    };

    if (gemm() < 0) return 3;

    // ---- tile-order checksum vs float64 from the EXACT fp8 bytes ----
    const uint8_t* A8 = (const uint8_t*)bA8.contents;
    const uint8_t* Bt8 = (const uint8_t*)bBt8.contents;
    const float* C = (const float*)bC.contents;
    std::vector<double> dA(nElem), dBt(nElem);
    for (size_t i = 0; i < nElem; ++i) { dA[i] = e4m3Decode(A8[i]); dBt[i] = e4m3Decode(Bt8[i]); }
    const int tilesN = D / TN, tilesM = D / TM;
    double maxRel = 0.0, refMax = 0.0;
    for (int im = 0; im < tilesM; ++im)
      for (int in = 0; in < tilesN; ++in)
        for (int r = 0; r < TM; ++r)
          for (int c = 0; c < TN; ++c) {
            const int m = im * TM + r, j = in * TN + c;
            double ref = 0.0;
            for (int k = 0; k < D; ++k) ref += dA[(size_t)m * D + k] * dBt[(size_t)j * D + k];
            const double got = (double)C[((size_t)im * tilesN + in) * TM * TN + (size_t)r * TN + c];
            const double re = (ref != 0.0) ? std::fabs(got - ref) / std::fabs(ref) : std::fabs(got - ref);
            if (re > maxRel) maxRel = re;
            if (std::fabs(ref) > refMax) refMax = std::fabs(ref);
          }
    const double tol = 1e-3;
    if (maxRel > tol) {
      std::printf("device=%s\nop=tiled matmul2d e4m3*e4m3->float %dx%dx%d (nt)  max_rel_err=%.6g refMax=%.1f CHECKSUM=GARBAGE\n",
                  dev.name.UTF8String, D, D, D, maxRel, refMax);
      return 1;
    }

    for (int i = 0; i < warmups; ++i) if (gemm() < 0) return 3;

    const double kFlop = 2.0 * (double)D * D * D;
    FILE* csv = csvPath ? std::fopen(csvPath, "w") : nullptr;
    if (csv) std::fprintf(csv, "path,dtype_combo,M,N,K,scope,layout,epilogue,run,gflops,gpu_ms,max_rel_err,checksum\n");
    std::vector<double> ms(reps), gflops(reps);
    for (int r = 0; r < reps; ++r) {
      const double t = gemm();
      if (t < 0) return 3;
      ms[r] = t; gflops[r] = kFlop / (t * 1e6);
      if (csv)
        std::fprintf(csv, "mpp-host-bound,e4m3*e4m3->float,%d,%d,%d,execution_simdgroups<4>,nt,none,%d,%.3f,%.6f,%.3g,PASS\n",
                     D, D, D, r, gflops[r], ms[r], maxRel);
      if ((r + 1) % 100 == 0 || r + 1 == reps) std::fprintf(stderr, "  rep %d/%d\n", r + 1, reps);
    }
    if (csv) std::fclose(csv);

    std::sort(ms.begin(), ms.end());
    std::sort(gflops.begin(), gflops.end());
    std::printf("device=%s\n", dev.name.UTF8String);
    std::printf("op=tiled matmul2d e4m3*e4m3->float %dx%dx%d (nt) tile=%dx%d simdgroups=4 threadgroups=%lux%lu\n",
                D, D, D, TM, TN, (unsigned long)grid.width, (unsigned long)grid.height);
    std::printf("checksum=PASS max_rel_err=%.3g (ref_max=%.1f)\n", maxRel, refMax);
    std::printf("reps=%d warmups=%d  median_gpu_ms=%.4f  median_gflops=%.1f  IQR_gflops=%.1f  (p25=%.1f p75=%.1f)\n",
                reps, warmups, pct(ms, 0.50), pct(gflops, 0.50), pct(gflops, 0.75) - pct(gflops, 0.25),
                pct(gflops, 0.25), pct(gflops, 0.75));
    if (csvPath) std::printf("csv=%s\n", csvPath);
    return 0;
  }
}
