// RIGEL fp8 matmul2d correctness host (Objective-C++) — Track A / H-2 accumulator signal on M4 Max.
// Pipeline: host floats -> GPU pack_e4m3 -> fp8 bytes -> {GPU matmul2d_fp8_128, host decodes the SAME
// bytes via OCP decode for a float64 reference} -> checksum. Because both operands are the identical
// fp8-quantized bytes, the checksum isolates the GEMM's ACCUMULATION precision (H-2), not quantization.
//
// Requires -std=metal4.1 + macOS 27. NOT a throughput result — the H-4 verdict needs the R>=30 harness.
// Build:
//   clang++ -std=c++17 -fobjc-arc -O2 -framework Metal -framework Foundation \
//     harness/probe/fp8_matmul.mm -o build/fp8_matmul
// Run: build/fp8_matmul build/fp8_matmul.metallib
#import <Metal/Metal.h>
#import <Foundation/Foundation.h>
#include <cstdio>
#include <cstdint>
#include <cmath>
#include <vector>

namespace {

constexpr int kDim = 128;                      // M = N = K
constexpr int kElems = kDim * kDim;

// OCP e4m3 decode (verified 0/256 vs GPU in phase0-fp8-semantics-001) — used for the float64 reference.
double e4m3Decode(uint8_t b) {
  const int sign = (b >> 7) & 0x1;
  const int exp = (b >> 3) & 0xF;
  const int man = b & 0x7;
  const double sgn = sign ? -1.0 : 1.0;
  if (exp == 0xF) return (man == 0x7) ? NAN : sgn * (1.0 + man / 8.0) * std::pow(2.0, exp - 7);
  if (exp == 0) return sgn * (man / 8.0) * std::pow(2.0, 1 - 7);
  return sgn * (1.0 + man / 8.0) * std::pow(2.0, exp - 7);
}

// --- Cell 1 (benign): small in-range inputs; tests basic correctness. All values e4m3-exact AND
//     fp16-exact, so this cell does NOT discriminate accumulator width (it only proves correctness).
float aBenign(int m, int k) { return (float)(((m + k) % 5) * 0.25f); }   // {0,0.25,0.5,0.75,1.0}
float bBenign(int k, int n) { return (float)(((k + n) % 4) * 0.5f); }    // {0,0.5,1.0,1.5}

// --- Cell 2 (accumulator stress, H-2): one large term + many tiny terms whose contribution is lost
//     if the K-reduction runs in fp16. A[m][0]=448 (e4m3 max), A[m][k>0]=0.0625 (=2^-4, e4m3-exact);
//     B[k][n]=1. True sum = 448 + 127*0.0625 = 455.9375 (fp32-exact). Under fp16, 448's ulp is 0.25,
//     so adding 0.0625 rounds away -> a fp16 accumulator collapses toward 448, losing ~7.94 (~1.7%).
float aStress(int m, int k) { return (k == 0) ? 448.0f : 0.0625f; }
float bStress(int k, int n) { return 1.0f; }

id<MTLComputePipelineState> makePipeline(id<MTLDevice> dev, id<MTLLibrary> lib, NSString* name) {
  NSError* err = nil;
  id<MTLFunction> fn = [lib newFunctionWithName:name];
  if (!fn) { std::fprintf(stderr, "RIGEL: function %s missing\n", name.UTF8String); return nil; }
  id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:&err];
  if (!pso) std::fprintf(stderr, "RIGEL: pso %s: %s\n", name.UTF8String, err.localizedDescription.UTF8String);
  return pso;
}

using FillFn = float (*)(int, int);

struct CellResult {
  bool pass;
  double refMax, maxRel, gpuMs, fp16seqRel;  // fp16seqRel: rel err of a fp16-sequential accumulator vs fp64 ref
};

// Pack -> matmul -> float64 reference, for one (fillA, fillB) cell. Also computes what a sequential
// fp16 accumulator WOULD yield, so the GPU result can be placed between fp32-ref and fp16-collapse.
CellResult runCell(id<MTLDevice> dev, id<MTLCommandQueue> q,
                   id<MTLComputePipelineState> psoPack, id<MTLComputePipelineState> psoMM,
                   FillFn fillA, FillFn fillB, const char* label) {
  std::vector<float> Af(kElems), Bf(kElems);
  for (int m = 0; m < kDim; ++m) for (int k = 0; k < kDim; ++k) Af[m * kDim + k] = fillA(m, k);
  for (int k = 0; k < kDim; ++k) for (int n = 0; n < kDim; ++n) Bf[k * kDim + n] = fillB(k, n);

  id<MTLBuffer> bAf = [dev newBufferWithBytes:Af.data() length:kElems * sizeof(float) options:MTLResourceStorageModeShared];
  id<MTLBuffer> bBf = [dev newBufferWithBytes:Bf.data() length:kElems * sizeof(float) options:MTLResourceStorageModeShared];
  id<MTLBuffer> bA8 = [dev newBufferWithLength:kElems options:MTLResourceStorageModeShared];
  id<MTLBuffer> bB8 = [dev newBufferWithLength:kElems options:MTLResourceStorageModeShared];
  id<MTLBuffer> bC = [dev newBufferWithLength:kElems * sizeof(float) options:MTLResourceStorageModeShared];
  uint32_t count = kElems;
  id<MTLBuffer> bCount = [dev newBufferWithBytes:&count length:sizeof(count) options:MTLResourceStorageModeShared];

  {  // pack both operands to e4m3
    id<MTLCommandBuffer> cmd = [q commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
    const NSUInteger w = psoPack.threadExecutionWidth;
    const NSUInteger groups = ((kElems / 4) + w - 1) / w;
    for (NSArray* pair in @[@[bAf, bA8], @[bBf, bB8]]) {
      [enc setComputePipelineState:psoPack];
      [enc setBuffer:pair[0] offset:0 atIndex:0];
      [enc setBuffer:pair[1] offset:0 atIndex:1];
      [enc setBuffer:bCount offset:0 atIndex:2];
      [enc dispatchThreadgroups:MTLSizeMake(groups, 1, 1) threadsPerThreadgroup:MTLSizeMake(w, 1, 1)];
    }
    [enc endEncoding]; [cmd commit]; [cmd waitUntilCompleted];
  }

  double gpuMs = 0.0;
  {  // fp8 matmul2d
    id<MTLCommandBuffer> cmd = [q commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
    [enc setComputePipelineState:psoMM];
    [enc setBuffer:bA8 offset:0 atIndex:0];
    [enc setBuffer:bB8 offset:0 atIndex:1];
    [enc setBuffer:bC offset:0 atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(psoMM.threadExecutionWidth, 1, 1)];
    [enc endEncoding]; [cmd commit]; [cmd waitUntilCompleted];
    if (cmd.status != MTLCommandBufferStatusCompleted)
      std::fprintf(stderr, "RIGEL[%s]: matmul status=%ld\n", label, (long)cmd.status);
    gpuMs = (cmd.GPUEndTime - cmd.GPUStartTime) * 1e3;
  }

  const uint8_t* A8 = (const uint8_t*)bA8.contents;
  const uint8_t* B8 = (const uint8_t*)bB8.contents;
  const float* C = (const float*)bC.contents;
  std::vector<double> dA(kElems), dB(kElems);
  for (int i = 0; i < kElems; ++i) { dA[i] = e4m3Decode(A8[i]); dB[i] = e4m3Decode(B8[i]); }

  double maxRel = 0.0, refMax = 0.0, fp16seqRel = 0.0;
  for (int m = 0; m < kDim; ++m) {
    for (int n = 0; n < kDim; ++n) {
      double ref = 0.0;
      _Float16 acc16 = (_Float16)0;            // sequential fp16 accumulator (one hypothesis for a narrow path)
      for (int k = 0; k < kDim; ++k) {
        ref += dA[m * kDim + k] * dB[k * kDim + n];
        acc16 = (_Float16)((float)acc16 + (float)(dA[m * kDim + k] * dB[k * kDim + n]));
      }
      const double got = (double)C[m * kDim + n];
      if (ref != 0.0) {
        maxRel = std::fmax(maxRel, std::fabs(got - ref) / std::fabs(ref));
        fp16seqRel = std::fmax(fp16seqRel, std::fabs((double)acc16 - ref) / std::fabs(ref));
      }
      refMax = std::fmax(refMax, std::fabs(ref));
    }
  }
  const double tol = 1e-3;
  const bool pass = (maxRel <= tol);
  std::printf("[%s] op=matmul2d dtype=e4m3*e4m3->float shape=%dx%dx%d ref_max=%.4f\n",
              label, kDim, kDim, kDim, refMax);
  std::printf("[%s] gpu_max_rel_err=%.3g   fp16_sequential_would_give_rel_err=%.3g   tol=%.1g\n",
              label, maxRel, fp16seqRel, tol);
  std::printf("[%s] gpu_time_ms=%.4f (LIVENESS only — NOT throughput)   CHECKSUM=%s\n",
              label, gpuMs, pass ? "PASS" : "GARBAGE");
  return {pass, refMax, maxRel, gpuMs, fp16seqRel};
}

}  // namespace

int main(int argc, const char* argv[]) {
  @autoreleasepool {
    const char* libPath = (argc > 1) ? argv[1] : "build/fp8_matmul.metallib";
    id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
    if (!dev) { std::fprintf(stderr, "RIGEL: no Metal device\n"); return 2; }

    NSError* err = nil;
    NSURL* url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:libPath]];
    id<MTLLibrary> lib = [dev newLibraryWithURL:url error:&err];
    if (!lib) { std::fprintf(stderr, "RIGEL: load metallib: %s\n", err.localizedDescription.UTF8String); return 2; }

    id<MTLComputePipelineState> psoPack = makePipeline(dev, lib, @"pack_e4m3");
    id<MTLComputePipelineState> psoMM = makePipeline(dev, lib, @"matmul2d_fp8_128");
    if (!psoPack || !psoMM) return 2;

    id<MTLCommandQueue> q = [dev newCommandQueue];

    const char* csvPath = (argc > 2) ? argv[2] : nullptr;
    std::printf("device=%s  op=e4m3*e4m3->float matmul2d  scope=execution_simdgroups<1>\n", dev.name.UTF8String);
    const CellResult benign = runCell(dev, q, psoPack, psoMM, aBenign, bBenign, "benign");
    const CellResult stress = runCell(dev, q, psoPack, psoMM, aStress, bStress, "accum-stress");

    if (csvPath) {
      FILE* csv = std::fopen(csvPath, "w");
      if (csv) {
        std::fprintf(csv, "cell,ref_max,gpu_rel_err,fp16_sequential_rel_err,gpu_ms,checksum\n");
        std::fprintf(csv, "benign,%.6f,%.6g,%.6g,%.4f,%s\n", benign.refMax, benign.maxRel,
                     benign.fp16seqRel, benign.gpuMs, benign.pass ? "PASS" : "GARBAGE");
        std::fprintf(csv, "accum-stress,%.6f,%.6g,%.6g,%.4f,%s\n", stress.refMax, stress.maxRel,
                     stress.fp16seqRel, stress.gpuMs, stress.pass ? "PASS" : "GARBAGE");
        std::fclose(csv);
      }
    }

    // H-2 read: on the stress cell, a sequential fp16 accumulator would post ~%.2g rel err; the GPU's
    // actual rel err places its effective accumulator. GPU << fp16 prediction => accumulates wider.
    std::printf("== H-2 accumulator read (stress cell) ==\n");
    std::printf("gpu_rel_err=%.3g vs fp16_sequential_prediction=%.3g -> %s\n",
                stress.maxRel, stress.fp16seqRel,
                (stress.maxRel < 0.1 * stress.fp16seqRel)
                  ? "GPU accumulates WIDER than sequential-fp16 (consistent with >=float accumulation)"
                  : "GPU rel err comparable to fp16 prediction — accumulator may be narrow (investigate)");
    std::printf("NOTE: matmul2d reduction order is unknown; fp16_sequential is one hypothesis, not a proof.\n");
    return (benign.pass && stress.pass) ? 0 : 1;
  }
}
