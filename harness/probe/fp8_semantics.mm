// RIGEL fp8 precision-semantics host (Objective-C++) — Track A / RQ2 + H-7 on M4 Max.
// Drives kernels/probes/fp8_semantics.metal:
//   (1) decode_fp8_all : reads back the M4 decode of all 256 byte patterns for e4m3 and e5m2,
//       compares each against an OCP-spec CPU reference, and reports conformance/divergence.
//       The shipped GPU pack/unpack is the source of truth; the OCP reference
//       only flags where M4 diverges from the published OCP fp8 spec (a constraint-catalog item).
//   (2) saturate_fp8   : measures the H-7 overflow behavior (e5m2/none -> Inf vs e4m3 saturate).
//
// Requires the metallib to be compiled with -std=metal4.1 and run on macOS 27.
// Build:
//   clang++ -std=c++17 -fobjc-arc -O2 -framework Metal -framework Foundation \
//     harness/probe/fp8_semantics.mm -o build/fp8_semantics
// Run (argv[1] = metallib path, argv[2] = optional CSV output path):
//   build/fp8_semantics build/fp8_semantics.metallib runs/<run-id>/fp8-decode.csv
#import <Metal/Metal.h>
#import <Foundation/Foundation.h>
#include <cstdio>
#include <cstdint>
#include <cmath>
#include <vector>

namespace {

constexpr int kPatternCount = 256;

// OCP fp8 reference decode. Returns the real value a byte pattern denotes under the OCP spec.
// NaN/Inf are returned as the IEEE double NaN/Inf so callers can compare class, not bits.
double ocpFp8Decode(uint8_t b, int expBits, int manBits, bool hasInf) {
  const int sign = (b >> 7) & 0x1;
  const int expMask = (1 << expBits) - 1;
  const int exp = (b >> manBits) & expMask;
  const int man = b & ((1 << manBits) - 1);
  const int bias = (1 << (expBits - 1)) - 1;
  const double sgn = sign ? -1.0 : 1.0;
  const double manScale = 1.0 / (1 << manBits);

  if (exp == expMask) {
    if (hasInf) {                              // e5m2: IEEE-like top exponent
      return (man == 0) ? sgn * INFINITY : NAN;
    }
    // e4m3: top exponent is finite except the all-ones mantissa, which is the sole NaN.
    if (man == (1 << manBits) - 1) return NAN;
    return sgn * (1.0 + man * manScale) * std::pow(2.0, exp - bias);
  }
  if (exp == 0) {                              // subnormal (man==0 -> signed zero)
    return sgn * (man * manScale) * std::pow(2.0, 1 - bias);
  }
  return sgn * (1.0 + man * manScale) * std::pow(2.0, exp - bias);  // normal
}

// Compare a GPU-decoded float against the OCP reference, treating NaN/Inf by class.
bool matchesReference(float gpu, double ref) {
  const double g = (double)gpu;
  if (std::isnan(ref)) return std::isnan(g);
  if (std::isinf(ref)) return std::isinf(g) && (std::signbit(g) == std::signbit(ref));
  if (std::isnan(g) || std::isinf(g)) return false;
  return std::fabs(g - ref) <= 1e-12 * (1.0 + std::fabs(ref));  // exact in practice
}

const char* classify(float v) {
  if (std::isnan(v)) return "NaN";
  if (std::isinf(v)) return std::signbit(v) ? "-Inf" : "+Inf";
  return "finite";
}

id<MTLComputePipelineState> makePipeline(id<MTLDevice> dev, id<MTLLibrary> lib, NSString* name) {
  NSError* err = nil;
  id<MTLFunction> fn = [lib newFunctionWithName:name];
  if (!fn) { std::fprintf(stderr, "RIGEL: function %s not found\n", name.UTF8String); return nil; }
  id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:&err];
  if (!pso) std::fprintf(stderr, "RIGEL: pipeline %s failed: %s\n", name.UTF8String,
                         err.localizedDescription.UTF8String);
  return pso;
}

bool runDispatch(id<MTLCommandQueue> q, id<MTLComputePipelineState> pso,
                 NSArray<id<MTLBuffer>>* buffers, NSUInteger gridX) {
  id<MTLCommandBuffer> cmd = [q commandBuffer];
  id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
  [enc setComputePipelineState:pso];
  for (NSUInteger i = 0; i < buffers.count; ++i) [enc setBuffer:buffers[i] offset:0 atIndex:i];
  const NSUInteger w = pso.threadExecutionWidth;
  const NSUInteger tgs = (gridX + w - 1) / w;
  [enc dispatchThreadgroups:MTLSizeMake(tgs, 1, 1) threadsPerThreadgroup:MTLSizeMake(w, 1, 1)];
  [enc endEncoding];
  [cmd commit];
  [cmd waitUntilCompleted];
  if (cmd.status != MTLCommandBufferStatusCompleted) {
    std::fprintf(stderr, "RIGEL: command buffer status=%ld error=%s\n", (long)cmd.status,
                 cmd.error ? cmd.error.localizedDescription.UTF8String : "(none)");
    return false;
  }
  return true;
}

}  // namespace

int main(int argc, const char* argv[]) {
  @autoreleasepool {
    const char* libPath = (argc > 1) ? argv[1] : "build/fp8_semantics.metallib";
    const char* csvPath = (argc > 2) ? argv[2] : nullptr;

    id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
    if (!dev) { std::fprintf(stderr, "RIGEL: no Metal device\n"); return 2; }

    NSError* err = nil;
    NSURL* url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:libPath]];
    id<MTLLibrary> lib = [dev newLibraryWithURL:url error:&err];
    if (!lib) { std::fprintf(stderr, "RIGEL: load metallib failed: %s\n",
                             err.localizedDescription.UTF8String); return 2; }

    id<MTLComputePipelineState> psoDecode = makePipeline(dev, lib, @"decode_fp8_all");
    id<MTLComputePipelineState> psoSat = makePipeline(dev, lib, @"saturate_fp8");
    if (!psoDecode || !psoSat) return 2;

    id<MTLCommandQueue> q = [dev newCommandQueue];

    // ---- (1) decode all 256 byte patterns ----
    id<MTLBuffer> e4 = [dev newBufferWithLength:kPatternCount * sizeof(float)
                                        options:MTLResourceStorageModeShared];
    id<MTLBuffer> e5 = [dev newBufferWithLength:kPatternCount * sizeof(float)
                                        options:MTLResourceStorageModeShared];
    if (!runDispatch(q, psoDecode, @[e4, e5], kPatternCount)) return 3;

    const float* ge4 = (const float*)e4.contents;
    const float* ge5 = (const float*)e5.contents;

    int mismatchE4 = 0, mismatchE5 = 0;
    double maxE4 = 0.0, maxE5 = 0.0;            // max |finite| representable per format
    FILE* csv = csvPath ? std::fopen(csvPath, "w") : nullptr;
    if (csv) std::fprintf(csv, "byte,format,gpu_value,ocp_ref,class,match\n");

    for (int b = 0; b < kPatternCount; ++b) {
      const double r4 = ocpFp8Decode((uint8_t)b, 4, 3, /*hasInf=*/false);
      const double r5 = ocpFp8Decode((uint8_t)b, 5, 2, /*hasInf=*/true);
      const bool m4 = matchesReference(ge4[b], r4);
      const bool m5 = matchesReference(ge5[b], r5);
      if (!m4) ++mismatchE4;
      if (!m5) ++mismatchE5;
      if (std::isfinite(ge4[b])) maxE4 = std::fmax(maxE4, std::fabs((double)ge4[b]));
      if (std::isfinite(ge5[b])) maxE5 = std::fmax(maxE5, std::fabs((double)ge5[b]));
      if (csv) {
        std::fprintf(csv, "%d,e4m3,%g,%g,%s,%s\n", b, ge4[b], r4, classify(ge4[b]), m4 ? "PASS" : "DIVERGE");
        std::fprintf(csv, "%d,e5m2,%g,%g,%s,%s\n", b, ge5[b], r5, classify(ge5[b]), m5 ? "PASS" : "DIVERGE");
      }
    }

    // ---- (2) saturation / H-7 ----
    const float testVals[] = {0.5f, 1.5f, 448.0f, 449.0f, 57344.0f, 57345.0f,
                              100000.0f, -100000.0f, INFINITY, NAN};
    const uint32_t count = (uint32_t)(sizeof(testVals) / sizeof(testVals[0]));
    id<MTLBuffer> inSat = [dev newBufferWithBytes:testVals length:sizeof(testVals)
                                          options:MTLResourceStorageModeShared];
    id<MTLBuffer> outSat = [dev newBufferWithLength:3u * count * sizeof(float)
                                            options:MTLResourceStorageModeShared];
    id<MTLBuffer> cntBuf = [dev newBufferWithBytes:&count length:sizeof(count)
                                           options:MTLResourceStorageModeShared];
    if (!runDispatch(q, psoSat, @[inSat, outSat, cntBuf], count)) return 3;
    const float* os = (const float*)outSat.contents;

    if (csv) std::fclose(csv);

    // Sibling saturation CSV (reproducible H-7 plotting): <decode-csv-dir>/fp8-saturation.csv.
    if (csvPath) {
      NSString* base = [NSString stringWithUTF8String:csvPath];
      NSString* satPath = [[base stringByDeletingLastPathComponent]
                            stringByAppendingPathComponent:@"fp8-saturation.csv"];
      FILE* sc = std::fopen(satPath.UTF8String, "w");
      if (sc) {
        std::fprintf(sc, "input,e4m3_saturate,e5m2_none,e5m2_saturate\n");
        for (uint32_t t = 0; t < count; ++t)
          std::fprintf(sc, "%g,%g,%g,%g\n", testVals[t], os[3*t+0], os[3*t+1], os[3*t+2]);
        std::fclose(sc);
      }
    }

    // ---- report ----
    std::printf("device=%s\n", dev.name.UTF8String);
    std::printf("== fp8 representable set (256 patterns) vs OCP reference ==\n");
    std::printf("e4m3: max_finite=%.6g  divergences_from_OCP=%d/256\n", maxE4, mismatchE4);
    std::printf("e5m2: max_finite=%.6g  divergences_from_OCP=%d/256\n", maxE5, mismatchE5);
    std::printf("== H-7 saturation (pack -> unpack) ==\n");
    std::printf("%-12s %14s %14s %14s\n", "input", "e4m3[sat]", "e5m2[none]", "e5m2[sat]");
    for (uint32_t t = 0; t < count; ++t)
      std::printf("%-12g %14g %14g %14g\n", testVals[t], os[3*t+0], os[3*t+1], os[3*t+2]);

    const bool conform = (mismatchE4 == 0 && mismatchE5 == 0);
    std::printf("OCP_CONFORMANCE=%s\n", conform ? "PASS" : "DIVERGE");
    if (csvPath) std::printf("csv=%s\n", csvPath);
    // Conformance is a *finding*, not a gate failure: a divergence is logged, not an error exit.
    return 0;
  }
}
