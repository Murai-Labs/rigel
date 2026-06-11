// RIGEL cooperative_tensor fragment-layout host (RQ4 / H-3). Dispatches a coop-layout dump kernel
// (kernels/probes/coop_layout.metal) for one (M,N,scope) config and reconstructs the opaque
// (thread, slot) -> (row, col) partition of the matmul2d destination cooperative_tensor — the
// M-series fragment layout Apple documents nowhere. Verifies the partition tiles the MxN output
// exactly once, prints per-thread capacity, and (for small tiles) the owner-thread grid; emits a CSV
// of (thread, slot, row, col) for the figure.
//
// Build: clang++ -std=c++17 -fobjc-arc -O2 -framework Metal -framework Foundation \
//   harness/probe/coop_layout.mm -o build/coop_layout
// Run:   build/coop_layout <metallib> <fn> <M> <N> <nThreads> [out.csv]
//        e.g. build/coop_layout build/coop_layout.metallib coop_32x32_sg1 32 32 32 runs/.../coop_32.csv
#import <Metal/Metal.h>
#import <Foundation/Foundation.h>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace {
constexpr int MAXSLOTS = 64;
constexpr int STRIDE = 1 + 2 * MAXSLOTS;   // must match the kernel
}  // namespace

int main(int argc, const char* argv[]) {
  @autoreleasepool {
    if (argc < 6) { std::fprintf(stderr, "usage: %s <metallib> <fn> <M> <N> <nThreads> [csv]\n", argv[0]); return 2; }
    const char* libPath = argv[1];
    NSString* fnName = [NSString stringWithUTF8String:argv[2]];
    const int M = std::atoi(argv[3]), N = std::atoi(argv[4]), nThreads = std::atoi(argv[5]);
    const char* csvPath = (argc > 6) ? argv[6] : nullptr;

    id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
    if (!dev) { std::fprintf(stderr, "RIGEL: no Metal device\n"); return 2; }
    NSError* err = nil;
    id<MTLLibrary> lib = [dev newLibraryWithURL:[NSURL fileURLWithPath:[NSString stringWithUTF8String:libPath]] error:&err];
    if (!lib) { std::fprintf(stderr, "RIGEL: load metallib: %s\n", err.localizedDescription.UTF8String); return 2; }
    id<MTLFunction> fn = [lib newFunctionWithName:fnName];
    id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:&err];
    if (!pso) { std::fprintf(stderr, "RIGEL: pso %s: %s\n", argv[2], err.localizedDescription.UTF8String); return 2; }

    id<MTLBuffer> bA = [dev newBufferWithLength:(size_t)M * M * 2 options:MTLResourceStorageModeShared];  // dummy half
    id<MTLBuffer> bB = [dev newBufferWithLength:(size_t)M * N * 2 options:MTLResourceStorageModeShared];
    const size_t outCount = (size_t)nThreads * STRIDE;
    id<MTLBuffer> bOut = [dev newBufferWithLength:outCount * sizeof(int) options:MTLResourceStorageModeShared];
    std::memset(bOut.contents, 0xFF, outCount * sizeof(int));   // -1 default

    id<MTLCommandQueue> q = [dev newCommandQueue];
    id<MTLCommandBuffer> cmd = [q commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
    [enc setComputePipelineState:pso];
    [enc setBuffer:bA offset:0 atIndex:0];
    [enc setBuffer:bB offset:0 atIndex:1];
    [enc setBuffer:bOut offset:0 atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(nThreads, 1, 1)];
    [enc endEncoding]; [cmd commit]; [cmd waitUntilCompleted];
    if (cmd.status != MTLCommandBufferStatusCompleted) { std::fprintf(stderr, "RIGEL: dispatch failed\n"); return 3; }

    const int* out = (const int*)bOut.contents;
    std::vector<int> owner((size_t)M * N, -1);   // (row,col) -> thread
    std::vector<int> ownerSlot((size_t)M * N, -1);
    int capMin = 1 << 30, capMax = 0, doubleCovered = 0;
    FILE* csv = csvPath ? std::fopen(csvPath, "w") : nullptr;
    if (csv) std::fprintf(csv, "thread,slot,row,col\n");

    for (int t = 0; t < nThreads; ++t) {
      const int cap = out[(size_t)t * STRIDE + 0];
      if (cap < capMin) capMin = cap;
      if (cap > capMax) capMax = cap;
      for (int i = 0; i < cap && i < MAXSLOTS; ++i) {
        const int row = out[(size_t)t * STRIDE + 1 + i * 2 + 0];
        const int col = out[(size_t)t * STRIDE + 1 + i * 2 + 1];
        if (row < 0 || col < 0) continue;              // invalid slot
        if (csv) std::fprintf(csv, "%d,%d,%d,%d\n", t, i, row, col);
        if (row < M && col < N) {
          const size_t k = (size_t)row * N + col;
          if (owner[k] != -1) ++doubleCovered;
          owner[k] = t; ownerSlot[k] = i;
        }
      }
    }
    if (csv) std::fclose(csv);

    int covered = 0; for (int v : owner) if (v != -1) ++covered;
    std::printf("config: fn=%s tile=%dx%d threads=%d\n", argv[2], M, N, nThreads);
    std::printf("per-thread capacity: min=%d max=%d  (uniform=%s)\n", capMin, capMax, capMin == capMax ? "yes" : "no");
    std::printf("coverage: %d/%d output elements owned; double-covered=%d  -> %s\n",
                covered, M * N, doubleCovered,
                (covered == M * N && doubleCovered == 0) ? "EXACT TILING (each element owned by 1 thread)" : "INCOMPLETE/OVERLAP");

    // owner-thread grid for small tiles (<=32 wide)
    if (M <= 32 && N <= 32) {
      std::printf("owner-thread grid (row x col -> thread id):\n");
      for (int r = 0; r < M; ++r) {
        std::printf("  ");
        for (int c = 0; c < N; ++c) std::printf("%3d", owner[(size_t)r * N + c]);
        std::printf("\n");
      }
    }
    if (csvPath) std::printf("csv=%s\n", csvPath);
    return 0;
  }
}
