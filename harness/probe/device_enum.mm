// RIGEL host probe (Objective-C++) — MTLDevice + feature-set enumeration.
// Confirms the harness language (G2.001) builds with Metal on this machine and
// fills the host-side device enumeration deferred from G1.002.
// Build: clang++ -std=c++17 -fobjc-arc -framework Metal -framework Foundation device_enum.mm -o device_enum
#import <Metal/Metal.h>
#import <Foundation/Foundation.h>
#include <cstdio>

int main() {
  @autoreleasepool {
    id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
    if (!dev) { std::fprintf(stderr, "RIGEL: no Metal device\n"); return 1; }
    std::printf("name=%s\n", dev.name.UTF8String);
    std::printf("registryID=%llu\n", (unsigned long long)dev.registryID);
    std::printf("unifiedMemory=%d\n", (int)dev.hasUnifiedMemory);
    std::printf("recommendedMaxWorkingSetGB=%.1f\n", dev.recommendedMaxWorkingSetSize / 1073741824.0);
    std::printf("maxThreadsPerThreadgroup=%lu\n", (unsigned long)dev.maxThreadsPerThreadgroup.width);
    std::printf("maxThreadgroupMemoryKB=%.1f\n", dev.maxThreadgroupMemoryLength / 1024.0);
    // Highest Metal GPU family this device reports
    struct { MTLGPUFamily f; const char* n; } fams[] = {
      {MTLGPUFamilyApple9,"Apple9"},{MTLGPUFamilyApple8,"Apple8"},
      {MTLGPUFamilyApple7,"Apple7"},{MTLGPUFamilyMetal3,"Metal3"}};
    for (auto& x : fams) if ([dev supportsFamily:x.f]) { std::printf("topGPUFamily=%s\n", x.n); break; }
    return 0;
  }
}
