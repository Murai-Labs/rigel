// RIGEL IOReport power reader (Objective-C++) — direct per-IP-block energy attribution (GPU/ANE/DRAM/
// CPU) for the H-1 dispatch-target question, where powermetrics fails to meter ANE/CPU power on M4
// (C-014). Reads the private IOReport "Energy Model" group (the channels asitop/macmon use) — which on
// this M4 Max INCLUDES an `ANE` energy channel (mJ), unlike the powermetrics text. Samples accumulated
// energy per channel over per-second deltas and prints power (W) for GPU / ANE / DRAM / CPU. Works
// WITHOUT root on this machine.
//
// IOReport symbols live in /usr/lib/libIOReport.dylib (no SDK link stub) — dlopen'd at runtime.
// Build: clang++ -std=c++17 -O2 -framework CoreFoundation harness/sweep/ioreport_power.mm -o build/ioreport_power
// Run:   build/ioreport_power <duration_s> [interval_ms]   (default 10s, 1000ms) — one CSV line per interval.
#import <CoreFoundation/CoreFoundation.h>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <chrono>
#include <dlfcn.h>
#include <thread>

typedef CFTypeRef SubRef;
typedef int (^IterB)(CFDictionaryRef);

static CFMutableDictionaryRef (*Copy)(CFStringRef, CFStringRef, uint64_t, uint64_t, uint64_t);
static SubRef (*Sub)(void*, CFMutableDictionaryRef, CFMutableDictionaryRef*, uint64_t, CFTypeRef);
static CFDictionaryRef (*Samp)(SubRef, CFMutableDictionaryRef, CFTypeRef);
static CFDictionaryRef (*Delta)(CFDictionaryRef, CFDictionaryRef, CFTypeRef);
static void (*Iter)(CFDictionaryRef, IterB);
static CFStringRef (*GName)(CFDictionaryRef);
static CFStringRef (*GUnit)(CFDictionaryRef);
static int64_t (*GVal)(CFDictionaryRef, void*);   // 2nd arg is an (unused) pointer, NOT an index

static const char* cstr(CFStringRef s) { static char b[256]; b[0] = 0; if (s) CFStringGetCString(s, b, 256, kCFStringEncodingUTF8); return b; }
static double unitToJ(const char* u) {
  if (!strcmp(u, "mJ")) return 1e-3;
  if (!strcmp(u, "uJ")) return 1e-6;
  if (!strcmp(u, "nJ")) return 1e-9;
  if (!strcmp(u, "J")) return 1.0;
  return 0.0;
}

int main(int argc, const char* argv[]) {
  const double dur_s = (argc > 1) ? std::atof(argv[1]) : 10.0;
  const double iv_ms = (argc > 2) ? std::atof(argv[2]) : 1000.0;

  void* h = dlopen("/usr/lib/libIOReport.dylib", RTLD_NOW);
  if (!h) { std::fprintf(stderr, "RIGEL: dlopen libIOReport failed: %s\n", dlerror()); return 2; }
  #define S(v, n) *(void**)&v = dlsym(h, n); if (!v) { std::fprintf(stderr, "RIGEL: dlsym %s\n", n); return 2; }
  S(Copy, "IOReportCopyChannelsInGroup"); S(Sub, "IOReportCreateSubscription");
  S(Samp, "IOReportCreateSamples"); S(Delta, "IOReportCreateSamplesDelta"); S(Iter, "IOReportIterate");
  S(GName, "IOReportChannelGetChannelName"); S(GUnit, "IOReportChannelGetUnitLabel");
  S(GVal, "IOReportSimpleGetIntegerValue");
  #undef S

  CFDictionaryRef c0 = (CFDictionaryRef)Copy(CFSTR("Energy Model"), nullptr, 0, 0, 0);
  if (!c0) { std::fprintf(stderr, "RIGEL: Energy Model group null\n"); return 2; }
  CFMutableDictionaryRef chans = CFDictionaryCreateMutableCopy(nullptr, 0, c0);
  CFMutableDictionaryRef subbed = nullptr;
  SubRef sub = Sub(nullptr, chans, &subbed, 0, nullptr);
  if (!sub) { std::fprintf(stderr, "RIGEL: subscription failed\n"); return 2; }

  std::printf("t_s,gpu_W,ane_W,dram_W,cpu_W\n");
  const auto t0 = std::chrono::steady_clock::now();
  CFDictionaryRef prev = Samp(sub, chans, nullptr);
  while (std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() < dur_s) {
    std::this_thread::sleep_for(std::chrono::milliseconds((long)iv_ms));
    CFDictionaryRef cur = Samp(sub, chans, nullptr);
    CFDictionaryRef d = Delta(prev, cur, nullptr);
    const double dt = iv_ms / 1000.0;
    __block double gpu = 0, ane = 0, dram = 0, cpu = 0;
    Iter(d, ^int(CFDictionaryRef ch) {
      char nm[256]; std::strncpy(nm, cstr(GName(ch)), sizeof(nm)); nm[sizeof(nm) - 1] = 0;
      char un[48]; { CFStringRef u = GUnit(ch); un[0] = 0; if (u) CFStringGetCString(u, un, 48, kCFStringEncodingUTF8); }
      const double jpu = unitToJ(un);
      if (jpu == 0.0) return 0;                       // skip non-energy (event) channels
      const double w = (double)GVal(ch, nullptr) * jpu / dt;
      if (!std::strcmp(nm, "GPU Energy")) gpu += w;   // the real GPU energy rail (nJ)
      else if (!std::strcmp(nm, "ANE")) ane += w;
      else if (!std::strcmp(nm, "DRAM")) dram += w;
      else if (std::strncmp(nm, "EACC", 4) == 0 || std::strncmp(nm, "PACC", 4) == 0) cpu += w;   // CPU cores
      return 0;
    });
    const double t = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::printf("%.1f,%.3f,%.3f,%.3f,%.3f\n", t, gpu, ane, dram, cpu);
    std::fflush(stdout);
    prev = cur;
  }
  return 0;
}
