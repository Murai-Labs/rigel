# Theoretical Scalar-ALU Peak — Apple M4 Max (40-core) — TASK G1.002

This is the roofline ceiling (cheap baseline A) the H-1 "hidden matrix datapath" claim must
exceed. **All figures below are ESTIMATES with stated assumptions and MUST be empirically
anchored by a measured ALU-bound microbench at TASK G3.002 before any H-1 conclusion is drawn.**

## Confirmed (measured)

- GPU cores: **40** (`system_profiler` — Q003 resolved).
- Metal language version: **400** (Metal 4.0).

## Assumed (pending empirical anchoring — do NOT cite as fact)

| Quantity | Assumed value | Basis | Anchor task |
|----------|---------------|-------|-------------|
| FP32 ALUs per GPU core | 128 | Standard Apple GPU core figure (M3/M4 family) | G3.002 |
| Sustained GPU clock | 1.578 GHz | Commonly reported M4 Max GPU max clock | G3.002 (measure sustained, not boost) |
| FP16 : FP32 throughput ratio | 2 : 1 | Apple GPUs historically run FP16 at 2× FP32 | G3.002 |

## Derived estimates (assumptions × confirmed core count)

- FP32 ALUs = 40 × 128 = **5120**.
- FP32 FMA peak = 5120 ALUs × 2 FLOP/FMA × 1.578e9 Hz ≈ **16.2 TFLOP/s** (estimate).
- FP16 peak ≈ 2 × FP32 ≈ **32.3 TFLOP/s** (estimate).

## Interpretation for H-1 (falsifiable prediction H-1a)

If measured MPP `matmul2d` FP16 GEMM throughput sits **at or below** the empirically-anchored
FP16 scalar-ALU peak, there is no dedicated matrix datapath on M4 Max (the win, if any, is
software scheduling). If it **exceeds** the FP16 ALU ceiling, that is evidence of an undocumented
matrix datapath. The clock and ALU-width assumptions above are the load-bearing uncertainty —
G3.002 must replace them with measured values before this comparison is trusted.
