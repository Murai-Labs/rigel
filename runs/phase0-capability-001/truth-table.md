# RIGEL Phase 0 — M4 Max Capability Truth-Table (G1 exit criterion)

Run ID: `phase0-capability-001` · Date: 2026-06-09 · Task: G1.001–G1.004
Reproduce: `kernels/probes/run_capability_probe.sh` (raw output: `probe-output.txt`).

## Environment (confirmed)

| Axis | Value | Floor met? |
|------|-------|-----------|
| Device | Apple M4 Max, **40 GPU cores**, 64 GB unified | — (Q003 resolved: 40-core) |
| macOS | 26.5.1 (25F80) | ✓ (≥26.4) |
| Xcode | 26.5 (17F42) | ✓ (≥26.1) |
| Swift | 6.3.2, target arm64-apple-macosx26.0 | ✓ |
| Metal Toolchain | 17F42 (installed in-session, 687.9 MB) | ✓ present |
| **Metal language version** | **`__METAL_VERSION__ == 400` (Metal 4.0)** | ✗ **4.1 NOT available** |

## Compile-availability column (empirical, `-std=metal4.0`)

| Feature | Compiles? | Class | Note |
|---------|-----------|-------|------|
| Trivial kernel | ✅ | DOCUMENTED | sanity |
| MPP `matmul2d` half×half→float | ✅ **+ RUNS** | DOCUMENTED | **dispatched on M4 Max, checksum PASS** (max_abs_err 7.2e-7 vs float64; `dispatch-smoke.txt`) — tensor_inline operands, classic encoder |
| `tensor` (device, tensor_handle) | ✅ | **HIDDEN** | **no public pointer ctor — host-bound only** (headers ≠ PDF's "views") |
| `cooperative_tensor` | header present | IMPLIED | `metal_cooperative_tensor` present; MPP integration probe deferred to harness |
| `simdgroup_matrix` (legacy 8×8) | header present | DOCUMENTED | baseline C present |
| `relaxed_precision` (matmul2d descriptor) | field present | DOCUMENTED | H-8 testable |
| `packed_numeric_type` | ✅ | **HIDDEN** | present but **int4b/uint4b only** |
| `int4b_format` / `uint4b_format` | ✅ | DOCUMENTED | `__HAVE_INT4B_FORMAT_TYPE__` defined |
| bfloat | ✅ | DOCUMENTED | `__HAVE_BFLOAT__` defined (OS 26.1 row) |
| `int2b_format` | ❌ | **CONTRADICTED** | spec Table 7.3 (4.1) lists it; absent here |
| `metal_fp8_e4m3_format` | ❌ | **CONTRADICTED** | 4.1 float format absent |
| `metal_fp8_e5m2_format` | ❌ | **CONTRADICTED** | 4.1 float format absent |
| `metal_fp4_e2m1_format` | ❌ | **CONTRADICTED** | 4.1 MXFP4 data format absent |
| `metal_fp8_ue8m0_format` | ❌ | **CONTRADICTED** | 4.1 scale format absent (blocks MXFP4) |
| `tensor_blockwise` / MXFP4 | ❌ | **CONTRADICTED** | block-scaling absent |
| `-std=metal4.1` | ❌ | **CONTRADICTED** | rejected; max accepted std is `metal4.0` |

> **"runs?" column status:** the baseline MPP `matmul2d` half×half→float is now **dispatched and
> checksum-verified** on M4 Max via the Obj-C++ host (`harness/probe/matmul2d_dispatch.mm` +
> `kernels/probes/matmul2d_dispatch.metal`, built to a metallib). The remaining per-feature
> dispatch probes (cooperative_tensor destination, row/col reductions, `execution_simdgroups<N>`
> N=2/4/max, int4b/uint4b GEMM) are deferred to the G2 harness build / early sweep — they are not
> G1 blockers, since G1's purpose (what exists/compiles on M4 Max) is decided and the baseline path
> is proven to run. The fp8/fp4/int2b/MXFP4 rows cannot be dispatched at all (absent).

## Headline Phase 0 finding (BLOCKING / re-scoping trigger)

**The installed toolchain (Xcode 26.5 / Metal Toolchain 17F42, SDK 26.5, macOS 26.5.1) is Metal
4.0, not Metal 4.1.** The Metal 4.0 tensor path is fully present (`matmul2d`,
`cooperative_tensor`, `simdgroup_matrix`, `packed_numeric_type` with int4b/uint4b, bfloat,
`relaxed_precision`). The **Metal 4.1 low-precision float frontier — fp8_e4m3, fp8_e5m2,
fp4_e2m1, ue8m0, int2b, and block-scaled MXFP4 — is absent.** This **CONTRADICTS spec §1.1**
("the 4.1 low-precision formats are present in shipped headers; you can start now") on this
machine as of 2026-06-09.

### What is testable NOW (Metal 4.0 surface) vs BLOCKED (needs the 4.1 toolchain)

| Research question | Status on this toolchain |
|-------------------|--------------------------|
| RQ1 / H-1 dispatch target | ✅ testable (half/float + int4b GEMM) |
| RQ3 / H-5 throughput cliffs | ✅ testable (4.0 dtypes) |
| RQ4 / H-3 cooperative_tensor layout | ✅ testable |
| RQ5 four-way shootout (simdgroup vs MPP vs coop vs ANE) | ✅ testable |
| RQ6 / H-9 compilation surface | ✅ testable |
| H-8 `relaxed_precision` cost | ✅ testable |
| int4b/uint4b low-precision GEMM | ✅ testable |
| **RQ2 / H-2 fp8/fp4 accumulator width** | ❌ blocked (no fp8/fp4) |
| **RQ2 / H-7 e5m2 no-saturation** | ❌ blocked (no e5m2) |
| **H-4 fp8/fp4 acceleration-vs-emulation truth-table (the likely headline)** | ❌ blocked (no fp8/fp4) |
| **MXFP4 reconstruction error** | ❌ blocked (no fp4/ue8m0/blockwise) |

A meaningful Act-I fraction is testable today; the spec's likely headline (H-4 fp8/fp4 emulation
truth-table) and the entire MXFP4 story require a real Metal 4.1 toolchain. **This is a gate-level
re-scoping decision, recorded and surfaced before any further
build.**

> **RESOLVED (2026-06-09):** Apple launched **Xcode 27** (~06-08,
> WWDC). Probed it: **Metal 4.1 ships in Xcode 27 + macOS 27.0.** On this M4 Max under the Xcode 27
> toolchain, all 11 probes PASS (`__METAL_VERSION__ 410`; fp8/fp4/ue8m0/int2b, MXFP4 alias, fp8
> matmul2d all COMPILE — see `probe-27.0.txt`). BUT a 4.1 binary **will not run on macOS 26.5**:
> "language version 4.1 which is not supported on this OS." So fp8/fp4 needs BOTH Xcode 27 AND a
> **macOS 27.0 upgrade** on this Mac; acceleration also needs M5 (on M4 → emulated, = H-4,
> measurable once on macOS 27). (Earlier capability calls predated
> Xcode 27 and are superseded.) The 4.0 surface still proceeds now. **Open question:
> upgrade to macOS 27.0 to unblock fp8/fp4 (H-4)?**

---

## ADDENDUM 2026-06-09 — macOS 27.0 runtime gate CLEARED (run `phase0-dispatch-41-001`)

The environment table above records the macOS **26.5.1** state (when 4.1 binaries would not load).
This Mac has since been upgraded to **macOS 27.0 (26A5353q)**. Under Xcode 27 + macOS 27, the
`-std=metal4.1` (`__METAL_VERSION__` 410) re-probe is **11/11 PASS**, and — the new fact — a 410
metallib now **LOADS and RUNS**:

| Axis | 26.5.1 (original) | 27.0 (now) |
|------|-------------------|-----------|
| `-std=metal4.1` compile | ❌ rejected (default 26.5 toolchain) | ✅ accepted (Xcode 27, 410) |
| 4.1 metallib **runtime load** | ❌ "language version 4.1 not supported on this OS" | ✅ **LOADS** |
| baseline matmul2d half×half→float **run** | ✅ (4.0 metallib) | ✅ **(4.1 metallib) CHECKSUM=PASS** |
| fp8/fp4/int2b/ue8m0/MXFP4 **compile** | ❌ (4.0 toolchain) | ✅ (all 11 probes PASS) |
| fp8/fp4 **hardware acceleration** | n/a | ⏳ M5-gated → expected EMULATED on M4 (H-4), now MEASURABLE |

Evidence: `runs/phase0-dispatch-41-001/runtime-load.txt`. The fp8/fp4 RQ2 wave (H-2/H-4/H-7, MXFP4)
is now unblocked to RUN on this M4 Max; per-dtype dispatch hosts are the next build (extend
`harness/probe/matmul2d_dispatch.mm` with fp8 tensor operands).
