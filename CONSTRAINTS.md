# RIGEL Constraint Catalog

Orion-format. Each entry: ID, title, class (DOCUMENTED / IMPLIED / HIDDEN / CONTRADICTED),
spec citation or "newly observed", reproducing artifact, failure mode (compile / runtime /
silent), severity, evidence. **Headline metric = count of HIDDEN + CONTRADICTED entries.**

> Documented-but-violable constraints are included for completeness but are NOT counted as
> discoveries. The abstract leads with HIDDEN + CONTRADICTED only.

## Running tally

- HIDDEN: 7 · CONTRADICTED: 3 · DOCUMENTED/IMPLIED background: 3 (C-006 fp8 conformance/H-7, C-009 fp4 grid, C-012 H-6 perf)
- **Discovery count (HIDDEN + CONTRADICTED): 11** — C-001..C-005, C-007 (fp8 stride-128), C-008 (fp8 accumulator), C-010 (tiling needs host-bound tensors), C-011 (H-4 fp8 EMULATED), C-013 (H-1 matmul2d GPU-executed, no matrix unit), **C-015 (H-3 cooperative_tensor fragment layout recovered)**. C-006/C-009/C-012/C-014 are controls/methodological.

---

### C-001 — Metal 4.1 ships in Xcode 27 + macOS 27.0; the spec's "Xcode 26.1+" claim is wrong; 4.1 is OS-runtime-gated
- **Class:** CONTRADICTED (high value — version-gating fact the spec gets wrong)
- **Spec:** §1.1 claims "the 4.1 low-precision formats are present in shipped headers… you can
  start now [on Xcode 26.1+]." **Empirically false on 26.x.** Measured progression (2026-06-09):
  Xcode 26.5 (stable) and 26.6 RC are BOTH Metal 4.0 (`__METAL_VERSION__ 400`, no
  `MTLLanguageVersion4_1`, no fp8/fp4). Metal 4.1 actually ships in **Xcode 27** (launched ~2026-06-08
  at WWDC) paired with **macOS 27.0** — not any 26.x.
- **Two-part gate (the real constraint):**
  1. **Compile** needs the **Xcode 27 toolchain** (Metal Toolchain 27A5194o, metal frontend
     `32023.917` — first frontend change vs 26.x's `32023.883`). Under it, on M4 Max: `-std=metal4.1`
     accepted, `__METAL_VERSION__ 410`, all 11 probes PASS (int2b, fp8 e4m3/e5m2, fp4 e2m1, ue8m0,
     MXFP4 `tensor_blockwise` alias, fp8×fp8→float `matmul2d`). SDK = MacOSX27.0; `MTLLanguageVersion4_1`
     + `MTLTensorDataType{Float8E4M3=142,Float8E5M2=141,Float8UE8M0=145,Float4E2M1=148}` (macos 27.0).
  2. **Run** needs **macOS 27.0**. On macOS 26.5 a 4.1 (version-410) metallib refuses to load:
     "This library is using language version 4.1 which is not supported on this OS." So Xcode 27 is
     necessary but NOT sufficient — the OS must match.
- **Reproducing artifact:** `kernels/probes/run_capability_probe.sh /path/to/Xcode-27.app` →
  `std=metal4.1 metal_version=410 pass=11 fail=0`; runtime gate shown by loading a 410 metallib via
  `build/matmul2d_dispatch` on macOS 26.5.
- **Failure mode:** compile (4.1 types) on <Xcode 27; runtime load ("language version 4.1 not
  supported on this OS") on <macOS 27.
- **Severity:** High — fp8/fp4/MXFP4 (RQ2/H-2/H-4/H-7) need BOTH Xcode 27 AND a macOS 27.0 upgrade on
  this Mac; acceleration additionally needs M5 (on M4 it is emulated = the H-4 finding, measurable
  once on macOS 27). The Metal 4.0 surface (RQ1, RQ3, RQ4, RQ5, RQ6, H-8, int4b) is unaffected; RIGEL
  builds there now.
- **Evidence:** `runs/phase0-capability-001/{probe-output.txt,probe-26.6-RC.txt,probe-27.0.txt,truth-table.md}`.

### C-002 — Metal 4.1 low-precision float formats absent (fp8_e4m3, fp8_e5m2, fp4_e2m1, ue8m0)
- **Class:** CONTRADICTED
- **Spec:** §2.1a, §2.22.2.1 Table 2.24 list these as Metal 4.1 format types. All four resolve to
  `unknown type name` under `-std=metal4.0` and appear in 0 toolchain headers.
- **Reproducing artifact:** `run_capability_probe.sh` (5 FAIL lines).
- **Failure mode:** compile (`unknown type name`).
- **Severity:** High — RQ2 (precision semantics for fp8/fp4), H-4 (acceleration-vs-emulation
  truth-table, the likely headline), and MXFP4 reconstruction are not runnable here.
- **Evidence:** `feature-probe.csv` rows `metal_fp8_*`, `metal_fp4_e2m1_format`.

### C-003 — int2b and block-scaled tensor_blockwise (MXFP4) absent
- **Class:** CONTRADICTED
- **Spec:** §2.2 Table 7.3 (int2b/uint2b, Metal 4.1) and §2.22.2.2 (`tensor_blockwise` MXFP4).
  `int2b_format` is `unknown type name`; `tensor_blockwise` and `ue8m0` appear in 0 headers, so the
  canonical `mxfp4_tensor` alias cannot be formed.
- **Reproducing artifact:** `run_capability_probe.sh` (`fmt_int2b_format` FAIL); header grep.
- **Failure mode:** compile.
- **Severity:** Medium-High — blocks the MXFP4 production-inference workload (RQ2, RQ8 lever).
- **Evidence:** `feature-probe.csv`, `probe-output.txt`.

### C-004 — A device `tensor` (tensor_handle) has no public pointer constructor — host-bound only
- **Class:** HIDDEN
- **Spec:** §2.22 describes `tensor<…>` views "passed via args/bindings/argument buffers or
  shader-allocated." The header (`metal_tensor`) makes the `__metal_tensor_t` constructor
  **private**; the only public ctors are default (null), copy, and extent-conversion. A device
  tensor cannot be built in-shader from a `device T*` + extents — it must arrive as a host-bound
  kernel argument (or be shader-allocated via the separate `tensor_inline` descriptor).
- **Reproducing artifact:** `kernels/probes/matmul2d_hhf.metal` (tensors as kernel params compiles);
  the naive `tensor tA(ptr, extents)` form fails with "no matching constructor".
- **Failure mode:** compile (no matching constructor).
- **Severity:** Medium — shapes the harness design: the host must create/bind MTLTensors;
  in-shader pointer→tensor is only via `tensor_inline`.
- **Evidence:** `metal_tensor` header lines ~1451–1490; probe compile logs.

### C-005 — Tensor support gated on `__HAVE_TENSOR__` + deployment target ≥ 26.2, not on a 4.1 std
- **Class:** HIDDEN
- **Spec:** §7 defers availability to the external Feature Set Tables. Empirically, the MPP headers
  gate on `#if defined(__METAL_VERSION__) && defined(__HAVE_TENSOR__)` and
  `__TENSOR_OPS_SUPPORT_DEPLOYMENT_TARGET_26_2 ((__ENVIRONMENT_OS_VERSION_MIN_REQUIRED__) >= 260200)`.
  `__HAVE_TENSOR__`, `__HAVE_INT4B_FORMAT_TYPE__`, and `__HAVE_BFLOAT__` are all defined under
  bare `-std=metal4.0` on this toolchain — so the tensor/MPP path is a Metal 4.0 feature here,
  decoupled from the 4.1 language std.
- **Reproducing artifact:** `kernels/probes/feature_macros.metal`; `MPPTensorOpsAvailability.h`.
- **Failure mode:** silent (availability is macro-gated; wrong deployment target → features vanish
  with no obvious error).
- **Severity:** Medium — the harness must set deployment target ≥ 26.2 and must not assume a 4.1 std.
- **Evidence:** `MPPTensorOpsAvailability.h`; macro probe output.

### C-006 — M4 Max fp8 is OCP-conformant; e5m2 is the only float format that overflows to Inf (H-7)
- **Class:** IMPLIED (background/control — NOT counted as a discovery per §2.7; the representable set
  is derivable from the OCP fp8 spec, and the saturation modes are explicit in the header)
- **Spec / source of truth:** `metal_packed_numeric` header (`pack`/`unpack`); OCP fp8 spec for the
  reference grid. Measured on macOS 27.0 under Xcode 27 (`-std=metal4.1`), run `phase0-fp8-semantics-001`.
- **Findings (measured via `metal::unpack` over all 256 byte patterns + `metal::pack` overflow tests):**
  1. **OCP conformance:** M4's fp8 decode matches the OCP fp8 reference EXACTLY for all 256 patterns in
     both e4m3 and e5m2 (0/256 divergences). e4m3 max finite = 448; e5m2 max finite = 57344. No HIDDEN
     numeric divergence — this is the control that lets H-2/H-4 stand on a known-correct grid.
  2. **Value counts:** e4m3 = 126 positive finite values (denser, narrow range); e5m2 = 123 (sparser,
     wide range, subnormals to ~1.526e-5). The precision-vs-range fp8 trade-off, quantified on M4.
  3. **H-7 saturation (runtime-measured):** e4m3's only valid `saturation_mode` is `saturate` — overflow
     (and even a +Inf *input*) clamps to ±448; e4m3 never yields Inf. e5m2's default mode is `none`
     (the SOLE float format permitting it): overflow → ±Inf, +Inf preserved. e5m2 with `saturate`
     clamps to ±57344. NaN propagates to NaN in all configs.
- **Reproducing artifact:** `kernels/probes/fp8_semantics.metal` + `harness/probe/fp8_semantics.mm`;
  figures via `analysis/src/rigel_analysis/plot_fp8.py`.
- **Failure mode:** silent — a caller assuming e4m3 can hold Inf, or that e5m2 clamps by default, gets
  wrong overflow behavior with no error (e5m2 default = `none` → Inf, not a clamp).
- **Severity:** Medium — fixes the numeric-correctness baseline for the H-4 acceleration measurement and
  flags the e5m2-default-`none` footgun for any kernel that packs activations.
- **Evidence:** `runs/phase0-fp8-semantics-001/{run-record.txt,semantics.txt,fp8-decode.csv,fp8-saturation.csv,*.png}`.

### C-007 — fp8 host-bound tensor_inline requires the inner stride aligned to 128 BYTES (data_handle = uchar*)
- **Class:** HIDDEN
- **Spec:** the v4.1 PDF documents `tensor_inline` and the fp8 formats but states no per-dtype inner-stride
  alignment rule. Empirically, the `tensor<device Fmt, extents, tensor_inline>` pointer constructor is
  SFINAE-gated on `__tensor_detail::__is_implied_stride_aligned_v<device Fmt, extents, 128>` — i.e. the
  innermost extent's stride must be a multiple of **128 bytes**. By byte width:
  fp4 (0.5 B) → inner dim mult of 256; fp8 (1 B) → mult of 128; half/bf16 (2 B) → mult of 64;
  float (4 B) → mult of 32. This is why the half×half probe ran at K=64 (64×2 = 128 B) but fp8 at
  K=64 (64 B) is rejected; fp8 needs K (and the row stride) a multiple of 128.
- **Second hidden fact:** the fp8 `tensor_inline` `data_handle_type` is **`device uchar*`**, NOT
  `device metal_fp8_e4m3_format*` — operand buffers must be bound/typed as raw bytes.
- **Reproducing artifact:** `kernels/probes/fp8_matmul.metal` (compiles at K=128, uchar*); compile
  failures at K=64 and with a `metal_fp8_e4m3_format*` pointer (probe logs in run-record).
- **Failure mode:** compile (no matching constructor — the alignment requirement is in a SFINAE note,
  easy to misread as "fp8 tensor_inline unsupported").
- **Severity:** High — constrains every fp8 sweep shape (K, N multiples of 128) and the harness buffer
  typing; a naïve fp8 port of the half host fails to compile with a misleading message.
- **Evidence:** `runs/phase0-fp8-matmul-001/run-record.txt`; `metal_tensor` header ~line 5325.

### C-008 — fp8 (e4m3) matmul2d accumulates in ≥ float32 on M4 Max (resolves H-2 for this path)
- **Class:** HIDDEN
- **Spec:** §-level accumulator width for the low-precision MPP path is not documented (H-2 is a
  pre-registered HIDDEN target). Measured: a stress cell A row = [448, 0.0625×127], B = 1, true sum
  455.9375. A sequential fp16 accumulator would yield 448.0 (1.74% rel err — the 127 small terms are
  lost under 448's fp16 ulp of 0.25). The GPU returns **bit-exact 455.9375** (rel err 0); 455.9375 is
  not even fp16-representable as a final value. The fp8×fp8→float path therefore accumulates with
  ≥ float32 precision, preserving all small contributions.
- **Caveat (logged, not hidden):** matmul2d's K-reduction order is unobserved; fp16-sequential is one
  hypothesis for a narrow path, not a proof of order. The primary evidence is the bit-exact recovery
  of a non-fp16-representable sum. A K/magnitude stress sweep (G2/G3 harness) will tighten this.
- **Reproducing artifact:** `harness/probe/fp8_matmul.mm` (accum-stress cell);
  `runs/phase0-fp8-matmul-001/{accumulator.csv, fp8_matmul_accumulator.png}`.
- **Failure mode:** silent — a model assuming fp8 GEMM accumulates narrowly would under-trust correct
  results (or vice-versa for a different vendor).
- **Severity:** High — directly informs the H-4 acceleration story: an emulated-but-float-accurate fp8
  path is a "correctness feature, not (yet) a perf feature" finding if throughput ties fp16 at G3.
- **Evidence:** `runs/phase0-fp8-matmul-001/run-record.txt`, `matmul.txt`.

### C-009 — M4 Max fp4_e2m1 grid is exactly OCP E2M1 (RQ2 control, completes the low-precision picture)
- **Class:** IMPLIED (background/control — NOT a discovery; the grid is the OCP E2M1 spec)
- **Source of truth:** `metal::unpack` over all 16 fp4_e2m1 patterns under Xcode 27 `-std=metal4.1` on
  macOS 27. Measured grid: {0, ±0.5, ±1, ±1.5, ±2, ±3, ±4, ±6}, max finite = 6 — exactly OCP E2M1
  (1 sign, 2 exp bias-1, 1 mantissa). With e4m3 (C-006) and e5m2, the M4 low-precision float grids are
  all OCP-conformant; conformance is the control the H-2/H-4 results stand on.
- **Reproducing artifact:** `kernels/probes/fp4_decode.metal` (committed); host = trivial 16-thread
  dispatch (commands in the kernel header). fp4 pack/unpack require N ∈ {8,16}.
- **Failure mode:** silent (a caller assuming a denser fp4 grid would mis-model quantization error).
- **Severity:** Low/Medium — fixes the fp4 numeric baseline for the (deferred) block-scaled MXFP4
  reconstruction work, where the ue8m0 shared scale rides on top of this 16-value grid.
- **Evidence:** `kernels/probes/fp4_decode.metal`; session log 2026-06-09.

### C-010 — MPP matmul2d tiling needs host-bound MTLTensors; tensor_inline cannot tile
- **Class:** HIDDEN
- **Spec:** the v4.1 PDF's matmul2d tiling examples slice tensors per threadgroup but do not state that
  this requires HOST-BOUND tensors. Empirically, on M4 Max:
  1. `tensor_inline`'s dynamic `slice(off0, off1)` does NOT offset the matmul2d op's READS — only the
     (0,0) tile computes correctly; every offset tile reads the same wrong region (all offset-tile
     corners returned the identical value 83.875, none matching their reference).
  2. `tensor_inline` has NO `static_slice` member (compile error) — the doc's high-performance tiling
     example (`A.static_slice<...>(...)`) is only valid on host-bound tensors.
  3. Root cause: `tensor_inline` is contiguous-only. A GEMM tile needs STRIDED sub-views — B's column
     tile and C's output tile have row stride = full N, not the tile width — which tensor_inline cannot
     express. Host-bound `MTLTensor`s carry strides; tensor_inline does not.
- **Binding consequence:** host-bound tensors have a `gpuResourceID` and NO `setTensor` exists on the
  classic `MTLComputeCommandEncoder` → they bind via the **MTL4 argument-table** path
  (`MTL4ArgumentTable` / `MTL4CommandEncoder`), a separate Metal-4 subsystem.
- **Reproducing artifact:** `kernels/probes/matmul2d_tiled.metal` + `harness/sweep/matmul2d_tiled.mm`
  (prints the per-tile correctness map: only tile (0,0) is `.`, all others `X`). Run:
  `./build/matmul2d_tiled build/matmul2d_tiled.metallib 512 1 1`.
- **Failure mode:** silent-ish — the kernel COMPILES and the (0,0) tile is correct, so a naïve
  tensor_inline tiling looks plausible until a full-matrix checksum catches the corruption.
- **Severity:** High — it dictates the throughput-harness architecture: real tiled GEMM (and thus the
  H-4 fp8-vs-fp16 throughput verdict, baseline D, and all Act-II kernels) must go through host-bound
  MTLTensors + MTL4 argument tables. The single-tile correctness probes (fp8/half) are unaffected.
- **Evidence:** `runs`/repro above; matmul2d header
  `MPPTensorOpsMatMul2d.h` (tiling examples use host-bound tensors throughout).

#### C-010 RESOLUTION (2026-06-09) — sidestepped via a contiguous-tile `nt` layout (no MTL4 needed)
The constraint stands for NATIVE row-major tiling (nn/tn layouts still need host-bound MTLTensors +
MTL4 argument tables). BUT a real tiled GEMM was achieved WITHOUT MTL4 by choosing a layout in which
every per-threadgroup tile is a CONTIGUOUS block: A as M×K (row tiles contiguous), **B pre-transposed
to N×K** (so the N-tile is contiguous; descriptor `transpose_right=true`), and C written
**tile-contiguous** (scatter/checksum off-GPU). Each tile is then a plain `tensor_inline` over an
offset pointer — no `slice()`. Verified BIT-EXACT (max_rel_err 0) for all tiles at 512/1024/2048
(`runs/phase1-tiled-half-001`). This is the `nt` entry of the layout axis; it unblocks the H-4
fp8-vs-fp16 throughput verdict (both run nt). The MTL4 host-bound-tensor path is still required to
characterize the nn/tn layouts natively (deferred). Artifacts: `kernels/probes/matmul2d_tiled.metal`,
`harness/sweep/matmul2d_tiled.mm`; the failed native-slice attempt is preserved as
`*_c010_repro.{metal,mm}`.

### C-011 — H-4: fp8 e4m3 matmul2d is EMULATED on M4 Max (~0.94× fp16, NOT accelerated)
- **Class:** HIDDEN (the spec's likely headline; the v4.1 PDF lists the fp8 formats as available but
  does NOT characterize their on-device acceleration — that is recoverable only by measurement)
- **Measured (phase1-tiled-fp8-001 vs phase1-tiled-half-001, identical nt kernel/tile/grid, R=100, both
  checksum bit-exact):** fp8/fp16 median GFLOP/s = 0.871× (512), 0.927× (1024), 0.941× (2048). fp8 peaks
  at 0.941× fp16 — far below the pre-registered 1.50× acceleration threshold ⇒ EMULATED.
- **Decisive logic:** fp8 operands are 1 byte vs fp16's 2, so a memory-bound kernel would be FASTER in
  fp8; fp8 is SLOWER ⇒ the matmul is compute-bound and fp8 carries pure unpack overhead with no
  low-precision datapath. Consistent with pre-M5 silicon (GPU neural accelerators arrive A19/M5).
- **Consequence:** on M4, fp8 is a memory-footprint/range feature, not a throughput feature. No "fp8 is
  faster" claim and no fp8 Act-II kernel on M4. A publishable characterization finding.
- **Reproducing artifact:** `kernels/probes/matmul2d_tiled_fp8.metal` + `harness/sweep/matmul2d_tiled_fp8.mm`;
  verdict via `analysis/src/rigel_analysis/h4_verdict.py`; figure `runs/phase1-tiled-fp8-001/h4_fp8_vs_fp16.png`.
- **Failure mode:** silent — a model assuming "fp8 = faster" on M4 would mis-budget; it is equal-or-slower.
- **Severity:** High — this is the Act-I headline (the H-4 truth-table for fp8 on M4 Max).
- **Evidence:** `runs/phase1-tiled-fp8-001/run-record.txt`.

### C-012 — H-6: §6.8 validated but MPP beats simdgroup_matrix by only 1.05–1.21× on M4 (+ H-1 signal)
- **Class:** DOCUMENTED (provides the perf evidence §6.8 asserts without proof) — NOT a HIDDEN/CONTRADICTED
  discovery: the deprecated path never WINS (spec §6.8's CONTRADICTED trigger is unmet), so §6.8 holds.
- **Measured (half×half→float, R=100, bit-exact; phase1-baseline-C-simdgroup-001 vs phase1-tiled-half-001):**
  MPP/simdgroup_matrix median GFLOP/s = 1.046× (512), 1.145× (1024), 1.208× (2048). MPP wins everywhere,
  but the margin is modest and simdgroup_matrix stays within ~20% (ties within ~5% at 512).
- **H-6 verdict:** §6.8's "abandon simdgroup_matrix for tensors+MPP" is directionally CORRECT on M4 (MPP ≥
  simdgroup at all sizes) but OVERSTATED — the legacy 8×8 path remains competitive (within ~20%), useful
  where simpler. A nuance the PDF's evidence-free assertion hides.
- **H-1 triangulation (signal 2 of ≥3):** MPP ≈ simdgroup_matrix (only 1.05–1.21×) + MPP fp16 below the
  scalar-ALU roofline (signal 1) ⇒ consistent with MPP lowering onto the simdgroup_matrix / FP32-ALU path,
  i.e. NO dedicated matrix datapath on M4 (H-1a). The 3rd signal (power-rail attribution) is still pending.
- **Reproducing artifact:** `kernels/probes/baselines.metal` (mm_simdgroup, mm_naive_tiled) +
  `harness/sweep/baseline_gemm.mm`; figure `runs/phase1-shootout-001/gemm_shootout.png`.
- **Severity:** Medium — feeds the path-selection decision guide (MPP is the default but simdgroup_matrix
  is a viable fallback) and the H-1 dispatch-target conclusion.
- **Evidence:** `runs/phase1-baseline-{B-naive,C-simdgroup}-001/run-record.txt`.

### C-013 — H-1: MPP matmul2d executes entirely on the GPU (no dedicated matrix unit, no ANE) on M4 Max
- **Class:** HIDDEN (the v4.1 PDF never states the dispatch target; the community claim is contested —
  this is the spec's "most novel single result"). Resolved by ≥3 independent triangulating signals (§7).
- **Three signals (all on M4 Max, all converging on H-1a):**
  1. **Throughput-ceiling:** fp16 MPP = 14.8 TFLOP/s @2048 < the scalar-ALU FP16 roofline ~32 TFLOP/s
     ⇒ no hidden matrix datapath beating the ALU ceiling (`phase1-tiled-half-001`).
  2. **Comparative throughput:** MPP ≈ simdgroup_matrix (1.05–1.21×, C-012) ⇒ MPP lowers onto the
     simdgroup_matrix / FP32-ALU path, not a separate unit (`phase1-baseline-C-simdgroup-001`).
  3. **Power-domain attribution:** under sustained MPP matmul2d, the GPU rail draws ~41.9 W (median;
     0 at idle) while the **ANE rail stays flat at 0 W across all 34 reported samples** ⇒ all-GPU, zero
     leakage to the ANE (`phase1-h1-power-001`, `h1_power_attribution.png`).
- **Verdict:** on M4 Max, MPP `matmul2d` physically executes on the GPU shader cores via the
  simdgroup_matrix / FP32-ALU path — there is **no dedicated matrix datapath and nothing routes to the
  ANE**. Confirms the H-1a falsifiable prediction; substantiates the "Apple's only tensor core is
  simdgroup_matrix" microarchitecture view on this specific chip (pre-M5).
- **Reproducing artifact:** `harness/sweep/sustained_gemm.mm` + `scripts/h1_power_attribution.sh`;
  figure `runs/phase1-h1-power-001/h1_power_attribution.png`; per-sample `power.csv`.
- **Failure mode:** n/a (positive measurement). Caveat: ANE-rail liveness control (run an ANE workload,
  confirm ANE Power rises) recommended to fully close the "flat rail = unused, not dead sensor" loop —
  the field IS reported every sample, which already argues for liveness.
- **Severity:** High — the load-bearing dispatch-target result (RQ1); anchors the path-selection guide
  and the whole "no M4 matrix unit; perf waits for M5" narrative.
- **Evidence:** `runs/phase1-h1-power-001/run-record.txt`; C-012 (signal 2); C-011 (supports).

#### C-013 CORRECTION (2026-06-10) — signal 3 reframed; ANE-exclusion is INDIRECT, not power-confirmed
The ANE-rail sensitivity control (phase1-h1-ane-control-001) showed powermetrics on THIS M4 Max /
macOS 27 reports **CPU Power and ANE Power as a constant 0 mW even under load** (C-014). So the original
"ANE flat 0 W ⇒ no ANE leakage" wording OVERSTATED the evidence. Corrected basis for signal 3:
- **Solid (reliable):** under MPP matmul2d the **GPU HW active residency = 100%** (idle 0%) and **GPU
  power = 41.9 W** ⇒ the matmul SATURATES the GPU ⇒ it is GPU-executed. (GPU rail + residency ARE live.)
- **ANE-exclusion is INDIRECT:** it rests on signal 2 (MPP ≈ simdgroup_matrix, 1.05–1.21× — if substantial
  work were offloaded to the ANE, MPP would exceed the GPU-only simdgroup path; it does not) plus the GPU
  being fully saturated. A DIRECT ANE-power/utilization confirmation is BLOCKED on this Mac by C-014 and is
  flagged as future work (IOReport / Instruments ANE track).
The core H-1a conclusion — **matmul2d is GPU-executed on the simdgroup_matrix/FP32-ALU path, no dedicated
matrix datapath** — STANDS on signals 1 + 2 + the GPU-saturation half of signal 3. The "zero ANE
involvement" sub-claim is downgraded to indirectly-supported. C-013 remains a HIDDEN discovery for the
dispatch-target / no-matrix-unit result; the tally is unchanged.

### C-014 — powermetrics does not meter CPU/ANE power on M4 Max (macOS 27); only GPU power+residency reliable
- **Class:** DOCUMENTED (methodological caveat — not a discovery, but load-bearing for the dispatch-target method).
- **Measured:** across both power runs, `CPU Power:` and `ANE Power:` read **0 mW in every sample**, even
  when the hardware is demonstrably busy: in phase1-h1-ane-control-001 a CoreML workload drove the CPU
  P1-cluster to **84% HW active residency** while `CPU Power: 0 mW` and `ANE Power: 0 mW` throughout. By
  contrast `GPU Power` (0→41.9 W) and `*HW active residency` fields ARE populated and reliable.
- **Consequence:** on this M4 Max / macOS 27, powermetrics gives **no usable ANE signal** (neither power
  nor residency — there is no "ANE active residency" field at all). ANE power/utilization attribution
  must use **IOReport** (the channel `asitop`/`macmon` read) or the **Instruments ANE track**, not the
  powermetrics text. GPU attribution via GPU power + GPU HW active residency is sound.
- **Bonus observation:** the Gemma-E2B CoreML chunk under `computeUnits=.cpuAndNeuralEngine` ran on the
  **CPU** (P-clusters 39–84%, GPU 0%), not the ANE — so it was not even a valid ANE workload; a direct
  ANE test needs a model whose ops are ANE-eligible and confirmed via IOReport/Instruments.
- **Reproducing artifact:** `runs/phase1-h1-ane-control-001/{run-record.txt,summary.txt}` (raw dumps
  gitignored); `scripts/ane_sensitivity_control.sh`.
- **Severity:** Medium — corrects the H-1 method (C-013) and warns anyone doing Apple-Silicon power
  attribution on M4/macOS 27.

#### C-014 UPDATE (2026-06-10) — built the IOReport reader; GPU is direct+root-free, ANE still blocked on the beta
Built `harness/sweep/ioreport_power.mm` (dlopen `/usr/lib/libIOReport.dylib`; "Energy Model" group;
ROOT-FREE). It DIRECTLY confirms the GPU: MPP matmul2d drives the GPU energy rail **0.27 → 47.6 W**
(idle vs load), independently corroborating powermetrics (~42 W) + the 100% GPU residency — so H-1
signal 3's GPU half is now backed by two instruments, no sudo. BUT direct ANE attribution is STILL
blocked, now shown to be an OS/ANE-stack issue, not just powermetrics:
- IOReport exposes an "ANE" energy channel (mJ) — it reads 0 in all conditions, but no workload reached
  the ANE: the Gemma LLM chunk runs on CPU under `.cpuAndNeuralEngine`, and the vision tower fails to
  compile for the ANE on macOS 27.0 beta ("MILCompilerForANE … ANECCompile() FAILED").
- IOReport's CPU energy channels (EACC/PACC, mJ) also read 0 even when the CPU is busy.
- Conclusion: on this M4 Max / macOS 27.0 beta, **only the GPU power/energy rail is reliably reported**
  (powermetrics AND IOReport agree); CPU/ANE energy do not populate, and the ANE compute stack itself
  fails. A direct ANE-exclusion measurement for H-1 is therefore unavailable on this beta; the IOReport
  reader is ready to capture it on stable macOS 27 / with an ANE-validated model. H-1's ANE-exclusion
  stays INDIRECT (signal 2). Evidence: `runs/phase1-h1-ioreport-001/{run-record.txt,summary.csv,*.png}`.

### C-015 — H-3: the opaque matmul2d cooperative_tensor fragment layout, reconstructed on M4 Max
- **Class:** HIDDEN (the v4.1 PDF declares the cooperative_tensor partition "opaque" / "device specific",
  §2.22.3.1, and documents no fragment layout — RQ4's explicit recover-the-hidden-layout target).
- **Method:** instantiate the matmul2d destination cooperative_tensor and dump, per lane,
  `get_capacity()` + `is_valid_element()` + `get_multidimensional_index()` (pure layout query, no GEMM).
- **Recovered (single simdgroup, EXACT tiling, uniform capacity, verified full coverage / 0 overlap):**
  - capacity per lane = **2·(M/8)·(N/8)**; the partition is a repeating **8×8 base fragment** tiled across
    the MxN output — a lane owns the SAME cell in every 8×8 block.
  - Within an 8×8 base: 4 quadrants → lane ranges (TL 0-7, BL 8-15, TR 16-23, BR 24-31). Within a 4×4
    quadrant (base B): `lane = B + 2·col_in_quad + row_pair` — each lane owns **2 vertically-adjacent rows
    in one column** of its quadrant. (16×16→cap 8; 32×32→cap 32, both exact.)
- **Multi-simdgroup (execution_simdgroups<4>, 64×32):** capacity 16/lane; `get_multidimensional_index`
  is SIMDGROUP-LOCAL (each simdgroup owns a 32×16 sub-tile). Global placement needs the simdgroup id —
  flagged as a follow-up; the single-simdgroup fragment above is the definitive base layout.
- **Reproducing artifact:** `kernels/probes/coop_layout.metal` + `harness/probe/coop_layout.mm`;
  figure `runs/phase3-coop-layout-001/coop_layout_32x32.png`; per-cell CSVs.
- **Failure mode:** n/a (positive reconstruction). **Severity:** High — this is the M-series equivalent
  of a documented tensor-core fragment layout (Apple provides none); it is the lever for RQ9
  (layout-aware tiling that pre-arranges data to the GPU's native partition to beat stock MPP).
- **Evidence:** `runs/phase3-coop-layout-001/run-record.txt`.

### C-016 — RQ4(b): cooperative_tensor is a fusion primitive, not a faster-GEMM primitive (M4 Max)
- **Class:** DOCUMENTED (measured perf characterization — the evidence the PDF asserts none of).
- **Measured (nt, 64×64 tile, 4 simdgroups, checksum bit-exact; phase3-coop-gemm-001):**
  - **Pure GEMM:** coop-destination ≈ host-bound/inline — coop/inline = 0.997 / 1.001 / 1.000 at
    512/1024/2048. No throughput benefit and no penalty: the single matmul2d call (internal K-loop) keeps
    results in registers, so there is no device round-trip to "skip" for a bare GEMM.
  - **Fused GEMM+bias:** fusing the bias in-register via the cooperative_tensor destination (using the
    H-3 fragment map) BEATS the decomposed GEMM-then-separate-bias path by **+16.5% (512), +7.5% (1024),
    +2.7% (2048)** — the saved device write→read→write round-trip on C (O(n²)); win largest for
    small/cache-resident matrices, shrinking as O(n³) GEMM compute dominates.
- **Conclusion:** use cooperative_tensor to FUSE epilogues (bias/activation/reduction), not to speed up a
  bare GEMM. Directly answers RQ4(b) ("does routing through a cooperative_tensor beat host-bound, and where").
- **Reproducing artifact:** `kernels/probes/matmul2d_coop.metal` + `harness/sweep/matmul2d_coop.mm`;
  figure `runs/phase3-coop-gemm-001/rq4b_coop_vs_hostbound.png`.
- **Severity:** Medium — feeds the path-selection decision guide and motivates RQ11 (fused-epilogue kernels).
- **Caveat:** D=512 cache-resident; D=1024 bimodal (H-5) — within-size comparisons use back-to-back reps.
- **Evidence:** `runs/phase3-coop-gemm-001/run-record.txt`.

#### C-015 ADDENDUM (2026-06-10, RQ9 lever) — input fragment layouts; the partition is UNIFIED
Dumped the LEFT/RIGHT input cooperative_tensors (get_left/right_input_cooperative_tensor; K-tile=8 — the
input fragment is empty under dynamic_extent K). Single-simdgroup: capacity 8/lane each; both inputs use
the **SAME 8×8 lane swizzle as the output** (LEFT in (k,m), RIGHT in (n,k)), replicated across the free
dim. => the M4 Max matmul2d fragment partition is **UNIFIED across A, B, and C** — one 8×8 swizzle.
Consequence for RQ9: there is NO intra-matmul layout mismatch to exploit; data already in the 8×8
fragment order can flow A→op→C without a re-swizzle. Figures coop_input_{left,right}.png.

### C-017 — RQ11: fused GEMM+bias+GELU (cooperative_tensor) beats the decomposed MLP path (clears ε at D≤1024)
- **Class:** DOCUMENTED (Act-II engineering win — the first rigel-kernels candidate to clear the §3 margin).
- **Measured (nt, 64×64 tile, 4 simdgroups, checksum bit-exact; phase3-fused-mlp-001):** a single-dispatch
  fused GEMM+bias+GELU (epilogue applied in-register on the cooperative_tensor via the H-3 map, one device
  store) beats the decomposed GEMM→bias→GELU (3 dispatches, 2 extra C round-trips) by **+12.9% (1024),
  +6.5% (2048)**; ~+20% at 512 (cache-resident, high H-5 variance). The **1024 result clears the
  pre-registered 1.10× ship margin**.
- **Fusion-depth law:** 2 fused ops (bias+GELU) beat 1 (bias, C-016: +16.5/+7.5/+2.7%) at every size —
  each saved epilogue round-trip adds ~O(n²) bandwidth; win largest in the small/mid (LLM-relevant) regime
  and shrinks as O(n³) GEMM dominates.
- **Conclusion:** cooperative_tensor epilogue fusion is the realizable layout-aware win (the RQ9 analysis
  predicted single-GEMM gains were unavailable). Motivates the RQ11 `rigel-kernels` fused FFN/attention blocks.
- **Reproducing artifact:** `kernels/probes/matmul2d_coop.metal` (mm_coop_bias_gelu, gelu_tiles) +
  `harness/sweep/fused_mlp.mm`; figure `runs/phase3-fused-mlp-001/rq11_fusion_win.png`.
- **Scope/honesty:** baseline = standard "GEMM then separate elementwise kernels"; D=512 cache-variance-prone;
  formal ship to rigel-kernels gates behind the paper submission. **Severity:** High (the Act-II payoff).
- **Evidence:** `runs/phase3-fused-mlp-001/run-record.txt`.

### C-018 — RQ11 attention: fusion must keep the matrix units; naive scalar flash loses ~9× (M4 Max)
- **Class:** DOCUMENTED (characterization / negative result for the naive approach; §2.5).
- **Measured (single head, d=64, checksum-correct; phase3-attention-001):** a fused scalar flash attention
  (online softmax, per-thread scalar dot products, no S×S materialization) is **~8.8–9.0× SLOWER** than the
  decomposed path (Q·Kᵀ and P·V on simdgroup_matrix GEMMs + a softmax pass) at S=512/1024/2048.
- **Finding:** attention fusion that sacrifices the matrix units LOSES badly — the GEMM throughput dwarfs
  the S×S round-trip it saves. This is the OPPOSITE regime from the MLP block (C-017, fusion WON): there
  fusion kept the matrix-unit GEMM and only fused a cheap elementwise epilogue in-register. So the RQ11
  epilogue-fusion win does NOT trivially extend to attention.
- **The real win (scoped):** a matrix-unit FlashAttention (tile K/V, online softmax in registers, per-block
  Q·Kᵀ/P·V on simdgroup_matrix) — substantial kernel engineering, deferred. At S≤2048/d=64 the time-win is
  bounded by the round-trip (small once the softmax is efficient); FlashAttention's bigger payoff is MEMORY
  (O(S) vs O(S²)) and long-sequence regimes.
- **Caveat:** the decomposed baseline uses a naive 1-thread/row softmax (slow); a fair baseline needs a
  parallel softmax (then the fusion ceiling shrinks).
- **Reproducing artifact:** `kernels/probes/attention.metal` + `harness/sweep/attention.mm`;
  figure `runs/phase3-attention-001/rq11_attention.png`.
- **Severity:** Medium — refines the RQ11 fusion thesis and the path-selection guide; scopes the FlashAttention work.

#### C-018 UPDATE (2026-06-10) — matrix-unit FlashAttention built (correct, 2× over scalar) but UNDER-PARALLELIZED
Built `flash_attn_mma` — a real tiled FlashAttention that KEEPS simdgroup_matrix for the per-block Q·Kᵀ
and P·V GEMMs, online softmax in threadgroup memory, no S×S materialization (one simdgroup / 32-query
block, 32-key blocks, d=64). Checksum-correct (rel_err ~7e-5). It is **2× faster than the scalar flash**
(matrix units help), BUT still **4.5–6.6× SLOWER than decomposed**, and DIVERGES with S (5× slower @512 →
7× @8192). Root cause: it is **under-parallelized** — one threadgroup per query block looping keys
SERIALLY gives S/32 threadgroups, vs the decomposed GEMMs' (S/32)² parallel threadgroups; decomposed's
parallelism advantage grows as S/32, exactly the observed divergence. The S×S round-trip flash avoids is
cheap on M4's bandwidth at S≤8192, so flash's overhead dominates.
**Verdict:** a correct matrix-unit flash is necessary but NOT sufficient to beat decomposed on M4 at these
sizes; the win requires **split-K / flash-decoding parallelism** (split keys across threadgroups + a
combine pass) to raise occupancy, plus larger tiles / fewer barriers — substantial optimization, deferred.
RQ11 net: epilogue fusion WINS (MLP, C-017); attention-fusion does not win without heavy parallelization,
and M4's ample bandwidth keeps the decomposed path strong at short/mid sequences. Figure rq11_attention.png
(now 5 sizes, 4 variants).

#### C-018 UPDATE-2 (2026-06-10) — split-K (flash-decoding) built; still loses to decomposed; flash kernels overhead-bound
Built `flash_attn_splitk` + `flash_combine` — split the keys across G threadgroups per query block (G =
min(S/32, 32)), each computes an UN-NORMALIZED partial (O_g, m_g, l_g), then a combine pass merges them
with the flash rescaling. Checksum-correct (rel_err 7.2e-5). Split-K **improves on the non-split MMA
flash by ~20–30%** (more occupancy), BUT still **3.6–5× SLOWER than decomposed** at S=512..8192, and the
gap does NOT close (-70% @512 → -79% @8192). Damningly, at S=8192 the ordering is
**scalar flash (20.2 ms) < split-K (22.2) < MMA flash (30.4)** — my barrier-heavy MMA/split-K kernels are
so overhead-bound (tiny 32×32 tiles, 4 threadgroup barriers per key-block, threadgroup-memory staging,
serial 32-lane softmax) that at long S they lose even to the trivial scalar flash.
**Honest verdict:** three correct flash variants (scalar → matrix-unit → split-K), each better than the
last, but NONE beats the decomposed MPP/simdgroup_matrix path on M4. The decomposed path is strong because
its GEMMs are big+efficient and M4's bandwidth makes the S×S round-trip cheap at S≤8192. A speed-winning
FlashAttention needs PRODUCTION-grade optimization (register tiling, multi-simdgroup per block, larger
tiles, minimal barriers) — beyond this characterization. On M4, FlashAttention's value at these sizes is
MEMORY (O(S) vs O(S²) — fitting long sequences) rather than wall-clock speed. RQ11 net unchanged: epilogue
fusion WINS (MLP, C-017); attention fusion does not beat decomposed without serious kernel optimization.

### C-019 — H-5: cache-resident GEMMs show GPU clock-state bimodality on M4 Max
- **Class:** DOCUMENTED (microarchitectural characterization resolving H-5; methodological — motivates the
  bootstrapped-CI reporting, like C-014. NOT counted in the 11 HIDDEN/CONTRADICTED discoveries.)
- **Measured (tiled fp16 GEMM, R=300/size; phase1-h5-bimodal-001):** per-rep throughput is **bimodal at
  small/cache-resident sizes**. D=512: two near-equal clusters at ~4.65 and ~6.5 TFLOP/s (145 vs 155 of 300
  reps), bootstrapped 95% CI on the median **[5.21, 5.96] TFLOP/s** (wide). D=1024: stable ~12.66 with a rare
  low-clock tail (8/300 reps at ~6.4), CI [12.65, 12.66]. D=2048: stable ~14.80, CI [14.79, 14.80].
- **Mechanism:** a short kernel finishes around the GPU clock ramp, so reps land in either a low or high
  P-state; longer kernels (D=2048) hold max clock. The **CI width is the H-5 signal**.
- **Consequence:** M4 throughput must be reported with per-rep distributions + bootstrapped CIs, not point
  medians — validates the contract's R>=30 + median+IQR + bootstrapped-CI reporting rule. Every throughput
  figure's error bars now derive from `timing.bootstrap_ci_median`.
- **Reproducing artifact:** `harness/sweep/matmul2d_tiled.mm` (per-rep CSV) +
  `analysis/src/rigel_analysis/plot_h5.py`; figure `runs/phase1-h5-bimodal-001/h5_clock_bimodality.png`.
- **Severity:** Medium — the load-bearing reason point-estimate throughput claims on M4 are untrustworthy
  for small problems; explains the D=512/D=1024 variance flagged across the fp8/fusion experiments.
