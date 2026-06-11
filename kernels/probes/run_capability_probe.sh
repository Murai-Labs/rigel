#!/usr/bin/env bash
# RIGEL Phase 0 capability probe (TASK G1.003) — compile-availability column.
# Re-runnable on any M-series Mac; works on both Metal 4.0 (Xcode 26.5) and 4.1 (Xcode 26.6+ beta).
# Covers the "compiles?" column only — the "runs?"/dispatch column needs the host harness.
#
# Usage:
#   kernels/probes/run_capability_probe.sh [/path/to/Xcode-beta.app | /path/to/Developer]
#   RIGEL_METAL_STD=metal4.1 kernels/probes/run_capability_probe.sh   # force a std
# If an Xcode path is given, it is used via DEVELOPER_DIR WITHOUT changing the system default
# (no xcode-select), so probing the beta is non-invasive.
set -u

# --- toolchain selection (non-invasive) ---
if [ "${1:-}" != "" ]; then
  case "$1" in
    *.app) export DEVELOPER_DIR="$1/Contents/Developer" ;;
    *)     export DEVELOPER_DIR="$1" ;;
  esac
fi
DD="${DEVELOPER_DIR:-$(xcode-select -p 2>/dev/null)}"

TMP="$(mktemp -d)"; trap 'rm -rf "$TMP"' EXIT
pass=0; fail=0

compiles() { # std, name, source  -> 0 if compiles
  printf '%s' "$3" > "$TMP/$2.metal"
  xcrun -sdk macosx metal -std="$1" -c "$TMP/$2.metal" -o "$TMP/$2.air" 2>"$TMP/$2.err"
}
probe() { # name, source  (uses $STD)
  if compiles "$STD" "$1" "$2"; then echo "PASS  $1"; pass=$((pass+1));
  else echo "FAIL  $1  -- $(grep -m1 -ioE "(unknown type name|no template named|error:)[^;]*" "$TMP/$1.err" | head -c 72)"; fail=$((fail+1)); fi
}

# --- auto-detect the highest accepted std (prefer metal4.1) ---
TRIVIAL='#include <metal_stdlib>
using namespace metal;
kernel void k(device float*o[[buffer(0)]],uint i[[thread_position_in_grid]]){o[i]=1.0f;}'
STD="${RIGEL_METAL_STD:-}"
if [ -z "$STD" ]; then
  for s in metal4.1 metal4.0; do
    if compiles "$s" "stdcheck" "$TRIVIAL"; then STD="$s"; break; fi
  done
  STD="${STD:-metal4.0}"
fi

CHIP="$(system_profiler SPDisplaysDataType 2>/dev/null | awk -F': ' '/Chipset Model/{print $2; exit}')"
MV="$(printf '#include <metal_stdlib>\nkernel void k(device int*o[[buffer(0)]]){o[0]=__METAL_VERSION__;}\n' > "$TMP/v.metal"; xcrun -sdk macosx metal -std="$STD" -E "$TMP/v.metal" 2>/dev/null | grep -oE 'o\[0\] ?= ?[0-9]+' | grep -oE '[0-9]+' | tail -1)"
echo "== RIGEL capability probe on ${CHIP:-unknown} =="
echo "DEVELOPER_DIR = $DD"
echo "metal         = $(xcrun -sdk macosx metal --version 2>/dev/null | head -1)"
echo "std (chosen)  = $STD"
echo "__METAL_VERSION__ = ${MV:-unknown}"
echo "std_metal4_1_accepted = $(compiles metal4.1 std41 "$TRIVIAL" && echo yes || echo no)"
echo

probe trivial "$TRIVIAL"

probe mpp_matmul2d_hhf '#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal; using namespace mpp::tensor_ops;
kernel void mm(tensor<device half,dextents<int32_t,2>> A,
               tensor<device half,dextents<int32_t,2>> B,
               tensor<device float,dextents<int32_t,2>> C,
               uint2 tg[[threadgroup_position_in_grid]]){
  constexpr auto d=matmul2d_descriptor(64,64,64);
  matmul2d<d,execution_simdgroups<1>> op;
  auto a=A.slice(0,tg.y*64);auto b=B.slice(tg.x*64,0);auto c=C.slice(tg.x*64,tg.y*64);
  op.run(a,b,c);}'

# Low-precision FORMAT TYPES (int4b present on 4.0; int2b + fp8/fp4/ue8m0 are 4.1).
for ty in int4b_format uint4b_format int2b_format \
          metal_fp8_e4m3_format metal_fp8_e5m2_format metal_fp4_e2m1_format metal_fp8_ue8m0_format; do
  probe "fmt_$ty" "#include <metal_stdlib>
#include <metal_packed_numeric>
using namespace metal;
kernel void k(){ $ty f;(void)f; }"
done

# MXFP4 block-scaled tensor alias (Metal spec §2.22.2.2 Figure 4) — 4.1.
probe mxfp4_tensor_alias '#include <metal_stdlib>
using namespace metal;
using mxfp4_t = tensor<metal_fp4_e2m1_format, dextents<int32_t,2>, tensor_handle,
                       tensor_blockwise<tensor_plane_scales, device metal_fp8_ue8m0_format, 32, 1>>;
kernel void k(){ }'

# fp8 x fp8 -> float matmul2d (host-bound) — 4.1 acceleration candidate (H-4).
probe mpp_matmul2d_fp8 '#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal; using namespace mpp::tensor_ops;
kernel void mm8(tensor<device metal_fp8_e4m3_format,dextents<int32_t,2>> A,
                tensor<device metal_fp8_e4m3_format,dextents<int32_t,2>> B,
                tensor<device float,dextents<int32_t,2>> C,
                uint2 tg[[threadgroup_position_in_grid]]){
  constexpr auto d=matmul2d_descriptor(64,64,64);
  matmul2d<d,execution_simdgroups<1>> op;
  auto a=A.slice(0,tg.y*64);auto b=B.slice(tg.x*64,0);auto c=C.slice(tg.x*64,tg.y*64);
  op.run(a,b,c);}'

echo
echo "== $pass pass / $fail fail =="
echo "SUMMARY std=$STD metal_version=${MV:-unknown} pass=$pass fail=$fail"
