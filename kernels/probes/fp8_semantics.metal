// RIGEL fp8 precision-semantics probe (Metal 4.1, requires -std=metal4.1 + macOS 27).
// Characterizes the M4 Max fp8 representable set and saturation behavior using the shipped
// metal::pack / metal::unpack path (the shipped GPU behavior is the source of truth), NOT the v4.1 PDF.
//
//   decode_fp8_all : for each of the 256 byte patterns, unpack as e4m3 AND e5m2 -> float.
//                    Yields the exact representable grid + NaN/Inf encodings on M4 (RQ2).
//   saturate_fp8   : pack a fixed set of boundary floats with three (format, saturation_mode)
//                    configs and unpack back. Measures H-7 (e5m2 no-saturation -> Inf, while
//                    e4m3 is forced to saturate; e5m2 can also clamp on request).
//
// fp8 pack/unpack operate on groups of N=4 (metal_packed_numeric: valid N for fp8 is {4,8}).
// We replicate the probed byte/value across all 4 lanes and read lane .x.
#include <metal_stdlib>
#include <metal_packed_numeric>
using namespace metal;

// One thread per byte pattern (grid = 256). Decodes byte i under both fp8 formats.
kernel void decode_fp8_all(device float* out_e4m3 [[buffer(0)]],
                           device float* out_e5m2 [[buffer(1)]],
                           uint i [[thread_position_in_grid]]) {
  if (i >= 256u) return;
  const uchar b = (uchar)i;
  const packed_vec<uchar, 4> storage = {b, b, b, b};

  const packed_numeric_type<metal_fp8_e4m3_format, 4> p43(storage);
  const packed_numeric_type<metal_fp8_e5m2_format, 4> p52(storage);
  out_e4m3[i] = unpack<float>(p43).x;
  out_e5m2[i] = unpack<float>(p52).x;
}

// Saturation / overflow characterization (H-7). Each thread packs one input float (replicated
// across a float4) three ways and unpacks back. out layout per thread t (stride 3):
//   [3t+0] = e4m3, to_nearest_even, saturate
//   [3t+1] = e5m2, to_nearest_even, none      (default for e5m2)
//   [3t+2] = e5m2, to_nearest_even, saturate
kernel void saturate_fp8(device const float* in [[buffer(0)]],
                         device float* out       [[buffer(1)]],
                         constant uint& count    [[buffer(2)]],
                         uint t [[thread_position_in_grid]]) {
  if (t >= count) return;
  const float4 v = float4(in[t]);

  const auto p43s = pack<metal_fp8_e4m3_format,
                         rounding_mode::to_nearest_even, saturation_mode::saturate>(v);
  const auto p52n = pack<metal_fp8_e5m2_format,
                         rounding_mode::to_nearest_even, saturation_mode::none>(v);
  const auto p52s = pack<metal_fp8_e5m2_format,
                         rounding_mode::to_nearest_even, saturation_mode::saturate>(v);

  out[3u * t + 0u] = unpack<float>(p43s).x;
  out[3u * t + 1u] = unpack<float>(p52n).x;
  out[3u * t + 2u] = unpack<float>(p52s).x;
}
