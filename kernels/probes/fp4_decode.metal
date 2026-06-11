// RIGEL fp4_e2m1 representable-set probe (Metal 4.1, macOS 27). Decodes all 16 fp4_e2m1 byte
// patterns via metal::unpack and confirms the M4 Max fp4 grid against the OCP E2M1 spec (RQ2).
// Companion to fp8_semantics.metal; fp4 pack/unpack operate on groups of N in {8,16}, so each thread
// replicates its 4-bit pattern across 8 fp4 elements (4 storage bytes) and reads lane 0.
//
// Reproduce (host is a trivial dispatch — see runs/.../run-record or the session log for the snippet):
//   DEVELOPER_DIR=<Xcode27>/Contents/Developer xcrun metal -std=metal4.1 -c kernels/probes/fp4_decode.metal -o build/fp4.air
//   xcrun metallib build/fp4.air -o build/fp4.metallib   (then dispatch 16 threads, read 16 floats)
// Verified result (M4 Max): {0, ±0.5, ±1, ±1.5, ±2, ±3, ±4, ±6}, max finite 6 — exactly OCP E2M1.
#include <metal_stdlib>
#include <metal_packed_numeric>
using namespace metal;

kernel void decode_fp4(device float* out [[buffer(0)]], uint i [[thread_position_in_grid]]) {
  if (i >= 16u) return;
  const uchar nibble = (uchar)i;
  const uchar byte = nibble | (nibble << 4);          // pack two identical fp4 per byte
  const packed_vec<uchar, 4> storage = {byte, byte, byte, byte};
  const packed_numeric_type<metal_fp4_e2m1_format, 8> p(storage);
  out[i] = unpack<float>(p)[0];
}
