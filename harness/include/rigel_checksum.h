// RIGEL float64-reference checksum gate (C++ side, TASK G2.004).
// Reusable extraction of the inline checksum first written in harness/probe/matmul2d_dispatch.mm:
// compare a GPU GEMM result C (row-major float, MxN) against a float64 reference computed from the
// SAME quantized inputs, and report max abs/rel error + PASS/GARBAGE for a given tolerance.
//
// The per-dtype tolerance itself lives in configs/dtype-tolerances.toml (the single source of truth);
// the harness driver passes the resolved tolerance in. NaN/Inf in the GPU output -> GARBAGE.
#ifndef RIGEL_CHECKSUM_H
#define RIGEL_CHECKSUM_H

#include <cmath>
#include <cstddef>

namespace rigel {

struct ChecksumResult {
  double max_abs_err;
  double max_rel_err;
  double ref_max;     // max |reference| — context for interpreting abs error
  bool pass;          // max_rel_err <= tol AND all outputs finite
};

// `ref(m, n)` returns the float64 reference for output element (m, n); `gpu` is row-major MxN float.
// Templated on the reference functor so callers compute the reference however they like (from half,
// from decoded fp8, etc.) without this header knowing the input dtype.
template <typename RefFn>
ChecksumResult checksum_mn(const float* gpu, int M, int N, double tol, RefFn ref) {
  double maxAbs = 0.0, maxRel = 0.0, refMax = 0.0;
  bool finite = true;
  for (int m = 0; m < M; ++m) {
    for (int n = 0; n < N; ++n) {
      const double got = (double)gpu[(std::size_t)m * N + n];
      if (!std::isfinite(got)) finite = false;
      const double r = ref(m, n);
      const double ae = std::fabs(got - r);
      if (ae > maxAbs) maxAbs = ae;
      const double re = (r != 0.0) ? ae / std::fabs(r) : ae;
      if (re > maxRel) maxRel = re;
      if (std::fabs(r) > refMax) refMax = std::fabs(r);
    }
  }
  return ChecksumResult{maxAbs, maxRel, refMax, finite && (maxRel <= tol)};
}

}  // namespace rigel

#endif  // RIGEL_CHECKSUM_H
