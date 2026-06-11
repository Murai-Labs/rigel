#include <metal_stdlib>
kernel void k(device int* o [[buffer(0)]]) {
  int b = 0;
#ifdef __HAVE_TENSOR__
  b |= 1;
#endif
#ifdef __HAVE_INT4B_FORMAT_TYPE__
  b |= 2;
#endif
#ifdef __HAVE_BFLOAT__
  b |= 4;
#endif
  o[0] = b;
}
