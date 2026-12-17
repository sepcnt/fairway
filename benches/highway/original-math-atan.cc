// Pinned arctangent-family accuracy tests; the prototypes substitute the kernel only.
#include <cfloat>
#include <cmath>
#include <cstring>
#include "hwy/base.h"
#ifndef HWY_DISABLED_TARGETS
#define HWY_DISABLED_TARGETS HWY_SVE
#endif

#undef HWY_TARGET_INCLUDE
#define HWY_TARGET_INCLUDE "original-math-atan.cc"
#include "hwy/foreach_target.h"
#include "hwy/highway.h"
#include "hwy/contrib/math/math_test-inl.h"

extern "C" {
void fairway_math_atan_packet_f32(unsigned, const float*, const float*, float*, size_t);
void fairway_math_atan_packet_f64(unsigned, const double*, const double*, double*, size_t);
}

HWY_BEFORE_NAMESPACE();
namespace hwy {
namespace HWY_NAMESPACE {
namespace {

#define FORWARD_ATAN(FUNC, OP)                                                  \
  template <class D, class V = Vec<D>>                                                  \
  HWY_NOINLINE V FUNC(D d, VecArg<V> v) {                                       \
    HWY_ALIGN TFromD<D> input[MaxLanes(d)], output[MaxLanes(d)];                  \
    Store(v, d, input);                                                        \
    if constexpr (sizeof(TFromD<D>) == 4)                                      \
      fairway_math_atan_packet_f32(OP, input, nullptr, output, Lanes(d));                        \
    else                                                                       \
      fairway_math_atan_packet_f64(OP, input, nullptr, output, Lanes(d));                        \
    return Load(d, output);                                                     \
  }
FORWARD_ATAN(CallAtan, 0)
FORWARD_ATAN(CallFastAtan, 1)
FORWARD_ATAN(CallFastAtanPositive, 2)
#undef FORWARD_ATAN

#define FORWARD_ATAN2(FUNC, OP)                                               \
  template <class D, class V = Vec<D>>                                       \
  HWY_NOINLINE V FUNC(D d, VecArg<V> y, VecArg<V> x) {                        \
    HWY_ALIGN TFromD<D> ys[MaxLanes(d)], xs[MaxLanes(d)], out[MaxLanes(d)];     \
    Store(y, d, ys);                                                         \
    Store(x, d, xs);                                                         \
    if constexpr (sizeof(TFromD<D>) == 4)                                    \
      fairway_math_atan_packet_f32(OP, ys, xs, out, Lanes(d));                       \
    else                                                                     \
      fairway_math_atan_packet_f64(OP, ys, xs, out, Lanes(d));                       \
    return Load(d, out);                                                     \
  }
FORWARD_ATAN2(CallAtan2, 0)
#if HWY_ARCH_ARM_A64
// The pinned AArch64 tests call both binary kernels directly.
FORWARD_ATAN2(Atan2, 0)
FORWARD_ATAN2(FastAtan2, 1)
#endif
FORWARD_ATAN2(CallFastAtan2, 1)
#undef FORWARD_ATAN2

#include "pinned_math_atan_regular.inc"
#include "pinned_math_atan2_cases.inc"
#include "pinned_math_fast_atan_cases.inc"

}  // namespace

void RunOriginalMathAtan() {
  TestAllAtan();
  TestAllAtan2();
  TestAllFastAtan();
  TestAllFastAtan2();
}
}  // namespace HWY_NAMESPACE
}  // namespace hwy
HWY_AFTER_NAMESPACE();

#if HWY_ONCE
namespace hwy {
HWY_EXPORT(RunOriginalMathAtan);
void DispatchOriginalMathAtan() {
  HWY_DYNAMIC_DISPATCH(RunOriginalMathAtan)();
}
}  // namespace hwy
int main(int argc, char** argv) {
  if (argc != 2) return 2;
  const int64_t target = std::strcmp(argv[1], "AVX2") == 0 ? HWY_AVX2 :
      std::strcmp(argv[1], "AVX3_ZEN4") == 0 ? HWY_AVX3_ZEN4 :
      std::strcmp(argv[1], "NEON") == 0 ? HWY_NEON :
      std::strcmp(argv[1], "NEON_WITHOUT_AES") == 0 ? HWY_NEON_WITHOUT_AES :
      std::strcmp(argv[1], "SVE2") == 0 ? HWY_SVE2 :
      std::strcmp(argv[1], "WASM") == 0 ? HWY_WASM :
      std::strcmp(argv[1], "SCALAR") == 0 ? HWY_SCALAR : 0;
  if (!(target & HWY_TARGETS & hwy::SupportedTargets())) return 3;
  hwy::SetSupportedTargetsForTest(target);
  hwy::DispatchOriginalMathAtan();
  return 0;
}
#endif
