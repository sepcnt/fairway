// Pinned exp-family accuracy tests; the prototypes substitute the kernel only.
#include <cfloat>
#include <cmath>
#include <cstring>
#include "hwy/base.h"
#ifndef HWY_DISABLED_TARGETS
#define HWY_DISABLED_TARGETS HWY_SVE
#endif

#undef HWY_TARGET_INCLUDE
#define HWY_TARGET_INCLUDE "original-math-exp.cc"
#include "hwy/foreach_target.h"
#include "hwy/highway.h"
#include "hwy/contrib/math/math_test-inl.h"

extern "C" {
void fairway_math_packet_f32(unsigned, const float*, float*, size_t);
void fairway_math_packet_f64(unsigned, const double*, double*, size_t);
}

HWY_BEFORE_NAMESPACE();
namespace hwy {
namespace HWY_NAMESPACE {
namespace {

#define FORWARD_EXP(FUNC, OP)                                                  \
  template <class D, class V = Vec<D>>                                                  \
  HWY_NOINLINE V FUNC(D d, VecArg<V> v) {                                       \
    HWY_ALIGN TFromD<D> input[MaxLanes(d)], output[MaxLanes(d)];                  \
    Store(v, d, input);                                                        \
    if constexpr (sizeof(TFromD<D>) == 4)                                      \
      fairway_math_packet_f32(OP, input, output, Lanes(d));                        \
    else                                                                       \
      fairway_math_packet_f64(OP, input, output, Lanes(d));                        \
    return Load(d, output);                                                     \
  }
FORWARD_EXP(CallExp, 0)
FORWARD_EXP(CallExp2, 1)
FORWARD_EXP(CallExpm1, 2)
FORWARD_EXP(CallFastExp, 3)
FORWARD_EXP(CallFastExp2, 4)
FORWARD_EXP(CallFastExpMinusOrZero, 5)
#undef FORWARD_EXP

#include "pinned_math_exp_regular.inc"
#include "pinned_math_expm1_zero.inc"
#include "pinned_math_fast_reference.inc"
#include "pinned_math_fast_exp_worst.inc"
#include "pinned_math_fast_exp_cases.inc"
#include "pinned_math_fast_exp_groups.inc"

}  // namespace

void RunOriginalMathExp() {
  TestAllExp();
  TestAllExp2();
  TestAllExpm1();
  TestAllExpm1SignedZero();
  TestAllFastExp();
  TestAllFastExp2();
  TestAllFastExpMinusOrZero();
}
}  // namespace HWY_NAMESPACE
}  // namespace hwy
HWY_AFTER_NAMESPACE();

#if HWY_ONCE
namespace hwy {
HWY_EXPORT(RunOriginalMathExp);
void DispatchOriginalMathExp() {
  HWY_DYNAMIC_DISPATCH(RunOriginalMathExp)();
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
  hwy::DispatchOriginalMathExp();
  return 0;
}
#endif
