// Pinned hyperbolic-family accuracy tests; the prototypes substitute the kernel only.
#include <cfloat>
#include <cmath>
#include <cstring>
#include "hwy/base.h"
#ifndef HWY_DISABLED_TARGETS
#define HWY_DISABLED_TARGETS HWY_SVE
#endif

#undef HWY_TARGET_INCLUDE
#define HWY_TARGET_INCLUDE "original-math-hyper.cc"
#include "hwy/foreach_target.h"
#include "hwy/highway.h"
#include "hwy/contrib/math/math_test-inl.h"

extern "C" {
void fairway_math_hyper_packet_f32(unsigned, const float*, float*, size_t);
void fairway_math_hyper_packet_f64(unsigned, const double*, double*, size_t);
}

HWY_BEFORE_NAMESPACE();
namespace hwy {
namespace HWY_NAMESPACE {
namespace {

#define FORWARD_HYPER(FUNC, OP)                                                  \
  template <class D, class V = Vec<D>>                                                  \
  HWY_NOINLINE V FUNC(D d, VecArg<V> v) {                                       \
    HWY_ALIGN TFromD<D> input[MaxLanes(d)], output[MaxLanes(d)];                  \
    Store(v, d, input);                                                        \
    if constexpr (sizeof(TFromD<D>) == 4)                                      \
      fairway_math_hyper_packet_f32(OP, input, output, Lanes(d));                        \
    else                                                                       \
      fairway_math_hyper_packet_f64(OP, input, output, Lanes(d));                        \
    return Load(d, output);                                                     \
  }
FORWARD_HYPER(CallAcosh, 0)
FORWARD_HYPER(CallAsinh, 1)
FORWARD_HYPER(CallAtanh, 2)
FORWARD_HYPER(CallSinh, 3)
FORWARD_HYPER(CallCosh, 4)
FORWARD_HYPER(CallTanh, 5)
FORWARD_HYPER(CallFastTanh, 6)
#undef FORWARD_HYPER

#include "pinned_math_hyper_cases.inc"

}  // namespace

void RunOriginalMathHyper() {
  TestAllAcosh();
  TestAllAsinh();
  TestAllAtanh();
  TestAllSinh();
  TestAllCosh();
  TestAllTanh();
  TestAllFastTanh();
}
}  // namespace HWY_NAMESPACE
}  // namespace hwy
HWY_AFTER_NAMESPACE();

#if HWY_ONCE
namespace hwy {
HWY_EXPORT(RunOriginalMathHyper);
void DispatchOriginalMathHyper() {
  HWY_DYNAMIC_DISPATCH(RunOriginalMathHyper)();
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
  hwy::DispatchOriginalMathHyper();
  return 0;
}
#endif
