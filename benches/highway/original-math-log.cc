// Pinned log-family accuracy tests; the prototypes substitute the kernel only.
#include <cfloat>
#include <cmath>
#include <cstring>
#include "hwy/base.h"
#ifndef HWY_DISABLED_TARGETS
#define HWY_DISABLED_TARGETS HWY_SVE
#endif

#undef HWY_TARGET_INCLUDE
#define HWY_TARGET_INCLUDE "original-math-log.cc"
#include "hwy/foreach_target.h"
#include "hwy/highway.h"
#include "hwy/contrib/math/math_test-inl.h"

extern "C" {
void fairway_math_log_packet_f32(unsigned, const float*, float*, size_t);
void fairway_math_log_packet_f64(unsigned, const double*, double*, size_t);
}

HWY_BEFORE_NAMESPACE();
namespace hwy {
namespace HWY_NAMESPACE {
namespace {

#define FORWARD_LOG(FUNC, OP)                                                  \
  template <class D, class V = Vec<D>>                                                  \
  HWY_NOINLINE V FUNC(D d, VecArg<V> v) {                                       \
    HWY_ALIGN TFromD<D> input[MaxLanes(d)], output[MaxLanes(d)];                  \
    Store(v, d, input);                                                        \
    if constexpr (sizeof(TFromD<D>) == 4)                                      \
      fairway_math_log_packet_f32(OP, input, output, Lanes(d));                        \
    else                                                                       \
      fairway_math_log_packet_f64(OP, input, output, Lanes(d));                        \
    return Load(d, output);                                                     \
  }
FORWARD_LOG(CallLog, 0)
FORWARD_LOG(CallLog2, 1)
FORWARD_LOG(CallLog10, 2)
FORWARD_LOG(CallLog1p, 3)
FORWARD_LOG(CallFastLog, 4)
FORWARD_LOG(CallFastLog2, 5)
FORWARD_LOG(CallFastLog10, 6)
FORWARD_LOG(CallFastLog1p, 7)
FORWARD_LOG(CallFastLogPositiveNormal, 8)
FORWARD_LOG(CallFastLog2PositiveNormal, 9)
FORWARD_LOG(CallFastLog10PositiveNormal, 10)
FORWARD_LOG(CallFastLog1pPositiveNormal, 11)
#undef FORWARD_LOG

#include "pinned_math_log_regular.inc"
#include "pinned_math_fast_reference.inc"
#include "pinned_math_fast_log_worst.inc"
#include "pinned_math_fast_log_ln.inc"
#include "pinned_math_fast_log_rest.inc"
#include "pinned_math_fast_log_groups.inc"

}  // namespace

void RunOriginalMathLog() {
  TestAllLog();
  TestAllLog2();
  TestAllLog10();
  TestAllLog1p();
  TestAllFastLog();
  TestAllFastLog2();
  TestAllFastLog10();
  TestAllFastLog1p();
}
}  // namespace HWY_NAMESPACE
}  // namespace hwy
HWY_AFTER_NAMESPACE();

#if HWY_ONCE
#include "original-target.h"

namespace hwy {
HWY_EXPORT(RunOriginalMathLog);
void DispatchOriginalMathLog() {
  HWY_DYNAMIC_DISPATCH(RunOriginalMathLog)();
}
}  // namespace hwy
int main(int argc, char** argv) {
  if (argc != 2) return 2;
  if (!fairway_test::SelectTarget(argv[1])) return 3;
  hwy::DispatchOriginalMathLog();
  return 0;
}
#endif
