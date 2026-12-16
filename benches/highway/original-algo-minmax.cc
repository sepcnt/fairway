// Forward the pinned MinMax correctness groups without changing the cases.
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <type_traits>
#include <vector>
#include <utility>

#undef HWY_TARGET_INCLUDE
#define HWY_TARGET_INCLUDE "original-algo-minmax.cc"
#include "hwy/foreach_target.h"
#include "hwy/contrib/algo/minmax-inl.h"
#include "hwy/tests/test_util-inl.h"

extern "C" void fairway_original_extrema(const void*, size_t, uint32_t, uint32_t, void*);

HWY_BEFORE_NAMESPACE();
namespace hwy {
namespace HWY_NAMESPACE {
namespace {
template <class T, class U>
std::pair<U, U> ForwardExtrema(const T* input, size_t count, uint32_t op) {
  constexpr uint32_t kind = sizeof(T) + (hwy::IsFloat<T>() ? 32 : std::is_signed_v<T> ? 16 : 0);
  U result[2]{};
  fairway_original_extrema(input, count, kind, op, result);
  return {result[0], result[1]};
}

#define MinValue(d, in, count) (ForwardExtrema<T, T>(in, count, 0).first)
#define MaxValue(d, in, count) (ForwardExtrema<T, T>(in, count, 1).second)
#define MinMaxValue(d, in, count) (ForwardExtrema<T, T>(in, count, 2))
#define IndexOfMin(d, in, count) (ForwardExtrema<T, size_t>(in, count, 3).first)
#define IndexOfMax(d, in, count) (ForwardExtrema<T, size_t>(in, count, 4).second)
#define IndexOfMinMax(d, in, count) (ForwardExtrema<T, size_t>(in, count, 5))
#include "pinned_algo_minmax.inc"
#undef IndexOfMinMax
#undef IndexOfMax
#undef IndexOfMin
#undef MinMaxValue
#undef MaxValue
#undef MinValue
}  // namespace

#ifdef FAIRWAY_EXTREMA_INDEX_TU
void RunOriginalIndexExtrema() {
  TestAllIndexOfMin();
  TestAllIndexOfMax();
  TestAllIndexOfExtremeInLongSpan();
}
#else
void RunOriginalIndexExtrema();
void RunOriginalExtrema() {
  RunOriginalIndexExtrema();
  TestAllMinValue();
  TestAllMaxValue();
  TestAllMinMaxValue();
  TestAllIndexOfMinMax();
}
#endif
}  // namespace HWY_NAMESPACE
}  // namespace hwy
HWY_AFTER_NAMESPACE();

#if HWY_ONCE && !defined(FAIRWAY_EXTREMA_INDEX_TU)
namespace hwy {
HWY_EXPORT(RunOriginalExtrema);
void DispatchOriginalExtrema() { HWY_DYNAMIC_DISPATCH(RunOriginalExtrema)(); }
}
int main(int argc, char** argv) {
  if (argc != 2) return 2;
  const int64_t target = std::strcmp(argv[1], "AVX2") == 0 ? HWY_AVX2 :
      std::strcmp(argv[1], "AVX3_ZEN4") == 0 ? HWY_AVX3_ZEN4 : 0;
  if (!(target & HWY_TARGETS & hwy::SupportedTargets())) return 3;
  hwy::SetSupportedTargetsForTest(target);
  hwy::DispatchOriginalExtrema();
  return 0;
}
#endif
