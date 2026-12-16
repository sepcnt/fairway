// Forward the pinned Count and CountIf correctness groups without changing the cases.
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <type_traits>
#include <vector>

#undef HWY_TARGET_INCLUDE
#define HWY_TARGET_INCLUDE "original-algo-count.cc"
#include "hwy/foreach_target.h"
#include "hwy/contrib/algo/count-inl.h"
#include "hwy/tests/test_util-inl.h"

extern "C" size_t fairway_original_count(const void*, size_t, const void*, uint32_t, uint32_t);

HWY_BEFORE_NAMESPACE();
namespace hwy {
namespace HWY_NAMESPACE {
namespace {
template <class T>
size_t ForwardCount(const T* input, size_t size, T value, uint32_t op) {
  constexpr uint32_t kind = sizeof(T) + (hwy::IsFloat<T>() ? 32 : std::is_signed_v<T> ? 16 : 0);
  return fairway_original_count(input, size, &value, kind, op);
}

#define Count(d, value, in, count) ForwardCount(in, count, value, 0)
#include "pinned_algo_count_begin.inc"
#define CountIf(d, in, count, pred) ((void)(pred), ForwardCount(in, count, ConvertScalarTo<T>(val), 1))
#include "pinned_algo_count_predicate.inc"
#undef CountIf
#define CountIf(d, in, count, pred) ((void)(pred), ForwardCount(in, count, value, 2))
#include "pinned_algo_count_overflow.inc"
#undef CountIf
#undef Count
}  // namespace

void RunOriginalCount() {
  TestAllCount();
  TestAllCountIf();
  TestAllLargeMatchingCount();
  TestAllNarrowMatchingCount();
}
}  // namespace HWY_NAMESPACE
}  // namespace hwy
HWY_AFTER_NAMESPACE();

#if HWY_ONCE
namespace hwy {
HWY_EXPORT(RunOriginalCount);
void DispatchOriginalCount() { HWY_DYNAMIC_DISPATCH(RunOriginalCount)(); }
}
int main(int argc, char** argv) {
  if (argc != 2) return 2;
  const int64_t target = std::strcmp(argv[1], "AVX2") == 0 ? HWY_AVX2 :
      std::strcmp(argv[1], "AVX3_ZEN4") == 0 ? HWY_AVX3_ZEN4 : 0;
  if (!(target & HWY_TARGETS & hwy::SupportedTargets())) return 3;
  hwy::SetSupportedTargetsForTest(target);
  hwy::DispatchOriginalCount();
  return 0;
}
#endif
