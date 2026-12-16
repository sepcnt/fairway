// Forward the pinned IsSorted correctness groups without changing the cases.
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <type_traits>
#include <vector>

#undef HWY_TARGET_INCLUDE
#define HWY_TARGET_INCLUDE "original-algo-is-sorted.cc"
#include "hwy/foreach_target.h"
#include "hwy/contrib/algo/is_sorted-inl.h"
#include "hwy/tests/test_util-inl.h"

extern "C" bool fairway_original_is_sorted(const void*, size_t, uint32_t, bool);

HWY_BEFORE_NAMESPACE();
namespace hwy {
namespace HWY_NAMESPACE {
namespace {
template <class T>
bool ForwardSorted(const T* input, size_t count, bool descending) {
  constexpr uint32_t kind = sizeof(T) + (hwy::IsFloat<T>() ? 32 : std::is_signed_v<T> ? 16 : 0);
  return fairway_original_is_sorted(input, count, kind, descending);
}

#define FW_ASC(d, in, count) ForwardSorted(in, count, false)
#define FW_DESC(d, in, count, comp) ((void)(comp), ForwardSorted(in, count, true))
#define FW_PICK_SORTED(d, in, count, fourth, pick, ...) pick
#define IsSorted(...) FW_PICK_SORTED(__VA_ARGS__, FW_DESC, FW_ASC, unused)(__VA_ARGS__)
#include "pinned_algo_is_sorted.inc"
#undef IsSorted
#undef FW_PICK_SORTED
#undef FW_DESC
#undef FW_ASC
}  // namespace

#ifdef FAIRWAY_SORTED_COMPARATOR_TU
void RunOriginalSortedComparator() {
  TestAllIsSortedComp();
}
#else
void RunOriginalSortedComparator();
void RunOriginalSorted() {
  TestAllIsSorted();
  RunOriginalSortedComparator();
}
#endif
}  // namespace HWY_NAMESPACE
}  // namespace hwy
HWY_AFTER_NAMESPACE();

#if HWY_ONCE && !defined(FAIRWAY_SORTED_COMPARATOR_TU)
namespace hwy {
HWY_EXPORT(RunOriginalSorted);
void DispatchOriginalSorted() { HWY_DYNAMIC_DISPATCH(RunOriginalSorted)(); }
}
int main(int argc, char** argv) {
  if (argc != 2) return 2;
  const int64_t target = std::strcmp(argv[1], "AVX2") == 0 ? HWY_AVX2 :
      std::strcmp(argv[1], "AVX3_ZEN4") == 0 ? HWY_AVX3_ZEN4 : 0;
  if (!(target & HWY_TARGETS & hwy::SupportedTargets())) return 3;
  hwy::SetSupportedTargetsForTest(target);
  hwy::DispatchOriginalSorted();
  return 0;
}
#endif
