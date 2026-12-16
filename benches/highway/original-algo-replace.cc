// Forward the pinned Replace and ReplaceIf correctness group without changing the cases.
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <type_traits>
#include <vector>

#undef HWY_TARGET_INCLUDE
#define HWY_TARGET_INCLUDE "original-algo-replace.cc"
#include "hwy/foreach_target.h"
#include "hwy/contrib/algo/transform-inl.h"
#include "hwy/tests/test_util-inl.h"

extern "C" void fairway_original_replace(void*, size_t, const void*, const void*, uint32_t, bool);

HWY_BEFORE_NAMESPACE();
namespace hwy {
namespace HWY_NAMESPACE {
namespace {
#include "pinned_algo_transform_helpers.inc"
#include "pinned_algo_replace_predicate.inc"

template <class T>
void ForwardReplace(T* input, size_t len, T next, T prior, bool use_predicate) {
  constexpr uint32_t kind = sizeof(T) + (hwy::IsFloat<T>() ? 32 : std::is_signed_v<T> ? 16 : 0);
  fairway_original_replace(input, len, &next, &prior, kind, use_predicate);
}
#define Replace(d, in, count, next, prior) ForwardReplace(in, count, next, prior, false)
#define ReplaceIf(d, in, count, next, pred) ((void)(pred), ForwardReplace(in, count, next, old_t, true))
#include "pinned_algo_replace_cases.inc"
#undef ReplaceIf
#undef Replace
#include "pinned_algo_replace_groups.inc"
}  // namespace

void RunOriginalReplace() { TestAllReplace(); }
}  // namespace HWY_NAMESPACE
}  // namespace hwy
HWY_AFTER_NAMESPACE();

#if HWY_ONCE
namespace hwy {
HWY_EXPORT(RunOriginalReplace);
void DispatchOriginalReplace() { HWY_DYNAMIC_DISPATCH(RunOriginalReplace)(); }
}
int main(int argc, char** argv) {
  if (argc != 2) return 2;
  const int64_t target = std::strcmp(argv[1], "AVX2") == 0 ? HWY_AVX2 :
      std::strcmp(argv[1], "AVX3_ZEN4") == 0 ? HWY_AVX3_ZEN4 : 0;
  if (!(target & HWY_TARGETS & hwy::SupportedTargets())) return 3;
  hwy::SetSupportedTargetsForTest(target);
  hwy::DispatchOriginalReplace();
  return 0;
}
#endif
