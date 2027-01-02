// Test adapter only: initially include the pinned header with its native
// static entrypoints renamed. Then bind the public spelling to Fairway.
// This header follows Highway's target-toggle convention; no test source,
// fixtures, assertions, gates or call arguments are altered.
#if defined(FAIRWAY_ORIGINAL_ARGSORT_BRIDGE_TOGGLE) == defined(HWY_TARGET_TOGGLE)
#ifdef FAIRWAY_ORIGINAL_ARGSORT_BRIDGE_TOGGLE
#undef FAIRWAY_ORIGINAL_ARGSORT_BRIDGE_TOGGLE
#else
#define FAIRWAY_ORIGINAL_ARGSORT_BRIDGE_TOGGLE
#endif

#define VQArgSortStatic OriginalVQArgSortStatic
#define VQStableArgSortStatic OriginalVQStableArgSortStatic
#define VQArgPartialSortStatic OriginalVQArgPartialSortStatic
#define VQStableArgPartialSortStatic OriginalVQStableArgPartialSortStatic
#define VQArgSelectStatic OriginalVQArgSelectStatic
#define VQStableArgSelectStatic OriginalVQStableArgSelectStatic
#include_next "hwy/contrib/sort/vqargsort-inl.h"
#undef VQArgSortStatic
#undef VQStableArgSortStatic
#undef VQArgPartialSortStatic
#undef VQStableArgPartialSortStatic
#undef VQArgSelectStatic
#undef VQStableArgSelectStatic

#include <utility>

HWY_BEFORE_NAMESPACE();
namespace hwy {
namespace HWY_NAMESPACE {
#define FORWARD_STATIC(NAME)                                              \
  template <class... Ts>                                                  \
  inline void NAME##Static(Ts&&... args) {                                \
    ::hwy::NAME(std::forward<Ts>(args)...);                                \
  }
FORWARD_STATIC(VQArgSort)
FORWARD_STATIC(VQStableArgSort)
FORWARD_STATIC(VQArgPartialSort)
FORWARD_STATIC(VQStableArgPartialSort)
FORWARD_STATIC(VQArgSelect)
FORWARD_STATIC(VQStableArgSelect)
#undef FORWARD_STATIC
}  // namespace HWY_NAMESPACE
}  // namespace hwy
HWY_AFTER_NAMESPACE();

#endif
