// Forward the pinned Transform correctness groups without changing the cases.
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <type_traits>
#include <vector>

#undef HWY_TARGET_INCLUDE
#define HWY_TARGET_INCLUDE "original-algo-transform.cc"
#include "hwy/foreach_target.h"
#include "hwy/contrib/algo/transform-inl.h"
#include "hwy/tests/test_util-inl.h"

extern "C" void fairway_original_transform(void*, size_t, const void*, const void*, const void*, uint32_t, uint32_t);

HWY_BEFORE_NAMESPACE();
namespace hwy {
namespace HWY_NAMESPACE {
namespace {
#include "pinned_algo_transform_helpers.inc"

template <class T>
void ForwardTransform(T* output, size_t len, const T* a, const T* b, uint32_t op) {
  const T alpha = ConvertScalarTo<T>(kAlpha);
  fairway_original_transform(output, len, a, b, &alpha, sizeof(T), op);
}

#define Transform(d, out, count, func) ((void)(func), ForwardTransform<T>(out, count, nullptr, nullptr, 0))
#define Transform1(d, out, count, a, func) ((void)(func), ForwardTransform<T>(out, count, a, nullptr, 1))
#define Transform2(d, out, count, a, b, func) ((void)(func), ForwardTransform<T>(out, count, a, b, 2))
#include "pinned_algo_transform_cases.inc"
#undef Transform2
#undef Transform1
#undef Transform
#include "pinned_algo_transform_groups.inc"
}  // namespace

void RunOriginalTransform() {
  TestAllTransform();
  TestAllTransform1();
  TestAllTransform2();
}
}  // namespace HWY_NAMESPACE
}  // namespace hwy
HWY_AFTER_NAMESPACE();

#if HWY_ONCE
namespace hwy {
HWY_EXPORT(RunOriginalTransform);
void DispatchOriginalTransform() { HWY_DYNAMIC_DISPATCH(RunOriginalTransform)(); }
}
int main(int argc, char** argv) {
  if (argc != 2) return 2;
  const int64_t target = std::strcmp(argv[1], "AVX2") == 0 ? HWY_AVX2 :
      std::strcmp(argv[1], "AVX3_ZEN4") == 0 ? HWY_AVX3_ZEN4 : 0;
  if (!(target & HWY_TARGETS & hwy::SupportedTargets())) return 3;
  hwy::SetSupportedTargetsForTest(target);
  hwy::DispatchOriginalTransform();
  return 0;
}
#endif
