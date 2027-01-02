// Forward the pinned Generate and Foreach correctness groups without changing the cases.
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <type_traits>
#include <vector>

#undef HWY_TARGET_INCLUDE
#define HWY_TARGET_INCLUDE "original-algo-rows.cc"
#include "hwy/foreach_target.h"
#include "hwy/contrib/algo/transform-inl.h"
#include "hwy/tests/test_util-inl.h"

extern "C" void fairway_original_generate(void*, size_t, uint32_t);
extern "C" void fairway_original_foreach(const void*, size_t, uint32_t, void*);

HWY_BEFORE_NAMESPACE();
namespace hwy {
namespace HWY_NAMESPACE {
namespace {
#include "pinned_algo_transform_helpers.inc"

template <class T>
constexpr uint32_t RowKind() {
  return sizeof(T) + (hwy::IsFloat<T>() ? 32 : std::is_signed_v<T> ? 16 : 0);
}

template <class T>
void ForwardGenerate(T* out, size_t count) {
  fairway_original_generate(out, count, RowKind<T>());
}

template <class T>
T ForwardForeach(const T* input, size_t count, T minimum) {
  fairway_original_foreach(input, count, RowKind<T>(), &minimum);
  return minimum;
}

#define Generate(d, out, count, func) ((void)(func), ForwardGenerate(out, count))
#define Foreach(d, in, count, no, func) ((void)(func), vmax = Set(d, ForwardForeach(in, count, GetLane(no))))
#include "pinned_algo_rows_cases.inc"
#undef Foreach
#undef Generate
#include "pinned_algo_rows_groups.inc"
}  // namespace

void RunOriginalRows() {
  TestAllGenerate();
  TestAllForeach();
}
}  // namespace HWY_NAMESPACE
}  // namespace hwy
HWY_AFTER_NAMESPACE();

#if HWY_ONCE
namespace hwy {
HWY_EXPORT(RunOriginalRows);
void DispatchOriginalRows() { HWY_DYNAMIC_DISPATCH(RunOriginalRows)(); }
}
int main(int argc, char** argv) {
  if (argc != 2) return 2;
  const int64_t target = std::strcmp(argv[1], "AVX2") == 0 ? HWY_AVX2 :
      std::strcmp(argv[1], "AVX3_ZEN4") == 0 ? HWY_AVX3_ZEN4 : 0;
  if (!(target & HWY_TARGETS & hwy::SupportedTargets())) return 3;
  hwy::SetSupportedTargetsForTest(target);
  hwy::DispatchOriginalRows();
  return 0;
}
#endif
