// Forward the pinned CopyIf correctness groups without changing the cases.
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <type_traits>
#include <vector>

#undef HWY_TARGET_INCLUDE
#define HWY_TARGET_INCLUDE "original-algo-copy.cc"
#include "hwy/foreach_target.h"
#include "hwy/contrib/algo/copy-inl.h"
#include "hwy/tests/test_util-inl.h"

extern "C" void fairway_original_span(void*, const void*, size_t, uint32_t, uint32_t);
extern "C" size_t fairway_original_copy_if(const void*, size_t, void*, size_t, uint32_t);

HWY_BEFORE_NAMESPACE();
namespace hwy {
namespace HWY_NAMESPACE {
namespace {
#include "pinned_algo_copy_generators.inc"

#ifdef FAIRWAY_SPAN_ONLY
template <class T>
constexpr uint32_t SpanKind() {
  return sizeof(T) + (hwy::IsFloat<T>() ? 32 : std::is_signed_v<T> ? 16 : 0);
}
template <class T>
void ForwardFill(T value, size_t count, T* output) {
  fairway_original_span(output, &value, count, SpanKind<T>(), 0);
}
template <class T>
void ForwardCopy(const T* input, size_t count, T* output) {
  fairway_original_span(output, input, count, SpanKind<T>(), 1);
}
template <class T>
void ForwardReverse(T* input, size_t count) {
  fairway_original_span(input, nullptr, count, SpanKind<T>(), 2);
}

#define Fill(d, value, count, out) ForwardFill(value, count, out)
#define Copy(d, in, count, out) ForwardCopy(in, count, out)
#include "pinned_algo_fill_copy.inc"
#undef Copy
#undef Fill
#define ReverseSpan(d, inout, count) ForwardReverse(inout, count)
#include "pinned_algo_reverse_span.inc"
#undef ReverseSpan
#else
template <class T, class Predicate>
T* ForwardCopyIf(const T* input, size_t count, T* output, size_t capacity,
                 const Predicate&) {
  constexpr uint32_t kind = sizeof(T) + (std::is_signed_v<T> ? 16 : 0);
  const size_t written = fairway_original_copy_if(input, count, output, capacity, kind);
  return output + written;
}

#define CopyIf(d, a, count, b, pred) ForwardCopyIf(a, count, b, num_odd, pred)
#include "pinned_algo_copy_cases.inc"
#undef CopyIf
#include "pinned_algo_copy_group.inc"
#endif
}  // namespace

void RunOriginalCopy() {
#ifdef FAIRWAY_SPAN_ONLY
  TestAllFill();
  TestAllCopy();
  TestAllReverseSpan();
#else
  TestAllCopyIf();
#endif
}
}  // namespace HWY_NAMESPACE
}  // namespace hwy
HWY_AFTER_NAMESPACE();

#if HWY_ONCE
namespace hwy {
HWY_EXPORT(RunOriginalCopy);
void DispatchOriginalCopy() { HWY_DYNAMIC_DISPATCH(RunOriginalCopy)(); }
}
int main(int argc, char** argv) {
  if (argc != 2) return 2;
  const int64_t target = std::strcmp(argv[1], "AVX2") == 0 ? HWY_AVX2 :
      std::strcmp(argv[1], "AVX3_ZEN4") == 0 ? HWY_AVX3_ZEN4 : 0;
  if (!(target & HWY_TARGETS & hwy::SupportedTargets())) return 3;
  hwy::SetSupportedTargetsForTest(target);
  hwy::DispatchOriginalCopy();
  return 0;
}
#endif
