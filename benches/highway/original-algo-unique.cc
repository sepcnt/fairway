// Forward only the pinned Unique correctness group, including its original
// count/misalignment sweep and boundary assertions.
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <type_traits>
#include <vector>

#undef HWY_TARGET_INCLUDE
#define HWY_TARGET_INCLUDE "original-algo-unique.cc"
#include "hwy/foreach_target.h"
#include "hwy/contrib/algo/find-inl.h"
#include "hwy/tests/test_util-inl.h"

extern "C" size_t fairway_original_find(const void*, size_t, const void*, uint32_t, uint32_t, uint32_t);
extern "C" size_t fairway_original_unique(void*, size_t, uint32_t);

HWY_BEFORE_NAMESPACE();
namespace hwy {
namespace HWY_NAMESPACE {
namespace {
#include "pinned_algo_unique_count.inc"

#ifdef FAIRWAY_FIND_ONLY
#include "pinned_algo_find_generator.inc"

template <class T>
constexpr uint32_t LaneKind() {
  return sizeof(T) + (hwy::IsFloat<T>() ? 32 : std::is_signed_v<T> ? 16 : 0);
}

template <class T>
size_t ForwardFind(const T* input, size_t count, T value, uint32_t op, uint32_t relation = 0) {
  return fairway_original_find(input, count, &value, LaneKind<T>(), op, relation);
}

template <class T>
bool ForwardEqualSpan(const T* input, const T* other, size_t count) {
  return fairway_original_find(input, count, other, LaneKind<T>(), 7, 0) != 0;
}

#define Find(d, value, in, count) ForwardFind(in, count, value, 0)
#define FindLast(d, value, in, count) ForwardFind(in, count, value, 1)
#define FW_FIND_greater(in, count, op) ForwardFind(in, count, ConvertScalarTo<T>(val), op, 0)
#define FW_FIND_always(in, count, op) ForwardFind(in, count, ConvertScalarTo<T>(0), op, 1)
#define FW_FIND_never(in, count, op) ForwardFind(in, count, ConvertScalarTo<T>(0), op, 2)
#define FW_QUANT_greater(in, count, op) FW_FIND_greater(in, count, op)
#define FW_QUANT_always(in, count, op) ForwardFind(in, count, LowestValue<T>(), op, 3)
#define FW_QUANT_never(in, count, op) ForwardFind(in, count, LowestValue<T>(), op, 4)
#define FindIf(d, in, count, pred) ((void)(pred), FW_FIND_##pred(in, count, 2))
#define FindLastIf(d, in, count, pred) ((void)(pred), FW_FIND_##pred(in, count, 3))
#define AnyOf(d, in, count, pred) ((void)(pred), FW_QUANT_##pred(in, count, 4) != 0)
#define AllOf(d, in, count, pred) ((void)(pred), FW_QUANT_##pred(in, count, 5) != 0)
#define NoneOf(d, in, count, pred) ((void)(pred), FW_QUANT_##pred(in, count, 6) != 0)
#include "pinned_algo_find_predicate.inc"
#undef NoneOf
#undef AllOf
#undef AnyOf
#undef FindLastIf
#undef FindIf
#undef FW_QUANT_never
#undef FW_QUANT_always
#undef FW_QUANT_greater
#undef FW_FIND_never
#undef FW_FIND_always
#undef FW_FIND_greater
#undef FindLast
#undef Find
#define EqualSpan(d, a, b, count) ForwardEqualSpan(a, b, count)
#include "pinned_algo_equal_span.inc"
#undef EqualSpan
#else
template <class D, class T>
size_t ForwardUnique(D, T* input, size_t count) {
  constexpr uint32_t kind = sizeof(T) + (std::is_signed_v<T> ? 16 : 0);
  return fairway_original_unique(input, count, kind);
}

#define Unique ForwardUnique
#include "pinned_algo_unique_cases.inc"
#undef Unique
#include "pinned_algo_unique_group.inc"
#endif
}  // namespace

void RunOriginalUnique() {
#ifdef FAIRWAY_FIND_ONLY
  TestAllFind();
  TestAllFindIf();
  TestAllAnyAllNone();
  TestAllEqualSpan();
#else
  TestAllUnique();
#endif
}
}  // namespace HWY_NAMESPACE
}  // namespace hwy
HWY_AFTER_NAMESPACE();

#if HWY_ONCE
namespace hwy {
HWY_EXPORT(RunOriginalUnique);
void DispatchOriginalUnique() { HWY_DYNAMIC_DISPATCH(RunOriginalUnique)(); }
}
int main(int argc, char** argv) {
  if (argc != 2) return 2;
  const int64_t target = std::strcmp(argv[1], "AVX2") == 0 ? HWY_AVX2 :
      std::strcmp(argv[1], "AVX3_SPR") == 0 ? HWY_AVX3_SPR :
      std::strcmp(argv[1], "AVX3_ZEN4") == 0 ? HWY_AVX3_ZEN4 :
      std::strcmp(argv[1], "NEON") == 0 ? HWY_NEON : 0;
  if (!(target & HWY_TARGETS & hwy::SupportedTargets())) return 3;
  hwy::SetSupportedTargetsForTest(target);
  hwy::DispatchOriginalUnique();
  return 0;
}
#endif
