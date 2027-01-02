// The original divisors, shapes and assertions stay in pinned_intdiv_cases.
#include <cstring>
#include <limits>
#include <memory>
#include <type_traits>
#include <vector>

#include "hwy/aligned_allocator.h"
#include "hwy/base.h"
#undef HWY_TARGET_INCLUDE
#define HWY_TARGET_INCLUDE "original-intdiv.cc"
#include "hwy/foreach_target.h"
#include "hwy/highway.h"
#include "hwy/tests/test_util-inl.h"

extern "C" void* fairway_intdiv_create(const void*, void*, uint32_t, int*);
extern "C" void fairway_intdiv_drop(void*);
extern "C" void fairway_intdiv_apply(const void*, void*, size_t, bool);
extern "C" uint64_t fairway_intdiv_div128(uint64_t, uint64_t);

HWY_BEFORE_NAMESPACE();
namespace hwy {
namespace HWY_NAMESPACE {
namespace {
template <typename T>
struct Params {
  T divisor;
  bool is_pow2;
  int pow2_shift;
  std::unique_ptr<void, decltype(&fairway_intdiv_drop)> plan;
};

template <typename T>
Params<T> ComputeDivisorParams(T divisor) {
  constexpr uint32_t kind = (std::is_signed<T>::value ? 8 : 0) + sizeof(T);
  T actual_divisor{};
  int shift = -1;
  auto* plan = fairway_intdiv_create(&divisor, &actual_divisor, kind, &shift);
  return {actual_divisor, shift >= 0, shift < 0 ? 0 : shift,
          {plan, &fairway_intdiv_drop}};
}

template <class D, class V>
V Apply(D d, V v, const Params<TFromD<D>>& p, bool floor) {
  HWY_ALIGN TFromD<D> lanes[MaxLanes(d)];
  Store(v, d, lanes);
  fairway_intdiv_apply(p.plan.get(), lanes, Lanes(d), floor);
  return Load(d, lanes);
}

template <class D, class V>
V IntDiv(D d, V v, const Params<TFromD<D>>& p) {
  return Apply(d, v, p, false);
}

template <class D, class V>
V IntDivFloor(D d, V v, const Params<TFromD<D>>& p) {
  return Apply(d, v, p, true);
}

template <class D, class V>
V DivideByScalar(D d, V v, TFromD<D> divisor) {
  return IntDiv(d, v, ComputeDivisorParams(divisor));
}

template <class D, class V>
V FloorDivideByScalar(D d, V v, TFromD<D> divisor) {
  return IntDivFloor(d, v, ComputeDivisorParams(divisor));
}

template <class T>
void DivideArrayByScalar(T* xs, size_t count, T divisor) {
  const auto p = ComputeDivisorParams(divisor);
  fairway_intdiv_apply(p.plan.get(), xs, count, false);
}

template <class T>
void FloorDivideArrayByScalar(T* xs, size_t count, T divisor) {
  const auto p = ComputeDivisorParams(divisor);
  fairway_intdiv_apply(p.plan.get(), xs, count, true);
}

namespace detail {
#include "pinned_intdiv_helper.inc"
#if HWY_HAVE_DIV128
uint64_t Div128HighBy(uint64_t high, uint64_t divisor) {
  return fairway_intdiv_div128(high, divisor);
}
#endif
}  // namespace detail

#include "pinned_intdiv_cases.inc"
}  // namespace

void RunOriginalIntDiv() {
  TestAllBasicDivision();
  TestAllPowerOf2Division();
  TestAllSignedDivision();
  TestAllFloorDivision();
  TestAllEdgeCases();
  TestAllRandomDivision();
  TestAllLargeDivisors();
  TestAllConvenienceAPI();
  TestAllArrayOperations();
  TestAllDiv128HighBy();
}
}  // namespace HWY_NAMESPACE
}  // namespace hwy
HWY_AFTER_NAMESPACE();

#if HWY_ONCE
namespace hwy {
HWY_EXPORT(RunOriginalIntDiv);
void DispatchOriginalIntDiv() { HWY_DYNAMIC_DISPATCH(RunOriginalIntDiv)(); }
}  // namespace hwy

int main(int argc, char** argv) {
  if (argc != 2) return 2;
  const int64_t target = std::strcmp(argv[1], "AVX2") == 0 ? HWY_AVX2 :
      std::strcmp(argv[1], "AVX3_ZEN4") == 0 ? HWY_AVX3_ZEN4 :
      std::strcmp(argv[1], "NEON") == 0 ? HWY_NEON :
      std::strcmp(argv[1], "SVE2") == 0 ? HWY_SVE2 :
      std::strcmp(argv[1], "WASM") == 0 ? HWY_WASM : 0;
  if (!(target & HWY_TARGETS & hwy::SupportedTargets())) return 3;
  hwy::SetSupportedTargetsForTest(target);
  hwy::DispatchOriginalIntDiv();
  return 0;
}
#endif
