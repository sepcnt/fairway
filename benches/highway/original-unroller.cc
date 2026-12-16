// Forward only operation calls. Inputs, assertions and target gates are pinned.
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <type_traits>
#include <cmath>
#include <vector>

#undef HWY_TARGET_INCLUDE
#define HWY_TARGET_INCLUDE "original-unroller.cc"
#include "hwy/foreach_target.h"
#include "hwy/highway.h"
#include "hwy/contrib/unroller/unroller-inl.h"
#include "hwy/tests/test_util-inl.h"

extern "C" ptrdiff_t fairway_unroller_find_f16(const void*, size_t, uint16_t);
extern "C" ptrdiff_t fairway_unroller_find_f32(const float*, size_t, float);
extern "C" ptrdiff_t fairway_unroller_find_f64(const double*, size_t, double);

extern "C" void fairway_unroller_dot_f32(uint32_t, const float*, const float*, float*, size_t);
extern "C" void fairway_unroller_dot_f64(uint32_t, const double*, const double*, double*, size_t);
extern "C" void fairway_unroller_f32_i32(const float*, int32_t*, size_t);
extern "C" void fairway_unroller_i32_f32(const int32_t*, float*, size_t);
extern "C" void fairway_unroller_f64_i32(const double*, int32_t*, size_t);
extern "C" void fairway_unroller_i32_f64(const int32_t*, double*, size_t);

HWY_BEFORE_NAMESPACE();
namespace hwy {
namespace HWY_NAMESPACE {
namespace {
template <typename T>
struct FindUnit;

template <typename T>
void Unroller(FindUnit<T>& unit, const T* input, MakeSigned<T>* index,
              ptrdiff_t num) {
  ptrdiff_t found;
  if constexpr (std::is_same_v<T, float>) {
    found = fairway_unroller_find_f32(input, static_cast<size_t>(num),
                                      unit.to_find);
  } else if constexpr (std::is_same_v<T, double>) {
    found = fairway_unroller_find_f64(input, static_cast<size_t>(num),
                                      unit.to_find);
  } else {
    uint16_t needle;
    memcpy(&needle, &unit.to_find, sizeof(needle));
    found = fairway_unroller_find_f16(input, static_cast<size_t>(num), needle);
  }
  *index = static_cast<MakeSigned<T>>(found);
}
template <typename T> struct MultiplyUnit;
template <typename T> struct AccumulateUnit;
template <typename T> struct DotUnit;
template <typename T> struct MinUnit;
template <typename From, typename To> struct ConvertUnit;

template <typename T>
using EnableNativeFloat = std::enable_if_t<
    std::is_same_v<T, float> || std::is_same_v<T, double>, int>;

template <typename T>
void ForwardDot(uint32_t op, const T* a, const T* b, T* out, ptrdiff_t n) {
  if constexpr (std::is_same_v<T, float>) {
    fairway_unroller_dot_f32(op, a, b, out, static_cast<size_t>(n));
  } else {
    fairway_unroller_dot_f64(op, a, b, out, static_cast<size_t>(n));
  }
}

template <typename T, EnableNativeFloat<T> = 0>
void Unroller(MultiplyUnit<T>&, T* a, T* b, T* out, ptrdiff_t n) {
  ForwardDot<T>(0, a, b, out, n);
}

template <typename T, EnableNativeFloat<T> = 0>
void Unroller(AccumulateUnit<T>&, const T* a, T* out, ptrdiff_t n) {
  ForwardDot<T>(1, a, nullptr, out, n);
}

template <typename T, EnableNativeFloat<T> = 0>
void Unroller(DotUnit<T>&, T* a, T* b, T* out, ptrdiff_t n) {
  ForwardDot<T>(2, a, b, out, n);
}

template <typename T, EnableNativeFloat<T> = 0>
void Unroller(MinUnit<T>&, const T* a, T* out, ptrdiff_t n) {
  ForwardDot<T>(3, a, nullptr, out, n);
}

template <typename From, typename To>
void Unroller(ConvertUnit<From, To>&, const From* input, To* out, ptrdiff_t n) {
  const size_t count = static_cast<size_t>(n);
  if constexpr (std::is_same_v<From, float>) {
    fairway_unroller_f32_i32(input, out, count);
  } else if constexpr (std::is_same_v<From, double>) {
    fairway_unroller_f64_i32(input, out, count);
  } else if constexpr (std::is_same_v<To, float>) {
    fairway_unroller_i32_f32(input, out, count);
  } else {
    fairway_unroller_i32_f64(input, out, count);
  }
}

#include "pinned_unroller_cases.inc"
}  // namespace

void RunOriginalUnrollerFind() { TestAllFind(); }
void RunOriginalUnrollerDotConvert() { TestAllDot(); TestAllConvert(); }

}  // namespace HWY_NAMESPACE
}  // namespace hwy
HWY_AFTER_NAMESPACE();

#if HWY_ONCE
namespace hwy {
HWY_EXPORT(RunOriginalUnrollerFind);
HWY_EXPORT(RunOriginalUnrollerDotConvert);
void DispatchOriginalUnroller(bool find) {
  if (find) {
    HWY_DYNAMIC_DISPATCH(RunOriginalUnrollerFind)();
  } else {
    HWY_DYNAMIC_DISPATCH(RunOriginalUnrollerDotConvert)();
  }
}
}  // namespace hwy

int main(int argc, char** argv) {
  if (argc != 3) return 2;
  const bool find = std::strcmp(argv[2], "find") == 0;
  if (!find && std::strcmp(argv[2], "dot-convert") != 0) return 2;
  const int64_t target = std::strcmp(argv[1], "AVX2") == 0 ? HWY_AVX2 :
      std::strcmp(argv[1], "AVX3_ZEN4") == 0 ? HWY_AVX3_ZEN4 :
      std::strcmp(argv[1], "NEON") == 0 ? HWY_NEON :
      std::strcmp(argv[1], "SVE2") == 0 ? HWY_SVE2 :
      std::strcmp(argv[1], "NEON_BF16") == 0 ? HWY_NEON_BF16 :
      std::strcmp(argv[1], "WASM") == 0 ? HWY_WASM :
      std::strcmp(argv[1], "SCALAR") == 0 ? HWY_SCALAR : 0;
  if (!(target & HWY_TARGETS & hwy::SupportedTargets())) return 3;
  hwy::SetSupportedTargetsForTest(target);
  hwy::DispatchOriginalUnroller(find);
  return 0;
}
#endif
