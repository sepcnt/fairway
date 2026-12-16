// Keep the original descriptor shapes, generators and assertions.
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <type_traits>

#undef HWY_TARGET_INCLUDE
#define HWY_TARGET_INCLUDE "original-dot.cc"
#include "hwy/foreach_target.h"
#include "hwy/highway.h"
#include "hwy/tests/test_util-inl.h"

extern "C" double fairway_original_dot(const void*, const void*, size_t,
                                       uint32_t);

HWY_BEFORE_NAMESPACE();
namespace hwy {
namespace HWY_NAMESPACE {
namespace {
struct Dot {
  enum {
    kAtLeastOneVector = 1,
    kMultipleOfVector = 2,
    kPaddedToVector = 4,
  };

  template <int kAssumptions, class D, typename T, typename U>
  static double Compute(D, const T* a, const U* b, size_t count) {
    // The Rust slice boundary gives the exact logical extent, even for
    // caller-provided padding. Descriptor width still determines all the
    // sizes, offsets, and assumption combinations in the original suite.
    constexpr uint32_t kind =
        std::is_same<T, float>::value ? (std::is_same<U, float>::value ? 0 : 5) :
        std::is_same<T, double>::value ? 1 :
        std::is_same<T, float16_t>::value ? 2 :
        std::is_same<T, bfloat16_t>::value ? 3 : 4;
    static_assert(sizeof(float16_t) == 2 && sizeof(bfloat16_t) == 2);
    return fairway_original_dot(a, b, count, kind);
  }
};
#include "pinned_dot_cases.inc"
}  // namespace

void RunOriginalDot() {
  TestAllDot();
  TestAllDotF32BF16();
  TestAllDotBF16();
  TestAllDotI16();
}
}  // namespace HWY_NAMESPACE
}  // namespace hwy
HWY_AFTER_NAMESPACE();

#if HWY_ONCE
namespace hwy {
HWY_EXPORT(RunOriginalDot);
void DispatchOriginalDot() { HWY_DYNAMIC_DISPATCH(RunOriginalDot)(); }
}  // namespace hwy

int main(int argc, char** argv) {
  if (argc != 2) return 2;
  const int64_t target = std::strcmp(argv[1], "AVX2") == 0 ? HWY_AVX2 :
      std::strcmp(argv[1], "AVX3_ZEN4") == 0 ? HWY_AVX3_ZEN4 :
      std::strcmp(argv[1], "NEON") == 0 ? HWY_NEON :
      std::strcmp(argv[1], "SVE2") == 0 ? HWY_SVE2 :
      std::strcmp(argv[1], "NEON_BF16") == 0 ? HWY_NEON_BF16 :
      std::strcmp(argv[1], "WASM") == 0 ? HWY_WASM :
      std::strcmp(argv[1], "SCALAR") == 0 ? HWY_SCALAR : 0;
  if (!(target & HWY_TARGETS & hwy::SupportedTargets())) return 3;
  hwy::SetSupportedTargetsForTest(target);
  hwy::DispatchOriginalDot();
  return 0;
}
#endif
