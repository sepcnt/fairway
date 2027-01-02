// Match the Rust shim's packet width to the selected Highway target.
#ifndef FAIRWAY_MATH_NATIVE_H_
#define FAIRWAY_MATH_NATIVE_H_

#include <cstdint>

#include "hwy/base.h"
#include "hwy/detect_targets.h"

// The "z4" entry points take an Avx512 token, not a vendor-specific token.
// The shim checks the full feature set before exposing any timed callbacks.
#define FAIRWAY_MATH_AVX512 (HWY_AVX3 | HWY_AVX3_DL | HWY_AVX3_ZEN4 | HWY_AVX3_SPR)
#define FAIRWAY_MATH_X86 (HWY_AVX2 | FAIRWAY_MATH_AVX512)

#if HWY_ARCH_X86
extern "C" bool fairway_math_native_supported(bool avx512);

inline bool FairwayMathX86Supported(int64_t target) {
  return (target & FAIRWAY_MATH_X86) &&
         fairway_math_native_supported(target != HWY_AVX2);
}

// Expanded inside each HWY_NAMESPACE, where HWY_TARGET and D are known.
#define FAIRWAY_MATH_X86_CALL(CALL, d)                                  \
  if constexpr (sizeof(TFromD<D>) == 4) {                               \
    if constexpr (HWY_TARGET == HWY_AVX2) {                             \
      if (Lanes(d) == 4) { CALL(a2, f32x4); }                           \
      else { CALL(a2, f32x8); }                                         \
    } else {                                                            \
      if (Lanes(d) == 4) { CALL(z4, f32x4); }                           \
      else if (Lanes(d) == 8) { CALL(z4, f32x8); }                      \
      else { CALL(z4, f32x16); }                                        \
    }                                                                   \
  } else {                                                              \
    if constexpr (HWY_TARGET == HWY_AVX2) {                             \
      if (Lanes(d) == 2) { CALL(a2, f64x2); }                           \
      else { CALL(a2, f64x4); }                                         \
    } else {                                                            \
      if (Lanes(d) == 2) { CALL(z4, f64x2); }                           \
      else if (Lanes(d) == 4) { CALL(z4, f64x4); }                      \
      else { CALL(z4, f64x8); }                                         \
    }                                                                   \
  }
#endif

#endif  // FAIRWAY_MATH_NATIVE_H_
