// Exact pinned Pow and FastPow acceptance, substituting only kernels.
#include <cmath>
#include <cstring>
#include "hwy/base.h"

#undef HWY_TARGET_INCLUDE
#define HWY_TARGET_INCLUDE "original-math-pow.cc"
#include "hwy/foreach_target.h"
#include "hwy/highway.h"
#include "hwy/contrib/math/math_test-inl.h"

extern "C" {
void fairway_math_pow_f32(bool, bool, const float*, const float*, float*, size_t);
void fairway_math_pow_f64(bool, bool, const double*, const double*, double*, size_t);
}

HWY_BEFORE_NAMESPACE();
namespace hwy {
namespace HWY_NAMESPACE {
namespace {
bool use_native;

template <bool Fast, class D, class V = Vec<D>>
HWY_NOINLINE V Forward(D d, VecArg<V> a, VecArg<V> b) {
  HWY_ALIGN TFromD<D> as[MaxLanes(d)], bs[MaxLanes(d)], out[MaxLanes(d)];
  Store(a, d, as);
  Store(b, d, bs);
  if constexpr (sizeof(TFromD<D>) == 4)
    fairway_math_pow_f32(use_native, Fast, as, bs, out, Lanes(d));
  else
    fairway_math_pow_f64(use_native, Fast, as, bs, out, Lanes(d));
  return Load(d, out);
}
template <class D, class V = Vec<D>>
HWY_NOINLINE V CallPow(D d, VecArg<V> a, VecArg<V> b) {
  return Forward<false, D, V>(d, a, b);
}
template <class D, class V = Vec<D>>
HWY_NOINLINE V CallFastPow(D d, VecArg<V> a, VecArg<V> b) {
  return Forward<true, D, V>(d, a, b);
}
#include "pinned_math_pow_cases.inc"
#include "pinned_math_fast_pow_cases.inc"
}  // namespace

void RunOriginalMathPow(bool native) {
  use_native = native;
  TestAllPow();
  TestAllFastPow();
}
}  // namespace HWY_NAMESPACE
}  // namespace hwy
HWY_AFTER_NAMESPACE();

#if HWY_ONCE
namespace hwy {
HWY_EXPORT(RunOriginalMathPow);
void DispatchOriginalMathPow(bool native) {
  HWY_DYNAMIC_DISPATCH(RunOriginalMathPow)(native);
}
}  // namespace hwy

int main(int argc, char** argv) {
  if (argc != 3) return 2;
  const bool native = std::strcmp(argv[2], "simd") == 0;
  if (!native && std::strcmp(argv[2], "scalar") != 0) return 2;
  const int64_t target = std::strcmp(argv[1], "AVX2") == 0 ? HWY_AVX2 :
      std::strcmp(argv[1], "AVX3_ZEN4") == 0 ? HWY_AVX3_ZEN4 :
      std::strcmp(argv[1], "NEON") == 0 ? HWY_NEON :
      std::strcmp(argv[1], "SVE2") == 0 ? HWY_SVE2 :
      std::strcmp(argv[1], "WASM") == 0 ? HWY_WASM :
      std::strcmp(argv[1], "SCALAR") == 0 ? HWY_SCALAR : 0;
  if (!(target & HWY_TARGETS & hwy::SupportedTargets())) return 3;
  hwy::SetSupportedTargetsForTest(target);
  hwy::DispatchOriginalMathPow(native);
}
#endif
