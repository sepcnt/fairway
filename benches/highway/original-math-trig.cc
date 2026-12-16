// Pinned trig groups. Substitute Fairway kernels, not upstream inputs or checks.
#include <cmath>
#include <cstring>
#include "hwy/base.h"

#undef HWY_TARGET_INCLUDE
#define HWY_TARGET_INCLUDE "original-math-trig.cc"
#include "hwy/foreach_target.h"
#include "hwy/highway.h"
#include "hwy/contrib/math/math_test-inl.h"

extern "C" {
void fairway_math_trig_f32(bool, unsigned, const float*, float*, size_t);
void fairway_math_trig_f64(bool, unsigned, const double*, double*, size_t);
}

HWY_BEFORE_NAMESPACE();
namespace hwy {
namespace HWY_NAMESPACE {
namespace {
bool use_native;

template <unsigned Op, class D, class V = Vec<D>>
HWY_NOINLINE V Forward(D d, VecArg<V> v) {
  HWY_ALIGN TFromD<D> in[MaxLanes(d)], out[MaxLanes(d)];
  Store(v, d, in);
  if constexpr (sizeof(TFromD<D>) == 4)
    fairway_math_trig_f32(use_native, Op, in, out, Lanes(d));
  else
    fairway_math_trig_f64(use_native, Op, in, out, Lanes(d));
  return Load(d, out);
}

#define FW_FORWARD(Name, Op)                                    \
  template <class D, class V = Vec<D>>                          \
  HWY_NOINLINE V Name(D d, VecArg<V> v) { return Forward<Op, D, V>(d, v); }
FW_FORWARD(CallAcos, 0)
FW_FORWARD(CallAsin, 1)
FW_FORWARD(CallCos, 2)
FW_FORWARD(CallSin, 3)
#undef FW_FORWARD

template <class D, class V = Vec<D>>
HWY_NOINLINE void CallSinCos(D d, VecArg<V> x, V& s, V& c) {
  s = Forward<4, D, V>(d, x);
  c = Forward<5, D, V>(d, x);
}

#include "pinned_math_trig_cases.inc"
}  // namespace

void RunOriginalMathTrig(bool native) {
  use_native = native;
  TestAllAcos();
  TestAllAsin();
  TestAllCos();
  TestAllSin();
  TestAllSinCosSin();
  TestAllSinCosCos();
}
}  // namespace HWY_NAMESPACE
}  // namespace hwy
HWY_AFTER_NAMESPACE();

#if HWY_ONCE
namespace hwy {
HWY_EXPORT(RunOriginalMathTrig);
void DispatchOriginalMathTrig(bool native) {
  HWY_DYNAMIC_DISPATCH(RunOriginalMathTrig)(native);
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
  hwy::DispatchOriginalMathTrig(native);
}
#endif
