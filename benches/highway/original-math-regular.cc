// Pinned Cbrt, Erf and signed-zero groups; substitute only kernels.
#include <cfloat>
#include <cmath>
#include <cstring>
#include "hwy/base.h"

#undef HWY_TARGET_INCLUDE
#define HWY_TARGET_INCLUDE "original-math-regular.cc"
#include "hwy/foreach_target.h"
#include "hwy/highway.h"
#include "hwy/contrib/math/math_test-inl.h"

extern "C" {
void fairway_math_regular_f32(bool, unsigned, const float*, float*, size_t);
void fairway_math_regular_f64(bool, unsigned, const double*, double*, size_t);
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
    fairway_math_regular_f32(use_native, Op, in, out, Lanes(d));
  else
    fairway_math_regular_f64(use_native, Op, in, out, Lanes(d));
  return Load(d, out);
}

#define FW_FORWARD(Name, Op)                                    \
  template <class D, class V = Vec<D>>                          \
  HWY_NOINLINE V Name(D d, VecArg<V> v) { return Forward<Op, D, V>(d, v); }
FW_FORWARD(CallCbrt, 0)
FW_FORWARD(CallErf, 1)
FW_FORWARD(CallSin, 2)
FW_FORWARD(CallTan, 3)
FW_FORWARD(CallAsin, 4)
FW_FORWARD(CallAtan, 5)
FW_FORWARD(CallAsinh, 6)
FW_FORWARD(CallAtanh, 7)
FW_FORWARD(CallLog1p, 8)
FW_FORWARD(CallSinh, 9)
FW_FORWARD(CallTanh, 10)
#undef FW_FORWARD

#include "pinned_math_cbrt_cases.inc"
#include "pinned_math_erf_cases.inc"
#include "pinned_math_signed_zero.inc"
}  // namespace

void RunOriginalMathRegular(bool native) {
  use_native = native;
  TestAllCbrt();
  TestAllErf();
  TestAllSignedZero();
}
}  // namespace HWY_NAMESPACE
}  // namespace hwy
HWY_AFTER_NAMESPACE();

#if HWY_ONCE
namespace hwy {
HWY_EXPORT(RunOriginalMathRegular);
void DispatchOriginalMathRegular(bool native) {
  HWY_DYNAMIC_DISPATCH(RunOriginalMathRegular)(native);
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
  hwy::DispatchOriginalMathRegular(native);
}
#endif
