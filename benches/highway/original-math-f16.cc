// Exact pinned f16 suite. Keep all data and acceptance code in its extracted source.
#include <cmath>
#include <cstring>
#include "hwy/base.h"

#ifndef HWY_DISABLED_TARGETS
#define HWY_DISABLED_TARGETS (HWY_NEON | HWY_SVE)
#endif

#undef HWY_TARGET_INCLUDE
#define HWY_TARGET_INCLUDE "original-math-f16.cc"
#include "hwy/foreach_target.h"
#include "hwy/highway.h"
#include "hwy/contrib/math/math_test-inl.h"

extern "C" {
void fairway_math_f16_unary(unsigned, const uint16_t*, uint16_t*, size_t);
void fairway_math_f16_packet_unary(unsigned, const uint16_t*, uint16_t*, size_t);
void fairway_math_f16_binary(unsigned, const uint16_t*, const uint16_t*, uint16_t*, size_t);
void fairway_math_f16_packet_binary(unsigned, const uint16_t*, const uint16_t*, uint16_t*, size_t);
void fairway_math_f16_sincos(const uint16_t*, uint16_t*, uint16_t*, size_t);
void fairway_math_f16_packet_sincos(const uint16_t*, uint16_t*, uint16_t*, size_t);
}

HWY_BEFORE_NAMESPACE();
namespace hwy {
namespace HWY_NAMESPACE {
namespace {
bool use_native;

template <unsigned Op, class D, class V = Vec<D>>
HWY_NOINLINE V ForwardUnary(D d, VecArg<V> x) {
  const RebindToUnsigned<D> du;
  HWY_ALIGN uint16_t in[MaxLanes(d)], out[MaxLanes(d)];
  Store(BitCast(du, x), du, in);
  if (use_native) fairway_math_f16_packet_unary(Op, in, out, Lanes(d));
  else fairway_math_f16_unary(Op, in, out, Lanes(d));
  return BitCast(d, Load(du, out));
}

template <unsigned Op, class D, class V = Vec<D>>
HWY_NOINLINE V ForwardBinary(D d, VecArg<V> a, VecArg<V> b) {
  const RebindToUnsigned<D> du;
  HWY_ALIGN uint16_t aa[MaxLanes(d)], bb[MaxLanes(d)], out[MaxLanes(d)];
  Store(BitCast(du, a), du, aa);
  Store(BitCast(du, b), du, bb);
  if (use_native) fairway_math_f16_packet_binary(Op, aa, bb, out, Lanes(d));
  else fairway_math_f16_binary(Op, aa, bb, out, Lanes(d));
  return BitCast(d, Load(du, out));
}

#define FW_UNARY(Name, Op)                                                \
  template <class D, class V = Vec<D>>                                     \
  HWY_NOINLINE V Call##Name(D d, VecArg<V> x) { return ForwardUnary<Op, D, V>(d, x); }
FW_UNARY(Acos, 0)
FW_UNARY(Acosh, 1)
FW_UNARY(Asin, 2)
FW_UNARY(Asinh, 3)
FW_UNARY(Atan, 4)
FW_UNARY(Atanh, 5)
FW_UNARY(Cbrt, 6)
FW_UNARY(Cos, 7)
FW_UNARY(Cosh, 8)
FW_UNARY(Erf, 9)
FW_UNARY(Exp, 10)
FW_UNARY(Exp2, 11)
FW_UNARY(Expm1, 12)
FW_UNARY(Log, 13)
FW_UNARY(Log10, 14)
FW_UNARY(Log1p, 15)
FW_UNARY(Log2, 16)
FW_UNARY(LogGamma, 17)
FW_UNARY(Sin, 18)
FW_UNARY(Sinh, 19)
FW_UNARY(Tan, 20)
FW_UNARY(Tanh, 21)
FW_UNARY(Tgamma, 22)
#undef FW_UNARY

template <bool HandleSubnormals, class D, class V = Vec<D>>
HWY_NOINLINE V Cbrt(D d, VecArg<V> x) {
  return ForwardUnary<HandleSubnormals ? 6 : 23, D, V>(d, x);
}

#define FW_BINARY(Name, Op)                                              \
  template <class D, class V = Vec<D>>                                    \
  HWY_NOINLINE V Call##Name(D d, VecArg<V> a, VecArg<V> b) {                 \
    return ForwardBinary<Op, D, V>(d, a, b);                               \
  }
FW_BINARY(Atan2, 0)
FW_BINARY(Hypot, 1)
FW_BINARY(Pow, 2)
#undef FW_BINARY

template <class D, class V = Vec<D>>
HWY_NOINLINE void CallSinCos(D d, VecArg<V> x, V& s, V& c) {
  const RebindToUnsigned<D> du;
  HWY_ALIGN uint16_t in[MaxLanes(d)], out_s[MaxLanes(d)], out_c[MaxLanes(d)];
  Store(BitCast(du, x), du, in);
  if (use_native) fairway_math_f16_packet_sincos(in, out_s, out_c, Lanes(d));
  else fairway_math_f16_sincos(in, out_s, out_c, Lanes(d));
  s = BitCast(d, Load(du, out_s));
  c = BitCast(d, Load(du, out_c));
}

#include "pinned_math_f16_cases.inc"
}  // namespace

void RunOriginalMathF16(bool native) {
  use_native = native;
  TestAllF16Tgamma();
  TestAllF16LogGamma();
  TestAllF16GammaBoundaries();
  TestAllF16Atan2();
  TestAllF16Hypot();
  TestAllF16Pow();
  TestAllF16BinaryBoundaries();
  TestAllF16Acosh();
  TestAllF16Asinh();
  TestAllF16Atanh();
  TestAllF16Cosh();
  TestAllF16Sinh();
  TestAllF16Tanh();
  TestAllF16HyperbolicBoundaries();
  TestAllF16Acos();
  TestAllF16Asin();
  TestAllF16Atan();
  TestAllF16Cbrt();
  TestAllF16CbrtNoSubnormals();
  TestAllF16Erf();
  TestAllF16UnarySignedZero();
  TestAllF16Exp();
  TestAllF16Exp2();
  TestAllF16Expm1();
  TestAllF16Log();
  TestAllF16Log10();
  TestAllF16Log1p();
  TestAllF16Log2();
  TestAllF16Sin();
  TestAllF16Cos();
  TestAllF16Tan();
  TestAllF16SinCosSin();
  TestAllF16SinCosCos();
}
}  // namespace HWY_NAMESPACE
}  // namespace hwy
HWY_AFTER_NAMESPACE();

#if HWY_ONCE
namespace hwy {
HWY_EXPORT(RunOriginalMathF16);
void DispatchOriginalMathF16(bool native) {
  HWY_DYNAMIC_DISPATCH(RunOriginalMathF16)(native);
}
}  // namespace hwy

int main(int argc, char** argv) {
  if (argc != 3) return 2;
  const bool native = std::strcmp(argv[2], "simd") == 0;
  if (!native && std::strcmp(argv[2], "scalar") != 0) return 2;
  const int64_t target = std::strcmp(argv[1], "AVX2") == 0 ? HWY_AVX2 :
      std::strcmp(argv[1], "AVX3_ZEN4") == 0 ? HWY_AVX3_ZEN4 :
      std::strcmp(argv[1], "NEON_BF16") == 0 ? HWY_NEON_BF16 :
      std::strcmp(argv[1], "SVE2") == 0 ? HWY_SVE2 : 0;
  if (!(target & HWY_TARGETS & hwy::SupportedTargets())) return 3;
  hwy::SetSupportedTargetsForTest(target);
  hwy::DispatchOriginalMathF16(native);
}
#endif
