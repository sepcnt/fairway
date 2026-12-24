// Stock math_benchmark.cc exp closures, forwarded into Criterion.
#include <stdint.h>
#include "hwy/base.h"

#ifndef FAIRWAY_MATH_EXP_BENCH_ABI
#define FAIRWAY_MATH_EXP_BENCH_ABI
struct MathExpBench {
  const char* name;
  uint32_t bits;
  uint32_t lanes;
  uint64_t (*highway)(size_t);
  uint64_t (*fairway)(size_t);
  uint64_t (*native)(size_t);
};
using MathExpEmit = void (*)(void*, const MathExpBench*);
extern "C" {
void fairway_math_exp_f32(unsigned, const float*, float*, size_t);
void fairway_math_exp_f64(unsigned, const double*, double*, size_t);
#if HWY_ARCH_X86
bool fairway_math_native_supported(bool);
#define FW_DECL(NAME) \
  uint64_t fairway_##NAME##_a2_f32x4(double); \
  uint64_t fairway_##NAME##_a2_f32x8(double); \
  uint64_t fairway_##NAME##_a2_f64x2(double); \
  uint64_t fairway_##NAME##_a2_f64x4(double); \
  uint64_t fairway_##NAME##_z4_f32x4(double); \
  uint64_t fairway_##NAME##_z4_f32x8(double); \
  uint64_t fairway_##NAME##_z4_f32x16(double); \
  uint64_t fairway_##NAME##_z4_f64x2(double); \
  uint64_t fairway_##NAME##_z4_f64x4(double); \
  uint64_t fairway_##NAME##_z4_f64x8(double)
FW_DECL(exp);
FW_DECL(exp2);
FW_DECL(fastexp);
FW_DECL(fastexp2);
FW_DECL(fastexpnormal);
FW_DECL(fastexp2normal);
#undef FW_DECL
#elif HWY_ARCH_ARM_A64
bool fairway_math_native_neon_supported();
#define FW_DECL(NAME) \
  uint64_t fairway_##NAME##_neon_f32x4(double); \
  uint64_t fairway_##NAME##_neon_f64x2(double)
FW_DECL(exp);
FW_DECL(exp2);
FW_DECL(fastexp);
FW_DECL(fastexp2);
FW_DECL(fastexpnormal);
FW_DECL(fastexp2normal);
#undef FW_DECL
#endif

}
#endif

#undef HWY_TARGET_INCLUDE
#define HWY_TARGET_INCLUDE "math-exp-fixture.cc"
#include "hwy/foreach_target.h"
#include "hwy/highway.h"
#include "hwy/contrib/math/math-inl.h"
#include "hwy/contrib/math/fast_math-inl.h"
#include "hwy/tests/test_util-inl.h"

HWY_BEFORE_NAMESPACE();
namespace hwy {
namespace HWY_NAMESPACE {
namespace {
namespace hn = hwy::HWY_NAMESPACE;

#define FAIRWAY_EXP_OPCODE_CallExp 0
#define FAIRWAY_EXP_OPCODE_CallExp2 1
#define FAIRWAY_EXP_OPCODE_CallFastExp 3
#define FAIRWAY_EXP_OPCODE_CallFastExp2 4
#define FAIRWAY_EXP_OPCODE_CallFastExpMinusOrZero 5
#define FAIRWAY_EXP_OPCODE_CallFastExp2Normal 6
#define FAIRWAY_EXP_OPCODE_CallFastExpNormal 5

// The fixture checks the backend once before returning timed callbacks.
template <class D, int Op>
uint64_t NativeInput(D d, double val) {
#if HWY_TARGET == HWY_AVX2 || HWY_TARGET == HWY_AVX3_ZEN4 || \
    (HWY_ARCH_ARM_A64 && (HWY_TARGET == HWY_NEON || HWY_TARGET == HWY_NEON_WITHOUT_AES))
#define FW_CALL(ISA, SHAPE) \
  if constexpr (Op == 0) return fairway_exp_##ISA##_##SHAPE(val); \
  else if constexpr (Op == 1) return fairway_exp2_##ISA##_##SHAPE(val); \
  else if constexpr (Op == 3) return fairway_fastexp_##ISA##_##SHAPE(val); \
  else if constexpr (Op == 4) return fairway_fastexp2_##ISA##_##SHAPE(val); \
  else if constexpr (Op == 5) return fairway_fastexpnormal_##ISA##_##SHAPE(val); \
  else return fairway_fastexp2normal_##ISA##_##SHAPE(val)
#if HWY_TARGET == HWY_NEON || HWY_TARGET == HWY_NEON_WITHOUT_AES
  (void)d;
  if constexpr (sizeof(TFromD<D>) == 4) {
    FW_CALL(neon, f32x4);
  } else {
    FW_CALL(neon, f64x2);
  }
#else
  if constexpr (sizeof(TFromD<D>) == 4) {
#if HWY_TARGET == HWY_AVX2
    if (Lanes(d) <= 4) { FW_CALL(a2, f32x4); }
    else { FW_CALL(a2, f32x8); }
#else
    if (Lanes(d) <= 4) { FW_CALL(z4, f32x4); }
    else if (Lanes(d) == 8) { FW_CALL(z4, f32x8); }
    else { FW_CALL(z4, f32x16); }
#endif
  } else {
#if HWY_TARGET == HWY_AVX2
    if (Lanes(d) <= 2) { FW_CALL(a2, f64x2); }
    else { FW_CALL(a2, f64x4); }
#else
    if (Lanes(d) <= 2) { FW_CALL(z4, f64x2); }
    else if (Lanes(d) == 4) { FW_CALL(z4, f64x4); }
    else { FW_CALL(z4, f64x8); }
#endif
  }
#endif
#undef FW_CALL
#else
  (void)d;
  (void)val;
  return 0;
#endif
}

// MAP and FUNC are the stock expressions; replace MeasureClosure with a
// callback over a single FuncInput. Both closures map/cast/broadcast and
// return the same first-lane bit format.
#define DEFINE_MATH_BENCH(NAME, FUNC, MAP)                                    \
  template <class D, int Mode>                                              \
  uint64_t NAME##Input(size_t in) {                                          \
    using T = hn::TFromD<D>;                                                 \
    const D d;                                                              \
    const double val = MAP;                                                 \
    const auto v = hn::Set(d, static_cast<T>(val));                          \
    if constexpr (Mode == 2) {                                              \
      return NativeInput<D, FAIRWAY_EXP_OPCODE_##NAME>(d, val);                \
    } else if constexpr (Mode == 1) {                                                    \
      HWY_ALIGN T input[MaxLanes(d)], output[MaxLanes(d)];                    \
      Store(v, d, input);                                                    \
      if constexpr (sizeof(T) == 4)                                         \
        fairway_math_exp_f32(FAIRWAY_EXP_OPCODE_##NAME, input, output, Lanes(d)); \
      else                                                                   \
        fairway_math_exp_f64(FAIRWAY_EXP_OPCODE_##NAME, input, output, Lanes(d)); \
      return static_cast<uint64_t>(BitCastScalar<MakeUnsigned<T>>(output[0])); \
    } else {                                                                 \
      const auto res = FUNC;                                                 \
      return static_cast<uint64_t>(BitCastScalar<MakeUnsigned<T>>(hn::GetLane(res))); \
    }                                                                        \
  }
#include "pinned_math_exp_bench.inc"
#undef DEFINE_MATH_BENCH

struct Enumerate {
  template <class T, class D>
  void operator()(T, D d) {
#define EMIT(NAME)                                                             \
    Emit({#NAME, uint32_t(sizeof(T) * 8), uint32_t(Lanes(d)),                    \
          &Call##NAME##Input<D, 0>, &Call##NAME##Input<D, 1>,                      \
          &Call##NAME##Input<D, 2>})
    EMIT(Exp);
    EMIT(FastExp);
    EMIT(FastExpNormal);
    EMIT(Exp2);
    EMIT(FastExp2);
    EMIT(FastExp2Normal);
    EMIT(FastExpMinusOrZero);
#undef EMIT
  }

  // ForPartialVectors constructs its test functor, so keep the callback
  // here while it enumerates this target. The public CLI enumerates serially.
  static void Emit(const MathExpBench& bench) { emit(context, &bench); }
  static thread_local MathExpEmit emit;
  static thread_local void* context;
};
thread_local MathExpEmit Enumerate::emit;
thread_local void* Enumerate::context;
}  // namespace

void EnumerateMathExp(MathExpEmit emit, void* context) {
  Enumerate::emit = emit;
  Enumerate::context = context;
  hn::ForFloat3264Types(hn::ForPartialVectors<Enumerate>());
}

}  // namespace HWY_NAMESPACE
}  // namespace hwy
HWY_AFTER_NAMESPACE();

#if HWY_ONCE
namespace hwy {
HWY_EXPORT(EnumerateMathExp);
extern "C" bool fairway_math_exp_enumerate(int64_t target, bool native, MathExpEmit emit, void* context) {
#if HWY_ARCH_X86
  if (native && !fairway_math_native_supported(target == HWY_AVX3_ZEN4)) return false;
#elif HWY_ARCH_ARM_A64
  if (native && ((target != HWY_NEON && target != HWY_NEON_WITHOUT_AES) ||
                 !fairway_math_native_neon_supported())) return false;
#else
  if (native) return false;
#endif
  SetSupportedTargetsForTest(0);
  if (!(target & HWY_TARGETS & SupportedTargets())) return false;
  SetSupportedTargetsForTest(target);
  HWY_DYNAMIC_DISPATCH(EnumerateMathExp)(emit, context);
  return true;
}
}  // namespace hwy
#endif
