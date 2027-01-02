// Pinned math_benchmark.cc tangent closures.
#include <cstdint>
#include "math-native.h"

#ifndef FAIRWAY_MATH_TAN_BENCH_ABI
#define FAIRWAY_MATH_TAN_BENCH_ABI
struct MathTanBench {
  const char* name;
  uint32_t bits, lanes;
  uint64_t (*highway)(size_t);
  uint64_t (*fairway)(size_t);
  uint64_t (*native)(size_t);
};
using MathTanEmit = void (*)(void*, const MathTanBench*);
extern "C" {
void fairway_math_tan_f32(unsigned, const float*, float*, size_t);
void fairway_math_tan_f64(unsigned, const double*, double*, size_t);
#if HWY_ARCH_X86
#define FW_SHAPE(OP, NAME, ID) \
  uint64_t fairway_tan_##OP##_a2_f32x4(double); \
  uint64_t fairway_tan_##OP##_a2_f32x8(double); \
  uint64_t fairway_tan_##OP##_a2_f64x2(double); \
  uint64_t fairway_tan_##OP##_a2_f64x4(double); \
  uint64_t fairway_tan_##OP##_z4_f32x4(double); \
  uint64_t fairway_tan_##OP##_z4_f32x8(double); \
  uint64_t fairway_tan_##OP##_z4_f32x16(double); \
  uint64_t fairway_tan_##OP##_z4_f64x2(double); \
  uint64_t fairway_tan_##OP##_z4_f64x4(double); \
  uint64_t fairway_tan_##OP##_z4_f64x8(double);
#endif

}
#endif

#undef HWY_TARGET_INCLUDE
#define HWY_TARGET_INCLUDE "math-tan-fixture.cc"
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

#define FAIRWAY_TAN_OPS(V) \
  V(tan, Tan, 0) \
  V(fasttan, FastTan, 1)
#if HWY_ARCH_X86
extern "C" {
FAIRWAY_TAN_OPS(FW_SHAPE)
}
#endif

enum {
#define FW_OPCODE(Op, Name, Id) Opcode_Call##Name = Id,
  FAIRWAY_TAN_OPS(FW_OPCODE)
#undef FW_OPCODE
};

template <class D, unsigned Op>
uint64_t NativeTan(D d, double val) {
#if (HWY_TARGET & FAIRWAY_MATH_X86)
#define FW_NATIVE_CALL(ISA, SHAPE) \
  if constexpr (Op == 0) return fairway_tan_tan_##ISA##_##SHAPE(val); \
  else return fairway_tan_fasttan_##ISA##_##SHAPE(val)
  FAIRWAY_MATH_X86_CALL(FW_NATIVE_CALL, d)
#undef FW_NATIVE_CALL
#else
  (void)d;
  (void)val;
#endif
  return 0;
}

#define DEFINE_MATH_BENCH(NAME, FUNC, MAP)                                   \
  template <class D, unsigned Mode>                                             \
  uint64_t NAME##Input(size_t in) {                                         \
    using T = hn::TFromD<D>;                                                \
    const D d;                                                             \
    const double val = MAP;                                                \
    const auto v = hn::Set(d, static_cast<T>(val));                          \
    if constexpr (Mode == 2) { \
      return NativeTan<D, Opcode_##NAME>(d, val); \
    } else if constexpr (Mode == 1) {                                                  \
      HWY_ALIGN T input[MaxLanes(d)], output[MaxLanes(d)];                    \
      Store(v, d, input);                                                   \
      if constexpr (sizeof(T) == 4)                                         \
        fairway_math_tan_f32(Opcode_##NAME, input, output, Lanes(d));        \
      else                                                                 \
        fairway_math_tan_f64(Opcode_##NAME, input, output, Lanes(d));        \
      return static_cast<uint64_t>(BitCastScalar<MakeUnsigned<T>>(output[0])); \
    } else {                                                                \
      const auto res = FUNC;                                               \
      return static_cast<uint64_t>(BitCastScalar<MakeUnsigned<T>>(GetLane(res))); \
    }                                                                       \
  }
#include "pinned_math_tan_bench.inc"
#undef DEFINE_MATH_BENCH

struct EnumerateTan {
  template <class T, class D>
  void operator()(T, D d) {
    // The shim has no native vectors narrower than 128 bits.
    const bool native_shape = sizeof(T) * Lanes(d) >= 16;
#define FW_EMIT(Op, Name, Id)                                                     \
    Emit({#Name, uint32_t(sizeof(T) * 8), uint32_t(Lanes(d)),                    \
          &Call##Name##Input<D, 0>, &Call##Name##Input<D, 1>, native_shape ? &Call##Name##Input<D, 2> : nullptr});
    FAIRWAY_TAN_OPS(FW_EMIT)
#undef FW_EMIT
  }

  static void Emit(const MathTanBench& bench) { emit(context, &bench); }
  static thread_local MathTanEmit emit;
  static thread_local void* context;
};
#undef FAIRWAY_TAN_OPS

thread_local MathTanEmit EnumerateTan::emit;
thread_local void* EnumerateTan::context;
}  // namespace

void EnumerateMathTan(MathTanEmit emit, void* context) {
  EnumerateTan::emit = emit;
  EnumerateTan::context = context;
  hn::ForFloat3264Types(hn::ForPartialVectors<EnumerateTan>());
}
}  // namespace HWY_NAMESPACE
}  // namespace hwy
HWY_AFTER_NAMESPACE();

#if HWY_ONCE
namespace hwy {
HWY_EXPORT(EnumerateMathTan);
extern "C" bool fairway_math_tan_enumerate(int64_t target, bool native,
                                           MathTanEmit emit, void* context) {
#if HWY_ARCH_X86
  if (native && !FairwayMathX86Supported(target)) return false;
#else
  if (native) return false;
#endif
  SetSupportedTargetsForTest(0);
  if (!(target & HWY_TARGETS & SupportedTargets())) return false;
  SetSupportedTargetsForTest(target);
  HWY_DYNAMIC_DISPATCH(EnumerateMathTan)(emit, context);
  return true;
}
}  // namespace hwy
#endif
