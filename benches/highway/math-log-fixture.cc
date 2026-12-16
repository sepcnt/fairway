// Pinned math_benchmark.cc scalar log closures.
#include <cstdint>
#include "hwy/base.h"

#ifndef FAIRWAY_MATH_LOG_BENCH_ABI
#define FAIRWAY_MATH_LOG_BENCH_ABI
struct MathLogBench {
  const char* name;
  uint32_t bits, lanes;
  uint64_t (*highway)(size_t);
  uint64_t (*fairway)(size_t);
  uint64_t (*native)(size_t);
};
using MathLogEmit = void (*)(void*, const MathLogBench*);
extern "C" {
void fairway_math_log_f32(unsigned, const float*, float*, size_t);
void fairway_math_log_f64(unsigned, const double*, double*, size_t);
#if HWY_ARCH_X86
bool fairway_math_native_supported(bool);
#define FW_SHAPE(OP, NAME, ID) \
  uint64_t fairway_log_##OP##_a2_f32x4(double); \
  uint64_t fairway_log_##OP##_a2_f32x8(double); \
  uint64_t fairway_log_##OP##_a2_f64x2(double); \
  uint64_t fairway_log_##OP##_a2_f64x4(double); \
  uint64_t fairway_log_##OP##_z4_f32x4(double); \
  uint64_t fairway_log_##OP##_z4_f32x8(double); \
  uint64_t fairway_log_##OP##_z4_f32x16(double); \
  uint64_t fairway_log_##OP##_z4_f64x2(double); \
  uint64_t fairway_log_##OP##_z4_f64x4(double); \
  uint64_t fairway_log_##OP##_z4_f64x8(double);
#elif HWY_ARCH_ARM_A64
bool fairway_math_native_neon_supported();
#define FW_SHAPE(OP, NAME, ID) \
  uint64_t fairway_log_##OP##_neon_f32x4(double); \
  uint64_t fairway_log_##OP##_neon_f64x2(double);
#endif

}
#endif

#undef HWY_TARGET_INCLUDE
#define HWY_TARGET_INCLUDE "math-log-fixture.cc"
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

#define FAIRWAY_LOG_OPS(V) \
  V(ln, Log, 0) \
  V(log2, Log2, 1) \
  V(log10, Log10, 2) \
  V(log1p, Log1p, 3) \
  V(fastln, FastLog, 4) \
  V(fastlog2, FastLog2, 5) \
  V(fastlog10, FastLog10, 6) \
  V(fastlog1p, FastLog1p, 7) \
  V(fastlnnormal, FastLogPositiveNormal, 8) \
  V(fastlog2normal, FastLog2PositiveNormal, 9) \
  V(fastlog10normal, FastLog10PositiveNormal, 10) \
  V(fastlog1pnormal, FastLog1pPositiveNormal, 11)
#if HWY_ARCH_X86 || HWY_ARCH_ARM_A64
extern "C" {
FAIRWAY_LOG_OPS(FW_SHAPE)
}
#endif

enum {
#define FW_OPCODE(Op, Name, Id) Opcode_Call##Name = Id,
  FAIRWAY_LOG_OPS(FW_OPCODE)
#undef FW_OPCODE
};

template <class D, unsigned Op>
uint64_t NativeLog(D d, double val) {
#if HWY_TARGET == HWY_AVX2 || HWY_TARGET == HWY_AVX3_ZEN4 || \
    (HWY_ARCH_ARM_A64 && (HWY_TARGET == HWY_NEON || HWY_TARGET == HWY_NEON_WITHOUT_AES))
#define FW_NATIVE_CALL(ISA, SHAPE) \
  if constexpr (Op == 0) return fairway_log_ln_##ISA##_##SHAPE(val); \
  else if constexpr (Op == 1) return fairway_log_log2_##ISA##_##SHAPE(val); \
  else if constexpr (Op == 2) return fairway_log_log10_##ISA##_##SHAPE(val); \
  else if constexpr (Op == 3) return fairway_log_log1p_##ISA##_##SHAPE(val); \
  else if constexpr (Op == 4) return fairway_log_fastln_##ISA##_##SHAPE(val); \
  else if constexpr (Op == 5) return fairway_log_fastlog2_##ISA##_##SHAPE(val); \
  else if constexpr (Op == 6) return fairway_log_fastlog10_##ISA##_##SHAPE(val); \
  else if constexpr (Op == 7) return fairway_log_fastlog1p_##ISA##_##SHAPE(val); \
  else if constexpr (Op == 8) return fairway_log_fastlnnormal_##ISA##_##SHAPE(val); \
  else if constexpr (Op == 9) return fairway_log_fastlog2normal_##ISA##_##SHAPE(val); \
  else if constexpr (Op == 10) return fairway_log_fastlog10normal_##ISA##_##SHAPE(val); \
  else if constexpr (Op == 11) return fairway_log_fastlog1pnormal_##ISA##_##SHAPE(val);
#if HWY_TARGET == HWY_NEON || HWY_TARGET == HWY_NEON_WITHOUT_AES
  (void)d;
  if constexpr (sizeof(TFromD<D>) == 4) {
    FW_NATIVE_CALL(neon, f32x4);
  } else {
    FW_NATIVE_CALL(neon, f64x2);
  }
#elif HWY_TARGET == HWY_AVX2
  if constexpr (sizeof(TFromD<D>) == 4) {
    if (Lanes(d) <= 4) {
      FW_NATIVE_CALL(a2, f32x4);
    }
    else {
      FW_NATIVE_CALL(a2, f32x8);
    }
  }
  if constexpr (sizeof(TFromD<D>) == 8) {
    if (Lanes(d) <= 2) {
      FW_NATIVE_CALL(a2, f64x2);
    }
    else {
      FW_NATIVE_CALL(a2, f64x4);
    }
  }
#endif
#if HWY_TARGET == HWY_AVX3_ZEN4
  if constexpr (sizeof(TFromD<D>) == 4) {
    if (Lanes(d) <= 4) {
      FW_NATIVE_CALL(z4, f32x4);
    }
    else if (Lanes(d) == 8) {
      FW_NATIVE_CALL(z4, f32x8);
    }
    else {
      FW_NATIVE_CALL(z4, f32x16);
    }
  }
  if constexpr (sizeof(TFromD<D>) == 8) {
    if (Lanes(d) <= 2) {
      FW_NATIVE_CALL(z4, f64x2);
    }
    else if (Lanes(d) == 4) {
      FW_NATIVE_CALL(z4, f64x4);
    }
    else {
      FW_NATIVE_CALL(z4, f64x8);
    }
  }
#endif
#undef FW_NATIVE_CALL
#else
  (void)d;
  (void)val;
#endif
  return 0;  // Not exposed on unsupported native targets.
}

#define DEFINE_MATH_BENCH(NAME, FUNC, MAP)                                   \
  template <class D, unsigned Mode>                                             \
  uint64_t NAME##Input(size_t in) {                                         \
    using T = hn::TFromD<D>;                                                \
    const D d;                                                             \
    const double val = MAP;                                                \
    const auto v = hn::Set(d, static_cast<T>(val));                          \
    if constexpr (Mode == 2) { \
      return NativeLog<D, Opcode_##NAME>(d, val); \
    } else if constexpr (Mode == 1) {                                                  \
      HWY_ALIGN T input[MaxLanes(d)], output[MaxLanes(d)];                    \
      Store(v, d, input);                                                   \
      if constexpr (sizeof(T) == 4)                                         \
        fairway_math_log_f32(Opcode_##NAME, input, output, Lanes(d));        \
      else                                                                 \
        fairway_math_log_f64(Opcode_##NAME, input, output, Lanes(d));        \
      return static_cast<uint64_t>(BitCastScalar<MakeUnsigned<T>>(output[0])); \
    } else {                                                                \
      const auto res = FUNC;                                               \
      return static_cast<uint64_t>(BitCastScalar<MakeUnsigned<T>>(GetLane(res))); \
    }                                                                       \
  }
#include "pinned_math_log_bench.inc"
#undef DEFINE_MATH_BENCH

struct EnumerateLogs {
  template <class T, class D>
  void operator()(T, D d) {
#if HWY_TARGET == HWY_NEON || HWY_TARGET == HWY_NEON_WITHOUT_AES
    // The NEON callbacks use one full 128-bit packet, not the partial shapes.
    const bool native_shape = sizeof(T) * Lanes(d) == 16;
#else
    const bool native_shape = true;
#endif
#define FW_EMIT(Op, Name, Id)                                                     \
    Emit({#Name, uint32_t(sizeof(T) * 8), uint32_t(Lanes(d)),                    \
          &Call##Name##Input<D, 0>, &Call##Name##Input<D, 1>,                   \
          native_shape ? &Call##Name##Input<D, 2> : nullptr});
    FAIRWAY_LOG_OPS(FW_EMIT)
#undef FW_EMIT
  }

  static void Emit(const MathLogBench& bench) { emit(context, &bench); }
  static thread_local MathLogEmit emit;
  static thread_local void* context;
};
#undef FAIRWAY_LOG_OPS

thread_local MathLogEmit EnumerateLogs::emit;
thread_local void* EnumerateLogs::context;
}  // namespace

void EnumerateMathLog(MathLogEmit emit, void* context) {
  EnumerateLogs::emit = emit;
  EnumerateLogs::context = context;
  hn::ForFloat3264Types(hn::ForPartialVectors<EnumerateLogs>());
}
}  // namespace HWY_NAMESPACE
}  // namespace hwy
HWY_AFTER_NAMESPACE();

#if HWY_ONCE
namespace hwy {
HWY_EXPORT(EnumerateMathLog);
extern "C" bool fairway_math_log_enumerate(int64_t target, bool native,
                                           MathLogEmit emit, void* context) {
#if HWY_ARCH_X86
  if (native && !fairway_math_native_supported(target == HWY_AVX3_ZEN4)) return false;
#elif HWY_ARCH_ARM_A64
  if (native && ((target != HWY_NEON && target != HWY_NEON_WITHOUT_AES) ||
                 !fairway_math_native_neon_supported())) {
    return false;
  }
#else
  if (native) return false;
#endif
  SetSupportedTargetsForTest(0);
  if (!(target & HWY_TARGETS & SupportedTargets())) return false;
  SetSupportedTargetsForTest(target);
  HWY_DYNAMIC_DISPATCH(EnumerateMathLog)(emit, context);
  return true;
}
}  // namespace hwy
#endif
