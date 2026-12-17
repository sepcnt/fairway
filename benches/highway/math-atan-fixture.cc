// Pinned arctangent benchmark closures, with only the kernel substituted.
#include <cstdint>
#include "hwy/base.h"

#ifndef FAIRWAY_MATH_ATAN_BENCH_ABI
#define FAIRWAY_MATH_ATAN_BENCH_ABI
struct MathAtanBench {
  const char* name;
  uint32_t bits, lanes;
  uint64_t (*highway)(size_t);
  uint64_t (*fairway)(size_t);
  uint64_t (*native)(size_t);
};
using MathAtanEmit = void (*)(void*, const MathAtanBench*);

#define FAIRWAY_ATAN_OPS(V) \
  V(Atan, atan, 0, 0, (double)) \
  V(FastAtan, fastatan, 1, 1, (double)) \
  V(FastAtanPositive, fastatanpositive, 2, 2, (double)) \
  V(Atan2, atan2, 0, 3, (double, double)) \
  V(FastAtan2, fastatan2, 1, 4, (double, double))

extern "C" {
void fairway_math_atan_f32(unsigned, const float*, float*, size_t);
void fairway_math_atan_f64(unsigned, const double*, double*, size_t);
void fairway_math_atan2_f32(unsigned, const float*, const float*, float*, size_t);
void fairway_math_atan2_f64(unsigned, const double*, const double*, double*, size_t);
#if HWY_ARCH_X86
bool fairway_math_native_supported(bool);
#define FW_DECL(Name, Op, ScalarId, NativeId, Args) \
  uint64_t fairway_arctan_##Op##_a2_f32x4 Args; \
  uint64_t fairway_arctan_##Op##_a2_f32x8 Args; \
  uint64_t fairway_arctan_##Op##_a2_f64x2 Args; \
  uint64_t fairway_arctan_##Op##_a2_f64x4 Args; \
  uint64_t fairway_arctan_##Op##_z4_f32x4 Args; \
  uint64_t fairway_arctan_##Op##_z4_f32x8 Args; \
  uint64_t fairway_arctan_##Op##_z4_f32x16 Args; \
  uint64_t fairway_arctan_##Op##_z4_f64x2 Args; \
  uint64_t fairway_arctan_##Op##_z4_f64x4 Args; \
  uint64_t fairway_arctan_##Op##_z4_f64x8 Args;
FAIRWAY_ATAN_OPS(FW_DECL)
#undef FW_DECL
#elif HWY_ARCH_ARM_A64
bool fairway_math_native_neon_supported();
#define FW_DECL(Name, Op, ScalarId, NativeId, Args) \
  uint64_t fairway_arctan_##Op##_neon_f32x4 Args; \
  uint64_t fairway_arctan_##Op##_neon_f64x2 Args;
FAIRWAY_ATAN_OPS(FW_DECL)
#undef FW_DECL
#endif
}
#endif

#undef HWY_TARGET_INCLUDE
#define HWY_TARGET_INCLUDE "math-atan-fixture.cc"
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

enum {
#define FW_OPCODE(Name, Op, ScalarId, NativeId, Args) \
  Scalar_Call##Name = ScalarId, Native_Call##Name = NativeId,
  FAIRWAY_ATAN_OPS(FW_OPCODE)
#undef FW_OPCODE
};

template <class D, unsigned Op>
uint64_t NativeAtan(D d, double y, double x = 0.0) {
#if HWY_TARGET == HWY_AVX2 || HWY_TARGET == HWY_AVX3_ZEN4 || \
    (HWY_ARCH_ARM_A64 && (HWY_TARGET == HWY_NEON || HWY_TARGET == HWY_NEON_WITHOUT_AES))
#define FW_CALL(Shape)                                                       \
  if constexpr (Op == 0) return fairway_arctan_atan_##Shape(y);               \
  else if constexpr (Op == 1) return fairway_arctan_fastatan_##Shape(y);      \
  else if constexpr (Op == 2) return fairway_arctan_fastatanpositive_##Shape(y); \
  else if constexpr (Op == 3) return fairway_arctan_atan2_##Shape(y, x);       \
  else return fairway_arctan_fastatan2_##Shape(y, x)
#if HWY_TARGET == HWY_NEON || HWY_TARGET == HWY_NEON_WITHOUT_AES
  (void)d;
  if constexpr (sizeof(TFromD<D>) == 4) {
    FW_CALL(neon_f32x4);
  } else {
    FW_CALL(neon_f64x2);
  }
#elif HWY_TARGET == HWY_AVX2
  if constexpr (sizeof(TFromD<D>) == 4) {
    if (Lanes(d) <= 4) { FW_CALL(a2_f32x4); }
    else { FW_CALL(a2_f32x8); }
  } else {
    if (Lanes(d) <= 2) { FW_CALL(a2_f64x2); }
    else { FW_CALL(a2_f64x4); }
  }
#else
  if constexpr (sizeof(TFromD<D>) == 4) {
    if (Lanes(d) <= 4) { FW_CALL(z4_f32x4); }
    else if (Lanes(d) <= 8) { FW_CALL(z4_f32x8); }
    else { FW_CALL(z4_f32x16); }
  } else {
    if (Lanes(d) <= 2) { FW_CALL(z4_f64x2); }
    else if (Lanes(d) <= 4) { FW_CALL(z4_f64x4); }
    else { FW_CALL(z4_f64x8); }
  }
#endif
#undef FW_CALL
#else
  (void)d;
  (void)y;
  (void)x;
  return 0;
#endif
}

template <class T>
uint64_t Bits(T value) {
  return static_cast<uint64_t>(BitCastScalar<MakeUnsigned<T>>(value));
}

#define DEFINE_MATH_BENCH(NAME, FUNC, MAP)                                  \
  template <class D, unsigned Mode>                                           \
  uint64_t NAME##Input(size_t in) {                                          \
    using T = TFromD<D>;                                                     \
    const D d;                                                              \
    const auto v = Set(d, static_cast<T>(MAP));                               \
    if constexpr (Mode == 1) {                                                \
      HWY_ALIGN T input[MaxLanes(d)], out[MaxLanes(d)];                       \
      Store(v, d, input);                                                   \
      if constexpr (sizeof(T) == 4)                                         \
        fairway_math_atan_f32(Scalar_##NAME, input, out, Lanes(d));            \
      else                                                                  \
        fairway_math_atan_f64(Scalar_##NAME, input, out, Lanes(d));            \
      return Bits(out[0]);                                                   \
    } else if constexpr (Mode == 2) {                                       \
      return NativeAtan<D, Native_##NAME>(d, MAP);                           \
    } else {                                                                \
      return Bits(GetLane(FUNC));                                           \
    }                                                                       \
  }
#define DEFINE_MATH_BENCH_2ARG(NAME, FUNC, YMAP, XMAP)                         \
  template <class D, unsigned Mode>                                           \
  uint64_t NAME##Input(size_t in) {                                          \
    using T = TFromD<D>;                                                     \
    const D d;                                                              \
    const auto y = Set(d, static_cast<T>(YMAP));                              \
    const auto x = Set(d, static_cast<T>(XMAP));                              \
    if constexpr (Mode == 1) {                                                \
      HWY_ALIGN T ys[MaxLanes(d)], xs[MaxLanes(d)], out[MaxLanes(d)];          \
      Store(y, d, ys);                                                       \
      Store(x, d, xs);                                                       \
      if constexpr (sizeof(T) == 4)                                         \
        fairway_math_atan2_f32(Scalar_##NAME, ys, xs, out, Lanes(d));           \
      else                                                                  \
        fairway_math_atan2_f64(Scalar_##NAME, ys, xs, out, Lanes(d));           \
      return Bits(out[0]);                                                   \
    } else if constexpr (Mode == 2) {                                       \
      return NativeAtan<D, Native_##NAME>(d, YMAP, XMAP);                    \
    } else {                                                                \
      return Bits(GetLane(FUNC));                                           \
    }                                                                       \
  }
#include "pinned_math_atan_bench.inc"
#include "pinned_math_atan2_bench.inc"
#undef DEFINE_MATH_BENCH
#undef DEFINE_MATH_BENCH_2ARG

struct EnumerateAtan {
  template <class T, class D>
  void operator()(T, D d) {
#if HWY_TARGET == HWY_NEON || HWY_TARGET == HWY_NEON_WITHOUT_AES
    // Return native entrypoints only for that callback's actual packet width.
    const bool native_shape = sizeof(T) * Lanes(d) == 16;
#else
    const bool native_shape = true;
#endif
#define FW_EMIT(Name, Op, ScalarId, NativeId, Args)                                                    \
    Emit({#Name, uint32_t(sizeof(T) * 8), uint32_t(Lanes(d)),                  \
          &Call##Name##Input<D, 0>, &Call##Name##Input<D, 1>, \
          native_shape ? &Call##Name##Input<D, 2> : nullptr});
    FAIRWAY_ATAN_OPS(FW_EMIT)
#undef FW_EMIT
  }

  static void Emit(const MathAtanBench& row) { emit(context, &row); }
  static thread_local MathAtanEmit emit;
  static thread_local void* context;
};

thread_local MathAtanEmit EnumerateAtan::emit;
thread_local void* EnumerateAtan::context;
}  // namespace

void EnumerateMathAtan(MathAtanEmit emit, void* context) {
  EnumerateAtan::emit = emit;
  EnumerateAtan::context = context;
  ForFloat3264Types(ForPartialVectors<EnumerateAtan>());
}
}  // namespace HWY_NAMESPACE
}  // namespace hwy
HWY_AFTER_NAMESPACE();

#if HWY_ONCE
namespace hwy {
HWY_EXPORT(EnumerateMathAtan);
extern "C" bool fairway_math_atan_enumerate(int64_t target, bool native,
                                          MathAtanEmit emit, void* context) {
  SetSupportedTargetsForTest(0);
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
  if (!(target & HWY_TARGETS & SupportedTargets())) return false;
  SetSupportedTargetsForTest(target);
  HWY_DYNAMIC_DISPATCH(EnumerateMathAtan)(emit, context);
  return true;
}
}  // namespace hwy
#endif
