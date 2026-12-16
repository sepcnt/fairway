// Pinned unrolled dot, including the complete 100,000-call timed loop.
#include <memory>
#include <string_view>
#include <type_traits>
#include <utility>
#define main PinnedUnrolledDotMain
#include "hwy/examples/dot_product_unroll.cc"
#undef main

extern "C" int64_t fairway_tutorial_native_target();
extern "C" float fairway_unrolled_dot_f32(const float*, const float*, size_t, bool);
extern "C" double fairway_unrolled_dot_f64(const double*, const double*, size_t, bool);
extern "C" int32_t fairway_unrolled_dot_i32(const int32_t*, const int32_t*, size_t, bool);

struct UnrolledDotBench {
  void* state;
  double (*once)(void*);
  bool (*verify)(void*);
  void (*drop)(void*);
};
namespace hwy {
namespace {
template <class T>
T FairwayDot(const T* a, const T* b, size_t len, bool simd) {
  if constexpr (std::is_same<T, float>::value) {
    return fairway_unrolled_dot_f32(a, b, len, simd);
  } else if constexpr (std::is_same<T, double>::value) {
    return fairway_unrolled_dot_f64(a, b, len, simd);
  } else {
    return fairway_unrolled_dot_i32(a, b, len, simd);
  }
}

template <class T, bool Rust>
struct DotCase {
  AlignedVector<T> data1;
  AlignedVector<T> data2;
  int reps;
  bool simd;
  T scalar = 0;
  T vector = 0;

  T Scalar() {
    T value{0};
    for (int r = 0; r < reps; ++r) {
      if constexpr (Rust) value = FairwayDot(data1.data(), data2.data(), data1.size(), false);
      else value = DotProductScalar(data1.data(), data2.data(), data1.size());
    }
    return value;
  }

  T Simd() {
    HWY_EXPORT_T(StockDotTable, DotProductSIMDUnrolled<T>);
    T value{0};
    for (int r = 0; r < reps; ++r) {
      if constexpr (Rust) value = FairwayDot(data1.data(), data2.data(), data1.size(), true);
      else value = HWY_DYNAMIC_DISPATCH_T(StockDotTable)(data1.data(), data2.data(), data1.size());
    }
    return value;
  }

  static double Once(void* raw) {
    auto& s = *static_cast<DotCase*>(raw);
    const double start = platform::Now();
    const T value = s.simd ? s.Simd() : s.Scalar();
    const double elapsed = platform::Now() - start;
    if (s.simd) s.vector = value;
    else s.scalar = value;
    return elapsed;
  }

  static bool Verify(void* raw) {
    auto& s = *static_cast<DotCase*>(raw);
    if (!s.simd) s.vector = s.Simd();
    if constexpr (IsFloat<T>()) {
      return ScalarAbs(s.scalar - s.vector) <= 1e-1;
    } else {
      return s.scalar == s.vector;
    }
  }

  static void Drop(void* raw) {
    delete static_cast<DotCase*>(raw);
  }
};

template <class T, bool Rust>
UnrolledDotBench Setup(bool simd, T max_v) {
#include "pinned_unrolled_dot_counts.inc"
#include "pinned_unrolled_dot_input.inc"
  using Case = DotCase<T, Rust>;
  std::unique_ptr<Case> s(new Case{std::move(data1), std::move(data2), reps, simd});
  if (simd) s->scalar = s->Scalar();
  return {s.release(), &Case::Once, &Case::Verify, &Case::Drop};
}
}  // namespace

extern "C" bool fairway_unrolled_dot_prepare(int64_t target, const char* kind,
                                              bool simd, bool rust, UnrolledDotBench* result) {
  if (!(SupportedTargets() & target) ||
      (rust && fairway_tutorial_native_target() != target)) return false;
  SetSupportedTargetsForTest(target);
  auto test = [&](auto tag, const char* name, auto max_v) {
    using T = decltype(tag);
    if (std::string_view(kind) == name) {
      *result = rust ? Setup<T, true>(simd, static_cast<T>(max_v))
                     : Setup<T, false>(simd, static_cast<T>(max_v));
      return 1;
    }
    return 0;
  };
  const auto prepare = [&]() {
#include "pinned_unrolled_dot_cases.inc"
    return 0;
  };
  return prepare() == 1;
}
}  // namespace hwy
