// Pinned advanced sum, including the complete 100,000-call timed loop.
#include <memory>
#include <type_traits>
#include <utility>
#define main PinnedAdvancedSumMain
#include "hwy/examples/sum_array_advanced.cc"
#undef main

extern "C" int64_t fairway_tutorial_native_target();
extern "C" float fairway_sum_tutorial_f32(const float*, size_t, bool);
extern "C" int32_t fairway_sum_tutorial_i32(const int32_t*, size_t, bool);

struct SumTutorialBench {
  void* state;
  double (*once)(void*);
  bool (*verify)(void*);
  void (*drop)(void*);
};
namespace hwy {
namespace {
template <class T>
T FairwaySum(const T* data, size_t len, bool simd) {
  if constexpr (std::is_same<T, float>::value) {
    return fairway_sum_tutorial_f32(data, len, simd);
  } else {
    return fairway_sum_tutorial_i32(data, len, simd);
  }
}

template <class T, bool Rust>
struct SumCase {
  AlignedVector<T> data;
  int reps;
  bool simd;
  T scalar = 0;
  T vector = 0;

  T Scalar() {
    T value{0};
    for (int r = 0; r < reps; ++r) {
      if constexpr (Rust) value = FairwaySum(data.data(), data.size(), false);
      else value = SumArrayScalar(data.data(), data.size());
    }
    return value;
  }

  T Simd() {
    HWY_EXPORT_T(StockSumTable, SumArraySIMD<T>);
    T value{0};
    for (int r = 0; r < reps; ++r) {
      if constexpr (Rust) value = FairwaySum(data.data(), data.size(), true);
      else value = HWY_DYNAMIC_DISPATCH_T(StockSumTable)(data.data(), data.size());
    }
    return value;
  }

  static double Once(void* raw) {
    auto& s = *static_cast<SumCase*>(raw);
    const double start = platform::Now();
    const T value = s.simd ? s.Simd() : s.Scalar();
    const double elapsed = platform::Now() - start;
    if (s.simd) s.vector = value;
    else s.scalar = value;
    return elapsed;
  }

  static bool Verify(void* raw) {
    auto& s = *static_cast<SumCase*>(raw);
    if (!s.simd) s.vector = s.Simd();
    if constexpr (IsFloat<T>()) {
      return ScalarAbs(s.scalar - s.vector) <= 1e-1;
    } else {
      return s.scalar == s.vector;
    }
  }

  static void Drop(void* raw) {
    delete static_cast<SumCase*>(raw);
  }
};

template <class T, bool Rust>
SumTutorialBench Setup(bool simd) {
#include "pinned_sum_tutorial_counts.inc"
#include "pinned_sum_tutorial_input.inc"
  using Case = SumCase<T, Rust>;
  std::unique_ptr<Case> s(new Case{std::move(data), reps, simd});
  if (simd) s->scalar = s->Scalar();
  return {s.release(), &Case::Once, &Case::Verify, &Case::Drop};
}
}  // namespace

extern "C" bool fairway_sum_tutorial_prepare(int64_t target, bool integer, bool simd,
                                            bool rust, SumTutorialBench* result) {
  if (!(SupportedTargets() & target) ||
      (rust && fairway_tutorial_native_target() != target)) return false;
  SetSupportedTargetsForTest(target);
  if (integer) *result = rust ? Setup<int32_t, true>(simd) : Setup<int32_t, false>(simd);
  else *result = rust ? Setup<float, true>(simd) : Setup<float, false>(simd);
  return true;
}
}  // namespace hwy
