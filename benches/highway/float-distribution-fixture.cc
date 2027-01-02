// The pinned example's original generator, verification, and repeated calls.
#include <memory>
#include <utility>

#define main PinnedFloatDistributionMain
#include "hwy/examples/float_distribution.cc"
#undef main

extern "C" int64_t fairway_tutorial_native_target();
extern "C" size_t fairway_float_distribution(const float*, size_t, float, uint8_t*, bool);

struct DistributionBench {
  void* state;
  double (*once)(void*);
  void (*drop)(void*);
};

namespace hwy {
namespace {
template <bool Rust, bool Simd>
size_t Distribution(const float* in, size_t len, float threshold,
                    uint8_t exp, uint8_t* out) {
  if constexpr (Rust) {
    return fairway_float_distribution(in, len, threshold, out, Simd);
  } else if constexpr (Simd) {
    return HWY_DYNAMIC_DISPATCH(FloatDistributionSIMD)(in, len, exp, out);
  } else {
    return FloatDistributionScalar(in, len, threshold, out);
  }
}

template <bool Rust, bool Simd>
struct Case {
  AlignedVector<float> input;
  AlignedVector<uint8_t> output;
  int repeats;
  float threshold;
  uint8_t exp;
  size_t written = 0;

  static double Once(void* raw) {
    auto& s = *static_cast<Case*>(raw);
    const double start = platform::Now();
    size_t written = 0;
    for (int r = 0; r < s.repeats; ++r) {
      written = Distribution<Rust, Simd>(s.input.data(), s.input.size(),
                                         s.threshold, s.exp, s.output.data());
    }
    const double elapsed = platform::Now() - start;
    s.written = written;
    return elapsed;
  }
  static void Drop(void* raw) { delete static_cast<Case*>(raw); }
};

template <bool Rust, bool Simd>
DistributionBench Prepare() {
  // Benchmark input must follow the same validation draws from the PRNG.
  const auto Verify = [](const float*, size_t, float) { return true; };
  DistributionBench result{};
  const auto setup = [&]() -> int {
#include "pinned_distribution_inputs.inc"
#include "pinned_distribution_bench.inc"
    using Bench = Case<Rust, Simd>;
    auto s = std::make_unique<Bench>(Bench{std::move(bench_in), std::move(bench_out),
                                         reps, bench_threshold, bench_threshold_val});
    result = {s.release(), &Bench::Once, &Bench::Drop};
    return 0;
  };
  if (setup() != 0) return {};
  return result;
}
}  // namespace

#include "pinned_distribution_verify.inc"

extern "C" bool fairway_distribution_accept(int64_t target, bool rust, bool simd) {
  if (!(SupportedTargets() & target) ||
      (rust && fairway_tutorial_native_target() != target)) return false;
  SetSupportedTargetsForTest(target);
  auto Verify = [&](const float* in, size_t count, float threshold) {
    return rust ? VerifyFairway(in, count, threshold, simd)
                : hwy::Verify(in, count, threshold);
  };
  const auto validate = [&]() -> int {
#include "pinned_distribution_inputs.inc"
    return 0;
  };
  return validate() == 0;
}

extern "C" bool fairway_distribution_prepare(int64_t target, bool simd, bool rust,
                                              DistributionBench* result) {
  if (!(SupportedTargets() & target) ||
      (rust && fairway_tutorial_native_target() != target)) return false;
  SetSupportedTargetsForTest(target);
  *result = rust ? (simd ? Prepare<true, true>() : Prepare<true, false>())
                 : (simd ? Prepare<false, true>() : Prepare<false, false>());
  return result->state != nullptr;
}
}  // namespace hwy
