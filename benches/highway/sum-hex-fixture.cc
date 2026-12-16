// Only the pinned scalar-source timing is comparable; its SIMD loop
// reads the first full block repeatedly instead of advancing the input.
#include <memory>
#include <utility>

#define main PinnedSumHexMain
#include "hwy/examples/sum_hex.cc"
#undef main

extern "C" int64_t fairway_tutorial_native_target();
extern "C" int32_t fairway_sum_hex(const uint8_t*, size_t, bool);

struct SumHexBench {
  void* state;
  double (*once)(void*);
  void (*drop)(void*);
};

namespace hwy {
namespace {
#include "pinned_sum_hex_test.inc"

template <bool Rust>
struct Case {
  std::string input;
  int repeats;
  volatile int32_t checksum = 0;

  static double Once(void* raw) {
    auto& s = *static_cast<Case*>(raw);
    const double start = platform::Now();
    int32_t sum = 0;
    for (int r = 0; r < s.repeats; ++r) {
      if constexpr (Rust) {
        sum += fairway_sum_hex(reinterpret_cast<const uint8_t*>(s.input.data()), s.input.size(), false);
      } else {
        sum += SumHexScalar(s.input.data(), s.input.size());
      }
    }
    const double elapsed = platform::Now() - start;
    s.checksum = sum;
    return elapsed;
  }

  static void Drop(void* raw) { delete static_cast<Case*>(raw); }
};

template <bool Rust>
SumHexBench Prepare() {
#include "pinned_sum_hex_setup.inc"
  using Bench = Case<Rust>;
  auto s = std::make_unique<Bench>(Bench{std::move(bench_str), reps});
  return {s.release(), &Bench::Once, &Bench::Drop};
}

bool Select(int64_t target, bool rust) {
  if (!(SupportedTargets() & target) ||
      (rust && fairway_tutorial_native_target() != target)) return false;
  SetSupportedTargetsForTest(target);
  return true;
}
}  // namespace

extern "C" bool fairway_sum_hex_accept(int64_t target, bool rust, bool simd) {
  if (!Select(target, rust)) return false;
  const auto TestOne = [rust, simd](const std::string& test_str) {
    return rust ? TestFairway(test_str, simd) : hwy::TestOne(test_str);
  };
  const auto validate = [&]() -> int {
#include "pinned_sum_hex_cases.inc"
    return 0;
  };
  return validate() == 0;
}

extern "C" bool fairway_sum_hex_prepare(int64_t target, bool rust, SumHexBench* result) {
  if (!Select(target, rust)) return false;
  *result = rust ? Prepare<true>() : Prepare<false>();
  return true;
}
}  // namespace hwy
