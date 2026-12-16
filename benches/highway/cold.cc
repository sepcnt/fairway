// Cold-only timing of the pinned BenchAllColdSort. Run in isolation before
// any warm benchmark; keep the original pause outside the measured interval.
#undef HWY_TARGET_INCLUDE
#define HWY_TARGET_INCLUDE "cold.cc"
#include "hwy/foreach_target.h"
#include "hwy/highway.h"

#include <cstddef>
#include <cstdint>

#include "hwy/contrib/sort/vqsort.h"
#include "hwy/contrib/thread_pool/futex.h"
#include "hwy/nanobenchmark.h"
#include "hwy/tests/test_util.h"
#include "hwy/timer.h"

using Direct = void (*)(uint32_t, uint32_t, bool, void*, size_t, size_t);

HWY_BEFORE_NAMESPACE();
namespace hwy {
namespace HWY_NAMESPACE {
namespace {

double ColdSamples(uint64_t samples, Direct fairway) {
  constexpr size_t kSize = 10 * 1000;
  double elapsed = 0.0;
  for (uint64_t sample = 0; sample < samples; ++sample) {
    HWY_ASSERT(hwy::GetGeneratorState() != nullptr);
    hwy::RandomState rng(static_cast<uint64_t>(hwy::Unpredictable1() * 129));
    HWY_ALIGN uint64_t items[kSize];
    for (size_t i = 0; i < kSize; ++i) {
      items[i] = static_cast<uint64_t>(hwy::Unpredictable1());
    }
    items[hwy::Random32(&rng) % kSize] =
        static_cast<uint64_t>(hwy::Unpredictable1() + 1);

    const auto ticks = fairway ? [&] {
      const auto start = hwy::timer::Start();
      fairway(4, 0, false, items, kSize, 0);
      return hwy::timer::Stop() - start;
    }() : [&] {
      const auto start = hwy::timer::Start();
      hwy::VQSort(items, kSize, hwy::SortAscending());
      return hwy::timer::Stop() - start;
    }();
    elapsed += static_cast<double>(ticks) /
               hwy::platform::InvariantTicksPerSecond();
    fprintf(stderr, "random output: %g\n",
            static_cast<double>(items[hwy::Random32(&rng) % kSize]));
    hwy::NanoSleep(100 * 1000 * 1000);
  }
  return elapsed;
}

}  // namespace
}  // namespace HWY_NAMESPACE
}  // namespace hwy
HWY_AFTER_NAMESPACE();

#if HWY_ONCE
namespace hwy {
HWY_EXPORT(ColdSamples);

extern "C" bool fairway_hwy_cold_available() {
  char cpu100[100];
  return platform::HaveTimerStop(cpu100);
}

extern "C" double fairway_hwy_cold_samples(uint64_t samples, Direct fairway) {
  return HWY_DYNAMIC_DISPATCH(ColdSamples)(samples, fairway);
}
}  // namespace hwy
#endif
