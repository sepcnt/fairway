// Preserve the pinned bench_parallel.cc workload at one worker only.
// Keep the original pool handoff and Highway worker body in the measurement.
#include <condition_variable>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

#include "hwy/timer.h"

#undef HWY_TARGET_INCLUDE
#define HWY_TARGET_INCLUDE "stock-single.cc"
#include "hwy/foreach_target.h"

#include "hwy/aligned_allocator.h"
#include "hwy/contrib/sort/algo-inl.h"

using StockDirect = void (*)(uint32_t, uint32_t, bool, void*, size_t, size_t);

HWY_BEFORE_NAMESPACE();
namespace hwy {
namespace HWY_NAMESPACE {
namespace {

#include "pinned_stock_worker.inc"

bool StockSingleAvailable() {
  return !HWY_ARCH_X86 || (HWY_TARGET == HWY_AVX2 || HWY_TARGET == HWY_AVX3 ||
                          HWY_TARGET == HWY_AVX3_ZEN4 ||
                          HWY_TARGET == HWY_AVX3_SPR);
}

template <bool kFairway>
double StockSingleSamplesImpl(uint64_t samples, StockDirect fairway) {
  constexpr size_t kSortWorkers = 1;
  // The pinned pool requires requested workers < pool size. The extra
  // worker participates only in the handoff, never in the sort.
  ThreadPool pool(kSortWorkers + 1);
  detail::SharedTraits<detail::TraitsLane<detail::OrderAscending<int64_t>>> st;
  const size_t num_keys = size_t{100} * 1000 * 1000;
  const Dist dist = Dist::kUniform32;
  SharedState shared;
  double elapsed = 0.0;
  for (uint64_t sample = 0; sample < samples; ++sample) {
    const Timestamp start;
    pool.RunOnThreads(kSortWorkers, [=, &shared](size_t thread) {
      if constexpr (kFairway) {
        auto aligned = AllocateAligned<int64_t>(num_keys);
        (void)GenerateInput(dist, aligned.get(), num_keys);
        const Timestamp worker_start;
        fairway(5, 0, false, aligned.get(), num_keys, 0);
        HWY_ASSERT(aligned[0] < aligned[num_keys - 1]);
      } else {
        RunWithoutVerify(st, dist, num_keys, Algo::kVQSort, shared, thread);
      }
    });
    elapsed += SecondsSince(start);
  }
  return elapsed;
}

double StockSingleSamples(uint64_t samples, StockDirect fairway) {
  if (fairway) return StockSingleSamplesImpl<true>(samples, fairway);
  return StockSingleSamplesImpl<false>(samples, fairway);
}

}  // namespace
}  // namespace HWY_NAMESPACE
}  // namespace hwy
HWY_AFTER_NAMESPACE();

#if HWY_ONCE
namespace hwy {
HWY_EXPORT(StockSingleAvailable);
HWY_EXPORT(StockSingleSamples);

extern "C" bool fairway_hwy_stock_single_available() {
  return HWY_DYNAMIC_DISPATCH(StockSingleAvailable)();
}

extern "C" double fairway_hwy_stock_single_samples(uint64_t samples,
                                                   StockDirect fairway) {
  return HWY_DYNAMIC_DISPATCH(StockSingleSamples)(samples, fairway);
}
}  // namespace hwy
#endif
