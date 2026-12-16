// Timing adaptation of pinned bench_parallel.cc. Its worker pool and
// Highway worker body are included verbatim from the selected checkout.
#include <condition_variable>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

#include "hwy/timer.h"

#undef HWY_TARGET_INCLUDE
#define HWY_TARGET_INCLUDE "parallel.cc"
#include "hwy/foreach_target.h"

#include "hwy/aligned_allocator.h"
#include "hwy/contrib/sort/algo-inl.h"

using ParallelDirect = void (*)(uint32_t, uint32_t, bool, void*, size_t,
                                size_t);

HWY_BEFORE_NAMESPACE();
namespace hwy {
namespace HWY_NAMESPACE {
namespace {

#include "pinned_parallel_worker.inc"

bool ParallelEnabled() {
  return !HWY_ARCH_X86 || (HWY_TARGET == HWY_AVX2 || HWY_TARGET == HWY_AVX3 ||
                          HWY_TARGET == HWY_AVX3_ZEN4 ||
                          HWY_TARGET == HWY_AVX3_SPR);
}

template <bool kFairway>
double ParallelSamplesImpl(size_t workers, uint64_t samples,
                           ParallelDirect fairway) {
  ThreadPool pool;
  detail::SharedTraits<detail::TraitsLane<detail::OrderAscending<int64_t>>> st;
  const size_t num_keys = size_t{100} * 1000 * 1000;
  const Dist dist = Dist::kUniform32;
  SharedState shared;
  double elapsed = 0.0;
  for (uint64_t sample = 0; sample < samples; ++sample) {
    const Timestamp start;
    pool.RunOnThreads(workers, [=, &shared](size_t thread) {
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

double ParallelSamples(size_t workers, uint64_t samples, ParallelDirect fairway) {
  if (fairway) return ParallelSamplesImpl<true>(workers, samples, fairway);
  return ParallelSamplesImpl<false>(workers, samples, fairway);
}

}  // namespace
}  // namespace HWY_NAMESPACE
}  // namespace hwy
HWY_AFTER_NAMESPACE();

#if HWY_ONCE
namespace hwy {
HWY_EXPORT(ParallelEnabled);
HWY_EXPORT(ParallelSamples);

extern "C" size_t fairway_hwy_parallel_threads() {
  return HWY_DYNAMIC_DISPATCH(ParallelEnabled)()
             ? std::thread::hardware_concurrency()
             : 0;
}

extern "C" double fairway_hwy_parallel_samples(
    size_t workers, uint64_t samples, ParallelDirect fairway) {
  return HWY_DYNAMIC_DISPATCH(ParallelSamples)(workers, samples, fairway);
}
}  // namespace hwy
#endif
