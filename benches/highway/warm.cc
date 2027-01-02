// Criterion timing boundary for the VQ rows of pinned bench_sort.cc.
// The generator, traits, baseline Run and direct verifier come from Highway.
#undef HWY_TARGET_INCLUDE
#define HWY_TARGET_INCLUDE "warm.cc"
#include "hwy/foreach_target.h"

#include <algorithm>
#include <array>
#include <vector>
#include <cstdint>
#include "hwy/contrib/sort/algo-inl.h"
#include "hwy/contrib/sort/result-inl.h"
#include "hwy/contrib/sort/sorting_networks-inl.h"
#include "hwy/contrib/sort/traits-inl.h"
#include "hwy/contrib/sort/traits128-inl.h"
#include "hwy/contrib/sort/vqargsort.h"
#include "hwy/timer.h"
#include "hwy/tests/test_util.h"
#include "hwy/print-inl.h"

namespace fairway_bench {
using Direct = void (*)(uint32_t, uint32_t, bool, void*, size_t, size_t);
using Indexed = void (*)(uint32_t, uint32_t, bool, bool, const void*, size_t,
                         size_t, uint64_t*, void*);
}  // namespace fairway_bench

HWY_BEFORE_NAMESPACE();
namespace hwy {
namespace HWY_NAMESPACE {
namespace {

#if VQSORT_ENABLED
template <uint32_t kKind, class Traits, bool kFairway>
double DirectSamples(size_t num_keys, Dist dist, uint64_t samples,
                     fairway_bench::Direct fairway) {
  using Order = typename Traits::Order;
  using Lane = typename Traits::LaneType;
  using Key = typename Traits::KeyType;
  constexpr size_t kSmallReps = 30;
  const size_t inner_reps = num_keys <= 128 ? kSmallReps : 1;
  detail::SharedTraits<Traits> st;
  const size_t num_lanes = num_keys * st.LanesPerKey();
  std::array<decltype(AllocateAligned<Lane>(num_lanes)), kSmallReps> aligned;
  for (size_t i = 0; i < inner_reps; ++i) {
    aligned[i] = AllocateAligned<Lane>(num_lanes);
  }
  SharedState shared;
  double elapsed = 0.0;
  for (uint64_t sample = 0; sample < samples; ++sample) {
    std::array<InputStats<Lane>, kSmallReps> stats;
    for (size_t i = 0; i < inner_reps; ++i) {
      stats[i] = GenerateInput(dist, aligned[i].get(), num_lanes);
    }
    const Timestamp start;
    for (size_t i = 0; i < inner_reps; ++i) {
      auto* keys = HWY_RCAST_ALIGNED(Key*, aligned[i].get());
      if constexpr (kFairway) {
        fairway(kKind, 0, !Order::IsAscending(), keys, num_keys, 0);
      } else {
        Run(Algo::kVQSort, keys, num_keys, shared, 0, 0, Order());
      }
    }
    elapsed += SecondsSince(start);
    for (size_t i = 0; i < inner_reps; ++i) {
      SortOrderVerifier<Traits>()(Algo::kVQSort, stats[i], aligned[i].get(),
                                  num_keys, num_keys);
    }
  }
  return elapsed;
}

template <uint32_t kKind, class Key, bool kFairway>
double IndexedSamples(size_t num_keys, Dist dist, uint64_t samples,
                      bool stable, fairway_bench::Indexed fairway) {
  using U = MakeUnsigned<Key>;
  auto bits = AllocateAligned<U>(num_keys);
  auto keys = AllocateAligned<Key>(num_keys);
  auto indices = AllocateAligned<uint64_t>(num_keys);
  auto scratch = AllocateAligned<uint128_t>(sizeof(Key) == 8 ? num_keys : 1);
  HWY_ASSERT(bits && keys && indices && scratch);
  // The Rust forwarding shim takes initialized indices; this happens once
  // outside the timer. Both sort APIs subsequently write the index array.
  for (size_t i = 0; i < num_keys; ++i) indices[i] = 0;

  const size_t inner_reps = num_keys <= 128 ? 30 : 1;
  double elapsed = 0.0;
  for (uint64_t sample = 0; sample < samples; ++sample) {
    (void)GenerateInput(dist, bits.get(), num_keys);
    for (size_t i = 0; i < num_keys; ++i) {
      keys[i] = IsFloat<Key>()
                    ? ConvertScalarTo<Key>(static_cast<MakeSigned<U>>(bits[i]))
                    : BitCastScalar<Key>(bits[i]);
    }

    const Timestamp start;
    for (size_t i = 0; i < inner_reps; ++i) {
      const SortAscending order;
      if constexpr (kFairway) {
        fairway(kKind, 0, false, stable, keys.get(), num_keys, 0, indices.get(), scratch.get());
      } else if constexpr (sizeof(Key) == 8) {
        if (stable) {
          VQStableArgSort(keys.get(), num_keys, indices.get(), scratch.get(),
                          order);
        } else {
          VQArgSort(keys.get(), num_keys, indices.get(), scratch.get(), order);
        }
      } else {
        if (stable) {
          VQStableArgSort(keys.get(), num_keys, indices.get(), order);
        } else {
          VQArgSort(keys.get(), num_keys, indices.get(), order);
        }
      }
    }
    elapsed += SecondsSince(start);
    for (size_t i = 1; i < num_keys; ++i) {
      const size_t prev = static_cast<size_t>(indices[i - 1]);
      HWY_ASSERT(!(keys[static_cast<size_t>(indices[i])] < keys[prev]));
    }
  }
  return elapsed;
}

template <bool kFairway>
double RunWarm(uint32_t kind, uint32_t operation, Dist dist, size_t n,
               uint64_t samples, fairway_bench::Direct direct,
               fairway_bench::Indexed indexed) {
  using detail::OrderAscending;
  using detail::OrderDescending;
  using detail::TraitsLane;
  if (operation != 0) {
    const bool stable = operation == 2;
    switch (kind) {
      case 3: return IndexedSamples<3, int32_t, kFairway>(n, dist, samples, stable, indexed);
      case 7: return IndexedSamples<7, float, kFairway>(n, dist, samples, stable, indexed);
#if HWY_HAVE_FLOAT64
      case 8: return IndexedSamples<8, double, kFairway>(n, dist, samples, stable, indexed);
#endif
      default: HWY_UNREACHABLE;
    }
  }

  switch (kind) {
    case 3: return DirectSamples<3, TraitsLane<OrderDescending<int32_t>>, kFairway>(n, dist, samples, direct);
    case 5: return DirectSamples<5, TraitsLane<OrderAscending<int64_t>>, kFairway>(n, dist, samples, direct);
#if HWY_HAVE_FLOAT16
    case 6: return DirectSamples<6, TraitsLane<OrderDescending<float16_t>>, kFairway>(n, dist, samples, direct);
#endif
    case 7: return DirectSamples<7, TraitsLane<OrderAscending<float>>, kFairway>(n, dist, samples, direct);
#if HWY_TARGET != HWY_SCALAR
    case 9: return DirectSamples<9, detail::Traits128<detail::OrderAscending128>, kFairway>(n, dist, samples, direct);
    case 11: return DirectSamples<11, detail::Traits128<detail::OrderAscendingKV128>, kFairway>(n, dist, samples, direct);
#endif
    default: HWY_UNREACHABLE;
  }
}
#endif

double WarmSamples(uint32_t kind, uint32_t operation, uint32_t dist, size_t n,
                   uint64_t samples, fairway_bench::Direct direct,
                   fairway_bench::Indexed indexed) {
#if VQSORT_ENABLED
  const auto distribution = static_cast<Dist>(dist);
  if (direct || indexed) {
    return RunWarm<true>(kind, operation, distribution, n, samples, direct, indexed);
  }
  return RunWarm<false>(kind, operation, distribution, n, samples, direct, indexed);
#else
  (void)kind;
  (void)operation;
  (void)dist;
  (void)n;
  (void)samples;
  (void)direct;
  (void)indexed;
  return -1.0;  // The upstream driver does not register a VQ row.
#endif
}

}  // namespace
}  // namespace HWY_NAMESPACE
}  // namespace hwy
HWY_AFTER_NAMESPACE();

#if HWY_ONCE
namespace hwy {
HWY_EXPORT(WarmSamples);
extern "C" double fairway_hwy_warm_samples(
    uint32_t kind, uint32_t operation, uint32_t dist, size_t n,
    uint64_t samples, fairway_bench::Direct direct,
    fairway_bench::Indexed indexed) {
  return HWY_DYNAMIC_DISPATCH(WarmSamples)(kind, operation, dist, n, samples,
                                          direct, indexed);
}
}  // namespace hwy
#endif

#if HWY_ONCE
namespace hwy {
namespace {
#define SORT_100M 0  // Default build of the pinned stock driver.
#include "pinned_sort_sizes.inc"
#undef SORT_100M
}  // namespace

extern "C" size_t fairway_hwy_warm_sizes(uint32_t mode, size_t* output,
                                         size_t capacity) {
  const auto sizes = SizesToBenchmark(static_cast<BenchmarkModes>(mode));
  if (output && capacity >= sizes.size()) {
    std::copy(sizes.begin(), sizes.end(), output);
  }
  return sizes.size();
}

extern "C" int64_t fairway_hwy_target_at(size_t index) {
  const auto targets = SupportedAndGeneratedTargets();
  return index < targets.size() ? targets[index] : 0;
}

extern "C" const char* fairway_hwy_target_name(int64_t target) {
  return TargetName(target);
}

extern "C" void fairway_hwy_set_target(int64_t target) {
  SetSupportedTargetsForTest(target);
}

extern "C" uint32_t fairway_hwy_warm_flags(int64_t target) {
  // BenchAllSort and BenchAllArgSort skip these x86 targets. A scalar build
  // does not compile VQSort, and the original 128-bit driver skips it.
  if ((HWY_SSE4 <= target && target <= HWY_SSE2 && Unpredictable1()) ||
      target == HWY_SCALAR) {
    return 0;
  }
  return 1 | (VQSortHaveFloat16() ? 2 : 0) |
         (VQSortHaveFloat64() ? 4 : 0) | 8;
}
}  // namespace hwy
#endif
