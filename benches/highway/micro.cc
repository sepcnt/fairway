// Optional SORT_BENCH_BASE_AND_PARTITION cases of pinned bench_sort.cc.
#undef HWY_TARGET_INCLUDE
#define HWY_TARGET_INCLUDE "micro.cc"
#include "hwy/foreach_target.h"

#include "hwy/contrib/sort/algo-inl.h"
#include "hwy/contrib/sort/result-inl.h"
#include "hwy/contrib/sort/sorting_networks-inl.h"
#include "hwy/contrib/sort/traits128-inl.h"
#include "hwy/print-inl.h"
#include "hwy/tests/test_util.h"
#include "hwy/timer.h"

namespace fairway_micro {
using Base = void (*)(uint32_t, uint32_t, bool, void*, size_t, size_t);
using Partition = void (*)(uint32_t, bool, void*, size_t, const void*);
}  // namespace fairway_micro

HWY_BEFORE_NAMESPACE();
namespace hwy {
namespace HWY_NAMESPACE {
namespace {
#if VQSORT_ENABLED
template <uint32_t kKind, class Traits, bool kFairway>
double BaseSamples(uint64_t samples, fairway_micro::Base fairway) {
  using Lane = typename Traits::LaneType;
  using Order = typename Traits::Order;
  const SortTag<Lane> d;
  detail::SharedTraits<Traits> st;
  const size_t N = Lanes(d);
  const size_t num_lanes = SortConstants::BaseCaseNumLanes(N);
  const size_t num_keys = num_lanes / st.LanesPerKey();
  auto keys = AllocateAligned<Lane>(num_lanes);
  auto scratch = AllocateAligned<Lane>(num_lanes + N);
  constexpr size_t kMul = AdjustedReps(600);
  double elapsed = 0.0;
  double sum = 0.0;
  for (uint64_t sample = 0; sample < samples; ++sample) {
    const auto stats = GenerateInput(Dist::kUniform32, keys.get(), num_lanes);
    const Timestamp start;
    for (size_t i = 0; i < kMul; ++i) {
      if constexpr (kFairway) {
        fairway(kKind, 0, !Order::IsAscending(), keys.get(), num_keys, 0);
      } else {
        detail::BaseCase(d, st, keys.get(), num_lanes, scratch.get());
      }
      sum += static_cast<double>(keys[0]);
    }
    elapsed += SecondsSince(start);
    SortOrderVerifier<Traits>()(Algo::kVQSort, stats, keys.get(), num_keys,
                                num_keys);
  }
  HWY_ASSERT(sum < 1E99);
  return elapsed;
}

template <uint32_t kKind, class Traits, bool kFairway>
double PartitionSamples(uint64_t samples, fairway_micro::Partition fairway) {
  using Lane = typename Traits::LaneType;
  using Order = typename Traits::Order;
  const SortTag<Lane> d;
  detail::SharedTraits<Traits> st;
  const size_t num_lanes = size_t{1} << AdjustedLog2Reps(20);
  auto keys = AllocateAligned<Lane>(num_lanes);
  HWY_ALIGN Lane buf[SortConstants::BufBytes<Lane>(HWY_MAX_BYTES) / sizeof(Lane)];
  uint64_t* state = GetGeneratorState();
  double elapsed = 0.0;
  double sum = 0.0;
  for (uint64_t sample = 0; sample < samples; ++sample) {
    (void)GenerateInput(Dist::kUniform8, keys.get(), num_lanes);
    detail::DrawSamples(d, st, keys.get(), num_lanes, buf, state);
    detail::SortSamples(d, st, buf);
    const auto pivot = detail::ChoosePivotByRank(d, st, buf);
    if constexpr (kFairway) {
      HWY_ALIGN Lane pivot_lanes[MaxLanes(d)];
      Store(pivot, d, pivot_lanes);
      const Timestamp start;
      fairway(kKind, !Order::IsAscending(), keys.get(), num_lanes - 1, pivot_lanes);
      elapsed += SecondsSince(start);
    } else {
      const Timestamp start;
      detail::Partition(d, st, keys.get(), num_lanes - 1, pivot, buf);
      elapsed += SecondsSince(start);
    }
    sum += static_cast<double>(keys[num_lanes / 2]);
  }
  HWY_ASSERT(sum != 999999);
  return elapsed;
}

template <bool kFairway>
double RunBase(uint32_t kind, uint64_t samples, fairway_micro::Base fairway) {
  using namespace detail;
  switch (kind) {
    case 7: return BaseSamples<7, TraitsLane<OrderAscending<float>>, kFairway>(samples, fairway);
    case 5: return BaseSamples<5, TraitsLane<OrderDescending<int64_t>>, kFairway>(samples, fairway);
    case 9: return BaseSamples<9, Traits128<OrderAscending128>, kFairway>(samples, fairway);
    default: HWY_UNREACHABLE;
  }
}

template <bool kFairway>
double RunPartition(uint32_t kind, uint64_t samples, fairway_micro::Partition fairway) {
  using namespace detail;
  switch (kind) {
    case 7: return PartitionSamples<7, TraitsLane<OrderDescending<float>>, kFairway>(samples, fairway);
    case 3: return PartitionSamples<3, TraitsLane<OrderDescending<int32_t>>, kFairway>(samples, fairway);
    case 5: return PartitionSamples<5, TraitsLane<OrderDescending<int64_t>>, kFairway>(samples, fairway);
    case 9: return PartitionSamples<9, Traits128<OrderAscending128>, kFairway>(samples, fairway);
    case 11: return PartitionSamples<11, Traits128<OrderAscendingKV128>, kFairway>(samples, fairway);
    default: HWY_UNREACHABLE;
  }
}
#endif

uint32_t MicroFlags() {
#if VQSORT_ENABLED
  if (HWY_TARGET == HWY_SSSE3) return 0;
  return (HWY_TARGET == HWY_SSE4 ? 0 : 1) | 2;
#else
  return 0;
#endif
}

double MicroBase(uint32_t kind, uint64_t samples, fairway_micro::Base fairway) {
#if VQSORT_ENABLED
  return fairway ? RunBase<true>(kind, samples, fairway)
                 : RunBase<false>(kind, samples, fairway);
#else
  (void)kind; (void)samples; (void)fairway;
  return -1.0;
#endif
}

double MicroPartition(uint32_t kind, uint64_t samples, fairway_micro::Partition fairway) {
#if VQSORT_ENABLED
  return fairway ? RunPartition<true>(kind, samples, fairway)
                 : RunPartition<false>(kind, samples, fairway);
#else
  (void)kind; (void)samples; (void)fairway;
  return -1.0;
#endif
}

}  // namespace
}  // namespace HWY_NAMESPACE
}  // namespace hwy
HWY_AFTER_NAMESPACE();

#if HWY_ONCE
namespace hwy {
HWY_EXPORT(MicroFlags);
HWY_EXPORT(MicroBase);
HWY_EXPORT(MicroPartition);

extern "C" uint32_t fairway_hwy_micro_flags() {
  return HWY_DYNAMIC_DISPATCH(MicroFlags)();
}
extern "C" double fairway_hwy_micro_base(uint32_t kind, uint64_t samples,
                                          fairway_micro::Base fairway) {
  return HWY_DYNAMIC_DISPATCH(MicroBase)(kind, samples, fairway);
}
extern "C" double fairway_hwy_micro_partition(uint32_t kind, uint64_t samples,
                                               fairway_micro::Partition fairway) {
  return HWY_DYNAMIC_DISPATCH(MicroPartition)(kind, samples, fairway);
}
}  // namespace hwy
#endif
