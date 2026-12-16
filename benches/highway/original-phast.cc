// Pinned PHast test cases with a Rust construction and query boundary.
#include <cstring>
#include <memory>
#include <type_traits>
#include "hwy/base.h"
#ifndef HWY_DISABLED_TARGETS
#define HWY_DISABLED_TARGETS (HWY_SSE2 | HWY_SSSE3 | HWY_SSE4)
#endif
#include "hwy/contrib/thread_pool/thread_pool.h"
#include "hwy/contrib/sort/vqsort.h"
#include "hwy/nanobenchmark.h"
#include "hwy/profiler.h"
#include "hwy/timer.h"

#ifndef FAIRWAY_PHAST_ABI
#define FAIRWAY_PHAST_ABI
struct PhastReport {
  size_t slots = 0, seed_bytes = 0, config_idx = 0, attempt_idx = 0;
};
extern "C" {
uint32_t fairway_phast_placement(size_t, size_t, uint32_t, uint32_t);
#define FAIRWAY_PHAST_DECLARE(T, N)                                                \
  void* fairway_phast##N##_make(const T*, size_t, size_t, size_t, PhastReport*);    \
  void fairway_phast##N##_drop(void*);                                             \
  uint32_t fairway_phast##N##_query(const void*, T);                                \
  void fairway_phast##N##_batch(const void*, const T*, uint32_t*, size_t)
FAIRWAY_PHAST_DECLARE(uint32_t, 32);
FAIRWAY_PHAST_DECLARE(uint64_t, 64);
#undef FAIRWAY_PHAST_DECLARE
}
#endif

#undef HWY_TARGET_INCLUDE
#define HWY_TARGET_INCLUDE "original-phast.cc"
#include "hwy/foreach_target.h"
#include "hwy/contrib/algo/find-inl.h"
#include "hwy/contrib/hash/hash-inl.h"
#include "hwy/contrib/random/random-inl.h"
#include "hwy/highway.h"
#include "hwy/tests/test_util-inl.h"

HWY_BEFORE_NAMESPACE();
namespace hwy {
namespace HWY_NAMESPACE {
namespace {
struct PhastData : PhastReport {
  std::shared_ptr<void> table;
  size_t NumSlots() const { return slots; }
  size_t AllocatedBytes(size_t payload_bytes) const {
    return slots * payload_bytes + seed_bytes;
  }
};

template <class K>
PhastData BuildPhast(Span<const K> keys, size_t payload, ThreadPool& pool) {
  PhastData data;
  if constexpr (std::is_same_v<K, uint32_t>) {
    data.table = std::shared_ptr<void>(
        fairway_phast32_make(keys.data(), keys.size(), payload, pool.NumWorkers(), &data),
        fairway_phast32_drop);
  } else {
    data.table = std::shared_ptr<void>(
        fairway_phast64_make(keys.data(), keys.size(), payload, pool.NumWorkers(), &data),
        fairway_phast64_drop);
  }
  return data;
}

#if (HWY_TARGET != HWY_SCALAR && HWY_TARGET != HWY_EMU128) || HWY_IDE
struct PhastPlacement {
  uint32_t num_slice_offsets, slice_mask;
  PhastPlacement(size_t slots, size_t length)
      : num_slice_offsets(static_cast<uint32_t>(slots - length + 1)),
        slice_mask(static_cast<uint32_t>(length - 1)) {}
};

template <class D>
auto DemoteTag32(D d) {
  if constexpr (sizeof(TFromD<D>) == 4) return d;
  else return Rebind<uint32_t, D>();
}

template <class K>
class PhastT {
 public:
  explicit PhastT(PhastData data) : data_(std::move(data)) {
    HWY_ASSERT_M(data_.NumSlots() > 0, "Build failed");
  }
  const PhastData& Data() const { return data_; }

  uint32_t operator()(K key) const {
    if constexpr (std::is_same_v<K, uint32_t>)
      return fairway_phast32_query(data_.table.get(), key);
    else
      return fairway_phast64_query(data_.table.get(), key);
  }

  template <class D, class V, class R>
  void operator()(D d, V first, V second, R& out0, R& out1) const {
    HWY_ALIGN K keys[2 * MaxLanes(d)];
    HWY_ALIGN uint32_t indices[2 * MaxLanes(d)];
    const size_t lanes = Lanes(d);
    Store(first, d, keys);
    Store(second, d, keys + lanes);
    if constexpr (std::is_same_v<K, uint32_t>)
      fairway_phast32_batch(data_.table.get(), keys, indices, 2 * lanes);
    else
      fairway_phast64_batch(data_.table.get(), keys, indices, 2 * lanes);
    const auto narrowed = DemoteTag32(d);
    out0 = Load(narrowed, indices);
    out1 = Load(narrowed, indices + lanes);
  }

  static uint32_t PosFromHashAndSeed(const PhastPlacement& pp, uint32_t hash, uint32_t seed) {
    return fairway_phast_placement(static_cast<size_t>(pp.num_slice_offsets) + pp.slice_mask,
                                    static_cast<size_t>(pp.slice_mask) + 1, hash, seed);
  }

 private:
  PhastData data_;
};

using Phast = PhastT<uint32_t>;

template <class K>
PhastT<K> MakePhast(Span<K> keys, size_t payload, ThreadPool& pool) {
  return PhastT<K>(BuildPhast(Span<const K>(keys.data(), keys.size()), payload, pool));
}
#endif

#include "pinned_phast_cases.inc"

void EmptyKeysReturnEmpty() {
#include "pinned_phast_empty.inc"
}
}  // namespace

void RunOriginalPhast(bool placement_only) {
  if (!placement_only) EmptyKeysReturnEmpty();
  TestSliceInvariant();
  TestDisjointSlicesNeverCollide();
  TestSliceBoundIsTight();
  if (!placement_only) {
    TestQueryConsistency();
    TestMultipleSizes();
  }
}
}  // namespace HWY_NAMESPACE
}  // namespace hwy
HWY_AFTER_NAMESPACE();

#if HWY_ONCE
namespace hwy {
HWY_EXPORT(RunOriginalPhast);
void DispatchOriginalPhast(bool placement_only) {
  HWY_DYNAMIC_DISPATCH(RunOriginalPhast)(placement_only);
}
}  // namespace hwy
int main(int argc, char** argv) {
  if (argc != 2) return 2;
  const int64_t target = std::strcmp(argv[1], "AVX2") == 0 ? HWY_AVX2 :
      std::strcmp(argv[1], "AVX3_ZEN4") == 0 ? HWY_AVX3_ZEN4 :
      std::strcmp(argv[1], "NEON") == 0 ? HWY_NEON :
      std::strcmp(argv[1], "SVE2-placement") == 0 ? HWY_SVE2 : 0;
  if (!(target & HWY_TARGETS & hwy::SupportedTargets())) return 3;
  hwy::SetSupportedTargetsForTest(target);
  hwy::DispatchOriginalPhast(target == HWY_SVE2);
  return 0;
}
#endif
