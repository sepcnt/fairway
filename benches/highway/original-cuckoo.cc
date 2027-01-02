// Forward the pinned Cuckoo correctness operations to the Rust API.
#include <cstring>
#include <memory>
#include "hwy/base.h"
#ifndef HWY_DISABLED_TARGETS
#define HWY_DISABLED_TARGETS (HWY_SSE2 | HWY_SSSE3 | HWY_SSE4)
#endif
#include "hwy/nanobenchmark.h"
#include "hwy/timer.h"

#undef HWY_TARGET_INCLUDE
#define HWY_TARGET_INCLUDE "original-cuckoo.cc"
#include "hwy/foreach_target.h"
#include "hwy/contrib/hash/hash-inl.h"
#include "hwy/contrib/random/random-inl.h"
#include "hwy/highway.h"
#include "hwy/tests/test_util-inl.h"

#ifndef FAIRWAY_CUCKOO_ABI
#define FAIRWAY_CUCKOO_ABI
struct FairwayCuckooReport {
  size_t buckets, slots;
  uint32_t primary, attempts, greedy_remaining;
  size_t NumBuckets() const { return buckets; }
  size_t NumSlots() const { return slots; }
};
extern "C" {
void* fairway_cuckoo_build(const uint32_t*, size_t, double, size_t, size_t, bool,
                           uint32_t, uint32_t, bool, FairwayCuckooReport*);
void fairway_cuckoo_drop(void*);
bool fairway_cuckoo_pack(void*);
bool fairway_cuckoo_contains(const void*, uint32_t);
uint64_t fairway_cuckoo_miss(const void*, const uint32_t*, size_t);
}
#endif

HWY_BEFORE_NAMESPACE();
namespace hwy {
namespace HWY_NAMESPACE {
namespace {
#if (HWY_TARGET != HWY_SCALAR && HWY_TARGET != HWY_EMU128) || HWY_IDE
enum class CuckooBuildAlgo : uint32_t { kHopcroftKarp = 0, kMinCost = 1, kLocalSearch = 2 };
struct CuckooBuildArgs {
  double epsilon = 0.25;
  uint32_t max_attempts = 100;
  CuckooBuildAlgo algo = CuckooBuildAlgo::kHopcroftKarp;
  bool require_no_secondary = false;
};
struct CuckooBuildStats {
  bool success = false;
  uint32_t attempts = 0, global_seed = 0, num_primary = 0;
};

template <typename Hash = WeakTwoMul, size_t Width = 0, size_t Min = 1, bool Pow2 = true>
struct CuckooTraits {
  static constexpr size_t kBucketSize = Width ? Width : 64 / sizeof(typename Hash::LaneType);
  static constexpr size_t kMinBuckets = Min;
  static constexpr bool kPow2 = Pow2;
};

class CuckooTable {
 public:
  static constexpr uint32_t kEmpty = ~uint32_t{0};
  static constexpr size_t kMinBucketsU16 = 1 << 18;
  CuckooTable(void* p, FairwayCuckooReport report)
      : handle_(p, fairway_cuckoo_drop), report_(report) {}
  bool IsEmpty() const { return handle_ == nullptr; }
  const FairwayCuckooReport& GetConfig() const { return report_; }
  bool QueryOne(uint32_t key) const { return fairway_cuckoo_contains(handle_.get(), key); }
  bool QueryOneU16(uint32_t key) const { return QueryOne(key); }
  void BuildU16Slots() { packed_ = fairway_cuckoo_pack(handle_.get()); }
  bool HasU16Slots() const { return packed_; }

  template <bool Precompute = false, class D>
  Mask<D> QueryBatch(D d, const uint32_t* keys) const {
    const uint64_t bits = fairway_cuckoo_miss(handle_.get(), keys, Lanes(d));
    alignas(8) uint8_t mask[8];
    for (size_t i = 0; i < sizeof(mask); ++i) mask[i] = static_cast<uint8_t>(bits >> (i * 8));
    return LoadMaskBits(d, mask);
  }
  template <bool Precompute = false, class D>
  Mask<D> QueryBatchU16(D d, const uint32_t* keys) const {
    return QueryBatch<Precompute>(d, keys);
  }

 private:
  std::unique_ptr<void, decltype(&fairway_cuckoo_drop)> handle_;
  FairwayCuckooReport report_;
  bool packed_ = false;
};

template <class Traits>
CuckooTable CuckooBuild(Traits, Span<const uint32_t> keys,
                        const CuckooBuildArgs& args = {}, CuckooBuildStats* stats = nullptr) {
  FairwayCuckooReport report{};
  auto* data = fairway_cuckoo_build(keys.data(), keys.size(), args.epsilon,
      Traits::kBucketSize, Traits::kMinBuckets, Traits::kPow2,
      static_cast<uint32_t>(args.algo), args.max_attempts, args.require_no_secondary, &report);
  if (stats) {
    stats->success = data != nullptr;
    stats->attempts = data ? report.attempts : args.max_attempts;
    stats->global_seed = data ? report.attempts - 1 : 0;
    stats->num_primary = report.primary;
  }
  return CuckooTable(data, report);
}
#endif
#include "pinned_cuckoo_cases.inc"
}  // namespace

void RunOriginalCuckoo(bool non_power_of_two_only) {
  if (!non_power_of_two_only) {
    TestAllBuildSmall();
    TestAllBuildMedium();
    TestAllQueryCorrectness();
    TestAllBatchQuery();
    TestAllBatchQueryU16();
    TestAllEpsilonSweep();
    TestAllOptimizedBuild();
    TestAllBucketSizeSweep();
  }
  TestAllNonPow2Buckets();
}
}  // namespace HWY_NAMESPACE
}  // namespace hwy
HWY_AFTER_NAMESPACE();

#if HWY_ONCE
namespace hwy {
HWY_EXPORT(RunOriginalCuckoo);
void DispatchOriginalCuckoo(bool non_power_of_two_only) {
  HWY_DYNAMIC_DISPATCH(RunOriginalCuckoo)(non_power_of_two_only);
}
}
int main(int argc, char** argv) {
  if (argc != 2) return 2;
  const int64_t target = std::strcmp(argv[1], "AVX2") == 0 ? HWY_AVX2 :
      std::strcmp(argv[1], "AVX3_ZEN4") == 0 ? HWY_AVX3_ZEN4 :
      std::strcmp(argv[1], "NEON") == 0 ? HWY_NEON :
      std::strcmp(argv[1], "SVE2-nonpow2") == 0 ? HWY_SVE2 : 0;
  if (!(target & HWY_TARGETS & hwy::SupportedTargets())) return 3;
  hwy::SetSupportedTargetsForTest(target);
  hwy::DispatchOriginalCuckoo(target == HWY_SVE2);
  return 0;
}
#endif
