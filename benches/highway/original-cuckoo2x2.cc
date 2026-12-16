// Exact pinned Cuckoo2x2 correctness source; forward only table operations.
#include <cstring>
#include <memory>
#include "hwy/base.h"
#ifndef HWY_DISABLED_TARGETS
#define HWY_DISABLED_TARGETS (HWY_SSE2 | HWY_SSSE3 | HWY_SSE4)
#endif
#include "hwy/contrib/thread_pool/thread_pool.h"
#include "hwy/nanobenchmark.h"
#include "hwy/profiler.h"
#include "hwy/timer.h"

#undef HWY_TARGET_INCLUDE
#define HWY_TARGET_INCLUDE "original-cuckoo2x2.cc"
#include "hwy/foreach_target.h"
#include "hwy/contrib/hash/hash-inl.h"
#include "hwy/highway.h"
#include "hwy/tests/test_util-inl.h"

#ifndef FAIRWAY_CUCKOO2X2_ABI
#define FAIRWAY_CUCKOO2X2_ABI
struct Cuckoo2x2Metadata {
  size_t buckets, config_idx, attempt_idx;
  size_t NumBuckets() const { return buckets; }
  size_t AllocatedBytes() const { return buckets * sizeof(uint32_t); }
};
extern "C" {
void* fairway_cuckoo2x2_make(const uint32_t*, size_t, size_t, Cuckoo2x2Metadata*);
void fairway_cuckoo2x2_drop(void*);
bool fairway_cuckoo2x2_contains(const void*, uint32_t);
uint64_t fairway_cuckoo2x2_missing(const void*, const uint32_t*, size_t);
}
#endif

HWY_BEFORE_NAMESPACE();
namespace hwy {
namespace HWY_NAMESPACE {
namespace {
#if (HWY_TARGET != HWY_SCALAR && HWY_TARGET != HWY_EMU128) || HWY_IDE
using Cuckoo2x2Data = ::Cuckoo2x2Metadata;

class Cuckoo2x2 {
 public:
  Cuckoo2x2(Span<const uint32_t> keys, ThreadPool& pool)
      : data_{}, handle_(fairway_cuckoo2x2_make(keys.data(), keys.size(),
                                               pool.NumWorkers(), &data_),
                         fairway_cuckoo2x2_drop) {
    HWY_ASSERT_M(handle_ != nullptr, "Build failed");
  }

  const Cuckoo2x2Data& Data() const { return data_; }
  bool Contains(uint32_t key) const {
    return fairway_cuckoo2x2_contains(handle_.get(), key);
  }

  template <class D>
  Mask<D> operator()(D d, Vec<D> v) const {
    HWY_ALIGN uint32_t keys[MaxLanes(d)];
    Store(v, d, keys);
    const uint64_t bits = fairway_cuckoo2x2_missing(handle_.get(), keys, Lanes(d));
    alignas(8) uint8_t mask[8];
    for (size_t i = 0; i < sizeof(mask); ++i) {
      mask[i] = static_cast<uint8_t>(bits >> (8 * i));
    }
    return LoadMaskBits(d, mask);
  }

 private:
  Cuckoo2x2Data data_;
  std::unique_ptr<void, decltype(&fairway_cuckoo2x2_drop)> handle_;
};

Cuckoo2x2 MakeCuckoo2x2(Span<const uint32_t> keys, ThreadPool& pool) {
  return Cuckoo2x2(keys, pool);
}
#endif

#include "pinned_cuckoo2x2_cases.inc"
}  // namespace

void RunOriginalCuckoo2x2() {
  TestScalarContains();
  TestSimdContains();
  TestMultipleSizes();
}
}  // namespace HWY_NAMESPACE
}  // namespace hwy
HWY_AFTER_NAMESPACE();

#if HWY_ONCE
namespace hwy {
HWY_EXPORT(RunOriginalCuckoo2x2);
void DispatchOriginalCuckoo2x2() {
  HWY_DYNAMIC_DISPATCH(RunOriginalCuckoo2x2)();
}
}  // namespace hwy
int main(int argc, char** argv) {
  if (argc != 2) return 2;
  const int64_t target = std::strcmp(argv[1], "AVX2") == 0 ? HWY_AVX2 :
      std::strcmp(argv[1], "AVX3_ZEN4") == 0 ? HWY_AVX3_ZEN4 :
      std::strcmp(argv[1], "NEON") == 0 ? HWY_NEON : 0;
  if (!(target & HWY_TARGETS & hwy::SupportedTargets())) return 3;
  hwy::SetSupportedTargetsForTest(target);
  hwy::DispatchOriginalCuckoo2x2();
  return 0;
}
#endif
