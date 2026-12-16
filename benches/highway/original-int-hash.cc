// Preserve the original integer-hash fixtures; forward only hash operations.
#include <cmath>
#include <cstring>
#include <limits>
#include <type_traits>
#include <vector>

#include "hwy/base.h"
#ifndef HWY_DISABLED_TARGETS
#define HWY_DISABLED_TARGETS (HWY_SSE2 | HWY_SSSE3 | HWY_SSE4)
#endif
#include "hwy/nanobenchmark.h"
#include "hwy/stats.h"

#undef HWY_TARGET_INCLUDE
#define HWY_TARGET_INCLUDE "original-int-hash.cc"
#include "hwy/foreach_target.h"
#include "hwy/bit_set.h"
#include "hwy/contrib/random/random-inl.h"
#include "hwy/contrib/sort/vqsort.h"
#include "hwy/contrib/thread_pool/thread_pool.h"
#include "hwy/highway.h"
#include "hwy/tests/test_util-inl.h"

extern "C" void fairway_original_int_hash(uint32_t, uint32_t, uint64_t, void*, size_t);

HWY_BEFORE_NAMESPACE();
namespace hwy {
namespace HWY_NAMESPACE {
namespace {
#include "original-int-hash-forwarding.h"

#include "pinned_int_hash_enum.inc"
#include "pinned_int_hash_cases.inc"
}  // namespace

void RunOriginalIntegerHash() {
  TestAllAvalanche();
  TestAllBias();
  TestAllBuckets();
  TestAllBijection();
  TestAllLanesEqual();
  TestAllEdgeCases();
  TestAllEdgeCases64();
  TestAllBijection64();
  TestAllMasked();
}
}  // namespace HWY_NAMESPACE
}  // namespace hwy
HWY_AFTER_NAMESPACE();

#if HWY_ONCE
namespace hwy {
HWY_EXPORT(RunOriginalIntegerHash);
void DispatchOriginalIntegerHash() {
  HWY_DYNAMIC_DISPATCH(RunOriginalIntegerHash)();
}
}  // namespace hwy

int main(int argc, char** argv) {
  if (argc != 2) return 2;
  const int64_t target = std::strcmp(argv[1], "AVX2") == 0 ? HWY_AVX2 :
      std::strcmp(argv[1], "AVX3_ZEN4") == 0 ? HWY_AVX3_ZEN4 :
      std::strcmp(argv[1], "NEON") == 0 ? HWY_NEON : 0;
  if (!(target & HWY_TARGETS & hwy::SupportedTargets())) return 3;
  hwy::SetSupportedTargetsForTest(target);
  hwy::DispatchOriginalIntegerHash();
  return 0;
}
#endif
