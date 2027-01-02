// This adapter substitutes only the three hash entry points.
#include <cstring>
#include <vector>

#undef HWY_TARGET_INCLUDE
#define HWY_TARGET_INCLUDE "original-highwayhash.cc"
#include "hwy/foreach_target.h"
#include "hwy/highway.h"
#include "hwy/tests/test_util-inl.h"

extern "C" void fairway_original_highwayhash(const uint64_t*, const uint8_t*,
                                             size_t, uint64_t*, size_t);

HWY_BEFORE_NAMESPACE();
namespace hwy {
namespace HWY_NAMESPACE {
namespace {
namespace hh {
HWY_MAYBE_UNUSED uint64_t HighwayHash64(const uint64_t* key, const uint8_t* input,
                                         size_t size) {
  uint64_t result;
  fairway_original_highwayhash(key, input, size, &result, 1);
  return result;
}

HWY_MAYBE_UNUSED void HighwayHash128(const uint64_t* key, const uint8_t* input,
                                      size_t size, uint64_t* result) {
  fairway_original_highwayhash(key, input, size, result, 2);
}

HWY_MAYBE_UNUSED void HighwayHash256(const uint64_t* key, const uint8_t* input,
                                      size_t size, uint64_t* result) {
  fairway_original_highwayhash(key, input, size, result, 4);
}
}  // namespace hh

#include "pinned_highwayhash_cases.inc"
}  // namespace

void RunOriginalHighwayHash() {
  TestGolden();
  TestLongInputs();
}
}  // namespace HWY_NAMESPACE
}  // namespace hwy
HWY_AFTER_NAMESPACE();

#if HWY_ONCE
namespace hwy {
HWY_EXPORT(RunOriginalHighwayHash);
void DispatchOriginalHighwayHash() { HWY_DYNAMIC_DISPATCH(RunOriginalHighwayHash)(); }
}  // namespace hwy

int main(int argc, char** argv) {
  if (argc != 2) return 2;
  const int64_t target = std::strcmp(argv[1], "AVX2") == 0 ? HWY_AVX2 :
      std::strcmp(argv[1], "AVX3_ZEN4") == 0 ? HWY_AVX3_ZEN4 :
      std::strcmp(argv[1], "NEON") == 0 ? HWY_NEON :
      std::strcmp(argv[1], "SVE2") == 0 ? HWY_SVE2 :
      std::strcmp(argv[1], "WASM") == 0 ? HWY_WASM : 0;
  if (!(target & HWY_TARGETS & hwy::SupportedTargets())) return 3;
  hwy::SetSupportedTargetsForTest(target);
  hwy::DispatchOriginalHighwayHash();
  return 0;
}
#endif
