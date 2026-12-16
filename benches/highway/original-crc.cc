// Forward the pinned CRC correctness groups without changing their bodies.
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

#undef HWY_TARGET_INCLUDE
#define HWY_TARGET_INCLUDE "original-crc.cc"
#include "hwy/foreach_target.h"
#include "hwy/highway.h"
#include "hwy/tests/test_util-inl.h"

extern "C" uint64_t fairway_original_crc64(const uint8_t*, size_t, uint64_t);

HWY_BEFORE_NAMESPACE();
namespace hwy {
namespace HWY_NAMESPACE {
namespace {
namespace crc {
uint64_t Crc64Xz(const uint8_t* input, size_t size, uint64_t previous = 0) {
  return fairway_original_crc64(input, size, previous);
}
}  // namespace crc
#include "pinned_crc_cases.inc"
}  // namespace

void RunOriginalCrc() {
  TestCheckValue();
  TestAgainstReference();
  TestStreaming();
}
}  // namespace HWY_NAMESPACE
}  // namespace hwy
HWY_AFTER_NAMESPACE();

#if HWY_ONCE
namespace hwy {
HWY_EXPORT(RunOriginalCrc);
void DispatchOriginalCrc() { HWY_DYNAMIC_DISPATCH(RunOriginalCrc)(); }
}  // namespace hwy

int main(int argc, char** argv) {
  if (argc != 2) return 2;
  const int64_t target = std::strcmp(argv[1], "AVX2") == 0 ? HWY_AVX2 :
      std::strcmp(argv[1], "AVX3_ZEN4") == 0 ? HWY_AVX3_ZEN4 :
      std::strcmp(argv[1], "NEON") == 0 ? HWY_NEON :
      std::strcmp(argv[1], "SVE2") == 0 ? HWY_SVE2 :
      std::strcmp(argv[1], "WASM") == 0 ? HWY_WASM :
      std::strcmp(argv[1], "SCALAR") == 0 ? HWY_SCALAR : 0;
  if (!(target & HWY_TARGETS & hwy::SupportedTargets())) return 3;
  hwy::SetSupportedTargetsForTest(target);
  hwy::DispatchOriginalCrc();
  return 0;
}
#endif
