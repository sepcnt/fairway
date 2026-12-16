// Forward unmodified pinned Base64 tests to the Fairway public operations.
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

#undef HWY_TARGET_INCLUDE
#define HWY_TARGET_INCLUDE "original-base64.cc"
#include "hwy/foreach_target.h"
#include "hwy/highway.h"
#include "hwy/tests/test_util-inl.h"

extern "C" size_t fairway_original_base64_size(size_t);
extern "C" size_t fairway_original_base64_encode(const uint8_t*, size_t, uint8_t*);
extern "C" bool fairway_original_base64_decode(const uint8_t*, size_t, uint8_t*, size_t*);

HWY_BEFORE_NAMESPACE();
namespace hwy {
namespace HWY_NAMESPACE {
namespace {
size_t ForwardBase64Encode(const uint8_t* input, size_t size, char* output) {
  return fairway_original_base64_encode(input, size, reinterpret_cast<uint8_t*>(output));
}
bool ForwardBase64Decode(const char* input, size_t size, uint8_t* output, size_t* written) {
  return fairway_original_base64_decode(reinterpret_cast<const uint8_t*>(input), size, output, written);
}
#define Base64EncodedSize(...) fairway_original_base64_size(__VA_ARGS__)
#define Base64Encode(...) ForwardBase64Encode(__VA_ARGS__)
#define Base64Decode(...) ForwardBase64Decode(__VA_ARGS__)
#include "pinned_base64_cases.inc"
#undef Base64Decode
#undef Base64Encode
#undef Base64EncodedSize
}  // namespace

void RunOriginalBase64() {
  TestBase64KnownVectors();
  TestBase64Lengths();
  TestBase64Invalid();
  TestBase64OverflowBounds();
}
}  // namespace HWY_NAMESPACE
}  // namespace hwy
HWY_AFTER_NAMESPACE();

#if HWY_ONCE
namespace hwy {
HWY_EXPORT(RunOriginalBase64);
void DispatchOriginalBase64() { HWY_DYNAMIC_DISPATCH(RunOriginalBase64)(); }
}  // namespace hwy

int main(int argc, char** argv) {
  if (argc != 2) return 2;
  const int64_t target = std::strcmp(argv[1], "AVX2") == 0 ? HWY_AVX2 :
      std::strcmp(argv[1], "AVX3_ZEN4") == 0 ? HWY_AVX3_ZEN4 :
      std::strcmp(argv[1], "AVX3") == 0 ? HWY_AVX3 :
      std::strcmp(argv[1], "AVX3_SPR") == 0 ? HWY_AVX3_SPR :
      std::strcmp(argv[1], "NEON") == 0 ? HWY_NEON :
      std::strcmp(argv[1], "SVE2") == 0 ? HWY_SVE2 :
      std::strcmp(argv[1], "WASM") == 0 ? HWY_WASM :
      std::strcmp(argv[1], "SCALAR") == 0 ? HWY_SCALAR : 0;
  if (!(target & HWY_TARGETS & hwy::SupportedTargets())) return 3;
  hwy::SetSupportedTargetsForTest(target);
  hwy::DispatchOriginalBase64();
  return 0;
}
#endif
