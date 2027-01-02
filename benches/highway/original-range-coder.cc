// Reuse pinned correctness bodies; change only the range-coder call boundary.
#include <cstring>
#include <vector>

#undef HWY_TARGET_INCLUDE
#define HWY_TARGET_INCLUDE "original-range-coder.cc"
#include "hwy/foreach_target.h"
#include "hwy/highway.h"
#include "hwy/contrib/coder/range_coder.h"
#include "hwy/contrib/coder/range_coder-inl.h"
#include "hwy/tests/test_util-inl.h"

extern "C" bool fairway_range_cumulative(uint32_t*, size_t, uint32_t*);
extern "C" void fairway_range_table(const uint32_t*, size_t, uint32_t*);
extern "C" size_t fairway_range_encode(const uint8_t*, size_t, const uint32_t*,
                                       size_t, uint8_t*, size_t);
extern "C" bool fairway_range_decode(const uint8_t*, size_t, uint8_t*, size_t,
                                     const uint32_t*, bool);

HWY_BEFORE_NAMESPACE();
namespace hwy {
namespace HWY_NAMESPACE {
namespace {
namespace rc {
bool DecodeInterleaved(const uint8_t* src, size_t comp_size, uint8_t* dst,
                       size_t orig_size, const uint32_t* table) {
  return fairway_range_decode(src, comp_size, dst, orig_size, table, true);
}
}  // namespace rc

bool CreateCumulativeProbs(std::vector<uint32_t>& cumulative,
                           std::vector<uint32_t>& freq) {
  cumulative.resize(freq.size() + 1);
  return fairway_range_cumulative(freq.data(), freq.size(), cumulative.data());
}

void BuildDecodeTable(uint32_t symbols, const std::vector<uint32_t>& cumulative,
                      std::vector<uint32_t>& table) {
  table.resize(kRangeProbScale);
  fairway_range_table(cumulative.data(), symbols + 1, table.data());
}

void EncodeInterleaved(const std::vector<uint8_t>& data,
                       std::vector<uint8_t>& encoded,
                       const std::vector<uint32_t>& cumulative) {
  encoded.resize(3 * kRangeLanes + 2 * data.size() + 2);
  encoded.resize(fairway_range_encode(data.data(), data.size(), cumulative.data(),
                                      cumulative.size(), encoded.data(),
                                      encoded.size()));
}

bool DecodeInterleavedScalar(const uint8_t* src, size_t comp_size, uint8_t* dst,
                             size_t orig_size, const uint32_t* table) {
  return fairway_range_decode(src, comp_size, dst, orig_size, table, false);
}

#include "pinned_range_coder_cases.inc"
}  // namespace

void RunOriginalRangeCoder() {
  TestRoundTripSizes();
  TestRoundTripModels();
}
}  // namespace HWY_NAMESPACE
}  // namespace hwy
HWY_AFTER_NAMESPACE();

#if HWY_ONCE
namespace hwy {
HWY_EXPORT(RunOriginalRangeCoder);
void DispatchOriginalRangeCoder() {
  HWY_DYNAMIC_DISPATCH(RunOriginalRangeCoder)();
}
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
  hwy::DispatchOriginalRangeCoder();
  return 0;
}
#endif
