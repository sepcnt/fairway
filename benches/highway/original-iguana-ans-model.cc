// Forward the unchanged original ANS32 correctness groups.
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

#undef HWY_TARGET_INCLUDE
#define HWY_TARGET_INCLUDE "original-iguana-ans-model.cc"
#include "hwy/foreach_target.h"
#include "hwy/contrib/iguana/ans.h"
#include "hwy/contrib/iguana/ans-inl.h"
#include "hwy/highway.h"
#include "hwy/tests/test_util-inl.h"

#ifndef FAIRWAY_ORIGINAL_IGUANA_ANS_MODEL_H_
#define FAIRWAY_ORIGINAL_IGUANA_ANS_MODEL_H_
extern "C" size_t fairway_original_ans_model(const uint8_t*, size_t, uint8_t*);
extern "C" size_t fairway_original_ans_dense(const uint8_t*, size_t, uint32_t*);

extern "C" size_t fairway_original_ans_encode(const uint8_t*, size_t, uint8_t*, size_t, size_t*);
extern "C" bool fairway_original_ans_decode(const uint8_t*, size_t, uint8_t*, size_t);

namespace hwy {
namespace iguana {
inline bool& ForwardFairwayEncode() { static thread_local bool value = false; return value; }

inline Span<const uint8_t> ForwardAns32Encode(const uint8_t* data, size_t size, Span<uint8_t> scratch) {
  if (!ForwardFairwayEncode()) return Ans32Encode(data, size, scratch);
  size_t offset = 0;
  const size_t length = fairway_original_ans_encode(data, size, scratch.data(), scratch.size(), &offset);
  return length ? Span<const uint8_t>(scratch.data() + offset, length) : Span<const uint8_t>();
}
inline bool ForwardAns32DecodeScalar(Span<const uint8_t> src, Span<uint8_t> dst) {
  if (ForwardFairwayEncode()) return Ans32DecodeScalar(src, dst);
  return fairway_original_ans_decode(src.data(), src.size(), dst.data(), dst.size());
}

struct ForwardAnsStatistics {
  const uint8_t* input;
  size_t size;
  static ForwardAnsStatistics FromData(const uint8_t* input, size_t size) {
    return {input, size};
  }
  size_t Serialize(uint8_t* output) const {
    return fairway_original_ans_model(input, size, output);
  }
};

inline size_t ForwardDeserializeTable(AnsDenseTable& table,
                                     const uint8_t* input, size_t size) {
  return fairway_original_ans_dense(input, size, table.data());
}
}  // namespace iguana
}  // namespace hwy
#endif

HWY_BEFORE_NAMESPACE();
namespace hwy {
namespace iguana_ans {
namespace HWY_NAMESPACE {
// Keep the inactive codec's large stack frame off the other wire direction.
HWY_NOINLINE bool DecodeWithHighway(Span<const uint8_t> src,
                                    Span<uint8_t> dst) {
  return Ans32Decode(src, dst);
}

inline bool ForwardAns32Decode(Span<const uint8_t> src, Span<uint8_t> dst) {
  if (hwy::iguana::ForwardFairwayEncode()) return DecodeWithHighway(src, dst);
  return fairway_original_ans_decode(src.data(), src.size(), dst.data(), dst.size());
}
}  // namespace HWY_NAMESPACE
}  // namespace iguana_ans
namespace HWY_NAMESPACE {
namespace {
#define Ans32Encode ForwardAns32Encode
#define Ans32DecodeScalar ForwardAns32DecodeScalar
#define Ans32Decode ForwardAns32Decode
#define AnsStatistics ForwardAnsStatistics
#define DeserializeAnsTable ForwardDeserializeTable
#include "pinned_iguana_ans_model.inc"
#undef DeserializeAnsTable
#undef AnsStatistics
#undef Ans32Decode
#undef Ans32DecodeScalar
#undef Ans32Encode
}  // namespace

void RunOriginalAnsModel(bool fairway_encode) {
  hwy::iguana::ForwardFairwayEncode() = fairway_encode;
  TestRoundTripSizes();
  TestRoundTripModels();
  TestSingleSymbolTableIsDense();
}
}  // namespace HWY_NAMESPACE
}  // namespace hwy
HWY_AFTER_NAMESPACE();

#if HWY_ONCE
namespace hwy {
HWY_EXPORT(RunOriginalAnsModel);
void DispatchOriginalAnsModel(bool encode) { HWY_DYNAMIC_DISPATCH(RunOriginalAnsModel)(encode); }
}  // namespace hwy

int main(int argc, char** argv) {
  if (argc != 3) return 2;
  const int64_t target = std::strcmp(argv[1], "AVX2") == 0 ? HWY_AVX2 :
      std::strcmp(argv[1], "AVX3_ZEN4") == 0 ? HWY_AVX3_ZEN4 :
      std::strcmp(argv[1], "NEON") == 0 ? HWY_NEON :
      std::strcmp(argv[1], "SVE2") == 0 ? HWY_SVE2 :
      std::strcmp(argv[1], "WASM") == 0 ? HWY_WASM :
      std::strcmp(argv[1], "SCALAR") == 0 ? HWY_SCALAR : 0;
  if (!(target & HWY_TARGETS & hwy::SupportedTargets())) return 3;
  hwy::SetSupportedTargetsForTest(target);
  const bool encode = std::strcmp(argv[2], "fairway-encode") == 0;
  if (!encode && std::strcmp(argv[2], "fairway-decode") != 0) return 2;
  hwy::DispatchOriginalAnsModel(encode);
  return 0;
}
#endif
