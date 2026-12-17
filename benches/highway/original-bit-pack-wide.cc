// Forward one side of the original round-trip at a time to check format interoperability.
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

#undef HWY_TARGET_INCLUDE
#define HWY_TARGET_INCLUDE "original-bit-pack-wide.cc"
#include "hwy/foreach_target.h"
#include "hwy/aligned_allocator.h"
#include "hwy/contrib/bit_pack/bit_pack-inl.h"
#include "hwy/nanobenchmark.h"
#include "hwy/tests/test_util-inl.h"
#include "hwy/timer.h"

extern "C" void fairway_original_bit_pack(const void*, void*, size_t, size_t, size_t, bool);

HWY_BEFORE_NAMESPACE();
namespace hwy {
extern size_t last_bits;
extern uint64_t best_target;
#if HWY_ONCE
size_t last_bits = 0;
uint64_t best_target = ~0ull;
#endif
namespace HWY_NAMESPACE {
namespace {

bool fairway_packs;

template <class T, size_t Bits, class Highway>
struct ForwardPack {
  template <class D>
  void Pack(D d, const T* raw, T* packed) const {
    if (fairway_packs) {
      fairway_original_bit_pack(raw, packed, Lanes(d), sizeof(T), Bits, true);
    } else {
      Highway{}.Pack(d, raw, packed);
    }
  }
  template <class D>
  void Unpack(D d, const T* packed, T* raw) const {
    if (fairway_packs) {
      Highway{}.Unpack(d, packed, raw);
    } else {
      fairway_original_bit_pack(packed, raw, Lanes(d), sizeof(T), Bits, false);
    }
  }
};

template <size_t B> using ForwardPack8 = ForwardPack<uint8_t, B, Pack8<B>>;
template <size_t B> using ForwardPack16 = ForwardPack<uint16_t, B, Pack16<B>>;
template <size_t B> using ForwardPack32 = ForwardPack<uint32_t, B, Pack32<B>>;
template <size_t B> using ForwardPack64 = ForwardPack<uint64_t, B, Pack64<B>>;
#include "pinned_bit_pack_cases.inc"
#ifdef FAIRWAY_NARROW_ONLY
#define Pack8 ForwardPack8
#define Pack16 ForwardPack16
#include "pinned_bit_pack_narrow_groups.inc"
#undef Pack16
#undef Pack8
#else
#define Pack32 ForwardPack32
#define Pack64 ForwardPack64
#include "pinned_bit_pack_wide_groups.inc"
#undef Pack64
#undef Pack32
#endif

}  // namespace
void RunOriginalBitPack(bool pack) {
  fairway_packs = pack;
#ifdef FAIRWAY_NARROW_ONLY
  TestAllPack8();
  TestAllPack16();
#else
  TestAllPack32();
  TestAllPack64();
#endif
}
}  // namespace HWY_NAMESPACE
}  // namespace hwy
HWY_AFTER_NAMESPACE();

#if HWY_ONCE
namespace hwy {
HWY_EXPORT(RunOriginalBitPack);
void DispatchOriginalBitPack(bool pack) { HWY_DYNAMIC_DISPATCH(RunOriginalBitPack)(pack); }
}  // namespace hwy
int main(int argc, char** argv) {
  if (argc != 3) return 2;
  const int64_t target = std::strcmp(argv[1], "AVX2") == 0 ? HWY_AVX2 :
      std::strcmp(argv[1], "AVX3_ZEN4") == 0 ? HWY_AVX3_ZEN4 :
      std::strcmp(argv[1], "NEON") == 0 ? HWY_NEON : 0;
  if (!(target & HWY_TARGETS & hwy::SupportedTargets())) return 3;
  hwy::SetSupportedTargetsForTest(target);
  if (std::strcmp(argv[2], "fairway-pack") == 0) {
    hwy::DispatchOriginalBitPack(true);
  } else if (std::strcmp(argv[2], "fairway-unpack") == 0) {
    hwy::DispatchOriginalBitPack(false);
  } else {
    return 2;
  }
  return 0;
}
#endif
