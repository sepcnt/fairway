// Pinned bit_pack_test.cc: one full-width pack / perturb / unpack / read.
#include <cstddef>
#include <cstdint>

#undef HWY_TARGET_INCLUDE
#define HWY_TARGET_INCLUDE "bit-pack-fixture.cc"
#include "hwy/foreach_target.h"
#include "hwy/aligned_allocator.h"
#include "hwy/contrib/bit_pack/bit_pack-inl.h"
#include "hwy/nanobenchmark.h"
#include "hwy/tests/test_util.h"

#ifndef FAIRWAY_BIT_PACK_FIXTURE_ABI_H_
#define FAIRWAY_BIT_PACK_FIXTURE_ABI_H_
namespace fairway_bit_pack {
using Phase = void (*)(const void*, void*, size_t, size_t, size_t, size_t, bool);
struct Case {
  virtual ~Case() = default;
  virtual uint64_t Run(Phase phase) = 0;
  virtual size_t Bytes() const = 0;
};
}

#endif  // FAIRWAY_BIT_PACK_FIXTURE_ABI_H_

HWY_BEFORE_NAMESPACE();
namespace hwy {
namespace HWY_NAMESPACE {
namespace {
#include "pinned_bit_pack_random.inc"

template <class T, size_t Bits, class Pack>
class OriginalRoundTrip final : public fairway_bit_pack::Case {
  static constexpr size_t kRows = sizeof(T) * 8;
  static constexpr size_t kLoops = AdjustedReps(8);
  using D = ScalableTag<T>;

 public:
  OriginalRoundTrip()
      : lanes_(Lanes(D{})), rng_(lanes_ * 129),
        raw_(AllocateAligned<T>(RawSize())), raw2_(AllocateAligned<T>(RawSize())),
        packed_(AllocateAligned<T>(PackedSize())) {
    for (size_t i = 0; i < RawSize(); ++i) raw_[i] = Random<Bits, T>(rng_);
  }

  size_t Bytes() const override { return RawSize() * ((Bits + 7) / 8); }

  uint64_t Run(fairway_bit_pack::Phase phase) override {
    return phase ? RoundTrip<true>(phase) : RoundTrip<false>(nullptr);
  }

 private:
  size_t RawSize() const { return kLoops * lanes_ * kRows; }
  size_t PackedSize() const { return kLoops * lanes_ * Bits; }

  template <bool Fairway>
  uint64_t RoundTrip(fairway_bit_pack::Phase phase) {
    const size_t num_per_loop = lanes_ * kRows;
    const size_t num_packed_per_loop = lanes_ * Bits;
    const size_t num = RawSize();
    const size_t num_packed = PackedSize();
    if constexpr (Fairway) {
      phase(raw_.get(), packed_.get(), lanes_, sizeof(T), Bits, kLoops, true);
    } else {
      for (size_t i = 0, pi = 0; i < num;
           i += num_per_loop, pi += num_packed_per_loop) {
        Pack{}.Pack(D{}, raw_.get() + i, packed_.get() + pi);
      }
    }
    T& val = packed_[Random32(&rng_) % num_packed];
    T zero = static_cast<T>(Unpredictable1() - 1);
    val = static_cast<T>(val + zero);
    if constexpr (Fairway) {
      phase(packed_.get(), raw2_.get(), lanes_, sizeof(T), Bits, kLoops, false);
    } else {
      for (size_t i = 0, pi = 0; i < num;
           i += num_per_loop, pi += num_packed_per_loop) {
        Pack{}.Unpack(D{}, packed_.get() + pi, raw2_.get() + i);
      }
    }
    return raw2_[Random32(&rng_) % num];
  }

  const size_t lanes_;
  RandomState rng_;
  AlignedPtr<T> raw_, raw2_, packed_;
};

// Only the exact widths instantiated by the original TestAllPack groups.
#define BIT_CASE(n) case n: return new OriginalRoundTrip<T, n, Pack<n>>()
template <class T, template <size_t> class Pack>
void* Create(size_t bits) {
  if constexpr (sizeof(T) == 1) {
    switch (bits) {
      BIT_CASE(1); BIT_CASE(2); BIT_CASE(3); BIT_CASE(4); BIT_CASE(5); BIT_CASE(6);
      BIT_CASE(7); BIT_CASE(8); default: return nullptr;
    }
  } else if constexpr (sizeof(T) == 2) {
    switch (bits) {
      BIT_CASE(1); BIT_CASE(2); BIT_CASE(3); BIT_CASE(4); BIT_CASE(5); BIT_CASE(6);
      BIT_CASE(7); BIT_CASE(8); BIT_CASE(9); BIT_CASE(10); BIT_CASE(11); BIT_CASE(12);
      BIT_CASE(13); BIT_CASE(14); BIT_CASE(15); BIT_CASE(16); default: return nullptr;
    }
  } else if constexpr (sizeof(T) == 4) {
    switch (bits) {
      BIT_CASE(1); BIT_CASE(2); BIT_CASE(6); BIT_CASE(11); BIT_CASE(16); BIT_CASE(31);
      BIT_CASE(32); default: return nullptr;
    }
  } else {
    switch (bits) {
      BIT_CASE(1); BIT_CASE(5); BIT_CASE(12); BIT_CASE(16); BIT_CASE(27); BIT_CASE(31);
      BIT_CASE(33); BIT_CASE(41); BIT_CASE(61); default: return nullptr;
    }
  }
}
#undef BIT_CASE
}  // namespace

void* CreateBitPackCase(size_t size, size_t bits) {
#if HWY_TARGET == HWY_AVX2 || HWY_TARGET == HWY_AVX3_ZEN4 || HWY_TARGET == HWY_NEON
  switch (size) {
    case 1: return Create<uint8_t, Pack8>(bits);
    case 2: return Create<uint16_t, Pack16>(bits);
    case 4: return Create<uint32_t, Pack32>(bits);
    case 8: return Create<uint64_t, Pack64>(bits);
    default: return nullptr;
  }
#else
  (void)size;
  (void)bits;
  return nullptr;
#endif
}
}  // namespace HWY_NAMESPACE
}  // namespace hwy
HWY_AFTER_NAMESPACE();

#if HWY_ONCE
namespace hwy {
HWY_EXPORT(CreateBitPackCase);
extern "C" int64_t fairway_bit_pack_target(int64_t target) {
  if (!(target & HWY_TARGETS & SupportedTargets())) return 0;
  SetSupportedTargetsForTest(target);
  return target;
}
extern "C" void* fairway_bit_pack_new(size_t size, size_t bits) {
  return HWY_DYNAMIC_DISPATCH(CreateBitPackCase)(size, bits);
}
extern "C" size_t fairway_bit_pack_bytes(void* handle) {
  return static_cast<fairway_bit_pack::Case*>(handle)->Bytes();
}
extern "C" uint64_t fairway_bit_pack_run(void* handle, fairway_bit_pack::Phase phase) {
  return static_cast<fairway_bit_pack::Case*>(handle)->Run(phase);
}
extern "C" void fairway_bit_pack_delete(void* handle) {
  delete static_cast<fairway_bit_pack::Case*>(handle);
}
}
#endif
