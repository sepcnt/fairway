// Stock Highway LeMac workload boundary; no additional target or input sizes.
#include <cstring>
#include "hwy/base.h"
#ifndef HWY_DISABLED_TARGETS
#define HWY_DISABLED_TARGETS                                                   \
  (HWY_SSE2 | HWY_SSSE3 | HWY_SSE4 | HWY_AVX3 | HWY_AVX3_SPR | HWY_AVX3_ZEN4 | \
   HWY_AVX10_2)
#endif
#include "hwy/aligned_allocator.h"
#include "hwy/nanobenchmark.h"

#ifndef FAIRWAY_LEMAC_ABI
#define FAIRWAY_LEMAC_ABI
struct LeMacOps {
  void* key;
  uint64_t (*run)(const void*, const uint8_t*, uint8_t*, size_t, uint64_t);
  void (*drop)(void*);
};
#endif

#undef HWY_TARGET_INCLUDE
#define HWY_TARGET_INCLUDE "lemac-fixture.cc"
#include "hwy/foreach_target.h"
#include "hwy/contrib/hash/lemac-inl.h"
#include "hwy/highway.h"

HWY_BEFORE_NAMESPACE();
namespace hwy {
namespace HWY_NAMESPACE {
namespace {
#if HWY_TARGET != HWY_SCALAR && HWY_TARGET != HWY_EMU128
#include "pinned_lemac_bench_sizes.inc"

template <class Key>
uint64_t Run(const void* key, const uint8_t* nonce, uint8_t* in, size_t size,
             uint64_t input) {
  in[0] = static_cast<uint8_t>(input);
  uint8_t hash[LeMac::kHashBytes];
  LeMacHash(*static_cast<const Key*>(key), nonce, in, size, hash);
  return static_cast<FuncOutput>(hash[0]);
}

template <class Key>
LeMacOps Prepare(Key key) {
  return {new Key(key), &Run<Key>, [](void* ptr) { delete static_cast<Key*>(ptr); }};
}
#endif
}  // namespace

bool LeMacPrepare(uint32_t kind, LeMacOps* ops, uint8_t* data, uint8_t* raw_key,
                  uint8_t* raw_nonce, size_t* sizes) {
#if HWY_TARGET != HWY_SCALAR && HWY_TARGET != HWY_EMU128
#include "pinned_lemac_bench_setup.inc"
  std::memcpy(data, in.get(), kMaxSize);
  std::memcpy(raw_key, key_bytes, sizeof(key_bytes));
  std::memcpy(raw_nonce, nonce, sizeof(nonce));
  std::memcpy(sizes, kSizes, sizeof(kSizes));
  switch (kind) {
    case 0: *ops = Prepare(LeMacMakeKey<1>(key_bytes)); return true;
    case 1: *ops = Prepare(LeMacMakeKey<2>(key_bytes)); return true;
    case 2: *ops = Prepare(LeMacMakeFingerprintKey<1>()); return true;
    case 3: *ops = Prepare(LeMacMakeFingerprintKey<2>()); return true;
  }
#else
  (void)kind; (void)ops; (void)data; (void)raw_key; (void)raw_nonce; (void)sizes;
#endif
  return false;
}
}  // namespace HWY_NAMESPACE
}  // namespace hwy
HWY_AFTER_NAMESPACE();

#if HWY_ONCE
namespace hwy {
HWY_EXPORT(LeMacPrepare);
extern "C" bool fairway_lemac_prepare(int64_t target, uint32_t kind,
                                     LeMacOps* ops, uint8_t* data, uint8_t* key,
                                     uint8_t* nonce, size_t* sizes) {
  if (!(target & HWY_TARGETS & hwy::SupportedTargets())) return false;
  hwy::SetSupportedTargetsForTest(target);
  return HWY_DYNAMIC_DISPATCH(LeMacPrepare)(kind, ops, data, key, nonce, sizes);
}
extern "C" uint64_t fairway_lemac_bench_input() {
  return static_cast<uint64_t>(hwy::Unpredictable1());
}
}
#endif
