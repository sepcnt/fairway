// Forward operations while retaining the pinned Highway test bodies.
#include <algorithm>
#include <array>
#include <cstring>
#include <memory>
#include <vector>

#include "hwy/base.h"
#ifndef HWY_DISABLED_TARGETS
#define HWY_DISABLED_TARGETS (HWY_SSE2 | HWY_SSSE3 | HWY_NEON_WITHOUT_AES | HWY_SVE)
#endif
#include "hwy/contrib/hash/lemac.h"

#undef HWY_TARGET_INCLUDE
#define HWY_TARGET_INCLUDE "original-lemac.cc"
#include "hwy/foreach_target.h"
#include "hwy/highway.h"
#include "hwy/tests/test_util-inl.h"

extern "C" {
void* fairway_lemac_key_new(size_t, bool, const uint8_t*);
void* fairway_lemac_key_clone(const void*);
void fairway_lemac_key_drop(void*);
void* fairway_lemac_state_new(const void*);
void* fairway_lemac_state_clone(const void*);
void fairway_lemac_state_drop(void*);
void fairway_lemac_update(void*, const uint8_t*, size_t);
void fairway_lemac_hash(const void*, const void*, const uint8_t*, const uint8_t*,
                       size_t, uint8_t*);
}

HWY_BEFORE_NAMESPACE();
namespace hwy {
namespace HWY_NAMESPACE {
namespace {
#if HWY_TARGET != HWY_SCALAR && HWY_TARGET != HWY_EMU128

template <size_t S>
using LeMacDefaultD = CappedTag<uint8_t, 16 * S>;

template <size_t S, class Variant = LeMacOriginal>
struct LeMacKey {
  explicit LeMacKey(const uint8_t* raw)
      : handle(fairway_lemac_key_new(S, IsSame<Variant, LeMacFingerprint>(), raw),
               fairway_lemac_key_drop) {}
  LeMacKey(const LeMacKey& other)
      : handle(fairway_lemac_key_clone(other.handle.get()), fairway_lemac_key_drop) {}
  std::unique_ptr<void, decltype(&fairway_lemac_key_drop)> handle;
};

template <size_t S = 2, class Variant = LeMacOriginal>
LeMacKey<S, Variant> LeMacMakeKey(const uint8_t* raw) {
  return LeMacKey<S, Variant>(raw);
}

template <size_t S = 2>
LeMacKey<S, LeMacFingerprint> LeMacMakeFingerprintKey() {
  return LeMacKey<S, LeMacFingerprint>(nullptr);
}

template <size_t S>
struct LeMacState {
  static constexpr size_t kMinUpdateBytes = 128 * S;
  LeMacState() = default;
  LeMacState(const LeMacState& other)
      : handle(fairway_lemac_state_clone(other.handle.get()), fairway_lemac_state_drop) {}
  template <class Variant>
  void Reset(const LeMacKey<S, Variant>& key) {
    handle.reset(fairway_lemac_state_new(key.handle.get()));
  }
  std::unique_ptr<void, decltype(&fairway_lemac_state_drop)> handle{
      nullptr, fairway_lemac_state_drop};
};

template <class D, size_t S>
void LeMacUpdate(D, LeMacState<S>& state, const uint8_t* data, size_t len) {
  fairway_lemac_update(state.handle.get(), data, len);
}

template <size_t S>
void LeMacUpdate(LeMacState<S>& state, const uint8_t* data, size_t len) {
  LeMacUpdate(LeMacDefaultD<S>(), state, data, len);
}

template <class D, size_t S, class Variant>
void LeMacFinalize(D, const LeMacKey<S, Variant>& key, const LeMacState<S>& state,
                   const uint8_t* data, size_t len, const uint8_t* nonce,
                   uint8_t* out) {
  fairway_lemac_hash(key.handle.get(), state.handle.get(), nonce, data, len, out);
}

template <size_t S, class Variant>
void LeMacFinalize(const LeMacKey<S, Variant>& key, const LeMacState<S>& state,
                   const uint8_t* data, size_t len, const uint8_t* nonce,
                   uint8_t* out) {
  LeMacFinalize(LeMacDefaultD<S>(), key, state, data, len, nonce, out);
}

template <size_t S, class Variant>
void LeMacHash(const LeMacKey<S, Variant>& key, const uint8_t* nonce,
               const uint8_t* data, size_t len, uint8_t* out) {
  fairway_lemac_hash(key.handle.get(), nullptr, nonce, data, len, out);
}

#include "pinned_lemac_cases.inc"
#endif
}  // namespace

void RunOriginalLeMac() {
#if HWY_TARGET != HWY_SCALAR && HWY_TARGET != HWY_EMU128
  TestOfficialVectors();
  TestGolden();
  TestUpdate();
  TestDistinct();
#endif
}
}  // namespace HWY_NAMESPACE
}  // namespace hwy
HWY_AFTER_NAMESPACE();

#if HWY_ONCE
namespace hwy {
HWY_EXPORT(RunOriginalLeMac);
void DispatchOriginalLeMac() { HWY_DYNAMIC_DISPATCH(RunOriginalLeMac)(); }
}

int main(int argc, char** argv) {
  if (argc != 2) return 2;
  const int64_t target = std::strcmp(argv[1], "AVX2") == 0 ? HWY_AVX2 :
      std::strcmp(argv[1], "AVX3_ZEN4") == 0 ? HWY_AVX3_ZEN4 :
      std::strcmp(argv[1], "NEON") == 0 ? HWY_NEON :
      std::strcmp(argv[1], "SVE2") == 0 ? HWY_SVE2 :
      std::strcmp(argv[1], "WASM") == 0 ? HWY_WASM : 0;
  if (!(target & HWY_TARGETS & hwy::SupportedTargets())) return 3;
  hwy::SetSupportedTargetsForTest(target);
  hwy::DispatchOriginalLeMac();
  return 0;
}
#endif
