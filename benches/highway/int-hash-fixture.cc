// Workload boundary for hwy/contrib/hash/hash_bench.cc.
#include <cstddef>
#include <cstdint>
#include <type_traits>

#include "hwy/base.h"
#ifndef HWY_DISABLED_TARGETS
#define HWY_DISABLED_TARGETS (HWY_SSE2 | HWY_SSSE3 | HWY_SSE4)
#endif
#include "hwy/nanobenchmark.h"

#ifndef FAIRWAY_INTEGER_HASH_ABI
#define FAIRWAY_INTEGER_HASH_ABI
struct IntegerHashOps {
  uint64_t (*one)(uint64_t, uint64_t);
  uint64_t (*batch)(uint64_t, void*, size_t, size_t);
};
#endif

#undef HWY_TARGET_INCLUDE
#define HWY_TARGET_INCLUDE "int-hash-fixture.cc"
#include "hwy/foreach_target.h"
#include "hwy/contrib/hash/hash-inl.h"
#include "hwy/contrib/random/random-inl.h"
#include "hwy/highway.h"

HWY_BEFORE_NAMESPACE();
namespace hwy {
namespace HWY_NAMESPACE {
namespace {
#include "pinned_int_hash_count.inc"

#if HWY_TARGET != HWY_SCALAR
template <class Hash>
uint64_t One(uint64_t key, uint64_t input) {
  using T = typename Hash::LaneType;
  return Hash(static_cast<T>(key))(static_cast<T>(input));
}

template <class Hash>
uint64_t Batch(uint64_t key, void* buffer, size_t count, size_t input) {
  using T = typename Hash::LaneType;
  auto* values = static_cast<T*>(buffer);
  HashArray(Hash(static_cast<T>(key)), values, count);
  return values[input];
}
#endif
}  // namespace

IntegerHashOps IntegerHashBenchOps(uint32_t kind) {
#if HWY_TARGET != HWY_SCALAR
  // Preserve the same instantiation order as both pinned enumerators.
  IntegerHashOps ops{};
  uint32_t i = 0;
  auto assign = [&](const auto& hash) {
    using H = std::decay_t<decltype(hash)>;
    if (i++ == kind) ops = {&One<H>, &Batch<H>};
  };
  ForeachHash(uint32_t{0}, assign);
  ForeachHash64(uint64_t{0}, assign);
  return ops;
#else
  (void)kind;
  return {};
#endif
}

uint64_t IntegerHashBenchSeed() {
#if HWY_TARGET != HWY_SCALAR
  AesCtrEngine engine(/*deterministic=*/true);
  return RngStream(engine, 0)();
#else
  return 0;
#endif
}

size_t IntegerHashBenchCount() { return kNumKeys; }
}  // namespace HWY_NAMESPACE
}  // namespace hwy
HWY_AFTER_NAMESPACE();

#if HWY_ONCE
namespace hwy {
HWY_EXPORT(IntegerHashBenchOps);
HWY_EXPORT(IntegerHashBenchSeed);
HWY_EXPORT(IntegerHashBenchCount);

extern "C" bool fairway_integer_hash_prepare(int64_t target, uint32_t kind,
                                              IntegerHashOps* ops, uint64_t* key,
                                              size_t* count) {
  if (!(target & HWY_TARGETS & hwy::SupportedTargets())) return false;
  hwy::SetSupportedTargetsForTest(target);
  *ops = HWY_DYNAMIC_DISPATCH(IntegerHashBenchOps)(kind);
  *key = HWY_DYNAMIC_DISPATCH(IntegerHashBenchSeed)();
  *count = HWY_DYNAMIC_DISPATCH(IntegerHashBenchCount)();
  return ops->one && ops->batch;
}

extern "C" uint64_t fairway_integer_hash_input() {
  return static_cast<uint64_t>(hwy::Unpredictable1());
}
}  // namespace hwy
#endif
