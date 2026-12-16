// Original ShardMul cases, substituting only the reducer boundary.
#include <cstring>
#include <memory>
#include "hwy/base.h"
#ifndef HWY_DISABLED_TARGETS
#define HWY_DISABLED_TARGETS (HWY_SSE2 | HWY_SSSE3 | HWY_SSE4)
#endif
#include "hwy/contrib/thread_pool/thread_pool.h"
#include "hwy/contrib/sort/vqsort.h"
#include "hwy/profiler.h"
#include "hwy/stats.h"
#include "hwy/timer.h"

#undef HWY_TARGET_INCLUDE
#define HWY_TARGET_INCLUDE "original-shardmul.cc"
#include "hwy/foreach_target.h"
#include "hwy/contrib/algo/find-inl.h"
#include "hwy/contrib/random/random-inl.h"
#include "hwy/highway.h"
#include "hwy/tests/test_util-inl.h"

extern "C" {
void* fairway_shardmul_build(const uint64_t*, size_t, const uint32_t*, size_t,
                            size_t, uint32_t*);
void fairway_shardmul_drop(void*);
uint32_t fairway_shardmul_reduce(const void*, uint64_t);
void fairway_shardmul_reduce_into(const void*, const uint64_t*, uint32_t*, size_t);
}

HWY_BEFORE_NAMESPACE();
namespace hwy {
namespace HWY_NAMESPACE {
namespace {
#if HWY_TARGET != HWY_SCALAR
struct ShardMulData {
  std::shared_ptr<void> handle;
  Stats s_bucket_reps;
};

ShardMulData BuildShardMul(Span<const uint64_t> keys, Span<const uint32_t> extra,
                           ThreadPool& pool) {
  uint32_t attempts[16] = {};
  ShardMulData data;
  data.handle = std::shared_ptr<void>(
      fairway_shardmul_build(keys.data(), keys.size(), extra.data(), extra.size(),
                            pool.NumWorkers(), attempts),
      fairway_shardmul_drop);
  if (data.handle) {
    for (uint32_t attempt : attempts) data.s_bucket_reps.Notify(static_cast<float>(attempt));
  }
  return data;
}

ShardMulData BuildShardMul(Span<const uint64_t> keys, ThreadPool& pool) {
  return BuildShardMul(keys, Span<const uint32_t>(), pool);
}

class ShardMul {
 public:
  explicit ShardMul(const ShardMulData& data) : handle_(data.handle) {}
  bool IsEmpty() const { return !handle_; }
  uint32_t operator()(uint64_t key) const { return fairway_shardmul_reduce(handle_.get(), key); }

  template <class D, class V>
  Vec<D> TwoVec(D d, V first, V second) const {
    const RepartitionToWide<D> wide;
    HWY_ALIGN uint64_t keys[MaxLanes(d)];
    HWY_ALIGN uint32_t outputs[MaxLanes(d)];
    Store(first, wide, keys);
    Store(second, wide, keys + Lanes(wide));
    fairway_shardmul_reduce_into(handle_.get(), keys, outputs, Lanes(d));
    return Load(d, outputs);
  }

 private:
  std::shared_ptr<void> handle_;
};

ShardMul MakeShardMul(Span<const uint64_t> keys, ThreadPool& pool) {
  return ShardMul(BuildShardMul(keys, pool));
}
#endif

#include "pinned_shardmul_cases.inc"
}  // namespace

void RunOriginalShardMul() {
  TestShardMulTwoVec();
  TestShardMulCollisionFree();
  TestShardMulExtraOutputs();
}
}  // namespace HWY_NAMESPACE
}  // namespace hwy
HWY_AFTER_NAMESPACE();

#if HWY_ONCE
namespace hwy {
HWY_EXPORT(RunOriginalShardMul);
void DispatchOriginalShardMul() {
  HWY_DYNAMIC_DISPATCH(RunOriginalShardMul)();
}
}  // namespace hwy
int main(int argc, char** argv) {
  if (argc != 2) return 2;
  const int64_t target = std::strcmp(argv[1], "AVX2") == 0 ? HWY_AVX2 :
      std::strcmp(argv[1], "AVX3_ZEN4") == 0 ? HWY_AVX3_ZEN4 :
      std::strcmp(argv[1], "NEON") == 0 ? HWY_NEON : 0;
  if (!(target & HWY_TARGETS & hwy::SupportedTargets())) return 3;
  hwy::SetSupportedTargetsForTest(target);
  hwy::DispatchOriginalShardMul();
  return 0;
}
#endif
