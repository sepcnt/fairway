// Private adapter for the optional pinned contrib/algo 10K Algo workloads.
// Extracted generators and operation functor come from the pinned source.
#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

#undef HWY_TARGET_INCLUDE
#define HWY_TARGET_INCLUDE "algo-fixture.cc"
#include "hwy/foreach_target.h"
#include "hwy/aligned_allocator.h"
#include "hwy/contrib/algo/find-inl.h"
#include "hwy/contrib/algo/copy-inl.h"
#include "hwy/nanobenchmark.h"
#include "hwy/tests/test_util.h"

HWY_BEFORE_NAMESPACE();
namespace hwy {
namespace HWY_NAMESPACE {
namespace {
#include "pinned_algo_bench_batch.inc"
#include "pinned_algo_bench_ctx.inc"
#include "pinned_algo_bench_unique_inputs.inc"
#include "pinned_algo_bench_unique_op.inc"
#include "pinned_algo_bench_copy_inputs.inc"
#include "pinned_algo_bench_copy_op.inc"

class Batch {
 public:
  virtual ~Batch() = default;
  virtual void** Prepare() = 0;
  virtual size_t Highway() = 0;
};

template <class Gen, class Func, class T>
class AlgoBatch final : public Batch {
  static constexpr size_t kBuffers = Func::kNumBuffers;

 public:
  AlgoBatch(size_t size, size_t param, uint64_t seed)
      : ctx_{Gen{}, RandomState(seed), size}, param_(param),
        storage_(HWY_MIN(kInnerRepsMax, HWY_MAX(kElemsPerInnerRep / size, size_t{3}))),
        aligned_(storage_.size()), pointers_(storage_.size() * kBuffers) {
    const size_t lanes = Lanes(ScalableTag<T>());
    for (size_t i = 0; i < storage_.size(); ++i) {
      for (size_t j = 0; j < kBuffers; ++j) {
        storage_[i][j] = AllocateAligned<T>(size + lanes);
        pointers_[i * kBuffers + j] = aligned_[i][j] = storage_[i][j].get();
      }
    }
  }
  void** Prepare() override {
    for (auto& buffers : aligned_) ctx_.gen(ctx_, buffers, param_);
    return pointers_.data();
  }
  size_t Highway() override {
    size_t total = 0;
    for (auto& buffers : aligned_) total += Func{}(ctx_, buffers);
    return total;
  }

 private:
  Ctx<Gen> ctx_;
  size_t param_;
  std::vector<std::array<AlignedPtr<T>, kBuffers>> storage_;
  std::vector<std::array<T*, kBuffers>> aligned_;
  std::vector<void*> pointers_;
};

template <class Gen, class Func>
void* CreateBatchTyped(size_t width, size_t size, size_t param, uint64_t seed) {
  switch (width) {
    case 1:
      if constexpr (Func::kBench8) return new AlgoBatch<Gen, Func, uint8_t>(size, param, seed);
      return nullptr;
    case 2: return new AlgoBatch<Gen, Func, int16_t>(size, param, seed);
    case 4: return new AlgoBatch<Gen, Func, int32_t>(size, param, seed);
    case 8: return new AlgoBatch<Gen, Func, int64_t>(size, param, seed);
    default: return nullptr;
  }
}
}  // namespace

void* CreateAlgoBatch(size_t width, size_t size, uint8_t workload, size_t param, uint64_t seed) {
  switch (workload) {
    case 0: return CreateBatchTyped<RandomRuns01, BenchUnique>(width, size, param, seed);
    case 1: return CreateBatchTyped<FixedRuns01, BenchUnique>(width, size, param, seed);
    case 2: return CreateBatchTyped<RandomDensity01, BenchCopyIf>(width, size, param, seed);
    default: return nullptr;
  }
}
void** PrepareAlgoBatch(void* batch) { return static_cast<Batch*>(batch)->Prepare(); }
size_t HighwayAlgoBatch(void* batch) { return static_cast<Batch*>(batch)->Highway(); }
void DeleteAlgoBatch(void* batch) { delete static_cast<Batch*>(batch); }
}  // namespace HWY_NAMESPACE
}  // namespace hwy
HWY_AFTER_NAMESPACE();

#if HWY_ONCE
namespace hwy {
HWY_EXPORT(CreateAlgoBatch);
HWY_EXPORT(PrepareAlgoBatch);
HWY_EXPORT(HighwayAlgoBatch);
HWY_EXPORT(DeleteAlgoBatch);

extern "C" int64_t fairway_algo_target(int64_t target) {
  if (!(target & HWY_TARGETS & SupportedTargets())) return 0;
  SetSupportedTargetsForTest(target);
  return target;
}
extern "C" uint64_t fairway_algo_seed() {
  return static_cast<uint64_t>(Unpredictable1() * 42);
}
extern "C" void* fairway_algo_batch_new(size_t width, size_t size, uint8_t workload, size_t param, uint64_t seed) {
  return HWY_DYNAMIC_DISPATCH(CreateAlgoBatch)(width, size, workload, param, seed);
}
extern "C" void** fairway_algo_batch_prepare(void* batch) {
  return HWY_DYNAMIC_DISPATCH(PrepareAlgoBatch)(batch);
}
extern "C" size_t fairway_algo_batch_highway(void* batch) {
  return HWY_DYNAMIC_DISPATCH(HighwayAlgoBatch)(batch);
}
extern "C" void fairway_algo_batch_delete(void* batch) {
  HWY_DYNAMIC_DISPATCH(DeleteAlgoBatch)(batch);
}
}  // namespace hwy
#endif
