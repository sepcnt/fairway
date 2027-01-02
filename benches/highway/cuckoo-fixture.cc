// Boundary for the pinned phast_bench.cc Cuckoo/Cuckoo16 throughput rows.
#include <cstring>
#include <memory>
#include <type_traits>
#include "hwy/base.h"
#ifndef HWY_DISABLED_TARGETS
#define HWY_DISABLED_TARGETS (HWY_SSE2 | HWY_SSSE3 | HWY_SSE4)
#endif
#include "hwy/contrib/thread_pool/thread_pool.h"
#include "hwy/nanobenchmark.h"
#include "hwy/per_target.h"

#ifndef FAIRWAY_CUCKOO_BENCH_ABI
#define FAIRWAY_CUCKOO_BENCH_ABI
struct CuckooReport { size_t buckets, slots; uint32_t primary, attempts, greedy_remaining; };
struct CuckooBench {
  void* state;
  uint64_t (*run)(void*);
  bool (*valid)(const void*);
  void (*drop)(void*);
  size_t bytes;
  size_t workers;
};
extern "C" {
void* fairway_cuckoo_build(const uint32_t*, size_t, double, size_t, size_t, bool,
                           uint32_t, uint32_t, bool, CuckooReport*);
void fairway_cuckoo_drop(void*);
bool fairway_cuckoo_pack(void*);
bool fairway_cuckoo_worker(const void*, const uint32_t*, size_t, size_t, size_t, bool);
int64_t fairway_cuckoo_native_target();
}
#endif

#undef HWY_TARGET_INCLUDE
#define HWY_TARGET_INCLUDE "cuckoo-fixture.cc"
#include "hwy/foreach_target.h"
#include "hwy/contrib/hash/cuckoo-inl.h"
#include "hwy/contrib/random/random-inl.h"
#include "hwy/highway.h"

extern "C" size_t fairway_cuckoo_workers();

HWY_BEFORE_NAMESPACE();
namespace hwy {
namespace HWY_NAMESPACE {
namespace {
#if HWY_TARGET != HWY_SCALAR && HWY_TARGET != HWY_EMU128
#include "pinned_cuckoo_bench_keys.inc"

ThreadPool& BenchPool() {
  static ThreadPool pool(fairway_cuckoo_workers() - 1);
  return pool;
}

template <bool U16, bool Pow2, bool Rust>
class Workload {
  static constexpr size_t kMin = U16 ? size_t{1} << 18 : 1;
  using Traits = CuckooTraits<WeakTwoMul, 0, kMin, Pow2>;
  using Stock = CuckooTableT<Traits>;
  using Port = std::unique_ptr<void, decltype(&fairway_cuckoo_drop)>;

 public:
  explicit Workload(size_t count, bool native)
      : keys_(GenerateKeys(count)), pool_(BenchPool()),
        per_worker_(pool_.NumWorkers() * HWY_ALIGNMENT),
        count_(count), native_(native) {
    const size_t lanes = Lanes(ScalableTag<uint32_t>());
    keys_per_chunk_ = RoundDownTo(count_ / pool_.NumWorkers(), lanes);
    HWY_ASSERT(count_ % lanes == 0);
    pool_.SetWaitMode(PoolWaitMode::kSpin);
    if constexpr (Rust) {
      CuckooReport report{};
      table_.reset(fairway_cuckoo_build(keys_.data(), keys_.size(),
          0.1, Traits::kBucketSize, kMin, Pow2, 1, 100, false, &report));
      if constexpr (U16) {
        if (table_ && !fairway_cuckoo_pack(table_.get())) table_.reset();
      }
    } else {
      CuckooBuildArgs args;
      args.epsilon = 0.1;
      args.max_attempts = 100;
      args.algo = CuckooBuildAlgo::kMinCost;
      table_ = CuckooBuild(Traits{}, Span<const uint32_t>(keys_.data(), keys_.size()), args);
      if constexpr (U16) {
        if (!table_.IsEmpty()) table_.BuildU16Slots();
      }
    }
  }

  bool Built() const {
    if constexpr (Rust) return table_ != nullptr;
    else return !table_.IsEmpty();
  }
  size_t Workers() const { return pool_.NumWorkers(); }
  size_t Bytes() const { return count_ * sizeof(uint32_t) * Workers(); }

  // Keep the same pool, per-worker offset, wrapped pass, masks, and return.
  // The Rust ABI crosses only once per worker, not once per vector.
  uint64_t Run() {
    const ScalableTag<uint32_t> d;
    const size_t n = Lanes(d);
    pool_.Run(0, pool_.NumWorkers(), [&](uint64_t, size_t worker) {
      const size_t start = worker * keys_per_chunk_;
      bool all_found = true;
      if constexpr (Rust) {
        all_found = fairway_cuckoo_worker(table_.get(), keys_.data(), count_, start, n, native_);
      } else {
        for (size_t i = 0; i < count_; i += n) {
          const size_t wrapped = (start + i) % count_;
          if constexpr (U16) {
            all_found &= AllFalse(d, table_.template QueryBatchU16<true>(d, &keys_[wrapped]));
          } else {
            all_found &= AllFalse(d, table_.QueryBatch(d, &keys_[wrapped]));
          }
        }
      }
      per_worker_[worker * HWY_ALIGNMENT] = all_found;
    });
    return per_worker_[Unpredictable1() * HWY_ALIGNMENT];
  }

  bool Valid() const {
    for (size_t i = 0; i < Workers(); ++i) {
      if (!per_worker_[i * HWY_ALIGNMENT]) return false;
    }
    return true;
  }

 private:
  AlignedVector<uint32_t> keys_;
  ThreadPool& pool_;
  AlignedVector<uint8_t> per_worker_;
  size_t count_, keys_per_chunk_;
  bool native_;
  std::conditional_t<Rust, Port, Stock> table_ = [] {
    if constexpr (Rust) return Port(nullptr, fairway_cuckoo_drop);
    else return Stock();
  }();
};

template <bool U16, bool Pow2, bool Rust>
bool Prepare(size_t count, bool native, CuckooBench* ops) {
  using W = Workload<U16, Pow2, Rust>;
  auto workload = std::make_unique<W>(count, native);
  if (!workload->Built()) return false;
  const size_t bytes = workload->Bytes(), workers = workload->Workers();
  *ops = {workload.release(),
          [](void* p) { return static_cast<W*>(p)->Run(); },
          [](const void* p) { return static_cast<const W*>(p)->Valid(); },
          [](void* p) { delete static_cast<W*>(p); }, bytes, workers};
  return true;
}
#endif
}  // namespace

bool CuckooPrepare(size_t count, bool u16, bool pow2, bool rust, bool native, CuckooBench* ops) {
#if HWY_TARGET != HWY_SCALAR && HWY_TARGET != HWY_EMU128
  if (rust) {
    if (u16) return pow2 ? Prepare<true, true, true>(count, native, ops)
                        : Prepare<true, false, true>(count, native, ops);
    return pow2 ? Prepare<false, true, true>(count, native, ops)
                : Prepare<false, false, true>(count, native, ops);
  }
  if (u16) return pow2 ? Prepare<true, true, false>(count, native, ops)
                      : Prepare<true, false, false>(count, native, ops);
  return pow2 ? Prepare<false, true, false>(count, native, ops)
              : Prepare<false, false, false>(count, native, ops);
#else
  (void)count; (void)u16; (void)pow2; (void)rust; (void)native; (void)ops;
  return false;
#endif
}
}  // namespace HWY_NAMESPACE
}  // namespace hwy
HWY_AFTER_NAMESPACE();

#if HWY_ONCE
namespace hwy {
HWY_EXPORT(CuckooPrepare);
extern "C" size_t fairway_cuckoo_workers() {
  // Core topology can include CPUs outside the process affinity. Keep both
  // participants and their byte counts within the same allowed worker set.
  const size_t available = ThreadPool::MaxThreads();
  const size_t cores = ThreadPool::NumThreadsFromCores();
  return 1 + HWY_MIN(HWY_MIN(cores, available), pool::kMaxThreads);
}
extern "C" bool fairway_cuckoo_prepare(int64_t isa, size_t count, bool u16,
                                       bool pow2, bool rust, bool native, CuckooBench* ops) {
  // Reset the previous selection between the two participants.
  SetSupportedTargetsForTest(0);
  if (!(isa & HWY_TARGETS & SupportedTargets())) return false;
  if (rust && native && fairway_cuckoo_native_target() != isa) return false;
  SetSupportedTargetsForTest(isa);
  return HWY_DYNAMIC_DISPATCH(CuckooPrepare)(count, u16, pow2, rust, native, ops);
}
}
#endif
