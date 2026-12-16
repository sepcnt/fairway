// Stock standalone Cuckoo load-factor sweep: construction timing only.
#include <memory>
#include "hwy/base.h"
#ifndef HWY_DISABLED_TARGETS
#define HWY_DISABLED_TARGETS (HWY_SSE2 | HWY_SSSE3 | HWY_SSE4)
#endif
#include "hwy/contrib/thread_pool/thread_pool.h"
#include "hwy/contrib/thread_pool/topology.h"
#include "hwy/contrib/hash/cuckoo2x2.h"

#ifndef FAIRWAY_CUCKOO_BUILD_ABI
#define FAIRWAY_CUCKOO_BUILD_ABI
struct CuckooReport { size_t buckets, slots; uint32_t primary, attempts, greedy_remaining; };
struct BuildBench {
  void* state;
  void* (*build)(void*);
  void (*drop_table)(void*);
  bool (*verify)(void*, const void*);
  void (*drop_state)(void*);
};
extern "C" {
void* fairway_cuckoo_build(const uint32_t*, size_t, double, size_t, size_t, bool,
                           uint32_t, uint32_t, bool, CuckooReport*);
void fairway_cuckoo_drop(void*);
bool fairway_cuckoo_contains(const void*, uint32_t);
void* fairway_cuckoo2x2_pool_new(size_t);
void fairway_cuckoo2x2_pool_drop(void*);
void* fairway_cuckoo2x2_build_in_pool(const void*, const uint32_t*, size_t);
void fairway_cuckoo2x2_drop(void*);
}
#endif

#undef HWY_TARGET_INCLUDE
#if defined(FAIRWAY_CUCKOO_LARGE_TU)
#define HWY_TARGET_INCLUDE "cuckoo-build-fixture-large.cc"
#else
#define HWY_TARGET_INCLUDE "cuckoo-build-fixture.cc"
#endif
#include "hwy/foreach_target.h"
#include "hwy/contrib/hash/cuckoo-inl.h"
#include "hwy/contrib/random/random-inl.h"
#include "hwy/highway.h"

HWY_BEFORE_NAMESPACE();
namespace hwy {
namespace HWY_NAMESPACE {
namespace {
#if HWY_TARGET != HWY_SCALAR && HWY_TARGET != HWY_EMU128
#include "pinned_cuckoo_build_setup.inc"

template <bool Rust>
class BuildTwoByTwo {
 public:
  explicit BuildTwoByTwo(size_t keys) : keys_(GenerateKeys(keys)) {
    if constexpr (Rust) {
      // Derive the stock pool size before constructing Rust workers. Never
      // hold two active pools, and keep setup out of construction timing.
      const size_t workers = MakePool().NumWorkers();
      rust_.reset(fairway_cuckoo2x2_pool_new(workers));
    } else {
      stock_.reset(new ThreadPool(MakePool()));
      stock_->SetWaitMode(PoolWaitMode::kSpin);
    }
  }

  void* Run() {
    if constexpr (Rust) {
      if (!rust_) return nullptr;
      return fairway_cuckoo2x2_build_in_pool(rust_.get(), keys_.data(), keys_.size());
    } else {
      auto table = BuildCuckoo2x2(Span<const uint32_t>(keys_.data(), keys_.size()), *stock_);
      if (table.entries.empty()) return nullptr;
      return new Cuckoo2x2Data(std::move(table));
    }
  }

  static void Drop(void* table) {
    if constexpr (Rust) fairway_cuckoo2x2_drop(table);
    else delete static_cast<Cuckoo2x2Data*>(table);
  }

 private:
  AlignedVector<uint32_t> keys_;
  std::unique_ptr<ThreadPool> stock_;
  std::unique_ptr<void, decltype(&fairway_cuckoo2x2_pool_drop)> rust_{
      nullptr, fairway_cuckoo2x2_pool_drop};
};

template <bool Rust>
BuildBench MakeTwoByTwo(size_t keys) {
  using W = BuildTwoByTwo<Rust>;
  return {
      new W(keys), [](void* p) { return static_cast<W*>(p)->Run(); }, &W::Drop,
      nullptr, [](void* p) { delete static_cast<W*>(p); },
  };
}

template <size_t Width, bool Pow2, bool Rust>
class BuildWork {
  using Traits = CuckooTraits<WeakTwoMul, Width, 1, Pow2>;
  using Stock = CuckooTableT<Traits>;
 public:
  BuildWork(size_t count, double epsilon, uint32_t attempts, uint32_t policy)
      : pool_(MakePool()), keys_(GenerateKeys(count)),
        epsilon_(epsilon), attempts_(attempts), policy_(policy) {
    pool_.SetWaitMode(PoolWaitMode::kSpin);
  }

  void* Run() {
    if constexpr (Rust) {

      return fairway_cuckoo_build(keys_.data(), keys_.size(), epsilon_, Width, 1,
                                 Pow2, policy_, attempts_, false, &report_);
    } else {
      CuckooBuildArgs args;
      args.epsilon = epsilon_;
      args.max_attempts = attempts_;
      args.algo = static_cast<CuckooBuildAlgo>(policy_);
      CuckooBuildStats stats;
      auto result = CuckooBuild(Traits{}, Span<const uint32_t>(keys_.data(), keys_.size()),
                                args, &stats);
      if (!stats.success) return nullptr;
      report_.primary = stats.num_primary;
      report_.attempts = stats.attempts;
      report_.greedy_remaining = stats.num_unmatched_after_greedy;
      // As in the standalone driver, destruction is outside the interval.
      return new Stock(std::move(result));
    }
  }

  static void Drop(void* ptr) {
    if constexpr (Rust) fairway_cuckoo_drop(ptr);
    else delete static_cast<Stock*>(ptr);
  }

  bool Verify(const void* ptr) const {
    fprintf(stderr, "%s: attempt=%u primary=%u after-greedy unmatched=%u\n",
            Rust ? "Fairway" : "Highway", report_.attempts - 1, report_.primary,
            report_.greedy_remaining);
    for (const uint32_t key : keys_) {
      if constexpr (Rust) {
        if (!fairway_cuckoo_contains(ptr, key)) return false;
      } else {
        if (!static_cast<const Stock*>(ptr)->QueryOne(key)) return false;
      }
    }
    return true;
  }

 private:
  ThreadPool pool_;
  AlignedVector<uint32_t> keys_;
  double epsilon_;
  uint32_t attempts_;
  uint32_t policy_;
  CuckooReport report_{};
};

template <size_t Width, bool Pow2, bool Rust>
BuildBench Make(size_t keys, double epsilon, uint32_t attempts, uint32_t policy) {
  using W = BuildWork<Width, Pow2, Rust>;
  return {
      new W(keys, epsilon, attempts, policy),
      [](void* p) { return static_cast<W*>(p)->Run(); }, &W::Drop,
      [](void* p, const void* table) { return static_cast<W*>(p)->Verify(table); },
      [](void* p) { delete static_cast<W*>(p); },
  };
}

template <size_t Width>
BuildBench Choose(size_t keys, double epsilon, uint32_t attempts, uint32_t policy,
                  bool pow2, bool rust) {
  if (rust) {
    return pow2 ? Make<Width, true, true>(keys, epsilon, attempts, policy)
                : Make<Width, false, true>(keys, epsilon, attempts, policy);
  }
  return pow2 ? Make<Width, true, false>(keys, epsilon, attempts, policy)
              : Make<Width, false, false>(keys, epsilon, attempts, policy);
}
#endif
}  // namespace

#if defined(FAIRWAY_CUCKOO_SPLIT_BUILD)
__attribute__((visibility("hidden"))) BuildBench CuckooBuildPrepareLarge(
    size_t keys, double epsilon, uint32_t attempts, uint32_t policy,
    size_t width, bool pow2, bool rust);
#endif

BuildBench
#if defined(FAIRWAY_CUCKOO_LARGE_TU)
CuckooBuildPrepareLarge
#else
CuckooBuildPrepare
#endif
    (size_t keys, double epsilon, uint32_t attempts, uint32_t policy,
     size_t width, bool pow2, bool rust) {
#if HWY_TARGET != HWY_SCALAR && HWY_TARGET != HWY_EMU128
#if !defined(FAIRWAY_CUCKOO_LARGE_TU)
  if (policy == 3) return rust ? MakeTwoByTwo<true>(keys) : MakeTwoByTwo<false>(keys);
#endif
  switch (width) {
#define RB(W) case W: return Choose<W>(keys, epsilon, attempts, policy, pow2, rust)
#if !defined(FAIRWAY_CUCKOO_LARGE_TU)
    RB(1); RB(2); RB(4);
#endif
#if defined(FAIRWAY_CUCKOO_LARGE_TU) || !defined(FAIRWAY_CUCKOO_SPLIT_BUILD)
    RB(8); RB(16); RB(32);
#else
    case 8: case 16: case 32:
      return CuckooBuildPrepareLarge(keys, epsilon, attempts, policy, width, pow2, rust);
#endif
#undef RB
  }
#else
  (void)keys; (void)epsilon; (void)attempts; (void)policy;
  (void)width; (void)pow2; (void)rust;
#endif
  return {};
}
}  // namespace HWY_NAMESPACE
}  // namespace hwy
HWY_AFTER_NAMESPACE();

#if HWY_ONCE && !defined(FAIRWAY_CUCKOO_LARGE_TU)
namespace hwy {
HWY_EXPORT(CuckooBuildPrepare);
extern "C" bool fairway_cuckoo_build_prepare(
    int64_t isa, size_t keys, double epsilon, uint32_t attempts,
    uint32_t policy, size_t width, bool pow2, bool rust, BuildBench* out) {
  SetSupportedTargetsForTest(0);
  if (!(isa & HWY_TARGETS & SupportedTargets())) return false;
  SetSupportedTargetsForTest(isa);
  *out = HWY_DYNAMIC_DISPATCH(CuckooBuildPrepare)(
      keys, epsilon, attempts, policy, width, pow2, rust);
  return out->state != nullptr;
}
}
#endif
