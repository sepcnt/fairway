// Only the ThreadPool operation boundary is replaced. Cases are extracted
// verbatim from the pinned source.
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <new>
#include <thread>
#include <vector>

#include "hwy/base.h"
#include "hwy/contrib/thread_pool/futex.h"
#include "hwy/contrib/thread_pool/thread_pool.h"
#include "hwy/tests/hwy_gtest.h"
#include "hwy/tests/test_util-inl.h"

extern "C" bool fairway_thread_pool_coprime(uint32_t, uint32_t);
extern "C" uint32_t fairway_thread_pool_stride(uint32_t, uint32_t);
extern "C" uint32_t fairway_thread_pool_next(uint32_t, uint32_t, uint32_t);

using RangeTask = void (*)(const void*, uint64_t, size_t);
extern "C" void* fairway_thread_pool_assignments(uint32_t);
extern "C" void fairway_thread_pool_reset(void*, uint64_t, uint64_t);
extern "C" void fairway_thread_pool_run_worker(const void*, uint32_t,
                                                const void*, RangeTask);
extern "C" void fairway_thread_pool_free_assignments(void*);

extern "C" void* fairway_thread_pool_waiter(size_t);
extern "C" void fairway_thread_pool_wake(const void*, uint32_t, uint8_t);
extern "C" void fairway_thread_pool_wait(const void*, size_t, uint32_t, uint8_t);
extern "C" void fairway_thread_pool_free_waiter(void*);

extern "C" void* fairway_thread_pool_new(size_t);
extern "C" size_t fairway_thread_pool_max_helpers();
extern "C" size_t fairway_thread_pool_workers(const void*);
extern "C" void fairway_thread_pool_set_wait(void*, bool);
extern "C" void fairway_thread_pool_run(void*, uint64_t, uint64_t,
                                         const void*, RangeTask);
extern "C" void fairway_thread_pool_drop(void*);

namespace hwy {
class FairwayThreadPool {
 public:
  explicit FairwayThreadPool(size_t helpers)
      : handle_(fairway_thread_pool_new(helpers)) {
    if (!handle_) throw std::bad_alloc();
  }

  FairwayThreadPool(const FairwayThreadPool&) = delete;
  FairwayThreadPool& operator=(const FairwayThreadPool&) = delete;
  ~FairwayThreadPool() { fairway_thread_pool_drop(handle_); }

  static size_t MaxThreads() { return fairway_thread_pool_max_helpers(); }
  size_t NumWorkers() const { return fairway_thread_pool_workers(handle_); }

  void SetWaitMode(PoolWaitMode wait) {
    fairway_thread_pool_set_wait(handle_, wait == PoolWaitMode::kSpin);
  }

  template <class F>
  void Run(uint64_t begin, uint64_t end, const F& f) {
    fairway_thread_pool_run(
        handle_, begin, end, &f,
        [](const void* state, uint64_t task, size_t worker) {
          (*static_cast<const F*>(state))(task, worker);
        });
  }

 private:
  void* handle_;
};

namespace pool {
namespace {

class ShuffledIota {
 public:
  explicit ShuffledIota(uint32_t stride) : stride_(stride) {}

  static bool CoprimeNonzero(uint32_t a, uint32_t b) {
    return fairway_thread_pool_coprime(a, b);
  }

  static uint32_t FindAnotherCoprime(uint32_t size, uint32_t seed) {
    return fairway_thread_pool_stride(size, seed);
  }

  uint32_t Next(uint32_t current, const Divisor64& divisor) const {
    return fairway_thread_pool_next(static_cast<uint32_t>(divisor.GetDivisor()),
                                    stride_, current);
  }

 private:
  uint32_t stride_;
};

#include "pinned_thread_pool_permutation.inc"

// The original TestTasks simulates all worker IDs on the calling thread.
// These wrappers only replace its worker-assignment API; no threads are spawned.
struct Shared {
  static Shared& Get() {
    static Shared shared;
    return shared;
  }
};
struct Stats {};
struct Worker {
  void* assignments;
  uint32_t index;
  void* waiter;
  uint32_t WorkerEpoch() const { return 1; }
};

struct FairwayWorkerLifecycle {
  static Worker* Init(uint8_t* storage, size_t threads, PoolWorkerMapping,
                      const Divisor64&, Shared&) {
    auto* workers = ::new (static_cast<void*>(storage)) Worker[threads + 1];
    auto* state = fairway_thread_pool_assignments(static_cast<uint32_t>(threads + 1));
    auto* waiter = fairway_thread_pool_waiter(threads);
    for (size_t index = 0; index <= threads; ++index) {
      workers[index] = Worker{state, static_cast<uint32_t>(index), waiter};
    }
    return workers;
  }

  static void Destroy(Worker* workers, size_t /* count */) {
    fairway_thread_pool_free_waiter(workers->waiter);
    fairway_thread_pool_free_assignments(workers->assignments);
  }
};

class Tasks {
 public:
  template <class F>
  void Set(uint64_t, uint64_t, const F& task) {
    context_ = &task;
    call_ = [](const void* context, uint64_t item, size_t worker) {
      (*static_cast<const F*>(context))(item, worker);
    };
  }

  static void DivideRangeAmongWorkers(uint64_t begin, uint64_t end,
                                       const Divisor64&, Worker* workers) {
    fairway_thread_pool_reset(workers->assignments, begin, end);
  }

  void WorkerRun(Worker* worker, const Shared&, Stats&) const {
    fairway_thread_pool_run_worker(worker->assignments, worker->index, context_, call_);
  }

 private:
  const void* context_ = nullptr;
  RangeTask call_ = nullptr;
};

struct WaitAdapter {
  uint8_t mode;
  void WakeWorkers(Worker* workers, uint32_t epoch) const {
    fairway_thread_pool_wake(workers->waiter, epoch, mode);
  }
  template <class Spin>
  void UntilWoken(const Worker& worker, const Spin&) const {
    fairway_thread_pool_wait(worker.waiter, worker.index - 1,
                             worker.WorkerEpoch(), mode);
  }
};

template <class Fn>
void FairwayCallWithConfig(const Config& config, Fn&& fn) {
  fn(SpinPause(), WaitAdapter{static_cast<uint8_t>(config.wait_type)});
}

#define WorkerLifecycle FairwayWorkerLifecycle
#define CallWithConfig FairwayCallWithConfig
#include "pinned_thread_pool_waiter.inc"
#include "pinned_thread_pool_assignments.inc"
#undef CallWithConfig
#undef WorkerLifecycle

#define ThreadPool FairwayThreadPool
#include "pinned_thread_pool_runtime.inc"
#undef ThreadPool


}  // namespace
}  // namespace pool

namespace {
#define ThreadPool FairwayThreadPool
#include "pinned_thread_pool_ping_pong.inc"
#undef ThreadPool
}  // namespace

}  // namespace hwy

HWY_TEST_MAIN();
