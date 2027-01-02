// Bind the pinned hash evaluator to either stock or Fairway mixers.
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <type_traits>
#include <vector>

#include "hwy/base.h"
#ifndef HWY_DISABLED_TARGETS
#define HWY_DISABLED_TARGETS (HWY_SSE2 | HWY_SSSE3 | HWY_SSE4)
#endif
#include "hwy/nanobenchmark.h"
#include "hwy/stats.h"

#undef HWY_TARGET_INCLUDE
#define HWY_TARGET_INCLUDE "original-hash-eval.cc"
#include "hwy/foreach_target.h"
#include "hwy/contrib/algo/find-inl.h"
#include "hwy/contrib/hash/hash-inl.h"
#include "hwy/contrib/random/random-inl.h"
#include "hwy/contrib/sort/vqsort.h"
#include "hwy/contrib/thread_pool/index_range.h"
#include "hwy/contrib/thread_pool/thread_pool.h"
#include "hwy/contrib/thread_pool/topology.h"
#include "hwy/profiler.h"
#include "hwy/timer.h"
#include "hwy/highway.h"
#include "hwy/tests/test_util-inl.h"

extern "C" void fairway_original_int_hash(uint32_t, uint32_t, uint64_t, void*, size_t);

HWY_BEFORE_NAMESPACE();
namespace hwy {
namespace HWY_NAMESPACE {
namespace {
#if HWY_TARGET != HWY_SCALAR
#ifndef FAIRWAY_HASH_EVAL_STOCK
#include "original-int-hash-forwarding.h"
#include "pinned_int_hash_enum.inc"
#endif
#include "pinned_hash_eval_cases.inc"
#endif
}  // namespace

void RunOriginalHashEval() {
#if HWY_TARGET != HWY_SCALAR
  RunAll();
#endif
}
}  // namespace HWY_NAMESPACE
}  // namespace hwy
HWY_AFTER_NAMESPACE();

#if HWY_ONCE
namespace hwy {
HWY_EXPORT(RunOriginalHashEval);
void DispatchOriginalHashEval() {
  HWY_DYNAMIC_DISPATCH(RunOriginalHashEval)();
}
}  // namespace hwy

int main(int argc, char** argv) {
  if (argc != 2) return 2;
  const int64_t target = std::strcmp(argv[1], "AVX2") == 0 ? HWY_AVX2 :
      std::strcmp(argv[1], "AVX3_ZEN4") == 0 ? HWY_AVX3_ZEN4 : 0;
  if (!(target & HWY_TARGETS & hwy::SupportedTargets())) return 3;
  const hwy::Topology topology;
  const size_t threads = topology.packages.empty()
      ? hwy::ThreadPool::MaxThreads() : topology.packages[0].cores.size() - 1;
  if (threads >= 8) {
    std::fprintf(stderr, "Stock hash_eval exceeds the eight-worker cap\n");
    return 4;
  }
  hwy::SetSupportedTargetsForTest(target);
  hwy::DispatchOriginalHashEval();
  return 0;
}
#endif
