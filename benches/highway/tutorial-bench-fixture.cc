#include <cmath>
#include <numeric>

#include "hwy/aligned_allocator.h"
#include "hwy/nanobenchmark.h"

#ifndef FAIRWAY_TUTORIAL_ABI
#define FAIRWAY_TUTORIAL_ABI
extern "C" int64_t fairway_tutorial_native_target();
extern "C" float fairway_tutorial_dot(const float*, const float*, size_t);
extern "C" void fairway_tutorial_delta(const float*, float*, size_t);
struct TutorialBench {
  void* state;
  size_t count;
  uint64_t (*run)(void*, size_t);
  void (*verify)(void*, size_t);
  void (*drop)(void*);
};
#endif

#undef HWY_TARGET_INCLUDE
#define HWY_TARGET_INCLUDE "tutorial-bench-fixture.cc"
#include "hwy/foreach_target.h"
#include "hwy/highway.h"

HWY_BEFORE_NAMESPACE();
namespace hwy {
namespace HWY_NAMESPACE {
namespace {
#if HWY_TARGET != HWY_SCALAR
using hwy::HWY_NAMESPACE::CombineShiftRightLanes;
#endif
#include "pinned_tutorial_inputs.inc"
#include "pinned_tutorial_kernels.inc"
#include "pinned_tutorial_rust.inc"

template <class T>
TutorialBench SetupTutorial() {
  const size_t count = T::NumItems() * size_t(Unpredictable1());
  return {new T, count,
          [](void* p, size_t n) -> uint64_t { return (*static_cast<T*>(p))(n); },
          [](void* p, size_t n) { static_cast<T*>(p)->Verify(n); },
          [](void* p) { delete static_cast<T*>(p); }};
}
}  // namespace

TutorialBench TutorialPrepare(uint32_t mode, bool rust) {
  if (mode == 0) return rust ? SetupTutorial<RustDot>() : SetupTutorial<BenchmarkDot>();
  return rust ? SetupTutorial<RustDelta>() : SetupTutorial<BenchmarkDelta>();
}
}  // namespace HWY_NAMESPACE
}  // namespace hwy
HWY_AFTER_NAMESPACE();

#if HWY_ONCE
namespace hwy {
HWY_EXPORT(TutorialPrepare);
extern "C" bool fairway_tutorial_prepare(int64_t target, uint32_t mode, bool rust,
                                         TutorialBench* result) {
  if (mode > 1 || !(SupportedTargets() & target) ||
      (rust && fairway_tutorial_native_target() != target)) return false;
  SetSupportedTargetsForTest(target);
  *result = HWY_DYNAMIC_DISPATCH(TutorialPrepare)(mode, rust);
  return true;
}
}  // namespace hwy
#endif
