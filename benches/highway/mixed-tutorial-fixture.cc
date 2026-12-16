// Benchmark the pinned scalar and SIMD functions without rewriting them.
#include <memory>
#include <utility>
#define main PinnedMixedDotMain
#include "hwy/examples/dot_product_mixed_precision.cc"
#undef main

extern "C" int64_t fairway_tutorial_native_target();
extern "C" uint32_t fairway_mixed_tutorial_dot(const uint8_t*, const uint8_t*,
                                              size_t, bool);

namespace hwy {
namespace {
struct MixedState {
  std::vector<uint8_t> a, b;
  bool rust, simd;
  uint32_t first, second;
};

uint32_t Evaluate(const MixedState& s, bool simd) {
  const auto* a = s.a.data();
  const auto* b = s.b.data();
  const size_t n = s.a.size();
  if (s.rust) return fairway_mixed_tutorial_dot(a, b, n, simd);
  return simd ? HWY_DYNAMIC_DISPATCH(DotProductSIMD)(a, b, n)
              : DotProductScalar(a, b, n);
}
}  // namespace

extern "C" void* fairway_mixed_tutorial_prepare(int64_t target, bool simd, bool rust) {
  if (!(SupportedTargets() & target) ||
      (rust && fairway_tutorial_native_target() != target)) return nullptr;
  SetSupportedTargetsForTest(target);
#include "pinned_mixed_tutorial_setup.inc"
  std::unique_ptr<MixedState> state(
      new MixedState{std::move(a), std::move(b), rust, simd, 0, 0});
  if (simd) state->first = Evaluate(*state, false);
  return state.release();
}

extern "C" double fairway_mixed_tutorial_once(void* raw) {
  auto& state = *static_cast<MixedState*>(raw);
  const double start = platform::Now();
  const uint32_t value = Evaluate(state, state.simd);
  const double elapsed = platform::Now() - start;
  if (state.simd) state.second = value;
  else state.first = value;
  return elapsed;
}

extern "C" bool fairway_mixed_tutorial_verify(void* raw) {
  auto& state = *static_cast<MixedState*>(raw);
  if (!state.simd) state.second = Evaluate(state, true);
  return state.first == state.second;
}

extern "C" void fairway_mixed_tutorial_drop(void* raw) {
  delete static_cast<MixedState*>(raw);
}
}  // namespace hwy
