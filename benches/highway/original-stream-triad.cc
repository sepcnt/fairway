// Reuse the stock optimized functions and comparator without altering source.
#include <array>
#include <cstring>
#include <memory>
#include <utility>
#define main PinnedHighwayStreamTriadMain
#include "hwy/examples/stream_triad.cc"
#undef main

extern "C" void fairway_stream_triad(uint32_t variant, float* a, const float* b,
                                     const float* c, size_t count, float q,
                                     size_t workers);

namespace hwy {
int AcceptStreamTriad() {
#include "pinned_stream_triad_setup.inc"
  const size_t workers = ThreadPool::MaxThreads() + 1;
  HWY_DYNAMIC_DISPATCH(StreamTriadScalar)(a_scalar.data(), b.data(), c.data(),
                                          q, count);
  fairway_stream_triad(1, a_simd.data(), b.data(), c.data(), count, q, workers);
  const bool simd_validate = HWY_DYNAMIC_DISPATCH(TriadValidate)(
      a_scalar.data(), a_simd.data(), count, threshold);
  fairway_stream_triad(2, a_scalar_threads.data(), b.data(), c.data(), count,
                       q, workers);
  const bool scalar_threads_validate = HWY_DYNAMIC_DISPATCH(TriadValidate)(
      a_scalar.data(), a_scalar_threads.data(), count, threshold);
  fairway_stream_triad(3, a_simd_threads.data(), b.data(), c.data(), count,
                       q, workers);
  const bool simd_threads_validate = HWY_DYNAMIC_DISPATCH(TriadValidate)(
      a_scalar.data(), a_simd_threads.data(), count, threshold);
  std::printf("Stream Triad original validator, %zu elements, %zu workers: "
              "SIMD=%d ThreadedScalarLabel=%d ThreadedSIMD=%d\n",
              count, workers, simd_validate, scalar_threads_validate,
              simd_threads_validate);
  if (simd_validate && scalar_threads_validate && simd_threads_validate) ret = 0;
  return ret;
}
}  // namespace hwy

#ifndef FAIRWAY_STREAM_TRIAD_FIXTURE
int main(int argc, char** argv) {
  if (argc != 2) return 2;
  int64_t target;
  if (std::strcmp(argv[1], "AVX2") == 0) target = HWY_AVX2;
  else if (std::strcmp(argv[1], "AVX3_ZEN4") == 0) target = HWY_AVX3_ZEN4;
  else return 2;
  if (!(hwy::SupportedTargets() & target)) return 2;
  hwy::SetSupportedTargetsForTest(target);
  return hwy::AcceptStreamTriad();
}
#else
extern "C" int64_t fairway_tutorial_native_target();

namespace hwy {
namespace {
struct TriadState {
  std::array<AlignedVector<float>, 4> output;
  AlignedVector<float> b, c;
  size_t count;
  float q, threshold;
  uint32_t variant;
  bool rust;
};

void RunTriad(TriadState& state, uint32_t variant) {
  float* a = state.output[variant].data();
  const float* b = state.b.data();
  const float* c = state.c.data();
  if (state.rust) {
    const size_t workers = variant == 3 ? ThreadPool::MaxThreads() + 1 : 1;
    return fairway_stream_triad(variant, a, b, c, state.count, state.q, workers);
  }
  switch (variant) {
    // Preserve the source's Threaded scalar label calling scalar.
    case 0:
    case 2:
      return HWY_DYNAMIC_DISPATCH(StreamTriadScalar)(a, b, c, state.q, state.count);
    case 1:
      return HWY_DYNAMIC_DISPATCH(StreamTriadSIMD)(a, b, c, state.q, state.count);
    default:
      return HWY_DYNAMIC_DISPATCH(StreamTriadSIMDThreads)(a, b, c, state.q, state.count);
  }
}

bool ValidTriad(TriadState& state, uint32_t variant) {
  return variant == 0 || HWY_DYNAMIC_DISPATCH(TriadValidate)(
      state.output[0].data(), state.output[variant].data(), state.count, state.threshold);
}
}  // namespace

extern "C" void* fairway_stream_triad_prepare(int64_t target, uint32_t variant, bool rust) {
  if (variant > 3 || !(SupportedTargets() & target) ||
      (rust && fairway_tutorial_native_target() != target) ||
      (variant == 3 && ThreadPool::MaxThreads() + 1 > 8)) return nullptr;
  SetSupportedTargetsForTest(target);
#include "pinned_stream_triad_setup.inc"
  (void)ret;
  std::unique_ptr<TriadState> state(new TriadState{
      {std::move(a_scalar), std::move(a_simd), std::move(a_scalar_threads),
       std::move(a_simd_threads)}, std::move(b), std::move(c),
      count, q, threshold, variant, rust});
  // Only the requested row will be timed. Reproduce the earlier
  // source operations and validations to preserve the cache state.
  for (uint32_t prior = 0; prior < variant; ++prior) {
    RunTriad(*state, prior);
    if (!ValidTriad(*state, prior)) return nullptr;
  }
  return state.release();
}

extern "C" double fairway_stream_triad_once(void* raw) {
  auto& state = *static_cast<TriadState*>(raw);
  const double begin = platform::Now();
  RunTriad(state, state.variant);
  return platform::Now() - begin;
}

extern "C" bool fairway_stream_triad_validate(void* raw) {
  auto& state = *static_cast<TriadState*>(raw);
  return ValidTriad(state, state.variant);
}

extern "C" void fairway_stream_triad_drop(void* raw) {
  delete static_cast<TriadState*>(raw);
}
}  // namespace hwy
#endif
