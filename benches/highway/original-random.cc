// Original Xoshiro reference bodies are preserved, including stock scalar Xoshiro.
#include <array>
#include <cstring>
#include <ctime>
#include <iostream>
#include <limits>
#include <memory>
#include <random>
#include <vector>

#undef HWY_TARGET_INCLUDE
#define HWY_TARGET_INCLUDE "original-random.cc"
#include "hwy/foreach_target.h"
#include "hwy/highway.h"
#include "hwy/contrib/random/random-inl.h"
#include "hwy/tests/test_util-inl.h"

extern "C" void* fairway_xoshiro_create(uint64_t, uint64_t, size_t);
extern "C" void fairway_xoshiro_drop(void*);
extern "C" void fairway_xoshiro_state(const void*, uint64_t*);
extern "C" void fairway_xoshiro_fill(void*, void*, size_t, bool);
extern "C" void* fairway_cached_xoshiro_create(uint64_t, uint64_t, size_t);
extern "C" void fairway_cached_xoshiro_drop(void*);
extern "C" uint64_t fairway_cached_xoshiro_next(void*);

extern "C" void* fairway_aes_ctr_create(bool);
extern "C" void fairway_aes_ctr_drop(void*);
extern "C" void* fairway_aes_ctr_stream(const void*, uint64_t);
extern "C" void fairway_aes_ctr_stream_drop(void*);
extern "C" uint64_t fairway_aes_ctr_next(void*);
extern "C" float fairway_aes_ctr_normalized(void*);

HWY_BEFORE_NAMESPACE();
namespace hwy {
namespace HWY_NAMESPACE {
namespace {
class VectorXoshiro {
  using Tag = ScalableTag<uint64_t>;
  static constexpr size_t kMax = MaxLanes(Tag());

 public:
  explicit VectorXoshiro(uint64_t seed, uint64_t thread = 0)
      : plan_(fairway_xoshiro_create(seed, thread, Lanes(Tag())),
              &fairway_xoshiro_drop) {}

  Vec<Tag> operator()() {
    HWY_ALIGN uint64_t data[kMax]{};
    fairway_xoshiro_fill(plan_.get(), data, Lanes(Tag()), false);
    return Load(Tag(), data);
  }
  AlignedVector<uint64_t> operator()(size_t n) {
    AlignedVector<uint64_t> data(n);
    fairway_xoshiro_fill(plan_.get(), data.data(), n, false);
    return data;
  }
  template <size_t N>
  std::array<uint64_t, N> operator()() {
    std::array<uint64_t, N> data{};
    fairway_xoshiro_fill(plan_.get(), data.data(), N, false);
    return data;
  }

  struct State {
    std::array<uint64_t, 4 * kMax> words{};
    size_t lanes;
    const uint64_t* operator[](std::array<size_t, 1> row) const {
      return words.data() + row[0] * lanes;
    }
  };

  State GetState() const {
    State state{{}, Lanes(Tag())};
    fairway_xoshiro_state(plan_.get(), state.words.data());
    return state;
  }

#if HWY_HAVE_FLOAT64
  Vec<ScalableTag<double>> Uniform() {
    const ScalableTag<double> d;
    HWY_ALIGN double data[MaxLanes(ScalableTag<double>())]{};
    fairway_xoshiro_fill(plan_.get(), data, Lanes(d), true);
    return Load(d, data);
  }
  AlignedVector<double> Uniform(size_t n) {
    AlignedVector<double> data(n);
    fairway_xoshiro_fill(plan_.get(), data.data(), n, true);
    return data;
  }
  template <size_t N>
  std::array<double, N> Uniform() {
    std::array<double, N> data{};
    fairway_xoshiro_fill(plan_.get(), data.data(), N, true);
    return data;
  }
#endif

 private:
  std::unique_ptr<void, decltype(&fairway_xoshiro_drop)> plan_;
};

template <size_t = 1024>
class CachedXoshiro {
 public:
  using result_type = uint64_t;

  explicit CachedXoshiro(uint64_t seed, uint64_t thread = 0)
      : plan_(fairway_cached_xoshiro_create(seed, thread, Lanes(ScalableTag<uint64_t>())),
              &fairway_cached_xoshiro_drop) {}

  static constexpr result_type min() { return 0; }
  static constexpr result_type max() { return std::numeric_limits<result_type>::max(); }
  result_type operator()() { return fairway_cached_xoshiro_next(plan_.get()); }

 private:
  std::unique_ptr<void, decltype(&fairway_cached_xoshiro_drop)> plan_;
};

class AesCtrEngine {
 public:
  explicit AesCtrEngine(bool deterministic)
      : engine_(fairway_aes_ctr_create(deterministic), &fairway_aes_ctr_drop) {}

  const void* handle() const { return engine_.get(); }

 private:
  std::unique_ptr<void, decltype(&fairway_aes_ctr_drop)> engine_;
};

class RngStream {
 public:
  RngStream(const AesCtrEngine& engine, uint64_t id)
      : stream_(fairway_aes_ctr_stream(engine.handle(), id),
                &fairway_aes_ctr_stream_drop) {}

  uint64_t operator()() { return fairway_aes_ctr_next(stream_.get()); }
  float Normalized() { return fairway_aes_ctr_normalized(stream_.get()); }

 private:
  std::unique_ptr<void, decltype(&fairway_aes_ctr_stream_drop)> stream_;
};

HWY_MAYBE_UNUSED float RandomNormalizedFloat(RngStream& stream) {
  return stream.Normalized();
}

#include "pinned_xoshiro_cases.inc"
#if HWY_TARGET != HWY_SCALAR
#include "pinned_aes_ctr_cases.inc"
#endif
}  // namespace

void RunOriginalXoshiro() {
  TestSeeding();
  TestMultiThreadSeeding();
  TestRandomUint64();
  TestNextNRandomUint64();
  TestNextFixedNRandomUint64();
  TestCachedXorshiro();
  TestUniformDist();
  TestNextNUniformDist();
  TestNextFixedNUniformDist();
  TestNextNRemainder();
  TestUniformCachedXorshiro();
}
void RunOriginalAesCtr() {
#if HWY_TARGET != HWY_SCALAR
  TestAesCtrDeterministic();
  TestAesCtrSeeded();
  TestAesCtrStreamsDiffer();
  TestAesCtrBitDistribution();
  TestAesCtrChiSquared();
  TestRandomNormalizedFloat();
#endif
}
}  // namespace HWY_NAMESPACE
}  // namespace hwy
HWY_AFTER_NAMESPACE();

#if HWY_ONCE
namespace hwy {
HWY_EXPORT(RunOriginalXoshiro);
HWY_EXPORT(RunOriginalAesCtr);
void DispatchOriginalAesCtr() { HWY_DYNAMIC_DISPATCH(RunOriginalAesCtr)(); }
void DispatchOriginalXoshiro() { HWY_DYNAMIC_DISPATCH(RunOriginalXoshiro)(); }
}  // namespace hwy

int main(int argc, char** argv) {
  const bool aes = argc == 3 && std::strcmp(argv[2], "aes") == 0;
  if (argc != 2 && !aes) return 2;
  const int64_t target = std::strcmp(argv[1], "AVX2") == 0 ? HWY_AVX2 :
      std::strcmp(argv[1], "AVX3_ZEN4") == 0 ? HWY_AVX3_ZEN4 :
      std::strcmp(argv[1], "NEON") == 0 ? HWY_NEON :
      (aes && std::strcmp(argv[1], "SVE2") == 0) ? HWY_SVE2 :
      std::strcmp(argv[1], "WASM") == 0 ? HWY_WASM :
      std::strcmp(argv[1], "SCALAR") == 0 ? HWY_SCALAR : 0;
  if (aes && target == HWY_SCALAR) return 3;
  if (!(target & HWY_TARGETS & hwy::SupportedTargets())) return 3;
  hwy::SetSupportedTargetsForTest(target);
  if (aes) {
    hwy::DispatchOriginalAesCtr();
  } else {
    hwy::DispatchOriginalXoshiro();
  }
  return 0;
}
#endif
