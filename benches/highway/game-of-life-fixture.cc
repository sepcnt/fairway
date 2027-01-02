// The pinned 512 x 512 seeded toroidal grid, 50 generations and parity check.
#include <algorithm>
#include <memory>
#include <utility>

#define main PinnedGameOfLifeMain
#include "hwy/examples/game_of_life.cc"
#undef main

extern "C" int64_t fairway_tutorial_native_target();
extern "C" void fairway_game_of_life(uint8_t*, uint8_t*, size_t, size_t, size_t, bool);

struct LifeBench {
  void* state;
  double (*once)(void*);
  void (*drop)(void*);
};

namespace hwy {
namespace {
template <bool Rust, bool Simd>
void Evolve(uint8_t* a, uint8_t* b, size_t nx, size_t ny, size_t rounds) {
  if constexpr (Rust) {
    fairway_game_of_life(a, b, nx, ny, rounds, Simd);
  } else if constexpr (Simd) {
    GameOfLifeSimd(a, b, nx, ny, rounds);
  } else {
    GameOfLifeScalar(a, b, nx, ny, rounds);
  }
}

template <bool Rust, bool Simd>
struct Case {
  AlignedVector<uint8_t> seed, first, second;
  size_t width, height, steps;

  static double Once(void* raw) {
    auto& s = *static_cast<Case*>(raw);
    std::copy(s.seed.begin(), s.seed.end(), s.first.begin());
    std::fill(s.second.begin(), s.second.end(), 0);
    const double start = platform::Now();
    Evolve<Rust, Simd>(s.first.data(), s.second.data(), s.width, s.height, s.steps);
    return platform::Now() - start;
  }
  static void Drop(void* raw) { delete static_cast<Case*>(raw); }
};

template <bool Rust, bool Simd>
LifeBench Prepare() {
#include "pinned_life_setup.inc"
  (void)validated;
  using Bench = Case<Rust, Simd>;
  auto s = std::make_unique<Bench>(Bench{std::move(a_scalar_byte), std::move(a_simd_byte),
                                       std::move(b_simd_byte), nx, ny, iterations});
  return {s.release(), &Bench::Once, &Bench::Drop};
}

bool Select(int64_t target, bool rust) {
  if (!(SupportedTargets() & target) ||
      (rust && fairway_tutorial_native_target() != target)) return false;
  SetSupportedTargetsForTest(target);
  return true;
}
}  // namespace

extern "C" bool fairway_life_accept(int64_t target, bool rust, bool simd) {
  if (!Select(target, rust)) return false;
#include "pinned_life_setup.inc"
  GameOfLifeScalar(a_scalar_byte.data(), b_scalar_byte.data(), nx, ny, iterations);
  if (rust) {
    fairway_game_of_life(a_simd_byte.data(), b_simd_byte.data(), nx, ny, iterations, simd);
  } else {
    GameOfLifeSimd(a_simd_byte.data(), b_simd_byte.data(), nx, ny, iterations);
  }
#include "pinned_life_verify.inc"
  return validated;
}

extern "C" bool fairway_life_prepare(int64_t target, bool simd, bool rust, LifeBench* result) {
  if (!Select(target, rust)) return false;
  *result = rust ? (simd ? Prepare<true, true>() : Prepare<true, false>())
                 : (simd ? Prepare<false, true>() : Prepare<false, false>());
  return true;
}
}  // namespace hwy
