// Pinned Newton-orbit tutorial with its three distinct timed phases.
#include <memory>

#define main PinnedMandelbrotMain
#include "hwy/examples/mandelbrot.cc"
#undef main

extern "C" int64_t fairway_tutorial_native_target();
extern "C" void fairway_mandelbrot(uint8_t*, uint8_t*, uint8_t*, float*, float*,
                                   size_t, size_t, size_t, size_t, size_t, float, bool, bool);
extern "C" void fairway_mandelbrot_rgb(const uint8_t*, const uint8_t*, const uint8_t*,
                                       uint8_t*, size_t, bool);

struct MandelbrotBench {
  void* state;
  double (*once)(void*);
  void (*drop)(void*);
};

namespace hwy {
namespace {
struct Image {
#include "pinned_mandelbrot_setup.inc"
  const size_t n = x_points * y_points;
  AlignedVector<uint8_t> r = AlignedVector<uint8_t>(n);
  AlignedVector<uint8_t> g = AlignedVector<uint8_t>(n);
  AlignedVector<uint8_t> b = AlignedVector<uint8_t>(n);
  AlignedVector<uint8_t> ppm = AlignedVector<uint8_t>(3*n);
  AlignedVector<float> x = AlignedVector<float>(n);
  AlignedVector<float> y = AlignedVector<float>(n);

  template <bool Rust, bool Simd>
  void Setup() {
    if constexpr (Rust) {
      fairway_mandelbrot(r.data(), g.data(), b.data(), x.data(), y.data(),
        x_points, y_points, iter_max_r, iter_max_g, iter_max_b, escape_value, false, Simd);
    } else if constexpr (Simd) {
      HWY_DYNAMIC_DISPATCH(MandelbrotSimdSetup)(r.data(), g.data(), b.data(), x.data(),
                                                y.data(), x_points, y_points);
    } else {
      MandelbrotScalarSetup(r.data(), g.data(), b.data(), x.data(), y.data(), x_points, y_points);
    }
  }

  template <bool Rust, bool Simd>
  void Compute() {
    if constexpr (Rust) {
      fairway_mandelbrot(r.data(), g.data(), b.data(), x.data(), y.data(),
        x_points, y_points, iter_max_r, iter_max_g, iter_max_b, escape_value, true, Simd);
    } else if constexpr (Simd) {
      HWY_DYNAMIC_DISPATCH(MandelbrotSimdCompute)(r.data(), g.data(), b.data(), x.data(),
          y.data(), x_points, y_points, iter_max_r, iter_max_g, iter_max_b, escape_value);
    } else {
      MandelbrotScalarCompute(r.data(), g.data(), b.data(), x.data(),
          y.data(), x_points, y_points, iter_max_r, iter_max_g, iter_max_b, escape_value);
    }
  }

  template <bool Rust, bool Simd>
  void Convert() {
    if constexpr (Rust) {
      fairway_mandelbrot_rgb(r.data(), g.data(), b.data(), ppm.data(), n, Simd);
    } else if constexpr (Simd) {
      HWY_DYNAMIC_DISPATCH(CreatePPMSimd)(r.data(), g.data(), b.data(), ppm.data(), x_points, y_points);
    } else {
      CreatePPMScalar(r.data(), g.data(), b.data(), ppm.data(), x_points, y_points);
    }
  }

  template <bool Rust, bool Simd>
  void Render() {
    Setup<Rust, Simd>();
    Compute<Rust, Simd>();
    Convert<Rust, Simd>();
  }
};

template <bool Rust, bool Simd>
struct Case {
  Image image;
  int phase;

  static double Once(void* raw) {
    auto& s = *static_cast<Case*>(raw);
    if (s.phase == 1) s.image.template Setup<Rust, Simd>();
    const double start = platform::Now();
    switch (s.phase) {
      case 0: s.image.template Setup<Rust, Simd>(); break;
      case 1: s.image.template Compute<Rust, Simd>(); break;
      case 2: s.image.template Convert<Rust, Simd>(); break;
    }
    return platform::Now() - start;
  }
  static void Drop(void* raw) { delete static_cast<Case*>(raw); }
};

template <bool Rust, bool Simd>
MandelbrotBench Prepare(int phase) {
  using Bench = Case<Rust, Simd>;
  auto s = std::make_unique<Bench>();
  s->phase = phase;
  if (phase == 2) {
    s->image.template Setup<Rust, Simd>();
    s->image.template Compute<Rust, Simd>();
  }
  return {s.release(), &Bench::Once, &Bench::Drop};
}

bool Select(int64_t target, bool rust) {
  if (!(SupportedTargets() & target) ||
      (rust && fairway_tutorial_native_target() != target)) return false;
  SetSupportedTargetsForTest(target);
  return DispatchedTarget() != HWY_SCALAR;
}
}  // namespace

extern "C" bool fairway_mandelbrot_accept(int64_t target, bool rust, bool simd) {
  if (!Select(target, rust)) return false;
  Image reference, actual;
  reference.Render<false, false>();
  if (!rust) actual.Render<false, true>();
  else if (simd) actual.Render<true, true>();
  else actual.Render<true, false>();
  return Validate(reference.ppm.data(), actual.ppm.data(), actual.x_points, actual.y_points);
}

extern "C" bool fairway_mandelbrot_prepare(int64_t target, int phase, bool simd, bool rust,
                                           MandelbrotBench* result) {
  if (!Select(target, rust)) return false;
  *result = rust ? (simd ? Prepare<true, true>(phase) : Prepare<true, false>(phase))
                 : (simd ? Prepare<false, true>(phase) : Prepare<false, false>(phase));
  return true;
}
}  // namespace hwy
