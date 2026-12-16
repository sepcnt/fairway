// Pinned FloatManip test groups with the arithmetic supplied by Fairway.
#include <cmath>
#include <cstring>
#include <limits>
#include <vector>
#include "hwy/base.h"
#ifndef HWY_DISABLED_TARGETS
#define HWY_DISABLED_TARGETS (HWY_NEON | HWY_SVE)
#endif

#undef HWY_TARGET_INCLUDE
#define HWY_TARGET_INCLUDE "original-float-manip.cc"
#include "hwy/foreach_target.h"
#include "hwy/highway.h"
#include "hwy/tests/test_util-inl.h"

extern "C" {
void fairway_ilogb_f32(const float*, int32_t*, size_t);
void fairway_ilogb_packet_f32(const float*, int32_t*, size_t);
void fairway_ilogb_f64(const double*, int64_t*, size_t);
void fairway_ilogb_packet_f64(const double*, int64_t*, size_t);
void fairway_logb_f32(const float*, float*, size_t);
void fairway_logb_packet_f32(const float*, float*, size_t);
void fairway_logb_f64(const double*, double*, size_t);
void fairway_logb_packet_f64(const double*, double*, size_t);
void fairway_modf_f32(const float*, float*, float*, size_t);
void fairway_modf_packet_f32(const float*, float*, float*, size_t);
void fairway_modf_f64(const double*, double*, double*, size_t);
void fairway_modf_packet_f64(const double*, double*, double*, size_t);
void fairway_nextafter_f32(const float*, const float*, float*, size_t);
void fairway_nextafter_packet_f32(const float*, const float*, float*, size_t);
void fairway_nextafter_f64(const double*, const double*, double*, size_t);
void fairway_nextafter_packet_f64(const double*, const double*, double*, size_t);
}

HWY_BEFORE_NAMESPACE();
namespace hwy {
namespace HWY_NAMESPACE {
namespace {
bool use_native;

template <class D>
auto Ilogb(D d, VFromD<D> v) {
  const RebindToSigned<D> di;
  HWY_ALIGN TFromD<D> x[MaxLanes(d)];
  HWY_ALIGN TFromD<decltype(di)> result[MaxLanes(d)];
  Store(v, d, x);
  if constexpr (sizeof(TFromD<D>) == 4)
    { if (use_native) fairway_ilogb_packet_f32(x, result, Lanes(d));
      else fairway_ilogb_f32(x, result, Lanes(d)); }
  else
    { if (use_native) fairway_ilogb_packet_f64(x, result, Lanes(d));
      else fairway_ilogb_f64(x, result, Lanes(d)); }
  return Load(di, result);
}

template <class D>
auto Logb(D d, VFromD<D> v) {
  HWY_ALIGN TFromD<D> x[MaxLanes(d)], result[MaxLanes(d)];
  Store(v, d, x);
  if constexpr (sizeof(TFromD<D>) == 4)
    { if (use_native) fairway_logb_packet_f32(x, result, Lanes(d));
      else fairway_logb_f32(x, result, Lanes(d)); }
  else
    { if (use_native) fairway_logb_packet_f64(x, result, Lanes(d));
      else fairway_logb_f64(x, result, Lanes(d)); }
  return Load(d, result);
}

template <class D>
auto Modf(D d, VFromD<D> v, VFromD<D>& integral) {
  HWY_ALIGN TFromD<D> x[MaxLanes(d)], ip[MaxLanes(d)], fp[MaxLanes(d)];
  Store(v, d, x);
  if constexpr (sizeof(TFromD<D>) == 4)
    { if (use_native) fairway_modf_packet_f32(x, fp, ip, Lanes(d));
      else fairway_modf_f32(x, fp, ip, Lanes(d)); }
  else
    { if (use_native) fairway_modf_packet_f64(x, fp, ip, Lanes(d));
      else fairway_modf_f64(x, fp, ip, Lanes(d)); }
  integral = Load(d, ip);
  return Load(d, fp);
}

template <class D>
auto NextAfter(D d, VFromD<D> from, VFromD<D> to) {
  HWY_ALIGN TFromD<D> a[MaxLanes(d)], b[MaxLanes(d)], result[MaxLanes(d)];
  Store(from, d, a);
  Store(to, d, b);
  if constexpr (sizeof(TFromD<D>) == 4)
    { if (use_native) fairway_nextafter_packet_f32(a, b, result, Lanes(d));
      else fairway_nextafter_f32(a, b, result, Lanes(d)); }
  else
    { if (use_native) fairway_nextafter_packet_f64(a, b, result, Lanes(d));
      else fairway_nextafter_f64(a, b, result, Lanes(d)); }
  return Load(d, result);
}

#include "pinned_float_manip_cases.inc"
}  // namespace

void RunOriginalFloatManip(bool native) {
  use_native = native;
  TestAllIlogb();
  TestAllLogb();
  TestAllModf();
  TestAllNextAfter();
}
}  // namespace HWY_NAMESPACE
}  // namespace hwy
HWY_AFTER_NAMESPACE();

#if HWY_ONCE
namespace hwy {
HWY_EXPORT(RunOriginalFloatManip);
void DispatchOriginalFloatManip(bool native) {
  HWY_DYNAMIC_DISPATCH(RunOriginalFloatManip)(native);
}
}  // namespace hwy
int main(int argc, char** argv) {
  const bool native = argc == 3 && std::strcmp(argv[2], "simd") == 0;
  if (argc != 2 && !native) return 2;
  const int64_t target = std::strcmp(argv[1], "AVX2") == 0 ? HWY_AVX2 :
      std::strcmp(argv[1], "AVX3_ZEN4") == 0 ? HWY_AVX3_ZEN4 :
      std::strcmp(argv[1], "NEON_WITHOUT_AES") == 0 ? HWY_NEON_WITHOUT_AES :
      std::strcmp(argv[1], "SVE2") == 0 ? HWY_SVE2 :
      std::strcmp(argv[1], "WASM") == 0 ? HWY_WASM :
      std::strcmp(argv[1], "SCALAR") == 0 ? HWY_SCALAR : 0;
  if (!(target & HWY_TARGETS & hwy::SupportedTargets())) return 3;
  hwy::SetSupportedTargetsForTest(target);
  hwy::DispatchOriginalFloatManip(native);
  return 0;
}
#endif
