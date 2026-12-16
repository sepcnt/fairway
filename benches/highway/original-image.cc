// Reuse pinned Highway SIMD loads, stores, sizes and assertions.
#include <cstring>
#include <memory>
#include <random>

#undef HWY_TARGET_INCLUDE
#define HWY_TARGET_INCLUDE "original-image.cc"
#include "hwy/foreach_target.h"
#include "hwy/highway.h"
#include "hwy/tests/test_util-inl.h"

extern "C" void* fairway_image_create(size_t, size_t, size_t, size_t);
extern "C" void fairway_image_drop(void*);
extern "C" void* fairway_image_row(void*, size_t);
extern "C" void fairway_image_init_padding(void*);

HWY_BEFORE_NAMESPACE();
namespace hwy {
namespace HWY_NAMESPACE {
namespace {
template <class T>
class Image {
 public:
  Image(size_t x, size_t y)
      : handle_(fairway_image_create(x, y, sizeof(T), Lanes(ScalableTag<uint8_t>())),
                &fairway_image_drop) {}

  T* MutableRow(size_t y) {
    return static_cast<T*>(fairway_image_row(handle_.get(), y));
  }

  const T* ConstRow(size_t y) const {
    return static_cast<T*>(fairway_image_row(handle_.get(), y));
  }

  void InitializePaddingForUnalignedAccesses() {
    fairway_image_init_padding(handle_.get());
  }

 private:
  std::unique_ptr<void, decltype(&fairway_image_drop)> handle_;
};

#include "pinned_image_cases.inc"
}  // namespace

void RunOriginalImage() {
  TestAligned();
  TestUnaligned();
}
}  // namespace HWY_NAMESPACE
}  // namespace hwy
HWY_AFTER_NAMESPACE();

#if HWY_ONCE
namespace hwy {
HWY_EXPORT(RunOriginalImage);
void DispatchOriginalImage() { HWY_DYNAMIC_DISPATCH(RunOriginalImage)(); }
}  // namespace hwy

int main(int argc, char** argv) {
  if (argc != 2) return 2;
  const int64_t target = std::strcmp(argv[1], "AVX2") == 0 ? HWY_AVX2 :
      std::strcmp(argv[1], "AVX3_ZEN4") == 0 ? HWY_AVX3_ZEN4 :
      std::strcmp(argv[1], "NEON") == 0 ? HWY_NEON :
      std::strcmp(argv[1], "SVE2") == 0 ? HWY_SVE2 :
      std::strcmp(argv[1], "WASM") == 0 ? HWY_WASM :
      std::strcmp(argv[1], "SCALAR") == 0 ? HWY_SCALAR : 0;
  if (!(target & HWY_TARGETS & hwy::SupportedTargets())) return 3;
  hwy::SetSupportedTargetsForTest(target);
  hwy::DispatchOriginalImage();
  return 0;
}
#endif
