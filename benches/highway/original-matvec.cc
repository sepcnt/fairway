// Forward the pinned MatVec correctness bodies without changing their cases.
#include "hwy/base.h"

#ifndef HWY_DISABLED_TARGETS
#define HWY_DISABLED_TARGETS (HWY_SVE2_128 | HWY_SVE2 | HWY_SVE_256 | HWY_NEON)
#endif

#include <cmath>
#include <cstring>
#include <type_traits>

#include "hwy/aligned_allocator.h"
#undef HWY_TARGET_INCLUDE
#define HWY_TARGET_INCLUDE "original-matvec.cc"
#include "hwy/foreach_target.h"
#include "hwy/contrib/algo/transform-inl.h"
#include "hwy/highway.h"
#include "hwy/contrib/thread_pool/thread_pool.h"
#include "hwy/contrib/thread_pool/topology.h"
#include "hwy/tests/test_util-inl.h"

extern "C" void fairway_original_matvec(const void*, const void*, const void*,
                                       void*, size_t, size_t, uint32_t);

HWY_BEFORE_NAMESPACE();
namespace hwy {
namespace HWY_NAMESPACE {
namespace {
template <size_t Rows, size_t Cols, class A, class B, class R>
void MatVecAdd(const A* mat, const B* vec, const B* bias, R* output,
               ThreadPool&) {
  // The pinned test selects only the caller thread on these targets.
  constexpr uint32_t kind =
      std::is_same<A, float>::value ? 0 :
      std::is_same<A, double>::value ? 1 :
      std::is_same<A, float16_t>::value ? 2 :
      std::is_same<B, float>::value ? 3 : 4;
  fairway_original_matvec(mat, vec, bias, output, Rows, Cols, kind);
}

template <size_t Rows, size_t Cols, class A, class B, class R>
void MatVec(const A* mat, const B* vec, R* output, ThreadPool& pool) {
  MatVecAdd<Rows, Cols>(mat, vec, static_cast<const B*>(nullptr), output, pool);
}

#include "pinned_matvec_cases.inc"
}  // namespace

void RunOriginalMatVec() {
  TestAllMatVecAdd();
  TestAllMatVecBF16();
  TestAllMatVecBF16Both();
}
}  // namespace HWY_NAMESPACE
}  // namespace hwy
HWY_AFTER_NAMESPACE();

#if HWY_ONCE
namespace hwy {
HWY_EXPORT(RunOriginalMatVec);
void DispatchOriginalMatVec() { HWY_DYNAMIC_DISPATCH(RunOriginalMatVec)(); }
}  // namespace hwy

int main(int argc, char** argv) {
  if (argc != 2) return 2;
  const int64_t target = std::strcmp(argv[1], "AVX2") == 0 ? HWY_AVX2 :
      std::strcmp(argv[1], "AVX3_ZEN4") == 0 ? HWY_AVX3_ZEN4 :
      std::strcmp(argv[1], "NEON_WITHOUT_AES") == 0 ? HWY_NEON_WITHOUT_AES :
      std::strcmp(argv[1], "NEON_BF16") == 0 ? HWY_NEON_BF16 : 0;
  if (!(target & HWY_TARGETS & hwy::SupportedTargets())) return 3;
  hwy::SetSupportedTargetsForTest(target);
  hwy::DispatchOriginalMatVec();
  return 0;
}
#endif
