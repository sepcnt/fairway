// Substitute one codec direction at a time in the original Iguana groups.
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

#include "hwy/contrib/iguana/iguana_detail.h"
#include "hwy/contrib/thread_pool/thread_pool.h"
#ifndef HWY_DISABLED_TARGETS
#define HWY_DISABLED_TARGETS HWY_IGUANA_DISABLED_TARGETS
#endif

#undef HWY_TARGET_INCLUDE
#define HWY_TARGET_INCLUDE "original-iguana-decode.cc"
#include "hwy/foreach_target.h"
#include "hwy/highway.h"
#include "hwy/contrib/iguana/iguana.h"
#include "hwy/contrib/iguana/iguana-inl.h"
#include "hwy/tests/test_util-inl.h"

#ifndef FAIRWAY_IGUANA_DECODE_FORWARD_H_
#define FAIRWAY_IGUANA_DECODE_FORWARD_H_
struct IguanaTestWorkspace;
extern "C" IguanaTestWorkspace* fairway_original_iguana_workspace_new();
extern "C" void fairway_original_iguana_workspace_drop(IguanaTestWorkspace*);
extern "C" size_t fairway_original_iguana_encode(const uint8_t*, size_t, uint8_t*, size_t, IguanaTestWorkspace*, size_t);
extern "C" size_t fairway_original_iguana_decode(const uint8_t*, size_t, uint8_t*, size_t, IguanaTestWorkspace*, size_t, bool);
extern "C" bool fairway_original_iguana_size(const uint8_t*, size_t, size_t*);
extern "C" size_t fairway_original_iguana_max_size(size_t);
extern "C" size_t fairway_original_iguana_workspace_size_for(size_t, size_t);
extern "C" size_t fairway_original_iguana_workspace_capacity(const IguanaTestWorkspace*);
extern "C" bool fairway_original_iguana_workspace_reserve(IguanaTestWorkspace*, size_t, size_t);

namespace hwy {
// Respect the cloud's explicit worker cap: Topology's package-wide
// count is not guaranteed to obey the process affinity.
struct CappedIguanaTestPool : ThreadPool {
  using ThreadPool::ThreadPool;
  static size_t NumThreadsFromCores() {
    const size_t n = ThreadPool::NumThreadsFromCores();
    return n < 7 ? n : 7;
  }
};
namespace iguana {
inline bool& EncodeWithFairway() { static thread_local bool value = false; return value; }

// Follow the original test's distinct shared and fresh workspace lifetimes.
struct ForwardWorkspace : IguanaWorkspace {
  IguanaTestWorkspace* rust = nullptr;
  ~ForwardWorkspace() { if (rust != nullptr) fairway_original_iguana_workspace_drop(rust); }
  bool Reserve(size_t bytes, size_t workers) {
    return fairway_original_iguana_workspace_reserve(Rust(), bytes, workers);
  }
  static size_t SizeFor(size_t bytes, size_t workers) {
    return fairway_original_iguana_workspace_size_for(bytes, workers);
  }
  size_t Capacity() const {
    return rust == nullptr ? 0 : fairway_original_iguana_workspace_capacity(rust);
  }
  IguanaTestWorkspace* Rust() {
    if (rust == nullptr) rust = fairway_original_iguana_workspace_new();
    return rust;
  }
};

inline size_t ForwardMaxCompressedSize(size_t size) {
  return EncodeWithFairway() ? fairway_original_iguana_max_size(size) : MaxCompressedSize(size);
}

inline bool ForwardDecompressedSize(Span<const uint8_t> input, size_t* size) {
  return EncodeWithFairway() ? DecompressedSize(input, size)
                            : fairway_original_iguana_size(input.data(), input.size(), size);
}

inline size_t ForwardCompress(Span<const uint8_t> input, Span<uint8_t> output, ForwardWorkspace& ws, ThreadPool& pool) {
  if (!EncodeWithFairway()) return Compress(input, output, ws, pool);
  return fairway_original_iguana_encode(input.data(), input.size(), output.data(), output.size(), ws.Rust(), pool.NumWorkers());
}

inline size_t FairwayDecode(Span<const uint8_t> input, Span<uint8_t> output, ForwardWorkspace& ws, ThreadPool& pool, bool scalar) {
  return fairway_original_iguana_decode(input.data(), input.size(), output.data(), output.size(), ws.Rust(), pool.NumWorkers(), scalar);
}

inline size_t ForwardDecompressScalar(Span<const uint8_t> input, Span<uint8_t> output, ForwardWorkspace& ws, ThreadPool& pool) {
  return EncodeWithFairway() ? DecompressScalar(input, output, ws, pool) : FairwayDecode(input, output, ws, pool, true);
}

inline size_t ForwardDecompress(Span<const uint8_t> input, Span<uint8_t> output, ForwardWorkspace& ws, ThreadPool& pool) {
  return EncodeWithFairway() ? Decompress(input, output, ws, pool) : FairwayDecode(input, output, ws, pool, false);
}
}  // namespace iguana
}  // namespace hwy
#endif

HWY_BEFORE_NAMESPACE();
namespace hwy {
namespace HWY_NAMESPACE {
namespace {
size_t ForwardDecompressStatic(Span<const uint8_t> input, Span<uint8_t> output,
                               iguana::ForwardWorkspace& ws, ThreadPool& pool) {
  return iguana::EncodeWithFairway() ? DecompressStatic(input, output, ws, pool)
                                    : iguana::FairwayDecode(input, output, ws, pool, false);
}
#define ThreadPool CappedIguanaTestPool
#define IguanaWorkspace ForwardWorkspace
#define MaxCompressedSize ForwardMaxCompressedSize
#define DecompressedSize ForwardDecompressedSize
#define Compress ForwardCompress
#define DecompressScalar ForwardDecompressScalar
#define DecompressStatic ForwardDecompressStatic
#define Decompress ForwardDecompress
#include "pinned_iguana_block_cases.inc"
#undef Decompress
#undef DecompressStatic
#undef DecompressScalar
#undef Compress
#undef DecompressedSize
#undef MaxCompressedSize
#undef IguanaWorkspace
#undef ThreadPool
}  // namespace

void RunOriginalIguanaDecode(bool fairway_encode, bool long_only, bool reserve_only) {
  hwy::iguana::EncodeWithFairway() = fairway_encode;
  if (reserve_only) {
    TestWorkspaceReserve();
    return;
  }
  if (long_only) {
    TestLongLiteralRunSplit();
    return;
  }
  if (fairway_encode) TestWorkspaceReserve();
  TestRoundTripSizes();
  TestRoundTripStructure();
  if (!fairway_encode) {
    TestRejectsMalformed();
    TestSecurityZipBomb();
    TestSecurityStreamTotalBomb();
    TestSecurityEmptyBlockIsExact();
    TestSecurityRejectedOutputIsCleared();
    TestSecurityMalformedContainer();
    TestSecurityMalformedLZ();
    TestSecurityMutationSweep();
    TestSecurityRandomInput();
  }
}
}  // namespace HWY_NAMESPACE
}  // namespace hwy
HWY_AFTER_NAMESPACE();

#if HWY_ONCE
namespace hwy {
HWY_EXPORT(RunOriginalIguanaDecode);
void DispatchOriginalIguanaDecode(bool encode, bool long_only, bool reserve_only) {
  HWY_DYNAMIC_DISPATCH(RunOriginalIguanaDecode)(encode, long_only, reserve_only);
}
}
int main(int argc, char** argv) {
  if (argc != 3) return 2;
  const int64_t target = std::strcmp(argv[1], "AVX2") == 0 ? HWY_AVX2 :
      std::strcmp(argv[1], "AVX3_ZEN4") == 0 ? HWY_AVX3_ZEN4 :
      std::strcmp(argv[1], "NEON") == 0 ? HWY_NEON : 0;
  const int64_t available = HWY_TARGETS & hwy::SupportedTargets();
  if (!(target & available)) return 3;
  const bool long_encode = std::strcmp(argv[2], "fairway-long") == 0;
  const bool long_decode = std::strcmp(argv[2], "fairway-long-decode") == 0;
  const bool long_only = long_encode || long_decode;
  // The stock long-literal case runs only on the best supported target.
  if (long_only && target != (available & -available)) return 3;
  hwy::SetSupportedTargetsForTest(target);
  const bool encode = long_encode || std::strcmp(argv[2], "fairway-encode") == 0;
  const bool reserve_only = std::strcmp(argv[2], "fairway-reserve") == 0;
  if (!encode && !long_decode && !reserve_only && std::strcmp(argv[2], "fairway-decode") != 0) return 2;
  hwy::DispatchOriginalIguanaDecode(encode, long_only, reserve_only);
  return 0;
}
#endif
