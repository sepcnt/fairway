// Criterion boundary for pinned TestIguanaThroughput. See the coverage notes
// for exact placement, worker, input, and timing scope.
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>

#include "hwy/aligned_allocator.h"
#include "hwy/contrib/iguana/iguana_detail.h"
#include "hwy/contrib/thread_pool/thread_pool.h"
#include "hwy/nanobenchmark.h"
#ifndef HWY_DISABLED_TARGETS
#define HWY_DISABLED_TARGETS HWY_IGUANA_DISABLED_TARGETS
#endif
#undef HWY_TARGET_INCLUDE
#define HWY_TARGET_INCLUDE "iguana-fixture.cc"
#include "hwy/foreach_target.h"
#include "hwy/contrib/iguana/iguana-inl.h"
#include "hwy/highway.h"

#ifndef FAIRWAY_IGUANA_FIXTURE_ONCE_
#define FAIRWAY_IGUANA_FIXTURE_ONCE_
struct IguanaTestWorkspace;
extern "C" IguanaTestWorkspace* fairway_original_iguana_workspace_new();
extern "C" void fairway_original_iguana_workspace_drop(IguanaTestWorkspace*);
extern "C" size_t fairway_original_iguana_encode(const uint8_t*, size_t, uint8_t*, size_t, IguanaTestWorkspace*, size_t);
extern "C" size_t fairway_original_iguana_decode(const uint8_t*, size_t, uint8_t*, size_t, IguanaTestWorkspace*, size_t, bool);
extern "C" bool fairway_original_iguana_reserve_phase(IguanaTestWorkspace*, size_t, size_t, bool);
namespace hwy {
namespace iguana_criterion {
#include "pinned_iguana_bench_file.inc"

constexpr const char* kDickens = "hwy/contrib/testdata/silesia_dickens.txt";

using FairwayWorkspace = std::unique_ptr<IguanaTestWorkspace, decltype(&fairway_original_iguana_workspace_drop)>;
struct Encoding {
  AlignedVector<uint8_t> src;
  AlignedVector<uint8_t> out;
  size_t written = 0;
};

using StaticDecode = size_t (*)(Span<const uint8_t>, Span<uint8_t>, iguana::IguanaWorkspace&, ThreadPool&);
struct Fixture {
  StaticDecode stock_static = nullptr;
  AlignedVector<uint8_t> input = ReadFile(kDickens);
  ThreadPool pool{HWY_MIN(ThreadPool::NumThreadsFromCores(), size_t{7})};
  const size_t index = static_cast<size_t>(Unpredictable1());
  Encoding enc[2];
  AlignedVector<uint8_t> compressed;
  AlignedVector<uint8_t> decoded[2][2];
  std::unique_ptr<iguana::IguanaWorkspace> stock;
  FairwayWorkspace rust{nullptr, fairway_original_iguana_workspace_drop};
};
}  // namespace iguana_criterion
}  // namespace hwy
#endif

HWY_BEFORE_NAMESPACE();
namespace hwy {
namespace HWY_NAMESPACE {
HWY_NOINLINE size_t IguanaDecodeStatic(Span<const uint8_t> src, Span<uint8_t> dst,
                                      iguana::IguanaWorkspace& ws, ThreadPool& pool) {
  return DecompressStatic(src, dst, ws, pool);
}
}  // namespace HWY_NAMESPACE
}  // namespace hwy
HWY_AFTER_NAMESPACE();

#if HWY_ONCE
namespace hwy {
HWY_EXPORT(IguanaDecodeStatic);
namespace iguana_criterion {
extern "C" bool fairway_iguana_select(bool avx2) {
  const int64_t target = avx2 ? HWY_AVX2 : HWY_AVX3_ZEN4;
  if ((SupportedTargets() & HWY_TARGETS & target) == 0) return false;
  SetSupportedTargetsForTest(target);
  return true;
}

extern "C" Fixture* fairway_iguana_new() {
  GetChosenTarget().Update(SupportedTargets());
  auto* f = new Fixture;
  f->stock_static = HWY_DYNAMIC_POINTER(IguanaDecodeStatic);
  return f;
}
extern "C" void fairway_iguana_delete(Fixture* f) { delete f; }
extern "C" uint64_t fairway_iguana_input_bytes() {
  // Only throughput metadata; do not read the file or start workers here.
  FILE* f = OpenDataFile(kDickens);
  HWY_ASSERT_M(f != nullptr, kDickens);
  HWY_ASSERT(fseek(f, 0, SEEK_END) == 0);
  const auto size = ftell(f);
  HWY_ASSERT(size >= 0);
  fclose(f);
  return static_cast<uint64_t>(size);
}

extern "C" void fairway_iguana_prepare_encode(Fixture* f) {
  const size_t n = f->input.size();
  for (auto& enc : f->enc) {
    enc.src = AlignedVector<uint8_t>(n);
    CopyBytes(f->input.data(), enc.src.data(), n);
    enc.out = AlignedVector<uint8_t>(iguana::MaxCompressedSize(n));
  }
  f->stock = std::make_unique<iguana::IguanaWorkspace>();
  f->rust.reset(fairway_original_iguana_workspace_new());
  HWY_ASSERT(f->stock->Reserve(n, f->pool.NumWorkers()));
  HWY_ASSERT(fairway_original_iguana_reserve_phase(f->rust.get(), n, f->pool.NumWorkers(), false));
}

extern "C" size_t fairway_iguana_encode_run(Fixture* f, bool fairway) {
  auto& enc = f->enc[fairway];
  const Span<const uint8_t> src(enc.src.data(), enc.src.size());
  const Span<uint8_t> dst(enc.out.data(), enc.out.size());
  enc.written = fairway ? fairway_original_iguana_encode(src.data(), src.size(), dst.data(), dst.size(),
                                                          f->rust.get(), f->pool.NumWorkers())
                        : iguana::Compress(src, dst, *f->stock, f->pool);
  return dst[f->index];
}

extern "C" void fairway_iguana_prepare_decode(Fixture* f) {
  const size_t n = f->input.size();
  HWY_ASSERT(f->enc[0].written > 0);
  HWY_ASSERT(f->enc[1].written > 0);
  f->compressed = std::move(f->enc[0].out);
  for (auto& enc : f->enc) {
    enc.src = AlignedVector<uint8_t>();
    enc.out = AlignedVector<uint8_t>();
  }
  f->stock = std::make_unique<iguana::IguanaWorkspace>();
  f->rust.reset(fairway_original_iguana_workspace_new());
  HWY_ASSERT(f->stock->Reserve(n, f->pool.NumWorkers()));
  HWY_ASSERT(fairway_original_iguana_reserve_phase(f->rust.get(), n, f->pool.NumWorkers(), true));
}

extern "C" void fairway_iguana_prepare_decode_case(Fixture* f, bool scalar) {
  for (auto& cases : f->decoded) cases[scalar] = AlignedVector<uint8_t>(f->input.size());
}

extern "C" size_t fairway_iguana_decode_run(Fixture* f, bool fairway, bool scalar) {
  auto& storage = f->decoded[fairway][scalar];
  const Span<const uint8_t> src(f->compressed.data(), f->enc[0].written);
  const Span<uint8_t> dst(storage.data(), storage.size());
  const size_t written = fairway ? fairway_original_iguana_decode(src.data(), src.size(), dst.data(), dst.size(),
                                                                 f->rust.get(), f->pool.NumWorkers(), scalar)
      : scalar ? iguana::DecompressScalar(src, dst, *f->stock, f->pool)
               : f->stock_static(src, dst, *f->stock, f->pool);
  HWY_ASSERT(written == f->input.size());
  return dst[f->index];
}

extern "C" void fairway_iguana_verify_decode(Fixture* f, bool scalar) {
  for (const auto& cases : f->decoded) {
    HWY_ASSERT(memcmp(cases[scalar].data(), f->input.data(), f->input.size()) == 0);
  }
}
}  // namespace iguana_criterion
}  // namespace hwy
#endif
