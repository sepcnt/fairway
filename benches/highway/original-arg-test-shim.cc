// ABI forwarding for pinned argsort_test.cc. No cases or assertions.
#include "hwy/contrib/sort/vqargsort.h"
#include <cstddef>
#include <cstdint>

extern "C" void fairway_scalar_index_for_upstream_test(
    std::uint32_t, std::uint32_t, bool, bool, const void*,
    std::size_t, std::size_t, std::uint64_t*, void*);

namespace hwy::detail {
namespace {
std::uint32_t kind(ArgSortKey k) {
  switch (k) {
    case ArgSortKey::kU16: return 0;
    case ArgSortKey::kI16: return 1;
    case ArgSortKey::kU32: return 2;
    case ArgSortKey::kI32: return 3;
    case ArgSortKey::kU64: return 4;
    case ArgSortKey::kI64: return 5;
    case ArgSortKey::kF16: return 6;
    case ArgSortKey::kF32: return 7;
    case ArgSortKey::kF64: return 8;
  }
  HWY_ABORT("Invalid ArgSortKey");
}
}
void ArgSortErased(ArgSortKey k,const void* keys,std::size_t n,std::uint64_t* out,
                   uint128_t* scratch,bool asc,bool stable) {
  fairway_scalar_index_for_upstream_test(kind(k),0,!asc,stable,keys,n,0,out,scratch);
}
void ArgSelectErased(ArgSortKey k,const void* keys,std::size_t n,std::size_t rank,
                     std::uint64_t* out,uint128_t* scratch,bool asc,bool stable) {
  fairway_scalar_index_for_upstream_test(kind(k),1,!asc,stable,keys,n,rank,out,scratch);
}
void ArgPartialSortErased(ArgSortKey k,const void* keys,std::size_t n,std::size_t count,
                          std::uint64_t* out,uint128_t* scratch,bool asc,bool stable) {
  fairway_scalar_index_for_upstream_test(kind(k),2,!asc,stable,keys,n,count,out,scratch);
}
}  // namespace hwy::detail
