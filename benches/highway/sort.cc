// Unmodified pinned Highway behind a measurement-only boundary.
#include <cstddef>
#include <cstdint>
#include "hwy/contrib/sort/vqsort.h"
#include "hwy/contrib/sort/vqargsort.h"

enum : std::uint32_t { U16,I16,U32,I32,U64,I64,F16,F32,F64,U128,KV32,KV64 };
enum : std::uint32_t { SORT,SELECT,PARTIAL };
static_assert(sizeof(hwy::uint128_t)==16 && alignof(hwy::uint128_t)==16);
static_assert(sizeof(hwy::K32V32)==8 && offsetof(hwy::K32V32,key)==4);
static_assert(sizeof(hwy::K64V64)==16 && offsetof(hwy::K64V64,key)==8);

template<class T, class Order>
int direct(void* keys,std::size_t n,std::size_t k,std::uint32_t op,Order order){
  auto* p=static_cast<T*>(keys);
  switch(op){
    case SORT: hwy::VQSort(p,n,order); return 0;
    case SELECT: hwy::VQSelect(p,n,k,order); return 0;
    case PARTIAL: hwy::VQPartialSort(p,n,k,order); return 0;
    default:return -1;
  }
}
template<class T>
int ordered(void* keys,std::size_t n,std::size_t k,std::uint32_t op,bool desc){
  if(desc)return direct<T>(keys,n,k,op,hwy::SortDescending{});
  return direct<T>(keys,n,k,op,hwy::SortAscending{});
}

extern "C" int fairway_hwy_direct(
  std::uint32_t kind,std::uint32_t op,bool desc,void* keys,std::size_t n,std::size_t k) {
  if((op==SELECT&&k>=n)||(op==PARTIAL&&k>n)||op>PARTIAL)return -1;
  if(n==0)return 0;
  switch(kind) {
    case U16:return ordered<std::uint16_t>(keys,n,k,op,desc);
    case I16:return ordered<std::int16_t>(keys,n,k,op,desc);
    case U32:return ordered<std::uint32_t>(keys,n,k,op,desc);
    case I32:return ordered<std::int32_t>(keys,n,k,op,desc);
    case U64:return ordered<std::uint64_t>(keys,n,k,op,desc);
    case I64:return ordered<std::int64_t>(keys,n,k,op,desc);
    case F32:return ordered<float>(keys,n,k,op,desc);
    case F16: return hwy::VQSortHaveFloat16()?ordered<hwy::float16_t>(keys,n,k,op,desc):1;
    case F64: return hwy::VQSortHaveFloat64()?ordered<double>(keys,n,k,op,desc):1;
    case U128:return ordered<hwy::uint128_t>(keys,n,k,op,desc);
    case KV32:return ordered<hwy::K32V32>(keys,n,k,op,desc);
    case KV64:return ordered<hwy::K64V64>(keys,n,k,op,desc);
    default:return -1;
  }
}

extern "C" int fairway_hwy_index(
  std::uint32_t kind,std::uint32_t op,bool desc,bool stable,const void* keys,
  std::size_t n,std::size_t k,std::uint64_t* indices,void* scratch){
  if((op==SELECT&&k>=n)||(op==PARTIAL&&k>n)||op>PARTIAL)return -1;
  if(n==0)return 0;
  using A=hwy::detail::ArgSortKey;
  constexpr A kinds[]={A::kU16,A::kI16,A::kU32,A::kI32,A::kU64,A::kI64,A::kF16,A::kF32,A::kF64};
  if(kind>=sizeof(kinds)/sizeof(kinds[0]))return -1;
  bool wide=kind==U64||kind==I64||kind==F64;
  if(wide&&!scratch)return -1;
  auto* buf=wide?static_cast<hwy::uint128_t*>(scratch):nullptr;
  switch(op){
    case SORT: hwy::detail::ArgSortErased(kinds[kind],keys,n,indices,buf,!desc,stable); break;
    case SELECT: hwy::detail::ArgSelectErased(kinds[kind],keys,n,k,indices,buf,!desc,stable); break;
    case PARTIAL: hwy::detail::ArgPartialSortErased(kinds[kind],keys,n,k,indices,buf,!desc,stable);break;
    default:return -1;
  }
  return 0;
}
