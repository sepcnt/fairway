// Link only for the original verification binaries. No test logic.
#include <cstddef>
#include <cstdint>
#include "hwy/contrib/sort/vqsort.h"

extern "C" void fairway_scalar_for_upstream_test(
    std::uint32_t kind,std::uint32_t op,bool desc,void*,std::size_t,std::size_t);

namespace hwy {
static_assert(sizeof(uint128_t)==16 && alignof(uint128_t)==16);
static_assert(sizeof(K32V32)==8 && offsetof(K32V32,key)==4);
static_assert(sizeof(K64V64)==16 && offsetof(K64V64,key)==8);

#define FORWARD(T, KIND, ORDER, DESC)                                          \
void FairwayVQSort(T* keys,std::size_t n,ORDER){                                \
  fairway_scalar_for_upstream_test(KIND,0,DESC,keys,n,0);                       \
}                                                                             \
void FairwayVQSelect(T* keys,std::size_t n,std::size_t k,ORDER){                \
  fairway_scalar_for_upstream_test(KIND,1,DESC,keys,n,k);                       \
}                                                                             \
void FairwayVQPartialSort(T* keys,std::size_t n,std::size_t k,ORDER){           \
  fairway_scalar_for_upstream_test(KIND,2,DESC,keys,n,k);                       \
}
#define BOTH(T,K) FORWARD(T,K,SortAscending,false) FORWARD(T,K,SortDescending,true)
BOTH(std::uint16_t,0)
BOTH(std::int16_t,1)
BOTH(std::uint32_t,2)
BOTH(std::int32_t,3)
BOTH(std::uint64_t,4)
BOTH(std::int64_t,5)
BOTH(float16_t,6)
BOTH(float,7)
BOTH(double,8)
BOTH(uint128_t,9)
BOTH(K32V32,10)
BOTH(K64V64,11)
#undef BOTH
#undef FORWARD
}  // namespace hwy
