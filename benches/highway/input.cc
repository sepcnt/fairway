// Benchmark inputs come from the pinned Highway benchmark generator.
// Nothing in this translation unit is timed by the warm sort cases.
#undef HWY_TARGET_INCLUDE
#define HWY_TARGET_INCLUDE "input.cc"
#include "hwy/foreach_target.h"
#include "hwy/contrib/sort/algo-inl.h"
#include "hwy/nanobenchmark.h"
#include "hwy/tests/test_util.h"
#include "hwy/timer.h"
#include <cstddef>
#include <cstdint>
#include <limits>

HWY_BEFORE_NAMESPACE();
namespace hwy {
namespace HWY_NAMESPACE {
namespace {

template<class T>
void DirectInput(Dist d,void* output,std::size_t n){
  (void)GenerateInput(d,static_cast<T*>(output),n);
}

template<class T>
void IndexInput(Dist d,void* output,std::size_t n){
  using U=MakeUnsigned<T>;
  auto bits=hwy::AllocateAligned<U>(n);
  auto* keys=static_cast<T*>(output);
  (void)GenerateInput(d,bits.get(),n);
  for(std::size_t i=0;i<n;++i){
    keys[i]=IsFloat<T>()?ConvertScalarTo<T>(static_cast<MakeSigned<U>>(bits[i]))
                        :BitCastScalar<T>(bits[i]);
  }
}

int GetInput(std::uint32_t k,std::uint32_t dist,bool indexed,void* out,std::size_t n){
  if((n>std::numeric_limits<std::size_t>::max()/2)||dist>2)return -1;
  if(n==0)return 0;
  Dist d=dist==0?Dist::kUniform8:dist==1?Dist::kUniform16:Dist::kUniform32;
  if(indexed){
    switch(k){
      case 3:IndexInput<std::int32_t>(d,out,n);return 0;
      case 7:IndexInput<float>(d,out,n);return 0;
#if HWY_HAVE_FLOAT64
      case 8:IndexInput<double>(d,out,n);return 0;
#endif
      default:return 1;
    }
  }
  switch(k){
    case 0:DirectInput<std::uint16_t>(d,out,n);return 0;
    case 1:DirectInput<std::int16_t>(d,out,n);return 0;
    case 2:DirectInput<std::uint32_t>(d,out,n);return 0;
    case 3:DirectInput<std::int32_t>(d,out,n);return 0;
    case 4:DirectInput<std::uint64_t>(d,out,n);return 0;
    case 5:DirectInput<std::int64_t>(d,out,n);return 0;
    case 6:
#if HWY_HAVE_FLOAT16
      DirectInput<hwy::float16_t>(d,out,n);return 0;
#else
      return 1;
#endif
    case 7:DirectInput<float>(d,out,n);return 0;
    case 8:
#if HWY_HAVE_FLOAT64
      DirectInput<double>(d,out,n);return 0;
#else
      return 1;
#endif
    case 9: case 11: {
      // The driver generates lanes into native aligned storage first.
      auto lanes=hwy::AllocateAligned<std::uint64_t>(2*n);
      (void)GenerateInput(d,lanes.get(),2*n);
      CopyBytes(lanes.get(),out,2*n*sizeof(std::uint64_t));return 0;
    }
    case 10:DirectInput<std::uint64_t>(d,out,n);return 0;
    default:return -1;
  }
}
const char* GetInputTarget(){return hwy::TargetName(HWY_TARGET);}
}  // namespace
}  // namespace HWY_NAMESPACE
}  // namespace hwy
HWY_AFTER_NAMESPACE();

#if HWY_ONCE
namespace hwy {
HWY_EXPORT(GetInput);
HWY_EXPORT(GetInputTarget);
extern "C" int fairway_hwy_input(
    std::uint32_t kind,std::uint32_t dist,bool indexed,void* keys,std::size_t n) {
  return HWY_DYNAMIC_DISPATCH(GetInput)(kind,dist,indexed,keys,n);
}
// Fixture and platform gate of the pinned BenchAllColdSort. Only
// reproduces preparation. A Criterion driver must still respect the first
// enabled target and the SORT_ONLY_COLD sleep policy.
extern "C" int fairway_hwy_cold_input(std::uint64_t* items,std::size_t n) {
  constexpr std::size_t kSize = 10 * 1000;
  if (n != kSize) return -1;
  char cpu100[100];
  if (!platform::HaveTimerStop(cpu100)) return 1;
  if (GetGeneratorState() == nullptr) return -1;
  RandomState rng(static_cast<std::uint64_t>(Unpredictable1() * 129));
  for (std::size_t i = 0; i < kSize; ++i) {
    items[i] = static_cast<std::uint64_t>(Unpredictable1());
  }
  items[Random32(&rng) % kSize] =
      static_cast<std::uint64_t>(Unpredictable1() + 1);
  return 0;
}
extern "C" const char* fairway_hwy_input_target() {
  return HWY_DYNAMIC_DISPATCH(GetInputTarget)();
}
}
#endif
