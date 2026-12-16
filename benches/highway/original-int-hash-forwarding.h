// Included inside the anonymous target namespace, once per Highway target.
template <typename T, size_t Bits, uint32_t Kind>
class RustHash {
 public:
  using LaneType = T;
  static constexpr size_t kWidth = sizeof(T) * 8;
  static constexpr T kMask = std::numeric_limits<T>::max() >> (kWidth - Bits);

  static constexpr const char* Name() {
    if constexpr (Kind == 0) return Bits == kWidth ? "Triple32" : "MaskedTriple32";
    if constexpr (Kind == 1) return Bits == kWidth ? "WeakTwoMul" : "MaskedWeakTwoMul";
    if constexpr (Kind == 2) return Bits == kWidth ? "Moremur" : "MaskedMoremur";
    return Bits == kWidth ? "WeakXMX" : "MaskedWeakXMX";
  }

  explicit RustHash(T key = 0) : key_(key & kMask) {}

  T operator()(T value) const {
    fairway_original_int_hash(Kind, Bits, key_, &value, 1);
    return value;
  }

  template <class D, class V>
  V OneVec(D d, V v) const {
    HWY_ALIGN T data[MaxLanes(d)];
    Store(v, d, data);
    fairway_original_int_hash(Kind, Bits, key_, data, Lanes(d));
    return Load(d, data);
  }

  template <class D, class V>
  void TwoVec(D d, V& a, V& b) const {
    HWY_ALIGN T data[2 * MaxLanes(d)];
    const size_t lanes = Lanes(d);
    Store(a, d, data);
    Store(b, d, data + lanes);
    fairway_original_int_hash(Kind, Bits, key_, data, 2 * lanes);
    a = Load(d, data);
    b = Load(d, data + lanes);
  }

 private:
  T key_;
};

template <size_t Bits> using MaskedTriple32 = RustHash<uint32_t, Bits, 0>;
template <size_t Bits> using MaskedWeakTwoMul = RustHash<uint32_t, Bits, 1>;
template <size_t Bits> using MaskedMoremur = RustHash<uint64_t, Bits, 2>;
template <size_t Bits> using MaskedWeakXMX = RustHash<uint64_t, Bits, 3>;
using Triple32 = MaskedTriple32<32>;
using WeakTwoMul = MaskedWeakTwoMul<32>;
using Moremur = MaskedMoremur<64>;
using WeakXMX = MaskedWeakXMX<64>;
