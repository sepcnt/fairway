// Forwarding-only adapter for selected original B-tree groups.
// The iterator bridge snapshots the real Rust traversal. It is neither a
// production iterator nor a benchmark path.
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <limits>
#include <map>
#include <string_view>
#include <set>
#include <stdexcept>
#include <memory>
#include <optional>
#include <type_traits>
#include <utility>
#include <unordered_map>
#include <vector>
#include "hwy/highway.h"
#include "hwy/contrib/btree/btree-inl.h"
#include "hwy/contrib/btree/btree_test_util-inl.h"
#include "hwy/tests/test_util-inl.h"

namespace {
struct Row {
  uint64_t key;
  uint64_t value;
  bool found;
};

struct RawTree {
  size_t root, first, last, size, branch_height, slots;
};
struct RawNode {
  uint64_t base;
  size_t children[17];
  uint64_t separators[16];
  size_t left, right, len;
  uint8_t data[492], kind, mode;
};
extern "C" RawTree fairway_btree_state(const void*);
extern "C" void* fairway_btree_snapshot_new(const void*);
extern "C" RawTree fairway_btree_snapshot_state(const void*);
extern "C" RawNode fairway_btree_snapshot_node(const void*, size_t, size_t*);
extern "C" void fairway_btree_snapshot_free(void*);
struct RawCursor { size_t leaf, slot; };
extern "C" RawCursor fairway_btree_position(const void*, uint64_t);
extern "C" Row fairway_btree_reverse_entry(const void*, size_t);
extern "C" Row fairway_btree_erase_next(void*, uint64_t);

extern "C" const void* fairway_btree_value_ref(const void*, uint64_t);
extern "C" void* fairway_btree_value_mut(void*, uint64_t, bool);
extern "C" void* fairway_btree_take(void*);
extern "C" void fairway_btree_clear(void*);
extern "C" Row fairway_btree_upper_bound(const void*, uint64_t);
extern "C" void* fairway_btree_build(uint32_t, uint32_t, const Row*, size_t, float);
extern "C" void fairway_btree_contains_batch(const void*, const uint64_t*, bool*, size_t);
extern "C" void* fairway_btree_clone(const void*);
extern "C" void fairway_btree_free(void*);
extern "C" size_t fairway_btree_len(const void*);
extern "C" Row fairway_btree_get(const void*, uint64_t);
extern "C" bool fairway_btree_insert_hint(void*, uint64_t, uint64_t, uint64_t, bool, bool);
extern "C" bool fairway_btree_key_less(const void*, uint64_t, uint64_t);
extern "C" bool fairway_btree_map_insert(void*, uint64_t, uint64_t, bool);
extern "C" void fairway_btree_swap(void*, void*);
extern "C" bool fairway_btree_map_erase(void*, uint64_t);
extern "C" void fairway_btree_copy_entries(const void*, Row*, size_t);
extern "C" void fairway_btree_query(const void*, const uint64_t*, Row*, size_t, bool);

struct DropTree {
  void operator()(void* tree) const { fairway_btree_free(tree); }
};

template <class K, class V, bool IsSet>
class BoundariesTree {
 public:
  using key_type = K;
  using key_compare = std::less<K>;
  using mapped_type = V;
  static constexpr bool kIsMap = !IsSet;
  using value_type = std::conditional_t<IsSet, K, std::pair<K, V>>;
  using reference = value_type&;
  using const_reference = const value_type&;
  using pointer = value_type*;
  using const_pointer = const value_type*;
  using allocator_type = std::allocator<value_type>;
  struct value_compare {
    const BoundariesTree* owner;
    bool operator()(const value_type& a, const value_type& b) const {
      return fairway_btree_key_less(owner->tree_.get(), RawKey(KeyOf(a)), RawKey(KeyOf(b)));
    }
  };
  using Storage = typename hwy::KeyCodec<K>::StorageKey;
  using Leaf = std::conditional_t<IsSet, hwy::LeafNode<Storage>, hwy::MapLeafNode<Storage, V>>;
  using Internal = hwy::InternalNode<Storage>;
  struct NativeState {
    void* root_ = nullptr;
    Leaf* first_leaf_ = nullptr;
    Leaf* last_leaf_ = nullptr;
    size_t num_elements_ = 0;
    size_t tree_height_ = 0;
  };

  const NativeState* state() const {
    if (!physical_active_ || physical_dirty_) {
      physical_active_ = true;
      ProjectPhysical();
    }
    return &state_;
  }
  template <typename T>
  struct Arrow {
    T entry;
    const T* operator->() const { return &entry; }
  };

  class const_iterator {
   public:
    using iterator_category = std::bidirectional_iterator_tag;
    using value_type = typename BoundariesTree::value_type;
    using difference_type = std::ptrdiff_t;
    using pointer = const value_type*;
    using reference = const value_type&;
    const_iterator() = default;
    const value_type& operator*() const {
      return returned_ ? *returned_ : tree_->entries_[at_];
    }
    auto operator->() const {
      const auto& entry = operator*();
      if constexpr (IsSet) {
        return Arrow<K>{entry};
      } else {
        struct Entry { const K first; const V& second; };
        return Arrow<Entry>{{entry.first, entry.second}};
      }
    }
    const_iterator& operator++() {
      ++at_;
      returned_.reset();
      return *this;
    }
    const_iterator operator++(int) {
      const_iterator previous = *this;
      ++*this;
      return previous;
    }
    const_iterator& operator--() {
      --at_;
      const auto row = fairway_btree_reverse_entry(tree_->tree_.get(), tree_->size() - 1 - at_);
      returned_ = FromRow(row);
      return *this;
    }
    size_t slot() const {
      return fairway_btree_position(tree_->tree_.get(), RawKey(KeyOf(operator*()))).slot;
    }
    Leaf* leaf() const {
      const RawCursor cursor = fairway_btree_position(tree_->tree_.get(), RawKey(KeyOf(operator*())));
      tree_->state();
      return tree_->projected_[tree_->projection_index_.at(cursor.leaf)].leaf.get();
    }
    bool operator==(const const_iterator& other) const {
      return tree_ == other.tree_ && at_ == other.at_;
    }
    bool operator!=(const const_iterator& other) const { return !(*this == other); }

   private:
    friend class BoundariesTree;
    const_iterator(const BoundariesTree* tree, size_t at,
                   std::optional<value_type> returned = std::nullopt)
        : tree_(tree), at_(at), returned_(std::move(returned)) {}
    const BoundariesTree* tree_ = nullptr;
    size_t at_ = 0;
    std::optional<value_type> returned_;
  };

  class mutable_iterator : public const_iterator {
   public:
    struct Reference { const K first; V& second; };
    mutable_iterator() = default;
    using const_iterator::operator->;

    mutable_iterator& operator=(const_iterator where) {
      const_iterator::operator=(std::move(where));
      return *this;
    }

    Arrow<Reference> operator->() {
      const K key = KeyOf(const_iterator::operator*());
      return {{key, *owner_->FindValue(key)}};
    }

   private:
    friend class BoundariesTree;
    mutable_iterator(BoundariesTree* owner, const_iterator where)
        : const_iterator(std::move(where)), owner_(owner) {}
    BoundariesTree* owner_ = nullptr;
  };

  using iterator = std::conditional_t<!IsSet && std::is_arithmetic_v<V>,
                                      mutable_iterator, const_iterator>;
  class const_reverse_iterator {
   public:
    value_type operator*() const {
      return FromRow(fairway_btree_reverse_entry(owner_->tree_.get(), offset_));
    }
    const_reverse_iterator& operator++() { ++offset_; return *this; }
    bool operator==(const const_reverse_iterator& other) const {
      return owner_ == other.owner_ && offset_ == other.offset_;
    }
    bool operator!=(const const_reverse_iterator& other) const { return !(*this == other); }
   private:
    friend class BoundariesTree;
    const_reverse_iterator(const BoundariesTree* owner, size_t offset)
        : owner_(owner), offset_(offset) {}
    const BoundariesTree* owner_;
    size_t offset_;
  };
  using reverse_iterator = const_reverse_iterator;

  BoundariesTree() : tree_(fairway_btree_build(KeyTag(), ValueBits(), nullptr, 0, 1.0f)) {}
  explicit BoundariesTree(const key_compare&) : BoundariesTree() {}
  key_compare key_comp() const { return {}; }
  value_compare value_comp() const { return {this}; }
  allocator_type get_allocator() const { return {}; }
  BoundariesTree(const BoundariesTree& other) : tree_(fairway_btree_clone(other.tree_.get())) {}
  BoundariesTree(std::initializer_list<K> keys)
      : BoundariesTree(BuildRows(keys.begin(), nullptr, keys.size(), 1.0f)) {}
  BoundariesTree(BoundariesTree&& other)
      : tree_(fairway_btree_take(other.tree_.get())) {
    other.Mutated();
  }
  BoundariesTree& operator=(BoundariesTree other) {
    tree_.swap(other.tree_);
    Mutated();
    return *this;
  }

  static BoundariesTree Build(const K* keys, size_t n, float fill = 1.0f) {
    return BuildRows(keys, nullptr, n, fill);
  }
  static BoundariesTree Build(const K* keys, const V* values, size_t n, float fill = 1.0f) {
    return BuildRows(keys, values, n, fill);
  }

  // The Rust tree stores packed native values, not C++ references. The
  // selected source test reads FindValue immediately across this ABI view.
  class MappedSlot {
   public:
    MappedSlot& operator=(const V& value) {
      owner_->Write(key_, value, true);
      return *this;
    }
    bool operator==(const V& value) const {
      owner_->Write(key_, V{}, false);
      return Decode(fairway_btree_get(owner_->tree_.get(), RawKey(key_)).value) == value;
    }

   private:
    friend class BoundariesTree;
    MappedSlot(BoundariesTree* owner, K key) : owner_(owner), key_(key) {}
    BoundariesTree* owner_;
    K key_;
  };

  decltype(auto) operator[](K key) {
    if constexpr (DirectMappedValue()) {
      auto* value = static_cast<V*>(fairway_btree_value_mut(tree_.get(), RawKey(key), true));
      // Do not reborrow arena storage while the returned loan is live.
      snapshot_current_ = false;
      physical_dirty_ = true;
      return *value;
    } else {
      return MappedSlot(this, key);
    }
  }

  const_iterator find(K key) const {
    return Convert(fairway_btree_get(tree_.get(), RawKey(key)));
  }

  template <class... Args>
  std::pair<const_iterator, bool> emplace(K key, Args&&... args) {
    if constexpr (IsSet) {
      return insert(key);
    } else {
      const bool inserted = Write(key, V(std::forward<Args>(args)...), false);
      return {find(key), inserted};
    }
  }

  size_t erase(K key) {
    const bool removed = fairway_btree_map_erase(tree_.get(), RawKey(key));
    if (removed) Mutated();
    return removed;
  }

  const_iterator erase(const_iterator pos) {
    const K key = KeyOf(*pos);
    const Row next = fairway_btree_erase_next(tree_.get(), RawKey(key));
    Mutated();
    return Convert(next);
  }

  V* FindValue(K key) requires (!IsSet && std::is_arithmetic_v<V>) {
    snapshot_current_ = false;
    physical_dirty_ = true;
    return static_cast<V*>(fairway_btree_value_mut(tree_.get(), RawKey(key), false));
  }
  const V* FindValue(K key) const {
    if constexpr (DirectMappedValue()) {
      return static_cast<const V*>(fairway_btree_value_ref(tree_.get(), RawKey(key)));
    }
    const Row row = fairway_btree_get(tree_.get(), RawKey(key));
    if (!row.found) return nullptr;
    found_value_ = Decode(row.value);
    return &found_value_;
  }

  V& at(K key) requires (!IsSet && std::is_arithmetic_v<V>) {
    if (V* value = FindValue(key)) return *value;
    throw std::out_of_range("B-tree map value");
  }
  const V& at(K key) const requires (!IsSet) {
    if (const V* value = FindValue(key)) return *value;
    throw std::out_of_range("B-tree map value");
  }
  std::pair<const_iterator, bool> insert_or_assign(K key, const V& value) {
    const bool inserted = Write(key, value, true);
    return {find(key), inserted};
  }

  std::pair<iterator, bool> insert(const value_type& entry) {
    const K key = KeyOf(entry);
    bool inserted;
    if constexpr (IsSet) {
      inserted = fairway_btree_map_insert(tree_.get(), RawKey(key), 0, false);
      if (inserted) Mutated();
    } else {
      inserted = Write(key, entry.second, false);
    }
    return {Writable(find(key)), inserted};
  }
  std::pair<const_iterator, bool> insert(K key, const V& value) {
    const bool inserted = Write(key, value, false);
    return {find(key), inserted};
  }
  iterator insert(const_iterator hint, const value_type& entry) {
    if constexpr (IsSet) return Writable(WriteHint(hint, entry, 0, false));
    else return Writable(WriteHint(hint, entry.first, Encode(entry.second), false));
  }

  iterator insert(const_iterator hint, K key, const V& value) {
    return Writable(WriteHint(hint, key, Encode(value), false));
  }

  template <class... Args>
  const_iterator emplace_hint(const_iterator hint, K key, Args&&... args) {
    if constexpr (IsSet) return insert(hint, key);
    else return insert(hint, key, V(std::forward<Args>(args)...));
  }

  iterator insert_or_assign(const_iterator hint, K key, const V& value) {
    return Writable(WriteHint(hint, key, Encode(value), true));
  }

  bool contains(K key) const { return fairway_btree_get(tree_.get(), RawKey(key)).found; }
  void clear() {
    fairway_btree_clear(tree_.get());
    Mutated();
  }
  size_t height() const { return fairway_btree_state(tree_.get()).branch_height; }
  const_reverse_iterator rbegin() const { return const_reverse_iterator(this, 0); }
  const_reverse_iterator rend() const { return const_reverse_iterator(this, size()); }
  const_reverse_iterator crbegin() const { return rbegin(); }
  const_reverse_iterator crend() const { return rend(); }
  const_iterator upper_bound(K key) const {
    return Convert(fairway_btree_upper_bound(tree_.get(), RawKey(key)));
  }
  bool empty() const { return size() == 0; }
  void swap(BoundariesTree& other) {
    if (&other == this) return;
    fairway_btree_swap(tree_.get(), other.tree_.get());
    Mutated();
    other.Mutated();
  }
  friend void swap(BoundariesTree& a, BoundariesTree& b) { a.swap(b); }
  const_iterator cbegin() const { return begin(); }
  const_iterator cend() const { return end(); }

  size_t size() const { return fairway_btree_len(tree_.get()); }
  const_iterator begin() const { Snapshot(); return const_iterator(this, 0); }
  const_iterator end() const { Snapshot(); return const_iterator(this, entries_.size()); }

  mutable_iterator begin() requires (!IsSet && std::is_arithmetic_v<V>) {
    return mutable_iterator(this, std::as_const(*this).begin());
  }
  mutable_iterator end() requires (!IsSet && std::is_arithmetic_v<V>) {
    return mutable_iterator(this, std::as_const(*this).end());
  }

  const_iterator lower_bound(K key) const {
    const uint64_t raw = RawKey(key);
    Row result{};
    fairway_btree_query(tree_.get(), &raw, &result, 1, true);
    return Convert(result);
  }

  void ContainsBatch(const K* keys, size_t n, bool* output) const {
    std::vector<uint64_t> input(n);
    for (size_t i = 0; i < n; ++i) input[i] = RawKey(keys[i]);
    fairway_btree_contains_batch(tree_.get(), input.data(), output, n);
  }
  void FindBatch(const K* keys, size_t n, const_iterator* output) const {
    const auto rows = Query(keys, n, false);
    for (size_t i = 0; i < n; ++i) output[i] = Convert(rows[i]);
  }
  void LowerBoundBatch(const K* keys, size_t n, const_iterator* output) const {
    const auto rows = Query(keys, n, true);
    for (size_t i = 0; i < n; ++i) output[i] = Convert(rows[i]);
  }
  void LookupBatch(const K* keys, size_t n, V* values, bool* found) const {
    const auto rows = Query(keys, n, false);
    for (size_t i = 0; i < n; ++i) {
      found[i] = rows[i].found;
      if (found[i]) values[i] = Decode(rows[i].value);
    }
  }

 private:
  iterator Writable(const_iterator it) {
    if constexpr (DirectMappedValue()) return mutable_iterator(this, std::move(it));
    else return it;
  }
  explicit BoundariesTree(void* tree) : tree_(tree) {}
  static constexpr uint32_t KeyTag() {
    if constexpr (std::is_pointer_v<K>) {
      return 200 + sizeof(K) * 8;
    } else if constexpr (std::is_enum_v<K>) {
      return (std::is_unsigned_v<std::underlying_type_t<K>> ? 400 : 300) + sizeof(K) * 8;
    } else {
      return sizeof(K) * 8 + (std::is_unsigned_v<K> ? 100 : 0);
    }
  }
  static uint64_t RawKey(K key) {
    if constexpr (std::is_pointer_v<K>) return reinterpret_cast<uintptr_t>(key);
    else return static_cast<uint64_t>(key);
  }
  static K DecodeKey(uint64_t raw) {
    if constexpr (std::is_pointer_v<K>) return reinterpret_cast<K>(static_cast<uintptr_t>(raw));
    else return static_cast<K>(raw);
  }
  using ValueWord = std::conditional_t<sizeof(V) == 4, uint32_t, uint64_t>;
  static uint64_t Encode(const V& value) {
    ValueWord bits{};
    // The ABI passes an integer, so leave padding zero rather than
    // importing indeterminate bytes from the original padded-value tests.
    auto put = [&](size_t offset, const auto& field) {
      std::memcpy(reinterpret_cast<unsigned char*>(&bits) + offset, &field, sizeof(field));
    };
    if constexpr (std::is_same_v<V, hwy::HWY_NAMESPACE::Padded32>) {
      put(offsetof(V, tag), value.tag);
      put(offsetof(V, ok), value.ok);
    } else if constexpr (std::is_same_v<V, hwy::HWY_NAMESPACE::Padded64>) {
      put(offsetof(V, id), value.id);
      put(offsetof(V, active), value.active);
    } else if constexpr (std::is_same_v<V, hwy::HWY_NAMESPACE::InteriorPadded64>) {
      put(offsetof(V, val), value.val);
      put(offsetof(V, count), value.count);
    } else {
      put(0, value);
    }
    return bits;
  }
  static V Decode(uint64_t value) {
    const ValueWord bits = static_cast<ValueWord>(value);
    V result;
    std::memcpy(&result, &bits, sizeof(V));
    return result;
  }
  bool Write(K key, const V& value, bool replace) {
    const bool inserted = fairway_btree_map_insert(tree_.get(), RawKey(key), Encode(value), replace);
    if (inserted || replace) Mutated();
    return inserted;
  }
  static constexpr bool DirectMappedValue() { return !IsSet && std::is_arithmetic_v<V>; }
  static constexpr uint32_t ValueBits() {
    return IsSet ? 0 : sizeof(V) * 8
        + (std::is_floating_point_v<V> ? 100 : (std::is_signed_v<V> ? 200 : 0));
  }
  static K KeyOf(const value_type& value) {
    if constexpr (IsSet) return value;
    else return value.first;
  }
  static BoundariesTree BuildRows(const K* keys, const V* values, size_t n, float fill) {
    std::vector<Row> rows(n);
    for (size_t i = 0; i < n; ++i) {
      rows[i] = Row{RawKey(keys[i]),
                    IsSet ? uint64_t{0} : Encode(values[i]), true};
    }
    return BoundariesTree(fairway_btree_build(KeyTag(), ValueBits(), rows.data(), n, fill));
  }
  void Snapshot() const {
    if (snapshot_current_) return;
    std::vector<Row> rows(size());
    fairway_btree_copy_entries(tree_.get(), rows.data(), rows.size());
    entries_.clear();
    entries_.reserve(rows.size());
    for (const Row& row : rows) {
      if constexpr (IsSet) entries_.push_back(DecodeKey(row.key));
      else entries_.emplace_back(DecodeKey(row.key), Decode(row.value));
    }
    snapshot_current_ = true;
  }
  std::vector<Row> Query(const K* keys, size_t n, bool lower) const {
    std::vector<uint64_t> input(n);
    std::vector<Row> output(n);
    for (size_t i = 0; i < n; ++i) input[i] = RawKey(keys[i]);
    fairway_btree_query(tree_.get(), input.data(), output.data(), n, lower);
    return output;
  }
  static value_type FromRow(Row row) {
    const auto key = DecodeKey(row.key);
    if constexpr (IsSet) return key;
    else return value_type{key, Decode(row.value)};
  }

  const_iterator Convert(Row row) const {
    if (!row.found) return end();
    Snapshot();
    const K key = DecodeKey(row.key);
    const auto pos = std::lower_bound(entries_.begin(), entries_.end(), key,
                                      [](const value_type& entry, K k) { return std::less<K>{}(KeyOf(entry), k); });
    const size_t index = pos != entries_.end() && KeyOf(*pos) == key
                             ? static_cast<size_t>(pos - entries_.begin())
                             : entries_.size() + 1;
    return const_iterator(this, index, FromRow(row));
  }
  const_iterator WriteHint(const_iterator hint, K key, uint64_t value, bool replace) {
    const bool at_end = hint == end();
    const uint64_t near = at_end ? 0 : RawKey(KeyOf(*hint));
    const bool inserted = fairway_btree_insert_hint(tree_.get(), RawKey(key), value, near, at_end, replace);
    if (inserted || replace) Mutated();
    return find(key);
  }

  struct Projection {
    std::unique_ptr<Leaf> leaf;
    std::unique_ptr<Internal> branch;
    void* address() const {
      return leaf ? static_cast<void*>(leaf.get()) : static_cast<void*>(branch.get());
    }
  };

  void Mutated() {
    snapshot_current_ = false;
    if (physical_active_) ProjectPhysical();
  }

  void ProjectPhysical() const {
    std::unique_ptr<void, decltype(&fairway_btree_snapshot_free)> snapshot(
        fairway_btree_snapshot_new(tree_.get()), fairway_btree_snapshot_free);
    const RawTree tree = fairway_btree_snapshot_state(snapshot.get());
    projection_index_.clear();
    projection_index_.reserve(tree.slots);
    projected_.resize(tree.slots);
    std::vector<RawNode> slots;
    slots.reserve(tree.slots);
    for (size_t i = 0; i < tree.slots; ++i) {
      size_t identity;
      slots.push_back(fairway_btree_snapshot_node(snapshot.get(), i, &identity));
      projection_index_.emplace(identity, i);
      const uint8_t kind = slots.back().kind;
      auto& node = projected_[i];
      if (kind != 1) node.leaf.reset();
      else if (!node.leaf) node.leaf = std::make_unique<Leaf>();
      if (kind != 2) node.branch.reset();
      else if (!node.branch) node.branch = std::make_unique<Internal>();
    }
    auto address = [&](size_t id) -> void* {
      return id == std::numeric_limits<size_t>::max() ? nullptr : projected_[projection_index_.at(id)].address();
    };
    for (size_t i = 0; i < tree.slots; ++i) {
      const auto& raw = slots[i];
      auto& node = projected_[i];
      if (node.leaf) {
        node.leaf->base_key = static_cast<Storage>(raw.base);
        node.leaf->SetNumKeys(static_cast<uint16_t>(raw.len));
        node.leaf->SetBitMode(raw.mode);
        node.leaf->SetPrev(static_cast<Leaf*>(address(raw.left)));
        node.leaf->SetNext(static_cast<Leaf*>(address(raw.right)));
        std::memcpy(node.leaf->KeyData(), raw.data, Leaf::kDataBytes);
      } else if (node.branch) {
        node.branch->num_keys = static_cast<uint8_t>(raw.len);
        for (size_t c = 0; c < Internal::kMaxChildren; ++c) {
          node.branch->children[c] = address(raw.children[c]);
        }
        for (size_t k = 0; k < Internal::kCapacity; ++k) {
          node.branch->keys[k] = static_cast<Storage>(raw.separators[k]);
        }
      }
    }
    physical_dirty_ = false;
    state_ = NativeState{address(tree.root), static_cast<Leaf*>(address(tree.first)),
                         static_cast<Leaf*>(address(tree.last)), tree.size, tree.branch_height};
  }

  mutable bool physical_active_ = false;
  mutable bool physical_dirty_ = false;
  mutable NativeState state_{};
  mutable std::vector<Projection> projected_;
  mutable std::unordered_map<size_t, size_t> projection_index_;
  std::unique_ptr<void, DropTree> tree_;
  mutable std::vector<value_type> entries_;
  mutable bool snapshot_current_ = false;
  mutable V found_value_{};
};
}  // namespace

namespace hwy {
template <class K> using BTreeSet = BoundariesTree<K, uint8_t, true>;
template <class K, class V> using BTreeMap = BoundariesTree<K, V, false>;
}

namespace {
using hwy::HWY_NAMESPACE::InteriorPadded64;
using hwy::HWY_NAMESPACE::KeyFromRawInt;
using hwy::HWY_NAMESPACE::Padded32;
using hwy::HWY_NAMESPACE::Padded64;
using hwy::HWY_NAMESPACE::RunFullTestSuite;
using hwy::HWY_NAMESPACE::VerifyEqualValues;
using hwy::HWY_NAMESPACE::VerifyPaddedMapOps;

namespace public_set32 {
#include "pinned_btree_set32_types.inc"
#include "pinned_btree_set32.inc"
}

namespace public_set64 {
#include "pinned_btree_set64_types.inc"
#include "pinned_btree_set64.inc"
}

namespace public_map32 {
#include "pinned_btree_map32_types.inc"
#include "pinned_btree_map32.inc"
}

namespace public_map64 {
#include "pinned_btree_map64_types.inc"
#include "pinned_btree_map64.inc"
}
}  // namespace

#if defined(FAIRWAY_BTREE_PUBLIC_ACCEPTANCE)
int main(int argc, char** argv) {
  if (argc != 2) return 2;
  const std::string_view group(argv[1]);
  if (group == "ptr-enum") {
    public_set32::TestBTreeSetEnum32();
    public_set64::TestBTreeSetPtrAndEnum64();
    public_map32::TestBTreeMapEnum32();
    public_map64::TestBTreeMapPtrAndEnum64();
  } else if (group == "batch") {
    public_map32::TestBatchOperations32();
    public_map64::TestBatchOperations64();
  } else if (group == "sets") {
    using namespace public_set32;
    using namespace public_set64;
    TestBTreeSetU32(); TestBTreeSetI32(); TestBTreeSetU64(); TestBTreeSetI64();
  } else if (group == "maps") {
    using namespace public_map32;
    using namespace public_map64;
#define RUN_MAP_KEY(K)    \
    TestBTreeMap##K##U32(); TestBTreeMap##K##I32(); \
    TestBTreeMap##K##U64(); TestBTreeMap##K##I64(); \
    TestBTreeMap##K##F32(); TestBTreeMap##K##F64()
    RUN_MAP_KEY(U32);
    RUN_MAP_KEY(I32);
    RUN_MAP_KEY(U64);
    RUN_MAP_KEY(I64);
#undef RUN_MAP_KEY
  } else {
    return 2;
  }
}
#else

namespace hwy {
namespace HWY_NAMESPACE {
template <typename TreeT, typename StdRefT>
void RunOriginalContainerScale() {
#include "pinned_btree_container_scale.inc"
}
}  // namespace HWY_NAMESPACE
}  // namespace hwy

#include "original-btree-external.h"

namespace key_acceptance {
using hwy::BTreeMap;
using hwy::BTreeSet;
using hwy::HWY_NAMESPACE::RunFullTestSuite;
#include "pinned_btree_enums32.inc"
#include "pinned_btree_enums64.inc"
#include "pinned_btree_keys_set32.inc"
#include "pinned_btree_keys_set64.inc"
#include "pinned_btree_keys_map32.inc"
#include "pinned_btree_keys_map64.inc"
}  // namespace key_acceptance

int main(int argc, char** argv) {
  if (argc == 2 && std::string_view(argv[1]) == "set-ptr-enum") {
    key_acceptance::TestBTreeSetEnum32();
    key_acceptance::TestBTreeSetPtrAndEnum64();
    return 0;
  }
  if (argc == 2 && std::string_view(argv[1]) == "map-ptr-enum") {
    key_acceptance::TestBTreeMapEnum32();
    key_acceptance::TestBTreeMapPtrAndEnum64();
    return 0;
  }
  if (argc == 2 && std::string_view(argv[1]) == "adapter-move") {
    move_acceptance::TestSetAdapterMove32();
    move_acceptance::TestSetAdapterMove64();
    move_acceptance::TestMapAdapterMove32();
    move_acceptance::TestMapAdapterMove64();
    return 0;
  }
  if (argc == 2 && std::string_view(argv[1]) == "exhaustive-leaf") {
    using namespace hwy::HWY_NAMESPACE;
    DoExhaustiveLeafKernelSweepTest<hwy::BTreeSet<uint32_t>>();
    DoExhaustiveLeafKernelSweepTest<hwy::BTreeSet<uint64_t>>();
    DoExhaustiveLeafKernelSweepTest<hwy::BTreeMap<uint32_t, uint64_t>>();
    DoExhaustiveLeafKernelSweepTest<hwy::BTreeMap<uint64_t, double>>();
    return 0;
  }
  if (argc == 2 && std::string_view(argv[1]) == "container-scale") {
    using namespace hwy::HWY_NAMESPACE;
    RunOriginalContainerScale<hwy::BTreeSet<uint32_t>, std::set<uint32_t>>();
    RunOriginalContainerScale<hwy::BTreeSet<uint64_t>, std::set<uint64_t>>();
    RunOriginalContainerScale<hwy::BTreeMap<uint32_t, uint64_t>, std::map<uint32_t, uint64_t>>();
    RunOriginalContainerScale<hwy::BTreeMap<uint64_t, double>, std::map<uint64_t, double>>();
    return 0;
  }

  public_set32::TestBTreeSetSignedBoundaries32();
  public_set64::TestBTreeSetSignedBoundaries64();
  public_map32::TestMapSignedBoundaries32();
  public_map64::TestMapSignedBoundaries64();
  public_map32::TestMapCustomValues32();
  public_map64::TestMapCustomValues64();
  hwy::HWY_NAMESPACE::DoDiverseBitModesTest<hwy::BTreeSet<uint32_t>>();
  hwy::HWY_NAMESPACE::DoDiverseBitModesTest<hwy::BTreeSet<uint64_t>>();
  hwy::HWY_NAMESPACE::DoDiverseBitModesTest<hwy::BTreeMap<uint32_t, uint64_t>>();
  hwy::HWY_NAMESPACE::DoDiverseBitModesTest<hwy::BTreeMap<uint64_t, double>>();
  hwy::HWY_NAMESPACE::DoBoundarySizeSweep<hwy::BTreeSet<uint32_t>, std::set<uint32_t>>();
  hwy::HWY_NAMESPACE::DoBoundarySizeSweep<hwy::BTreeSet<uint64_t>, std::set<uint64_t>>();
  hwy::HWY_NAMESPACE::DoBoundarySizeSweep<hwy::BTreeMap<uint32_t, uint64_t>, std::map<uint32_t, uint64_t>>();
  hwy::HWY_NAMESPACE::DoBoundarySizeSweep<hwy::BTreeMap<uint64_t, double>, std::map<uint64_t, double>>();
  hwy::HWY_NAMESPACE::DoExtremeBoundariesTest<hwy::BTreeSet<uint32_t>, std::set<uint32_t>>();
  hwy::HWY_NAMESPACE::DoExtremeBoundariesTest<hwy::BTreeSet<uint64_t>, std::set<uint64_t>>();
  hwy::HWY_NAMESPACE::DoExtremeBoundariesTest<hwy::BTreeMap<uint32_t, uint64_t>, std::map<uint32_t, uint64_t>>();
  hwy::HWY_NAMESPACE::DoExtremeBoundariesTest<hwy::BTreeMap<uint64_t, double>, std::map<uint64_t, double>>();
  public_map32::TestMapSpecificSemantics<uint32_t, uint64_t>();
  public_map32::TestMapSpecificSemantics<uint32_t, float>();
  public_map64::TestMapSpecificSemantics<uint64_t, double>();
  public_map32::TestMapSpecificSemantics<int32_t, uint32_t>();
  public_map32::TestMapSpecificSemantics<int32_t, uint64_t>();
  public_map64::TestMapSpecificSemantics<int64_t, uint32_t>();
  public_map64::TestMapSpecificSemantics<int64_t, uint64_t>();
  hwy::HWY_NAMESPACE::DoSiblingRebalanceTest<hwy::BTreeSet<uint32_t>>();
  hwy::HWY_NAMESPACE::DoEraseIteratorTest<hwy::BTreeSet<uint32_t>, std::set<uint32_t>>();
  hwy::HWY_NAMESPACE::DoInsertHintTest<hwy::BTreeSet<uint32_t>, std::set<uint32_t>>();
  hwy::HWY_NAMESPACE::DoCopyAndSwapTest<hwy::BTreeSet<uint32_t>, std::set<uint32_t>>();
  hwy::HWY_NAMESPACE::DoSiblingRebalanceTest<hwy::BTreeSet<uint64_t>>();
  hwy::HWY_NAMESPACE::DoEraseIteratorTest<hwy::BTreeSet<uint64_t>, std::set<uint64_t>>();
  hwy::HWY_NAMESPACE::DoInsertHintTest<hwy::BTreeSet<uint64_t>, std::set<uint64_t>>();
  hwy::HWY_NAMESPACE::DoCopyAndSwapTest<hwy::BTreeSet<uint64_t>, std::set<uint64_t>>();
  hwy::HWY_NAMESPACE::DoSiblingRebalanceTest<hwy::BTreeMap<uint32_t, uint64_t>>();
  hwy::HWY_NAMESPACE::DoEraseIteratorTest<hwy::BTreeMap<uint32_t, uint64_t>, std::map<uint32_t, uint64_t>>();
  hwy::HWY_NAMESPACE::DoInsertHintTest<hwy::BTreeMap<uint32_t, uint64_t>, std::map<uint32_t, uint64_t>>();
  hwy::HWY_NAMESPACE::DoCopyAndSwapTest<hwy::BTreeMap<uint32_t, uint64_t>, std::map<uint32_t, uint64_t>>();
  hwy::HWY_NAMESPACE::DoSiblingRebalanceTest<hwy::BTreeMap<uint64_t, double>>();
  hwy::HWY_NAMESPACE::DoEraseIteratorTest<hwy::BTreeMap<uint64_t, double>, std::map<uint64_t, double>>();
  hwy::HWY_NAMESPACE::DoInsertHintTest<hwy::BTreeMap<uint64_t, double>, std::map<uint64_t, double>>();
  hwy::HWY_NAMESPACE::DoCopyAndSwapTest<hwy::BTreeMap<uint64_t, double>, std::map<uint64_t, double>>();
  hwy::HWY_NAMESPACE::DoSiblingRebalanceTest<hwy::BTreeSet<int32_t>>();
  hwy::HWY_NAMESPACE::DoSiblingRebalanceTest<hwy::BTreeSet<int64_t>>();
  hwy::HWY_NAMESPACE::DoSiblingRebalanceTest<hwy::BTreeMap<int32_t, uint32_t>>();
  hwy::HWY_NAMESPACE::DoSiblingRebalanceTest<hwy::BTreeMap<int64_t, uint64_t>>();
  hwy::HWY_NAMESPACE::DoEraseIteratorTest<hwy::BTreeSet<int32_t>, std::set<int32_t>>();
  hwy::HWY_NAMESPACE::DoEraseIteratorTest<hwy::BTreeSet<int64_t>, std::set<int64_t>>();
  hwy::HWY_NAMESPACE::DoEraseIteratorTest<hwy::BTreeMap<int32_t, uint32_t>, std::map<int32_t, uint32_t>>();
  hwy::HWY_NAMESPACE::DoEraseIteratorTest<hwy::BTreeMap<int64_t, uint64_t>, std::map<int64_t, uint64_t>>();
  hwy::HWY_NAMESPACE::DoInsertHintTest<hwy::BTreeSet<int32_t>, std::set<int32_t>>();
  hwy::HWY_NAMESPACE::DoInsertHintTest<hwy::BTreeSet<int64_t>, std::set<int64_t>>();
  hwy::HWY_NAMESPACE::DoInsertHintTest<hwy::BTreeMap<int32_t, uint32_t>, std::map<int32_t, uint32_t>>();
  hwy::HWY_NAMESPACE::DoInsertHintTest<hwy::BTreeMap<int64_t, uint64_t>, std::map<int64_t, uint64_t>>();
  hwy::HWY_NAMESPACE::DoCopyAndSwapTest<hwy::BTreeSet<int32_t>, std::set<int32_t>>();
  hwy::HWY_NAMESPACE::DoCopyAndSwapTest<hwy::BTreeSet<int64_t>, std::set<int64_t>>();
  hwy::HWY_NAMESPACE::DoCopyAndSwapTest<hwy::BTreeMap<int32_t, uint32_t>, std::map<int32_t, uint32_t>>();
  hwy::HWY_NAMESPACE::DoCopyAndSwapTest<hwy::BTreeMap<int64_t, uint64_t>, std::map<int64_t, uint64_t>>();

}
#endif  // FAIRWAY_BTREE_PUBLIC_ACCEPTANCE
