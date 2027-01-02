// ABI forwarding for the original engine-only adapter-move group.
// State fields reflect the actual Rust allocation, not a rebuilt C++ tree.
namespace move_acceptance {

extern "C" void* fairway_btree_external_create();
extern "C" void fairway_btree_external_free(void*);
extern "C" void* fairway_btree_view_create(uint32_t, const void*);
extern "C" void fairway_btree_view_free(void*);
extern "C" void fairway_btree_view_insert(void*, uint64_t, uint64_t);
extern "C" bool fairway_btree_view_contains(const void*, uint64_t);
extern "C" void fairway_btree_view_clear(void*);
extern "C" void* fairway_btree_view_take(void*);
extern "C" void fairway_btree_view_move(void*, void*);
extern "C" void fairway_btree_view_copy(void*, const void*);
struct RustState {
  uintptr_t root;
  size_t size;
};
extern "C" RustState fairway_btree_view_state(const void*);

enum class ScopedSignedEnum64 : int64_t {};

template <class K, class V, bool Map>
class MoveTree {
 public:
  using key_type = K;
  using mapped_type = V;
  static constexpr bool kIsMap = Map;

  struct State {
    explicit State(bool external = true)
        : handle(external ? fairway_btree_external_create() : nullptr,
                 fairway_btree_external_free) {}
    void* root_ = nullptr;
    size_t num_elements_ = 0;
    std::unique_ptr<void, void (*)(void*)> handle;
  };

  explicit MoveTree(State* external = nullptr)
      : external_(external),
        view_(fairway_btree_view_create(Shape(), external ? external->handle.get() : nullptr),
              fairway_btree_view_free) {
    Refresh();
  }

  MoveTree(MoveTree&& source)
      : view_(fairway_btree_view_take(source.view_.get()), fairway_btree_view_free) {
    source.Refresh();
    Refresh();
  }

  MoveTree& operator=(MoveTree&& source) {
    fairway_btree_view_move(view_.get(), source.view_.get());
    source.Refresh();
    Refresh();
    return *this;
  }

  MoveTree& operator=(const MoveTree& source) {
    fairway_btree_view_copy(view_.get(), source.view_.get());
    Refresh();
    return *this;
  }

  void insert(K key) {
    fairway_btree_view_insert(view_.get(), Key(key), 0);
    Refresh();
  }

  void insert(K key, const V& value) {
    uint64_t bits = 0;
    std::memcpy(&bits, &value, sizeof(V));
    fairway_btree_view_insert(view_.get(), Key(key), bits);
    Refresh();
  }

  bool contains(K key) const {
    return fairway_btree_view_contains(view_.get(), Key(key));
  }

  void clear() {
    fairway_btree_view_clear(view_.get());
    Refresh();
  }

  const State* state() const {
    Refresh();
    return external_ ? external_ : &owned_;
  }

  size_t size() const { return state()->num_elements_; }
  bool empty() const { return size() == 0; }

 private:
  static constexpr uint32_t Shape() {
    if constexpr (!Map) {
      if constexpr (std::is_same_v<K, uint32_t>) return 0;
      if constexpr (std::is_same_v<K, int64_t>) return 1;
      if constexpr (std::is_same_v<K, void*>) return 2;
      if constexpr (std::is_same_v<K, ScopedSignedEnum64>) return 3;
    } else {
      if constexpr (std::is_same_v<K, uint32_t> && std::is_same_v<V, uint64_t>) return 4;
      if constexpr (std::is_same_v<K, uint64_t> && std::is_same_v<V, double>) return 5;
      if constexpr (std::is_same_v<K, const uint64_t*> && std::is_same_v<V, uint64_t>) return 6;
    }
    HWY_ABORT("Unknown original adapter shape");
  }

  static uint64_t Key(K key) {
    if constexpr (std::is_pointer_v<K>) return reinterpret_cast<uintptr_t>(key);
    else return static_cast<uint64_t>(key);
  }

  void Refresh() const {
    State* state = external_ ? external_ : &owned_;
    auto actual = fairway_btree_view_state(view_.get());
    state->root_ = reinterpret_cast<void*>(actual.root);
    state->num_elements_ = actual.size;
  }

  State* external_ = nullptr;
  mutable State owned_{false};
  std::unique_ptr<void, void (*)(void*)> view_;
};

template <class K>
using BTreeSet = MoveTree<K, uint8_t, false>;
template <class K, class V>
using BTreeMap = MoveTree<K, V, true>;

using hwy::HWY_NAMESPACE::DoAdapterMoveTest;
#include "pinned_btree_move_set32.inc"
#include "pinned_btree_move_set64.inc"
#include "pinned_btree_move_map32.inc"
#include "pinned_btree_move_map64.inc"
}  // namespace move_acceptance
