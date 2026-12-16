// Untimed input staging shared by the paired Criterion series. The .inc
// blocks are verbatim ranges of the pinned btree_benchmark.cc.
#include "btree-fixture.h"

#include "absl/container/btree_map.h"
#include "absl/container/btree_set.h"

using namespace fairway_btree;

extern "C" {

Fixture* fairway_btree_fixture_create(uint32_t shape, size_t n, bool memory) {
  if (n == 0) return nullptr;
  switch (shape) {
    case 0:
      if (memory) return new MemoryInput<uint32_t>(n);
      return new SetInput<uint32_t>(n);
    case 1:
      if (memory) return new MemoryInput<uint64_t>(n);
      return new SetInput<uint64_t>(n);
    case 2:
      if (memory) return new MemoryInput<uint32_t>(n);
      return new MapInput<uint32_t, uint64_t>(n);
    case 3:
      if (memory) return new MemoryInput<uint64_t>(n);
      return new MapInput<uint64_t, double>(n);
    default:
      return nullptr;
  }
}

void fairway_btree_fixture_destroy(void* fixture) {
  delete static_cast<Fixture*>(fixture);
}

Slice fairway_btree_fixture_column(const void* fixture, uint32_t column) {
  return static_cast<const Fixture*>(fixture)->Get(static_cast<Column>(column));
}

struct Counts {
  size_t erase;
  size_t walk_passes;
  size_t walk_steps;
};

Counts fairway_btree_fixture_counts(const void* fixture) {
  const Fixture& f = *static_cast<const Fixture*>(fixture);
  return {f.erase_count, f.walk_passes, f.walk_steps};
}

}  // extern "C"

namespace fairway_btree {

// The original latency suites compare these reductions and insert counts to
// Abseil. The paired adapter obtains the expectations without timing Abseil.
struct Expected {
  uint64_t find;
  uint64_t lower;
  uint64_t walk;
  size_t unique_inserts;
};

template <class KeyT>
Expected ExpectedSet(const SetInput<KeyT>& input) {
  absl::btree_set<KeyT> absl_tree(input.build_keys.begin(),
                                  input.build_keys.end());
  Expected expect{};
  for (const KeyT key : input.query_keys) {
    expect.find += absl_tree.find(key) != absl_tree.end();
  }
  for (const KeyT key : input.query_keys) {
    const auto it = absl_tree.lower_bound(key);
    if (it != absl_tree.end()) expect.lower += *it;
  }
  for (size_t pass = 0; pass < input.walk_passes; ++pass) {
    for (const KeyT key : absl_tree) expect.walk += key;
  }
  absl::btree_set<KeyT> absl_dyn_set;
  for (const KeyT key : input.mutation) {
    absl_dyn_set.insert(key);
  }
  expect.unique_inserts = absl_dyn_set.size();
  return expect;
}

template <class KeyT, class ValueT>
Expected ExpectedMap(const MapInput<KeyT, ValueT>& input) {
  std::vector<std::pair<KeyT, ValueT>> kv_pairs;
  kv_pairs.reserve(input.build_keys.size());
  for (size_t i = 0; i < input.build_keys.size(); ++i) {
    kv_pairs.emplace_back(input.build_keys[i], input.build_values[i]);
  }
  absl::btree_map<KeyT, ValueT> absl_map(kv_pairs.begin(), kv_pairs.end());
  Expected expect{};
  for (const KeyT key : input.query_keys) {
    const auto it = absl_map.find(key);
    if (it != absl_map.end()) expect.find += static_cast<uint64_t>(it->second);
  }
  for (const KeyT key : input.query_keys) {
    const auto it = absl_map.lower_bound(key);
    if (it != absl_map.end()) expect.lower += static_cast<uint64_t>(it->second);
  }
  for (size_t pass = 0; pass < input.walk_passes; ++pass) {
    for (const auto& [key, value] : absl_map) {
      expect.walk += static_cast<uint64_t>(key) + static_cast<uint64_t>(value);
    }
  }
  absl::btree_map<KeyT, ValueT> absl_dyn_map;
  for (const auto& kv : input.mutations) {
    absl_dyn_map.insert(kv);
  }
  expect.unique_inserts = absl_dyn_map.size();
  return expect;
}

}  // namespace fairway_btree

extern "C" Expected fairway_btree_expected(const void* fixture, uint32_t shape) {
  const auto* input = static_cast<const Fixture*>(fixture);
  switch (shape) {
    case 0: return ExpectedSet(*static_cast<const SetInput<uint32_t>*>(input));
    case 1: return ExpectedSet(*static_cast<const SetInput<uint64_t>*>(input));
    case 2: return ExpectedMap(*static_cast<const MapInput<uint32_t, uint64_t>*>(input));
    case 3: return ExpectedMap(*static_cast<const MapInput<uint64_t, double>*>(input));
    default: return {};
  }
}
