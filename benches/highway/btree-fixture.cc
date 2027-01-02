// Untimed input staging shared by the paired Criterion series. The .inc
// blocks are verbatim ranges of the pinned btree_benchmark.cc.
#include "btree-fixture.h"

#include <map>
#include <random>
#include <set>

#include "hwy/contrib/random/random-inl.h"

namespace fairway_btree {

using hwy::HWY_NAMESPACE::AesCtrEngine;
using hwy::HWY_NAMESPACE::RngStream;

#include "pinned_btree_uniform.inc"

template <typename KeyT>
SetInput<KeyT>::SetInput(size_t num_keys) {
#include "pinned_btree_set_build_input.inc"
#include "pinned_btree_set_query_input.inc"
#include "pinned_btree_set_mutation_input.inc"
#include "pinned_btree_walk_count.inc"
  build_keys = std::move(keys);
  query_keys = std::move(queries);
  mutation = std::move(mutation_keys);
  erase_count = kNumErases;
  walk_passes = kIterPasses;
  walk_steps = kTotalIterSteps;
}

template <typename KeyT, typename ValueT>
MapInput<KeyT, ValueT>::MapInput(size_t num_keys) {
#include "pinned_btree_map_build_input.inc"
#include "pinned_btree_map_query_input.inc"
#include "pinned_btree_map_mutation_input.inc"
#include "pinned_btree_walk_count.inc"
  build_keys = std::move(keys);
  build_values = std::move(vals);
  query_keys = std::move(queries);
  mutations = std::move(mutation_pairs);
  mutation_keys_column.reserve(mutations.size());
  mutation_values_column.reserve(mutations.size());
  for (const auto& [key, value] : mutations) {
    mutation_keys_column.push_back(key);
    mutation_values_column.push_back(value);
  }
  erase_count = kNumErases;
  walk_passes = kIterPasses;
  walk_steps = kTotalIterSteps;
}

template <typename KeyT>
MemoryInput<KeyT>::MemoryInput(size_t n) {
#include "pinned_btree_memory_input.inc"
  dense_keys = std::move(keys);
  wide_keys = std::move(worst);
  erase_count = n / 2;
}

}  // namespace fairway_btree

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

// Reference results are computed outside both timed series.
struct Expected {
  uint64_t find;
  uint64_t lower;
  uint64_t walk;
  size_t unique_inserts;
};

template <class KeyT>
Expected ExpectedSet(const SetInput<KeyT>& input) {
  std::set<KeyT> tree(input.build_keys.begin(), input.build_keys.end());
  Expected expect{};
  for (const KeyT key : input.query_keys) {
    expect.find += tree.find(key) != tree.end();
  }
  for (const KeyT key : input.query_keys) {
    const auto it = tree.lower_bound(key);
    if (it != tree.end()) expect.lower += *it;
  }
  for (size_t pass = 0; pass < input.walk_passes; ++pass) {
    for (const KeyT key : tree) expect.walk += key;
  }
  std::set<KeyT> dyn_set;
  for (const KeyT key : input.mutation) {
    dyn_set.insert(key);
  }
  expect.unique_inserts = dyn_set.size();
  return expect;
}

template <class KeyT, class ValueT>
Expected ExpectedMap(const MapInput<KeyT, ValueT>& input) {
  std::vector<std::pair<KeyT, ValueT>> kv_pairs;
  kv_pairs.reserve(input.build_keys.size());
  for (size_t i = 0; i < input.build_keys.size(); ++i) {
    kv_pairs.emplace_back(input.build_keys[i], input.build_values[i]);
  }
  std::map<KeyT, ValueT> map(kv_pairs.begin(), kv_pairs.end());
  Expected expect{};
  for (const KeyT key : input.query_keys) {
    const auto it = map.find(key);
    if (it != map.end()) expect.find += static_cast<uint64_t>(it->second);
  }
  for (const KeyT key : input.query_keys) {
    const auto it = map.lower_bound(key);
    if (it != map.end()) expect.lower += static_cast<uint64_t>(it->second);
  }
  for (size_t pass = 0; pass < input.walk_passes; ++pass) {
    for (const auto& [key, value] : map) {
      expect.walk += static_cast<uint64_t>(key) + static_cast<uint64_t>(value);
    }
  }
  std::map<KeyT, ValueT> dyn_map;
  for (const auto& kv : input.mutations) {
    dyn_map.insert(kv);
  }
  expect.unique_inserts = dyn_map.size();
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
