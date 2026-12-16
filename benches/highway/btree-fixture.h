#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <utility>
#include <vector>

#include "absl/random/random.h"

namespace fairway_btree {

enum class Column : uint32_t {
  kBuildKeys,
  kBuildValues,
  kQueries,
  kMutationKeys,
  kMutationValues,
  kMemoryKeys,
  kMemoryWorst,
};

struct Slice {
  const void* data;
  size_t len;
};

template <class T>
Slice View(const std::vector<T>& column) {
  return {column.data(), column.size()};
}

struct Fixture {
  size_t erase_count = 0;
  size_t walk_passes = 0;
  size_t walk_steps = 0;
  virtual ~Fixture() = default;
  virtual Slice Get(Column column) const = 0;
};

template <class KeyT>
struct SetInput : Fixture {
  std::vector<KeyT> build_keys;
  std::vector<KeyT> query_keys;
  std::vector<KeyT> mutation;

  explicit SetInput(size_t num_keys) {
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

  Slice Get(Column column) const override {
    switch (column) {
      case Column::kBuildKeys: return View(build_keys);
      case Column::kQueries: return View(query_keys);
      case Column::kMutationKeys: return View(mutation);
      default: return {};
    }
  }
};

template <class KeyT, class ValueT>
struct MapInput : Fixture {
  std::vector<KeyT> build_keys;
  std::vector<ValueT> build_values;
  std::vector<KeyT> query_keys;
  std::vector<std::pair<KeyT, ValueT>> mutations;
  std::vector<KeyT> mutation_keys_column;
  std::vector<ValueT> mutation_values_column;

  explicit MapInput(size_t num_keys) {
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

  Slice Get(Column column) const override {
    switch (column) {
      case Column::kBuildKeys: return View(build_keys);
      case Column::kBuildValues: return View(build_values);
      case Column::kQueries: return View(query_keys);
      case Column::kMutationKeys: return View(mutation_keys_column);
      case Column::kMutationValues: return View(mutation_values_column);
      default: return {};
    }
  }
};

template <class KeyT>
struct MemoryInput : Fixture {
  std::vector<KeyT> dense_keys;
  std::vector<KeyT> wide_keys;

  explicit MemoryInput(size_t n) {
#include "pinned_btree_memory_input.inc"
    dense_keys = std::move(keys);
    wide_keys = std::move(worst);
    erase_count = n / 2;
  }

  Slice Get(Column column) const override {
    switch (column) {
      case Column::kMemoryKeys: return View(dense_keys);
      case Column::kMemoryWorst: return View(wide_keys);
      default: return {};
    }
  }
};

}  // namespace fairway_btree
