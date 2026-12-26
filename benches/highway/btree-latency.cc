// Re-enter per Highway target, as the pinned benchmark does. Its direct
// BTreeSet/BTreeMap kernels, not the public per-operation dispatch wrappers,
// are the baseline here.
#undef HWY_TARGET_INCLUDE
#define HWY_TARGET_INCLUDE "btree-latency.cc"
#include "hwy/foreach_target.h"
#include "hwy/contrib/btree/btree-inl.h"
#include "hwy/nanobenchmark.h"
#include "btree-fixture.h"

#include <memory>

namespace fairway_btree {
#ifndef FAIRWAY_BTREE_LATENCY_TYPES
#define FAIRWAY_BTREE_LATENCY_TYPES
enum class Phase : uint32_t {
  kBuild, kFind, kLower, kUpper, kWalk, kBatchFind, kBatchLower, kInsert, kErase,
};

struct Latency {
  double seconds;
  uint64_t result;
  int64_t target;
};

struct Footprint {
  size_t bytes;
  size_t live;
};

struct Footprints {
  Footprint rows[7];
  int64_t target;
};
#endif
}  // namespace fairway_btree

HWY_BEFORE_NAMESPACE();
namespace hwy {
namespace HWY_NAMESPACE {

using fairway_btree::Latency;
using fairway_btree::Phase;

template <class KeyT>
Latency SetLatency(const fairway_btree::SetInput<KeyT>& input, Phase phase) {
  const auto& keys = input.build_keys;
  const auto& queries = input.query_keys;
  const auto& mutation_keys = input.mutation;
  const size_t kNumQueries = queries.size();
  const size_t kNumMutations = mutation_keys.size();
  const size_t kNumErases = input.erase_count;
  const size_t kIterPasses = input.walk_passes;

  if (phase == Phase::kBuild) {
#include "pinned_btree_set_build_phase.inc"
    return {end_hwy - start_hwy, hwy_tree.size(), HWY_TARGET};
  }

  if (phase == Phase::kInsert || phase == Phase::kErase) {
    BTreeSet<KeyT> hwy_dyn_set;
#include "pinned_btree_set_insert_phase.inc"
    if (phase == Phase::kInsert) {
      return {mi_hwy_1 - mi_hwy_0, hwy_dyn_set.size(), HWY_TARGET};
    }
#include "pinned_btree_set_erase_phase.inc"
    return {me_hwy_1 - me_hwy_0, 0, HWY_TARGET};
  }

  auto hwy_tree = BTreeSet<KeyT>::Build(keys.data(), keys.size());
  switch (phase) {
    case Phase::kFind: {
      uint64_t hwy_hits = 0;
#include "pinned_btree_set_find_phase.inc"
      return {t3 - t2, hwy_hits, HWY_TARGET};
    }
    case Phase::kLower: {
      uint64_t hwy_lb_sum = 0;
#include "pinned_btree_set_lower_phase.inc"
      return {r3 - r2, hwy_lb_sum, HWY_TARGET};
    }
    case Phase::kUpper: {
      uint64_t hwy_ub_sum = 0;
#include "pinned_btree_set_upper_phase.inc"
      return {u3 - u2, hwy_ub_sum, HWY_TARGET};
    }
    case Phase::kWalk: {
      uint64_t hwy_iter_sum = 0;
#include "pinned_btree_set_walk_phase.inc"
      return {it3 - it2, hwy_iter_sum, HWY_TARGET};
    }
    case Phase::kBatchFind: {
#include "pinned_btree_set_batch_find_phase.inc"
      return {b1 - b0, batch_hits, HWY_TARGET};
    }
    case Phase::kBatchLower: {
#include "pinned_btree_set_batch_lower_phase.inc"
      return {blb1 - blb0, batch_lb_sum, HWY_TARGET};
    }
    default: return {};
  }
}

template <class KeyT, class ValueT>
Latency MapLatency(const fairway_btree::MapInput<KeyT, ValueT>& input,
                   Phase phase) {
  const auto& keys = input.build_keys;
  const auto& vals = input.build_values;
  const auto& queries = input.query_keys;
  const auto& mutation_pairs = input.mutations;
  const size_t kNumQueries = queries.size();
  const size_t kNumMutations = mutation_pairs.size();
  const size_t kNumErases = input.erase_count;
  const size_t kIterPasses = input.walk_passes;

  if (phase == Phase::kBuild) {
#include "pinned_btree_map_build_phase.inc"
    return {end_hwy - start_hwy, hwy_map.size(), HWY_TARGET};
  }

  if (phase == Phase::kInsert || phase == Phase::kErase) {
    BTreeMap<KeyT, ValueT> hwy_dyn_map;
#include "pinned_btree_map_insert_phase.inc"
    if (phase == Phase::kInsert) {
      return {mi_hwy_1 - mi_hwy_0, hwy_dyn_map.size(), HWY_TARGET};
    }
#include "pinned_btree_map_erase_phase.inc"
    return {me_hwy_1 - me_hwy_0, 0, HWY_TARGET};
  }

  auto hwy_map = BTreeMap<KeyT, ValueT>::Build(keys.data(), vals.data(), keys.size());
  switch (phase) {
    case Phase::kFind: {
      uint64_t hwy_hits = 0;
#include "pinned_btree_map_find_phase.inc"
      return {t3 - t2, hwy_hits, HWY_TARGET};
    }
    case Phase::kLower: {
      uint64_t hwy_lb_sum = 0;
#include "pinned_btree_map_lower_phase.inc"
      return {r3 - r2, hwy_lb_sum, HWY_TARGET};
    }
    case Phase::kUpper: {
      uint64_t hwy_ub_sum = 0;
#include "pinned_btree_map_upper_phase.inc"
      return {u3 - u2, hwy_ub_sum, HWY_TARGET};
    }
    case Phase::kWalk: {
      uint64_t hwy_iter_sum = 0;
#include "pinned_btree_map_walk_phase.inc"
      return {it3 - it2, hwy_iter_sum, HWY_TARGET};
    }
    case Phase::kBatchFind: {
#include "pinned_btree_map_batch_find_phase.inc"
      return {b1 - b0, batch_val_sum, HWY_TARGET};
    }
    case Phase::kBatchLower: {
#include "pinned_btree_map_batch_lower_phase.inc"
      return {blb1 - blb0, batch_lb_sum, HWY_TARGET};
    }
    default: return {};
  }
}

HWY_NOINLINE Latency BtreeLatency(const void* fixture, uint32_t shape,
                                 uint32_t operation) {
  using namespace fairway_btree;
  const auto phase = static_cast<Phase>(operation);
  const auto* input = static_cast<const Fixture*>(fixture);
  switch (shape) {
    case 0: return SetLatency(*static_cast<const SetInput<uint32_t>*>(input), phase);
    case 1: return SetLatency(*static_cast<const SetInput<uint64_t>*>(input), phase);
    case 2: return MapLatency(*static_cast<const MapInput<uint32_t, uint64_t>*>(input), phase);
    case 3: return MapLatency(*static_cast<const MapInput<uint64_t, double>*>(input), phase);
    default: return {};
  }
}

// The pinned build disables TCMalloc. The seven rows take live node bytes
// divided by live elements, and are never elapsed-time benchmarks.
template <class KeyT>
struct SetMemoryOps {
  using Key = KeyT;
  using Tree = BTreeSet<KeyT>;
  static Tree Build(const std::vector<KeyT>& keys) {
    return Tree::Build(keys.data(), keys.size());
  }
  static void Insert(Tree& tree, KeyT key) { tree.insert(key); }
};

template <class KeyT, class ValueT>
struct MapMemoryOps {
  using Key = KeyT;
  using Tree = BTreeMap<KeyT, ValueT>;
  static Tree Build(const std::vector<KeyT>& keys) {
    std::vector<ValueT> vals(keys.begin(), keys.end());
    return Tree::Build(keys.data(), vals.data(), keys.size());
  }
  static void Insert(Tree& tree, KeyT key) {
    tree.insert({key, static_cast<ValueT>(key)});
  }
};

template <class Tree>
fairway_btree::Footprint NodeFootprint(const Tree& tree) {
  return {tree.AllocatedBytes(), tree.size()};
}

template <class Ops>
std::pair<fairway_btree::Footprint, fairway_btree::Footprint> InsertEraseFootprint(
    const std::vector<typename Ops::Key>& keys, size_t num_erase) {
  typename Ops::Tree tree;
  for (auto key : keys) Ops::Insert(tree, key);
  HWY_ASSERT(tree.size() == keys.size());
  const auto after_insert = NodeFootprint(tree);
  for (size_t i = 0; i < num_erase; ++i) tree.erase(keys[i]);
  HWY_ASSERT(tree.size() == keys.size() - num_erase);
  return {after_insert, num_erase ? NodeFootprint(tree) : fairway_btree::Footprint{}};
}

template <class Ops>
fairway_btree::Footprints MemoryRows(
    const fairway_btree::MemoryInput<typename Ops::Key>& input) {
  const auto& keys = input.dense_keys;
  const auto& worst = input.wide_keys;
  const auto rand = InsertEraseFootprint<Ops>(keys, input.erase_count);
  auto sorted = keys;
  std::sort(sorted.begin(), sorted.end());
  const auto asc = InsertEraseFootprint<Ops>(sorted, 0).first;
  std::reverse(sorted.begin(), sorted.end());
  const auto desc = InsertEraseFootprint<Ops>(sorted, 0).first;
  return {{NodeFootprint(Ops::Build(keys)), rand.first, rand.second, asc, desc,
           NodeFootprint(Ops::Build(worst)), InsertEraseFootprint<Ops>(worst, 0).first},
          HWY_TARGET};
}

HWY_NOINLINE fairway_btree::Footprints BtreeMemory(const void* fixture, uint32_t shape) {
  using namespace fairway_btree;
  const auto* input = static_cast<const Fixture*>(fixture);
  switch (shape) {
    case 0: return MemoryRows<SetMemoryOps<uint32_t>>(*static_cast<const MemoryInput<uint32_t>*>(input));
    case 1: return MemoryRows<SetMemoryOps<uint64_t>>(*static_cast<const MemoryInput<uint64_t>*>(input));
    case 2: return MemoryRows<MapMemoryOps<uint32_t, uint64_t>>(*static_cast<const MemoryInput<uint32_t>*>(input));
    case 3: return MemoryRows<MapMemoryOps<uint64_t, double>>(*static_cast<const MemoryInput<uint64_t>*>(input));
    default: return {};
  }
}

}  // namespace HWY_NAMESPACE
}  // namespace hwy
HWY_AFTER_NAMESPACE();

#if HWY_ONCE
namespace hwy {
// Select the exact compiled target before invoking the original phase. No
// process-global dispatch mock is used, and there is no weaker fallback.
extern "C" int64_t fairway_btree_highway_target(uint32_t requested) {
  const int64_t available = SupportedTargets() & HWY_TARGETS;
  const int64_t wanted = requested == 0 ? HWY_AVX3_ZEN4 :
                         requested == 1 ? HWY_AVX2 :
                         requested == 2 ? HWY_AVX3 :
                         requested == 3 ? HWY_AVX3_SPR :
                         requested == 4 ? HWY_NEON : 0;
  return available & wanted;
}

extern "C" fairway_btree::Latency fairway_btree_highway_latency(
    const void* fixture, uint32_t shape, uint32_t phase, int64_t target) {
#if HWY_TARGETS & HWY_AVX3_SPR
  if (target == HWY_AVX3_SPR) return N_AVX3_SPR::BtreeLatency(fixture, shape, phase);
#endif
#if HWY_TARGETS & HWY_AVX3
  if (target == HWY_AVX3) return N_AVX3::BtreeLatency(fixture, shape, phase);
#endif
#if HWY_TARGETS & HWY_AVX3_ZEN4
  if (target == HWY_AVX3_ZEN4) {
    return N_AVX3_ZEN4::BtreeLatency(fixture, shape, phase);
  }
#endif
#if HWY_TARGETS & HWY_AVX2
  if (target == HWY_AVX2) return N_AVX2::BtreeLatency(fixture, shape, phase);
#endif
#if HWY_TARGETS & HWY_NEON
  if (target == HWY_NEON) return N_NEON::BtreeLatency(fixture, shape, phase);
#endif
  return {};
}

extern "C" fairway_btree::Footprints fairway_btree_highway_memory(
    const void* fixture, uint32_t shape, int64_t target) {
#if HWY_TARGETS & HWY_AVX3_SPR
  if (target == HWY_AVX3_SPR) return N_AVX3_SPR::BtreeMemory(fixture, shape);
#endif
#if HWY_TARGETS & HWY_AVX3
  if (target == HWY_AVX3) return N_AVX3::BtreeMemory(fixture, shape);
#endif
#if HWY_TARGETS & HWY_AVX3_ZEN4
  if (target == HWY_AVX3_ZEN4) return N_AVX3_ZEN4::BtreeMemory(fixture, shape);
#endif
#if HWY_TARGETS & HWY_AVX2
  if (target == HWY_AVX2) return N_AVX2::BtreeMemory(fixture, shape);
#endif
#if HWY_TARGETS & HWY_NEON
  if (target == HWY_NEON) return N_NEON::BtreeMemory(fixture, shape);
#endif
  return {};
}
}  // namespace hwy
#endif
