// Build-only compatibility for the pinned original driver, whose Abseil
// includes are guarded but whose benchmark bodies refer to these types.
#pragma once

#include <absl/container/btree_map.h>
#include <absl/container/btree_set.h>
#include <absl/random/random.h>
