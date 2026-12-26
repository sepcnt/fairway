// Use Highway's own names and only targets compiled for this test and
// supported on this host. An unavailable ISA must not silently fall back.
#ifndef FAIRWAY_ORIGINAL_TARGET_H_
#define FAIRWAY_ORIGINAL_TARGET_H_

#include <cstdint>
#include <cstring>

#include "hwy/targets.h"

namespace fairway_test {
inline bool SelectTarget(const char* name, int64_t allowed = HWY_TARGETS) {
  for (const int64_t target : hwy::SupportedAndGeneratedTargets()) {
    if ((target & allowed) && std::strcmp(name, hwy::TargetName(target)) == 0) {
      hwy::SetSupportedTargetsForTest(target);
      return true;
    }
  }
  return false;
}
}  // namespace fairway_test

#endif  // FAIRWAY_ORIGINAL_TARGET_H_
