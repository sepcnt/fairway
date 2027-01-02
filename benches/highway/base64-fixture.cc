// Timing adaptation of the pinned Base64 correctness cases. The unchanged
// tests run untimed to capture inputs at the original encode/decode calls.
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

#undef HWY_TARGET_INCLUDE
#define HWY_TARGET_INCLUDE "base64-fixture.cc"
#include "hwy/foreach_target.h"
#include "hwy/contrib/base64/base64-inl.h"
#include "hwy/tests/test_util-inl.h"

#ifndef FAIRWAY_BASE64_FIXTURE_ABI_H_
#define FAIRWAY_BASE64_FIXTURE_ABI_H_
namespace fairway_base64 {
struct Row {
  const uint8_t* input;
  uint8_t* output;
  size_t size;
  size_t capacity;
};
using Run = size_t (*)(const Row*, size_t, bool);
struct Batch {
  explicit Batch(bool decode) : decode(decode) {}
  virtual ~Batch() = default;
  virtual size_t Highway() = 0;
  void Add(const uint8_t* input, size_t size, size_t capacity) {
    inputs.emplace_back(size);
    if (size != 0) memcpy(inputs.back().data(), input, size);
    outputs.emplace_back(capacity);
    bytes += size;
  }
  void Seal() {
    rows.reserve(inputs.size());
    for (size_t i = 0; i < inputs.size(); ++i) {
      rows.push_back({inputs[i].data(), outputs[i].data(), inputs[i].size(),
                      outputs[i].size()});
    }
  }
  bool decode;
  size_t bytes = 0;
  std::vector<std::vector<uint8_t>> inputs, outputs;
  std::vector<Row> rows;
};
}  // namespace fairway_base64
#endif

HWY_BEFORE_NAMESPACE();
namespace hwy {
namespace HWY_NAMESPACE {
namespace {
thread_local fairway_base64::Batch* capture;

size_t CaptureEncode(const uint8_t* input, size_t size, char* output) {
  if (!capture->decode) capture->Add(input, size, Base64EncodedSize(size));
  return Base64Encode(input, size, output);
}
bool CaptureDecode(const char* input, size_t size, uint8_t* output,
                   size_t* written) {
  if (capture->decode) {
    capture->Add(reinterpret_cast<const uint8_t*>(input), size, size / 4 * 3);
  }
  return Base64Decode(input, size, output, written);
}

#define Base64Encode(...) CaptureEncode(__VA_ARGS__)
#define Base64Decode(...) CaptureDecode(__VA_ARGS__)
#include "pinned_base64_cases.inc"
#undef Base64Decode
#undef Base64Encode

struct Batch final : fairway_base64::Batch {
  Batch(unsigned group, bool decode) : fairway_base64::Batch(decode), group(group) {
    capture = this;
    switch (group) {
      case 0: TestBase64KnownVectors(); break;
      case 1: TestBase64Lengths(); break;
      case 2: TestBase64Invalid(); break;
    }
    capture = nullptr;
    Seal();
  }

  size_t Highway() override {
    size_t total = 0;
    if (!decode) {
      for (const auto& row : rows) {
        total += Base64Encode(row.input, row.size,
                              reinterpret_cast<char*>(row.output));
      }
    } else {
      for (const auto& row : rows) {
        size_t written = 0;
        const char* input = reinterpret_cast<const char*>(row.input);
        const bool ok = group == 2
            ? DecodeNoInline(input, row.size, row.output, &written)
            : Base64Decode(input, row.size, row.output, &written);
        total += 2 * written + ok;
      }
    }
    return total;
  }

 private:
  // The original invalid-input group calls the codec through a noinline
  // boundary. Capture uses a separate entry that never runs in timing.
  static HWY_NOINLINE bool DecodeNoInline(const char* input, size_t size,
                                         uint8_t* output, size_t* written) {
    return Base64Decode(input, size, output, written);
  }
  unsigned group;
};
}  // namespace

void* CreateBase64Batch(unsigned group, bool decode) {
  if (group > 2 || (group == 2 && !decode)) return nullptr;
  return new Batch(group, decode);
}

}  // namespace HWY_NAMESPACE
}  // namespace hwy
HWY_AFTER_NAMESPACE();

#if HWY_ONCE
namespace hwy {
HWY_EXPORT(CreateBase64Batch);
extern "C" int64_t fairway_base64_target(int64_t target) {
  if (!(target & HWY_TARGETS & SupportedTargets())) return 0;
  SetSupportedTargetsForTest(target);
  return target;
}
extern "C" void* fairway_base64_new(unsigned group, bool decode) {
  return HWY_DYNAMIC_DISPATCH(CreateBase64Batch)(group, decode);
}
extern "C" size_t fairway_base64_bytes(void* handle) {
  return static_cast<fairway_base64::Batch*>(handle)->bytes;
}
extern "C" size_t fairway_base64_rows(void* handle) {
  return static_cast<fairway_base64::Batch*>(handle)->rows.size();
}
extern "C" size_t fairway_base64_run(void* handle, fairway_base64::Run run) {
  auto& b = *static_cast<fairway_base64::Batch*>(handle);
  return run ? run(b.rows.data(), b.rows.size(), b.decode) : b.Highway();
}
extern "C" void fairway_base64_delete(void* handle) {
  delete static_cast<fairway_base64::Batch*>(handle);
}
}  // namespace hwy
#endif
