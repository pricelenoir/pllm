// Shared helpers for pllm tests.
#pragma once
#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <sys/stat.h>
#include <vector>

#include "core/safetensors.h"

namespace pllm::test {

inline std::string src_path(const std::string& rel) { return std::string(PLLM_SOURCE_DIR) + "/" + rel; }
inline std::string model_dir() { return src_path("models/Qwen3-0.6B"); }
inline std::string golden_path(const std::string& name) { return src_path("tests/golden/data/" + name); }
inline bool exists(const std::string& p) {
  struct stat st {};
  return ::stat(p.c_str(), &st) == 0;
}

// Normalized max error: max|a - ref| / max(1, max|ref|). Normalized because
// a few "massive activation" channels reach ~6,500 while most values are O(1).
struct ErrStats {
  double max_abs = 0, ref_max = 0;
  double normalized() const { return max_abs / std::max(1.0, ref_max); }
};

inline ErrStats compare(const float* a, const float* ref, size_t n) {
  ErrStats s;
  for (size_t i = 0; i < n; ++i) {
    s.max_abs = std::max(s.max_abs, double(std::fabs(a[i] - ref[i])));
    s.ref_max = std::max(s.ref_max, double(std::fabs(ref[i])));
  }
  return s;
}

// Reads an f32 or i32 tensor from a golden safetensors file.
inline std::vector<float> golden_f32(const SafeTensors& st, const std::string& name) {
  auto out = st.to_f32(name);
  EXPECT_TRUE(out) << out.error();
  return out.value_or(std::vector<float>{});
}
inline std::vector<int> golden_i32(const SafeTensors& st, const std::string& name) {
  const TensorInfo* t = st.find(name);
  EXPECT_TRUE(t && t->dtype == DType::kI32) << name;
  if (!t) return {};
  std::vector<int> out(size_t(t->numel()));
  std::memcpy(out.data(), t->data, out.size() * 4);
  return out;
}

}  // namespace pllm::test

#define PLLM_REQUIRE_MODEL()                                                                   \
  do {                                                                                           \
    if (!pllm::test::exists(pllm::test::model_dir() + "/model.safetensors"))                 \
      GTEST_SKIP() << "model not downloaded (models/Qwen3-0.6B)";                                \
    if (!pllm::test::exists(pllm::test::golden_path("basic.safetensors")))                   \
      GTEST_SKIP() << "golden data missing: run .venv/bin/python scripts/dump_golden.py";         \
  } while (0)
