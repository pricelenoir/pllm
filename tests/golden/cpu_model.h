// The CPU model shared by every golden test in the binary (a template: one static instance across files).
// Loading takes ~0.3 s and 1.2 GB, so it happens once per weight format.
#pragma once
#include <memory>

#include "kernels/cpu/backend.h"
#include "model/qwen3.h"
#include "test_util.h"

namespace pllm::test {

template <WeightFormat F = WeightFormat::kBf16>
Qwen3<CpuBackend>& cpu_model() {
  using Model = Qwen3<CpuBackend>;
  static ThreadPool pool(ThreadPool::default_threads());
  static CpuBackend backend(pool);
  static std::unique_ptr<Model> m = [] {
    auto loaded = Model::load(model_dir(), backend, {.weights = F});
    EXPECT_TRUE(loaded) << loaded.error();
    return loaded ? std::make_unique<Model>(std::move(*loaded)) : nullptr;
  }();
  return *m;
}

}  // namespace pllm::test
