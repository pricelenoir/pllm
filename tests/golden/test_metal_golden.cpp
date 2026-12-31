// Golden tests on the Metal backend: the CPU's checks (golden_checks.h), and the CPU's bits.
// Built only with PLLM_METAL=ON; skips when there is no usable GPU.
#include "golden/golden_checks.h"
#include "kernels/cpu/backend.h"
#include "kernels/metal/backend.h"

namespace pllm {
namespace {

using Model = Qwen3<MetalBackend>;

std::unique_ptr<Model> load(WeightFormat f = WeightFormat::kBf16) {
  static MetalBackend backend;
  auto m = Model::load(test::model_dir(), backend, {.weights = f});
  EXPECT_TRUE(m) << m.error();
  return m ? std::make_unique<Model>(std::move(*m)) : nullptr;
}
Model* model() {
  static const std::unique_ptr<Model> m = load();
  return m.get();
}

#define PLLM_REQUIRE_METAL_MODEL()                          \
  do {                                                      \
    PLLM_REQUIRE_MODEL();                                   \
    if (!metal::available()) GTEST_SKIP() << "no Metal GPU"; \
  } while (0)

class MetalGoldenCase : public ::testing::TestWithParam<const char*> {};
TEST_P(MetalGoldenCase, CloseToHF) {
  PLLM_REQUIRE_METAL_MODEL();
  golden::check_hidden_and_logits(*model(), GetParam());
  golden::check_greedy(*model(), GetParam());
}
TEST_P(MetalGoldenCase, IncrementalMatchesBatched) {
  PLLM_REQUIRE_METAL_MODEL();
  golden::check_incremental_matches_batched(*model(), GetParam());
  EXPECT_LE(golden::check_all_logits_match_incremental(*model(), GetParam()), 0.0);
}
INSTANTIATE_TEST_SUITE_P(Cases, MetalGoldenCase, ::testing::Values("basic", "chat"));

TEST(MetalGolden, ConcurrentAndPreempted) {
  PLLM_REQUIRE_METAL_MODEL();
  EXPECT_EQ(golden::check_concurrent_greedy(*model(), {.kv_tokens = 1024, .max_running = 3}, 4, 3).max_seqs_per_step, 3);
  EXPECT_GE(golden::check_concurrent_greedy(*model(), {.kv_tokens = 80}, 1, 0).preemptions, 1);
}
TEST(MetalGolden, PrefixCache) {
  PLLM_REQUIRE_METAL_MODEL();
  golden::check_prefix_shared_logits(*model());
}
TEST(MetalGolden, SpeculationChangesNothing) {
  PLLM_REQUIRE_METAL_MODEL();
  golden::check_speculation_changes_nothing(*model(), KvFormat::kBf16);
}
TEST(MetalGolden, SamplingIgnoresLoad) {
  PLLM_REQUIRE_METAL_MODEL();
  golden::check_sampled_outputs_ignore_load(*model());
}

// The same logits on two processors: a prompt and 16 greedy tokens, bit for bit, in every weight and K/V format, and also under load.
class MetalEqualsCpu : public ::testing::TestWithParam<WeightFormat> {};
TEST_P(MetalEqualsCpu, EveryLogit) {
  PLLM_REQUIRE_METAL_MODEL();
  ThreadPool pool(ThreadPool::default_threads());
  CpuBackend backend(pool);
  auto cpu = Qwen3<CpuBackend>::load(test::model_dir(), backend, {.weights = GetParam()});
  ASSERT_TRUE(cpu) << cpu.error();
  const auto gpu = load(GetParam());
  ASSERT_TRUE(gpu);
  auto prompt = test::golden_i32(golden::open_golden("sys_b"), "tokens");
  for (int i = 0; i < 200; ++i) prompt.push_back(1000 + 37 * i);  // more than one chunk
  for (KvFormat kv : {KvFormat::kFp32, KvFormat::kBf16}) {
    const auto a = golden::solo_logits(*cpu, prompt, 16, kv), b = golden::solo_logits(*gpu, prompt, 16, kv);
    ASSERT_EQ(a.size(), b.size());
    EXPECT_EQ(std::memcmp(a.data(), b.data(), a.size() * sizeof(float)), 0) << "K/V format " << int(kv);
    golden::check_deterministic_under_load(*gpu, kv);
  }
}
INSTANTIATE_TEST_SUITE_P(Formats, MetalEqualsCpu, ::testing::Values(WeightFormat::kBf16, WeightFormat::kInt8, WeightFormat::kInt4),
                         [](const auto& i) { return std::string(format_name(i.param)); });

}  // namespace
}  // namespace pllm
