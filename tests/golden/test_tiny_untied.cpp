// An untied lm_head and a sharded checkpoint, the layout of Qwen3-8B, on a tiny random Qwen3
// (scripts/make_tiny_model.py). The same golden checks as Qwen3-0.6B, against its own HF dump.
#include "golden/golden_checks.h"
#include "kernels/cpu/backend.h"

namespace pllm {
namespace {

std::string tiny_dir() { return test::src_path("models/tiny-untied"); }

Qwen3<CpuBackend>* tiny_model(WeightFormat w) {
  static ThreadPool pool(ThreadPool::default_threads());
  static CpuBackend backend(pool);
  static std::map<WeightFormat, std::unique_ptr<Qwen3<CpuBackend>>> models;
  auto& m = models[w];
  if (!m) {
    auto loaded = Qwen3<CpuBackend>::load(tiny_dir(), backend, {.weights = w});
    EXPECT_TRUE(loaded) << loaded.error();
    if (loaded) m = std::make_unique<Qwen3<CpuBackend>>(std::move(*loaded));
  }
  return m.get();
}

#define PLLM_REQUIRE_TINY()                                                                                  \
  do {                                                                                                       \
    if (!test::exists(tiny_dir() + "/model.safetensors.index.json"))                                         \
      GTEST_SKIP() << "no tiny model: run .venv/bin/python scripts/make_tiny_model.py";                     \
    if (!test::exists(test::golden_path("tiny/basic.safetensors")))                                          \
      GTEST_SKIP() << "no tiny golden: run scripts/dump_golden.py --model models/tiny-untied --out tests/golden/data/tiny --n 16"; \
  } while (0)

class TinyUntiedCase : public ::testing::TestWithParam<const char*> {};
TEST_P(TinyUntiedCase, HiddenStatesAndLogits) {
  PLLM_REQUIRE_TINY();
  golden::check_hidden_and_logits(*tiny_model(WeightFormat::kBf16), GetParam());
}
TEST_P(TinyUntiedCase, AllLogitsMatchIncremental) {
  PLLM_REQUIRE_TINY();
  EXPECT_EQ(golden::check_all_logits_match_incremental(*tiny_model(WeightFormat::kBf16), GetParam()), 0.0);
}
TEST_P(TinyUntiedCase, GreedyMatchesHF) {
  PLLM_REQUIRE_TINY();
  golden::check_greedy(*tiny_model(WeightFormat::kBf16), GetParam());
}
INSTANTIATE_TEST_SUITE_P(Cases, TinyUntiedCase, ::testing::Values("tiny/basic", "tiny/chat", "tiny/sys_a"));

// int8 quantizes the untied lm_head from lm_head.weight (not from the embedding, as a tied model would). Bounds are
// ~2x the measured values (worst hidden 0.038, logits 0.59, teacher-forced 15 and 16 of 16).
TEST(TinyUntied, Int8CloseToHF) {
  PLLM_REQUIRE_TINY();
  for (const char* c : {"tiny/basic", "tiny/chat"}) {
    auto e = golden::measure_quant_error(*tiny_model(WeightFormat::kInt8), c);
    std::printf("  [%s] int8: worst hidden %.4f, logits %.3f, teacher-forced %d/16\n", c, e.hidden_worst,
                e.logits_max_abs, e.forced_agree);
    EXPECT_LE(e.hidden_worst, 0.08) << c;
    EXPECT_LE(e.logits_max_abs, 1.2) << c;
    EXPECT_TRUE(e.same_argmax) << c;
    EXPECT_GE(e.forced_agree, 13) << c;
  }
}

}  // namespace
}  // namespace pllm
