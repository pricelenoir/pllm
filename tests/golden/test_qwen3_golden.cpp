// Golden tests on the CPU backend (the checks themselves are in golden_checks.h, shared with CUDA).
#include <fstream>

#include "golden/golden_checks.h"
#include "golden/cpu_model.h"

namespace pllm {
namespace {

Qwen3<CpuBackend>& model() { return test::cpu_model(); }

TEST(Qwen3Golden, Layer0Intermediates) {
  PLLM_REQUIRE_MODEL();
  golden::check_layer0(model());
}

class Qwen3GoldenCase : public ::testing::TestWithParam<const char*> {};
TEST_P(Qwen3GoldenCase, HiddenStatesAndLogits) {
  PLLM_REQUIRE_MODEL();
  golden::check_hidden_and_logits(model(), GetParam());
}
TEST_P(Qwen3GoldenCase, IncrementalMatchesBatched) {
  PLLM_REQUIRE_MODEL();
  golden::check_incremental_matches_batched(model(), GetParam());
}
TEST_P(Qwen3GoldenCase, AllLogitsMatchIncremental) {
  PLLM_REQUIRE_MODEL();
  EXPECT_EQ(golden::check_all_logits_match_incremental(model(), GetParam()), 0.0);  // bit-identical on the CPU
}
TEST_P(Qwen3GoldenCase, GreedyMatchesHF) {
  PLLM_REQUIRE_MODEL();
  golden::check_greedy(model(), GetParam());
}
INSTANTIATE_TEST_SUITE_P(Cases, Qwen3GoldenCase, ::testing::Values("basic", "chat"));

// int8 weights are not exact. The error bounds are ~2x the measured values (worst hidden 0.039, logits 0.59).
// Token agreement is teacher-forced (HF's prefix at every position). Free-running greedy is reported but not asserted:
// one near-tie early on changes every later token (sys_a diverges at token 15 of 32).
TEST(Qwen3Int8, CloseToHF) {
  PLLM_REQUIRE_MODEL();
  for (const char* c : {"basic", "chat", "sys_a", "sys_b"}) {
    auto e = golden::measure_quant_error(test::cpu_model<WeightFormat::kInt8>(), c);
    EXPECT_LE(e.hidden_worst, 0.08) << c;
    EXPECT_LE(e.logits_max_abs, 1.2) << c;
    EXPECT_TRUE(e.same_argmax) << c;
    EXPECT_GE(e.forced_agree, 28) << c;  // of 32
  }
}

// int4 weights are much further from HF than int8 (WikiText-2, without AWQ: KL 0.20, +13.2% PPL). Measured here: worst
// hidden 1.04, logits 6.21, teacher-forced >= 24/32. The bounds are looser, ~2x the values for groups of 64 (1.31,
// 8.36, >= 23/32). The worst normalized hidden error reaches ~1, i.e. as large as the hidden state's biggest value
// (~8,000, a massive activation) at some layer: the metric saturates at 4 bits, and KL on real text (`pllm ppl`) is the
// measure to trust. What must hold: the first token matches HF, and most teacher-forced tokens do.
TEST(Qwen3Int4, CloseToHF) {
  PLLM_REQUIRE_MODEL();
  for (const char* c : {"basic", "chat", "sys_a", "sys_b"}) {
    auto e = golden::measure_quant_error(test::cpu_model<WeightFormat::kInt4>(), c);
    EXPECT_LE(e.hidden_worst, 2.6) << c;
    EXPECT_LE(e.logits_max_abs, 17.0) << c;
    EXPECT_TRUE(e.same_argmax) << c;
    EXPECT_GE(e.forced_agree, 18) << c;  // of 32
  }
}

// AWQ: the folding (matrix columns x s, norms / s, up_proj rows / s) must leave the model the same model.
// int8's error is small enough that a folding bug (wrong axis, a missed norm) would blow straight through int8's own
// bounds, so this holds int8 + AWQ to Qwen3Int8.CloseToHF's bounds. Needs scripts/awq_calibrate.py's output.
TEST(Qwen3Int8Awq, CloseToHF) {
  PLLM_REQUIRE_MODEL();
  const std::string awq = std::string(PLLM_SOURCE_DIR) + "/models/awq/qwen3-0.6b-int4-g32.safetensors";
  if (!std::ifstream(awq)) GTEST_SKIP() << "no AWQ scales: run scripts/awq_calibrate.py";
  static ThreadPool pool(ThreadPool::default_threads());
  static CpuBackend backend(pool);
  auto loaded = Qwen3<CpuBackend>::load(test::model_dir(), backend, {.weights = WeightFormat::kInt8, .awq = awq});
  ASSERT_TRUE(loaded) << loaded.error();
  for (const char* c : {"basic", "chat", "sys_a", "sys_b"}) {
    auto e = golden::measure_quant_error(*loaded, c);
    EXPECT_LE(e.hidden_worst, 0.08) << c;
    EXPECT_LE(e.logits_max_abs, 1.2) << c;
    EXPECT_TRUE(e.same_argmax) << c;
    EXPECT_GE(e.forced_agree, 28) << c;
  }
}

}  // namespace
}  // namespace pllm
