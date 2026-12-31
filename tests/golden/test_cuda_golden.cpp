// Golden tests on the CUDA backend: the same checks and data as the CPU (golden_checks.h).
// Built only with PLLM_CUDA=ON; skips when no CUDA device is present.
#include "golden/golden_checks.h"
#include "kernels/cuda/backend.h"

namespace pllm {
namespace {

using Model = Qwen3<CudaBackend>;

Model* model() {
  static std::unique_ptr<CudaBackend> backend;
  static std::unique_ptr<Model> m;
  if (!m && cuda::device_count() > 0) {
    backend = std::make_unique<CudaBackend>();
    auto loaded = Model::load(test::model_dir(), *backend);
    EXPECT_TRUE(loaded) << loaded.error();
    if (loaded) m = std::make_unique<Model>(std::move(*loaded));
  }
  return m.get();
}

#define PLLM_REQUIRE_CUDA_MODEL()                                         \
  do {                                                                      \
    PLLM_REQUIRE_MODEL();                                                 \
    if (cuda::device_count() == 0) GTEST_SKIP() << "no CUDA device";        \
    ASSERT_TRUE(model()) << "model failed to load on the GPU";              \
  } while (0)

TEST(CudaGolden, Layer0Intermediates) {
  PLLM_REQUIRE_CUDA_MODEL();
  golden::check_layer0(*model());
}

class CudaGoldenCase : public ::testing::TestWithParam<const char*> {};
TEST_P(CudaGoldenCase, HiddenStatesAndLogits) {
  PLLM_REQUIRE_CUDA_MODEL();
  golden::check_hidden_and_logits(*model(), GetParam());
}
TEST_P(CudaGoldenCase, IncrementalMatchesBatched) {
  PLLM_REQUIRE_CUDA_MODEL();
  golden::check_incremental_matches_batched(*model(), GetParam());
}
TEST_P(CudaGoldenCase, AllLogitsMatchIncremental) {
  PLLM_REQUIRE_CUDA_MODEL();
  EXPECT_LE(golden::check_all_logits_match_incremental(*model(), GetParam()), 0.0);
}
TEST_P(CudaGoldenCase, GreedyMatchesHF) {
  PLLM_REQUIRE_CUDA_MODEL();
  golden::check_greedy(*model(), GetParam());
}
INSTANTIATE_TEST_SUITE_P(Cases, CudaGoldenCase, ::testing::Values("basic", "chat"));

// Longer prompts, where a near-tie may turn a greedy token: given HF's prefix, the top token must (almost) always agree.
TEST(CudaGolden, Bf16CloseToHF) {
  PLLM_REQUIRE_CUDA_MODEL();
  for (const char* c : {"sys_a", "sys_b"}) EXPECT_GE(golden::measure_quant_error(*model(), c).forced_agree, 31) << c;  // of 32
}

// Continuous batching on the GPU: same scenarios as the CPU's EngineGolden tests.
TEST(CudaGolden, BatchedLogitsMatchSingle) {
  PLLM_REQUIRE_CUDA_MODEL();
  golden::check_batched_logits_match_single(*model());
}
TEST(CudaGolden, ConcurrentAndPreempted) {
  PLLM_REQUIRE_CUDA_MODEL();
  EXPECT_EQ(golden::check_concurrent_greedy(*model(), {.kv_tokens = 1024, .max_running = 3}, 4, 3).max_seqs_per_step, 3);
  EXPECT_GE(golden::check_concurrent_greedy(*model(), {.kv_tokens = 80}, 1, 0).preemptions, 1);
}

// The GPU must keep the CPU's determinism guarantee: bit-exact under random load, with sampling too.
// A failure here means that a kernel's summation order depends on the batch.
TEST(CudaGolden, DeterministicUnderLoad) {
  PLLM_REQUIRE_CUDA_MODEL();
  golden::check_deterministic_under_load(*model());
  golden::check_sampled_outputs_ignore_load(*model());
}
// A long prompt spans many KV pages and prefill chunks, all interleaved with other requests.
TEST(CudaGolden, DeterministicUnderLoadLongPrompt) {
  PLLM_REQUIRE_CUDA_MODEL();
  golden::check_deterministic_under_load(*model(), KvFormat::kFp32, 1500);
}

// K/V rounded to bf16 once, when stored: half the memory, still bit-exact under load.
TEST(CudaGolden, DeterministicUnderLoadBf16Kv) {
  PLLM_REQUIRE_CUDA_MODEL();
  golden::check_deterministic_under_load(*model(), KvFormat::kBf16);
}

TEST(CudaGolden, SpeculationChangesNothing) {
  PLLM_REQUIRE_CUDA_MODEL();
  golden::check_speculation_changes_nothing(*model(), KvFormat::kFp32);
  golden::check_speculation_changes_nothing(*model(), KvFormat::kBf16);
}

// Prefix cache on the GPU: shared pages give the same logits and tokens as computing the whole prompt.
TEST(CudaGolden, PrefixCache) {
  PLLM_REQUIRE_CUDA_MODEL();
  golden::check_prefix_shared_logits(*model());
  auto r = golden::check_prefix_greedy(*model(), {.kv_tokens = 1024}, {"sys_a", "sys_b", "sys_a"}, 3);
  EXPECT_EQ(r.stats[2].cached_tokens, 80);
  EXPECT_GE(golden::check_prefix_greedy(*model(), {.kv_tokens = 160}, {"sys_a", "sys_b", "sys_a"}, 0).counters.preemptions, 1);
}

// int8 weights on the GPU: the CPU's W8A8 arithmetic, so the same bounds as Qwen3Int8.CloseToHF.
TEST(CudaGolden, Int8CloseToHFAndDeterministic) {
  PLLM_REQUIRE_CUDA_MODEL();
  static CudaBackend backend;
  auto loaded = Model::load(test::model_dir(), backend, {.weights = WeightFormat::kInt8});
  ASSERT_TRUE(loaded) << loaded.error();
  for (const char* c : {"basic", "chat", "sys_a", "sys_b"}) {
    auto e = golden::measure_quant_error(*loaded, c);
    EXPECT_LE(e.hidden_worst, 0.08) << c;
    EXPECT_LE(e.logits_max_abs, 1.2) << c;
    EXPECT_TRUE(e.same_argmax) << c;
    EXPECT_GE(e.forced_agree, 28) << c;
  }
  golden::check_deterministic_under_load(*loaded);
}

// int4 on the GPU: the CPU's W4A8 arithmetic, so the same bounds as Qwen3Int4.CloseToHF.
TEST(CudaGolden, Int4CloseToHFAndDeterministic) {
  PLLM_REQUIRE_CUDA_MODEL();
  static CudaBackend backend;
  auto loaded = Model::load(test::model_dir(), backend, {.weights = WeightFormat::kInt4});
  ASSERT_TRUE(loaded) << loaded.error();
  for (const char* c : {"basic", "chat", "sys_a", "sys_b"}) {
    auto e = golden::measure_quant_error(*loaded, c);
    EXPECT_LE(e.hidden_worst, 2.6) << c;
    EXPECT_LE(e.logits_max_abs, 17.0) << c;
    EXPECT_TRUE(e.same_argmax) << c;
    EXPECT_GE(e.forced_agree, 18) << c;
  }
  golden::check_deterministic_under_load(*loaded);
}

}  // namespace
}  // namespace pllm
