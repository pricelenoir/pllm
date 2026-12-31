// Determinism: a request's logits are bit-identical whatever else shares its forward passes (batch size, batch
// position, prompt chunking, page placement, preemption). Checked for every weight format, because int8 and int4 add
// their own per-token code paths (activation quantization, the residual pass for outliers). The checks live in
// golden_checks.h so the CUDA backend runs the same ones.
#include "golden/cpu_model.h"
#include "golden/golden_checks.h"

namespace pllm {
namespace {

TEST(Determinism, UnderLoadBf16) {
  PLLM_REQUIRE_MODEL();
  golden::check_deterministic_under_load(test::cpu_model());
}

TEST(Determinism, UnderLoadInt8) {
  PLLM_REQUIRE_MODEL();
  golden::check_deterministic_under_load(test::cpu_model<WeightFormat::kInt8>());
}

TEST(Determinism, UnderLoadInt4) {
  PLLM_REQUIRE_MODEL();
  golden::check_deterministic_under_load(test::cpu_model<WeightFormat::kInt4>());
}

TEST(Determinism, UnderLoadLongPrompt) {
  PLLM_REQUIRE_MODEL();
  golden::check_deterministic_under_load(test::cpu_model(), KvFormat::kFp32, 400);
}

// bf16 K/V: rounding happens per value when a token is stored, so it can't depend on the batch either.
TEST(Determinism, UnderLoadBf16Kv) {
  PLLM_REQUIRE_MODEL();
  golden::check_deterministic_under_load(test::cpu_model(), KvFormat::kBf16);
}

TEST(Determinism, SpeculationBf16) {
  PLLM_REQUIRE_MODEL();
  golden::check_speculation_changes_nothing(test::cpu_model());
}

TEST(Determinism, SpeculationInt8Bf16Kv) {
  PLLM_REQUIRE_MODEL();
  golden::check_speculation_changes_nothing(test::cpu_model<WeightFormat::kInt8>(), KvFormat::kBf16);
}

TEST(Determinism, SpeculationInt4) {
  PLLM_REQUIRE_MODEL();
  golden::check_speculation_changes_nothing(test::cpu_model<WeightFormat::kInt4>());
}

TEST(Determinism, SampledEngineOutputsIgnoreLoad) {
  PLLM_REQUIRE_MODEL();
  golden::check_sampled_outputs_ignore_load(test::cpu_model());
}

}  // namespace
}  // namespace pllm
