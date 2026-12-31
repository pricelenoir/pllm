// Receipts: an answer made under load verifies on the same backend and on another, and any change to it is found.
#include "golden/cpu_model.h"
#include "golden/golden_checks.h"
#if PLLM_METAL
#include "kernels/metal/backend.h"
#endif

namespace pllm {
namespace {

TEST(Receipts, VerifyOnCpu) {
  PLLM_REQUIRE_MODEL();
  golden::check_receipts(test::cpu_model<WeightFormat::kInt8>(), test::cpu_model<WeightFormat::kInt8>());
  golden::check_receipts(test::cpu_model<WeightFormat::kInt4>(), test::cpu_model<WeightFormat::kInt4>(), KvFormat::kBf16);
}

#if PLLM_METAL
TEST(Receipts, VerifyAcrossBackends) {
  PLLM_REQUIRE_MODEL();
  if (!metal::available()) GTEST_SKIP() << "no Metal GPU";
  MetalBackend backend;
  auto gpu = Qwen3<MetalBackend>::load(test::model_dir(), backend, {.weights = WeightFormat::kInt4});
  ASSERT_TRUE(gpu) << gpu.error();
  golden::check_receipts(*gpu, test::cpu_model<WeightFormat::kInt4>());
  golden::check_receipts(test::cpu_model<WeightFormat::kInt4>(), *gpu);
}
#endif

}  // namespace
}  // namespace pllm
