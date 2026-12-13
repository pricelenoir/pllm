// Roofline model: hand-checked counts for Qwen3-0.6B, and the roofline's behavior.
#include "perf/roofline.h"

#include <gtest/gtest.h>

namespace pllm {
namespace {

Config qwen3_06b() {  // models/Qwen3-0.6B/config.json
  Config c;
  c.hidden = 1024; c.layers = 28; c.heads = 16; c.kv_heads = 8; c.head_dim = 128; c.intermediate = 3072;
  c.vocab = 151936; c.tied = true;
  return c;
}

TEST(Roofline, MatrixParamsMatchHandCount) {
  // per layer: qkv (2048 + 2*1024)*1024 + o 1024*2048 + gate/up 2*3072*1024 + down 1024*3072 = 15,728,640
  // x 28 layers = 440,401,920, + lm_head 151,936 * 1024 = 155,582,464 -> 595,984,384
  EXPECT_DOUBLE_EQ(perf::matrix_params(qwen3_06b()), 595'984'384.0);
}

TEST(Roofline, DecodeAtBatchOneIsMemoryBound) {
  const auto hw = *perf::hardware("m1-pro");
  perf::Workload w{.batch = 1, .context = 0};
  auto b = perf::decode_bound(qwen3_06b(), w, hw);
  const double kv_write = 28.0 * 2 * 1024 * 4;  // one position's K and V, fp32, all layers
  EXPECT_DOUBLE_EQ(b.bytes, 595'984'384.0 * 2 + kv_write);
  EXPECT_FALSE(b.compute_bound);
  EXPECT_NEAR(b.tok_s, 117e9 / b.bytes, 1e-9);
  EXPECT_NEAR(b.tok_s, 98.2, 0.1);  // the M1 Pro's practical decode limit
}

TEST(Roofline, Int8HalvesTheWeightBytes) {
  const auto hw = *perf::hardware("rtx4090");
  perf::Workload bf{.batch = 1, .context = 0}, q8 = bf;
  q8.weights = WeightFormat::kInt8;
  const double wb = perf::decode_bound(qwen3_06b(), bf, hw).bytes, wq = perf::decode_bound(qwen3_06b(), q8, hw).bytes;
  EXPECT_NEAR((wq - 229'376) / (wb - 229'376), (1.0 + 4.0 / 64) / 2.0, 1e-12);  // minus the KV write
}

// int4 with the lm_head kept in int8: the body and the head are counted in their own formats.
TEST(Roofline, MixedLmHeadFormatCountsEachPart) {
  const auto c = qwen3_06b();
  const double head = double(c.vocab) * c.hidden, body = perf::matrix_params(c) - head;
  perf::Workload w{.weights = WeightFormat::kInt4};
  EXPECT_DOUBLE_EQ(perf::weight_bytes(c, w), (body + head) * (0.5 + 4.0 / kQuant4Group));
  w.lm_head = WeightFormat::kInt8;
  EXPECT_DOUBLE_EQ(perf::weight_bytes(c, w), body * (0.5 + 4.0 / kQuant4Group) + head * (1.0 + 4.0 / kQuantGroup));
}

TEST(Roofline, CrossoverIsWhereTheRoofsMeet) {
  const auto hw = *perf::hardware("rtx4090");
  // With long contexts every extra sequence adds its KV reads (512 tokens x 28 layers x 2 x 1024 x 4 B = 117 MB
  // in fp32) faster than it adds FLOPs, so decode never turns compute-bound: batching can't escape memory.
  EXPECT_GE(perf::crossover_batch(qwen3_06b(), {.context = 512}, hw), 1e9);
  perf::Workload w{.context = 0};  // weights only: compute catches up at a finite batch
  const double B = perf::crossover_batch(qwen3_06b(), w, hw);
  EXPECT_GT(B, 1);
  w.batch = int(B) + 1;
  EXPECT_TRUE(perf::decode_bound(qwen3_06b(), w, hw).compute_bound);
  w.batch = int(B);
  EXPECT_FALSE(perf::decode_bound(qwen3_06b(), w, hw).compute_bound);
}

TEST(Roofline, LongPrefillIsComputeBound) {
  perf::Workload w{.prefill = 2048};
  EXPECT_TRUE(perf::prefill_bound(qwen3_06b(), w, *perf::hardware("rtx4090")).compute_bound);
  EXPECT_FALSE(perf::hardware("tpu-v9"));
}

}  // namespace
}  // namespace pllm
