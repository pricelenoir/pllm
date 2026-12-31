#include "runtime/receipt.h"

#include <gtest/gtest.h>

#include <bit>
#include <random>

#include "core/digest.h"
#include "kernels/cpu/backend.h"

namespace pllm {
namespace {

uint64_t plain_digest(const std::vector<float>& x) {
  uint64_t sum = 0;
  for (size_t i = 0; i < x.size(); ++i) sum += digest_term(uint32_t(i), std::bit_cast<uint32_t>(x[i]));
  return sum;
}

TEST(Digest, SameForAnyNumberOfThreads) {
  std::mt19937 rng(3);
  std::normal_distribution<float> normal;
  std::vector<float> x(151936);
  for (float& v : x) v = normal(rng);
  for (int threads : {1, 3, 8}) {
    ThreadPool pool(threads);
    CpuBackend cpu(pool);
    uint64_t d = 0;
    cpu.digest(&d, x.data(), 1, int(x.size()));
    EXPECT_EQ(d, plain_digest(x)) << threads << " threads";
  }
}

TEST(Digest, SeesOneBitTheSignOfZeroAndTheOrder) {
  const std::vector<float> x = {1.0f, 2.0f, 0.0f, 4.0f};
  auto y = x;
  y[1] = std::nextafter(2.0f, 3.0f);
  EXPECT_NE(plain_digest(x), plain_digest(y));
  EXPECT_NE(plain_digest(x), plain_digest({1.0f, 2.0f, -0.0f, 4.0f}));
  EXPECT_NE(plain_digest(x), plain_digest({2.0f, 1.0f, 0.0f, 4.0f}));
  EXPECT_NE(plain_digest({0.0f}), plain_digest({0.0f, 0.0f}));
}

// Receipts outlive the program that made them: the function may not change.
TEST(Digest, KnownValue) { EXPECT_EQ(plain_digest({0.0f}), 0xe220a8397b1dcdafULL); }  // splitmix64's first output for seed 0

Receipt example() {
  return {.model = "Qwen3 \"0.6B\"", .backend = "metal", .awq = "a.safetensors", .weights = WeightFormat::kInt4, .lm_head = WeightFormat::kInt8,
          .kv = KvFormat::kBf16, .sampling = {.temperature = 0.7f, .top_p = 0.95f, .seed = 1234567890123}, .prompt = {1, 2, 151644},
          .tokens = {5, 0}, .digests = {0x00000000000000ffULL, 0xfedcba9876543210ULL}};
}

TEST(Receipt, SurvivesJson) {
  const Receipt a = example();
  const std::string json = a.to_json();
  for (const std::string& text : {json, "{\"id\": \"x\", \"receipt\":" + json + "}",
                                  "data: {\"choices\":[]}\n\ndata: {\"receipt\":" + json + "}\n\ndata: [DONE]\n\n"}) {
    const auto b = Receipt::parse(text);
    ASSERT_TRUE(b) << b.error();
    EXPECT_EQ(b->to_json(), json);
    EXPECT_EQ(b->model, a.model);
    EXPECT_EQ(b->sampling.temperature, a.sampling.temperature);
    EXPECT_EQ(b->sampling.top_p, a.sampling.top_p);
    EXPECT_EQ(b->sampling.seed, a.sampling.seed);
    EXPECT_EQ(b->digests, a.digests);
  }
}

TEST(Receipt, RejectsDamage) {
  const std::string json = example().to_json();
  auto with = [&](std::string_view from, std::string_view to) {
    std::string s = json;
    const size_t at = s.find(from);
    EXPECT_NE(at, s.npos) << from;
    return s.replace(at, from.size(), to);
  };
  for (const std::string& bad : {
           std::string(""), std::string("{}"), std::string("[]"), std::string("data: {}\n"), json.substr(0, json.size() - 1),
           with("\"pllm_receipt\":1", "\"pllm_receipt\":2"), with("int4", "int5"), with("bf16", "fp8"), with("0.7", "-1"),
           with("[5,0]", "[]"), with("[5,0]", "[5]"), with("[5,0]", "[5,-1]"), with("[5,0]", "[5,0.5]"), with("[5,0]", "[5,1e99]"),
           with("[1,2,151644]", "[]"), with("[1,2,151644]", "\"abc\""), with("fedc", "fedx"), with("fedc", "fed")})
    EXPECT_FALSE(Receipt::parse(bad)) << bad;
}

}  // namespace
}  // namespace pllm
