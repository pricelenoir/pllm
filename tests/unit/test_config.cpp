// config.json parsing: both RoPE layouts (top-level keys, transformers 5's rope_parameters), and RoPE scaling is
// refused rather than silently ignored.
#include "core/config.h"

#include <gtest/gtest.h>

#include <unistd.h>

#include <cstdlib>
#include <fstream>

namespace pllm {
namespace {

Result<Config> parse(const std::string& extra, const std::string& layers = "2") {
  char path[] = "/tmp/pllm_config_XXXXXX";  // unique: ctest runs these tests in parallel
  close(mkstemp(path));
  std::ofstream(path) << R"({"hidden_size": 128, "num_attention_heads": 4, "num_key_value_heads": 2,
    "intermediate_size": 256, "vocab_size": 1000, "num_hidden_layers": )" << layers << extra << "}";
  auto c = load_config(path);
  unlink(path);
  return c;
}

TEST(Config, RopeThetaTopLevel) {
  auto c = parse(R"(, "rope_theta": 1000000, "rope_scaling": null)");
  ASSERT_TRUE(c) << c.error();
  EXPECT_EQ(c->rope_theta, 1e6f);
}

TEST(Config, RopeThetaInRopeParameters) {
  auto c = parse(R"(, "rope_parameters": {"rope_theta": 500000, "rope_type": "default"})");
  ASSERT_TRUE(c) << c.error();
  EXPECT_EQ(c->rope_theta, 5e5f);
}

TEST(Config, RopeScalingIsRefused) {
  EXPECT_FALSE(parse(R"(, "rope_scaling": {"rope_type": "yarn", "factor": 4.0})"));
  EXPECT_FALSE(parse(R"(, "rope_parameters": {"rope_theta": 1e6, "rope_type": "yarn"})"));
}

TEST(Config, HeadDimMustBeAMultipleOf32) {
  EXPECT_TRUE(parse(R"(, "head_dim": 64)"));
  EXPECT_FALSE(parse(R"(, "head_dim": 48)"));
  EXPECT_FALSE(parse(R"(, "head_dim": 0)"));
}

TEST(Config, SizesMustBePositiveAndSane) {
  EXPECT_TRUE(parse("", "2"));
  for (const char* layers : {"0", "-1", "1e30", "null", "\"2\""}) EXPECT_FALSE(parse("", layers)) << layers;
  EXPECT_TRUE(parse(R"(, "head_dim": null)"));  // null = absent
}

}  // namespace
}  // namespace pllm
