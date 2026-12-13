// Perplexity / KL divergence math, on hand-checkable logits.
#include <gtest/gtest.h>

#include <cmath>
#include <vector>

#include "runtime/eval.h"

namespace pllm {
namespace {

TEST(Eval, UniformLogitsHaveNllLogV) {
  const int V = 1000;
  std::vector<float> s(V, 3.0f), scratch(2 * V);
  EXPECT_NEAR(eval::score(s.data(), nullptr, 17, V, scratch.data()).nll, std::log(double(V)), 1e-6);
}

TEST(Eval, KlOfIdenticalDistributionsIsZero) {
  const int V = 50000;
  std::vector<float> s(V), scratch(2 * V);
  for (int i = 0; i < V; ++i) s[size_t(i)] = std::sin(float(i)) * 8.0f;
  auto p = eval::score(s.data(), s.data(), 3, V, scratch.data());
  EXPECT_LE(p.kl, 1e-9);
  EXPECT_TRUE(p.same_top);
}

TEST(Eval, KlMatchesHandComputedValue) {
  // P = softmax(r) = (0.5, 0.25, 0.25) and Q = softmax(s) = (0.25, 0.5, 0.25), via log-probabilities as logits.
  // KL(P||Q) = 0.5 ln 2 + 0.25 ln 0.5 + 0 = 0.25 ln 2.
  const float r[3] = {std::log(0.5f), std::log(0.25f), std::log(0.25f)};
  const float s[3] = {std::log(0.25f), std::log(0.5f), std::log(0.25f)};
  std::vector<float> scratch(6);
  auto p = eval::score(s, r, 1, 3, scratch.data());
  EXPECT_NEAR(p.kl, 0.25 * std::log(2.0), 1e-6);
  EXPECT_NEAR(p.nll, -std::log(0.5), 1e-6);  // target 1 has Q = 0.5
  EXPECT_FALSE(p.same_top);
}

}  // namespace
}  // namespace pllm
