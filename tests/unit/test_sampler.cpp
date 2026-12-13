#include "runtime/sampler.h"

#include <gtest/gtest.h>

#include <random>
#include <vector>

namespace pllm {
namespace {

std::vector<float> logits() { return {0.1f, 2.0f, 1.9f, -3.0f, 0.5f}; }

TEST(Sampler, GreedyIsArgmax) {
  Sampler s({0.0f, 1.0f, 0});
  auto l = logits();
  EXPECT_EQ(s.sample(l.data(), 5), 1);
}

TEST(Sampler, TinyTopPIsArgmax) {
  Sampler s({1.0f, 1e-6f, 123});
  for (int i = 0; i < 50; ++i) {
    auto l = logits();
    EXPECT_EQ(s.sample(l.data(), 5), 1);
  }
}

TEST(Sampler, SeedIsDeterministicAndDistributionIsSane) {
  Sampler a({1.0f, 1.0f, 42}), b({1.0f, 1.0f, 42});
  int counts[5] = {};
  for (int i = 0; i < 4000; ++i) {
    auto l1 = logits(), l2 = logits();
    int x = a.sample(l1.data(), 5);
    ASSERT_EQ(x, b.sample(l2.data(), 5));
    ++counts[x];
  }
  // softmax(logits): p1 ≈ 0.42, p2 ≈ 0.38, p3 ≈ 0.003. Loose bounds.
  EXPECT_GT(counts[1], 1400);
  EXPECT_GT(counts[2], 1200);
  EXPECT_LT(counts[3], 60);
}

TEST(Sampler, TopPExcludesTail) {
  // With top_p = 0.85 the nucleus is {1, 2} (0.42 + 0.38 = 0.80 < 0.85 -> also add token 4 at ~0.08).
  Sampler s({1.0f, 0.85f, 7});
  for (int i = 0; i < 2000; ++i) {
    auto l = logits();
    int x = s.sample(l.data(), 5);
    EXPECT_TRUE(x == 1 || x == 2 || x == 4) << x;
  }
}

// Adding 300,000 tiny probabilities to 0.52 rounds each one up, so the total comes out ~0.6% too large and the highest
// draws run past the last token. That must not return the last id, which has probability 0 here.
TEST(Sampler, RoundingNeverPicksAnImpossibleToken) {
  std::vector<float> l(300'003, -16.411f);
  l[0] = 0.0f;
  l[l.size() - 2] = -0.1f;
  l.back() = -200.0f;
  uint64_t seed = 0;
  while (std::mt19937_64(seed)() >> 40 < uint64_t(0.998 * 0x1p24)) ++seed;  // a seed whose first draw is that high
  EXPECT_EQ(Sampler({1.0f, 1.0f, seed}).sample(l.data(), int(l.size())), 0);
}

// The draw uses only mt19937_64's bits (fixed by the standard) and plain float math, so these tokens should be the
// same with libc++ and libstdc++; std::uniform_real_distribution is implementation-defined. Not yet run with
// libstdc++: `scripts/linux_build.sh linux/amd64 gcc` checks it.
TEST(Sampler, SameDrawsOnEveryPlatform) {
  Sampler s({1.0f, 0.95f, 42});
  std::vector<int> got;
  for (int i = 0; i < 16; ++i) {
    auto l = logits();
    got.push_back(s.sample(l.data(), 5));
  }
  EXPECT_EQ(got, (std::vector<int>{2, 2, 2, 1, 4, 1, 2, 1, 1, 1, 1, 2, 2, 2, 2, 0}));  // recorded on macOS (libc++)
}

}  // namespace
}  // namespace pllm
