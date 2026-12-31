#include "runtime/draft.h"

#include <gtest/gtest.h>

#include <vector>

namespace pllm {
namespace {

std::vector<int> draft(std::vector<int> tokens, int max) {
  const auto d = lookup_draft(tokens, max);
  return {d.begin(), d.end()};
}

TEST(LookupDraft, NothingToRepeat) {
  EXPECT_TRUE(draft({}, 4).empty());
  EXPECT_TRUE(draft({1, 2}, 4).empty());
  EXPECT_TRUE(draft({1, 2, 3, 4, 5, 6}, 4).empty());
  EXPECT_TRUE(draft({1, 2, 3, 9, 1, 2, 3}, 0).empty());
  EXPECT_TRUE(draft({1, 2, 3, 9, 1, 2, 3}, -1).empty());
}

TEST(LookupDraft, WhatFollowedLastTime) {
  EXPECT_EQ(draft({1, 2, 3, 4, 5, 6, 1, 2, 3}, 2), (std::vector<int>{4, 5}));
  EXPECT_EQ(draft({1, 2, 3, 4, 1, 2, 3, 5, 1, 2, 3}, 1), (std::vector<int>{5}));  // the latest occurrence wins
  EXPECT_EQ(draft({7, 2, 3, 4, 8, 2, 3}, 1), (std::vector<int>{4}));              // 2 tokens in common are enough
  EXPECT_EQ(draft({1, 2, 3, 4, 9, 2, 3, 5, 1, 2, 3}, 1), (std::vector<int>{4}));  // but 3 are better
}

TEST(LookupDraft, StopsAtTheEnd) {
  EXPECT_EQ(draft({1, 2, 3, 1, 2, 3}, 8), (std::vector<int>{1, 2, 3}));
  EXPECT_EQ(draft({5, 5, 5, 5}, 8), (std::vector<int>{5}));  // an occurrence may overlap the last tokens
}

}  // namespace
}  // namespace pllm
