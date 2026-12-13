// Paged KV cache bookkeeping: page accounting, failure atomicity, LIFO reuse.
// Prefix cache: matching, refcounts, LRU leaf eviction, duplicate handling.
#include <gtest/gtest.h>

#include <numeric>

#include "kernels/cpu/backend.h"
#include "model/kv_cache.h"

namespace pllm {
namespace {

struct KvCacheTest : ::testing::Test {
  ThreadPool pool{1};
  CpuBackend be{pool};
  KvCache<CpuBackend> kv{be, /*layers=*/2, /*kv_dim=*/8, /*tokens=*/100, /*page_size=*/16};  // 7 pages
};

TEST_F(KvCacheTest, SizesAndLayerOffsets) {
  EXPECT_EQ(kv.num_pages, 7);  // ceil(100 / 16)
  EXPECT_EQ(kv.capacity_tokens(), 112);
  EXPECT_EQ(kv.free_pages(), 7);
  EXPECT_EQ(kv.k.size(), size_t(2 * 7 * 16 * 8));
  EXPECT_EQ(kv.k_layer(1) - kv.k_layer(0), 7 * 16 * 8);
}

TEST_F(KvCacheTest, ReserveGrowsByWholePages) {
  Sequence s;
  ASSERT_TRUE(kv.reserve(s, 1));
  EXPECT_EQ(s.pages, (std::vector<int>{0}));
  ASSERT_TRUE(kv.reserve(s, 16));  // still fits in page 0
  EXPECT_EQ(s.pages.size(), 1u);
  ASSERT_TRUE(kv.reserve(s, 17));
  EXPECT_EQ(s.pages, (std::vector<int>{0, 1}));
  EXPECT_EQ(kv.free_pages(), 5);
  EXPECT_EQ(kv_row(s.pages.data(), 0, 17, 16), 1 * 16 + 1);  // position 17 = row 1 of page 1
}

TEST_F(KvCacheTest, FailedReserveChangesNothing) {
  Sequence a, b;
  ASSERT_TRUE(kv.reserve(a, 5 * 16));
  EXPECT_FALSE(kv.reserve(b, 3 * 16));  // needs 3, only 2 free
  EXPECT_TRUE(b.pages.empty());
  EXPECT_EQ(kv.free_pages(), 2);
  EXPECT_TRUE(kv.reserve(b, 2 * 16));
  EXPECT_EQ(kv.free_pages(), 0);
}

TEST_F(KvCacheTest, ReleaseReturnsPagesAndReusesLifo) {
  Sequence a, b;
  ASSERT_TRUE(kv.reserve(a, 3 * 16));  // pages 0, 1, 2
  a.len = 40;
  kv.release(a);
  EXPECT_TRUE(a.pages.empty());
  EXPECT_EQ(a.len, 0);
  EXPECT_EQ(kv.free_pages(), 7);
  ASSERT_TRUE(kv.reserve(b, 3 * 16));
  EXPECT_EQ(b.pages, (std::vector<int>{0, 1, 2}));  // the just-freed pages come back first, in order
}


// ---- Prefix cache ----

std::vector<int> iota(int n, int start = 0) {
  std::vector<int> v(static_cast<size_t>(n));
  std::iota(v.begin(), v.end(), start);
  return v;
}

// Runs a sequence over `toks` the way the engine does (reserve, "forward", commit) and returns it, still holding
// its pages.
Sequence fill(KvCache<CpuBackend>& kv, const std::vector<int>& toks) {
  Sequence s;
  kv.match(s, toks.data(), int(toks.size()));
  EXPECT_TRUE(kv.reserve(s, int(toks.size())));
  s.len = int(toks.size());
  kv.commit(s, toks.data());
  return s;
}

TEST_F(KvCacheTest, CommitRegistersOnlyFullPages) {
  auto t = iota(40);  // 2 full pages + 8 tokens
  Sequence a = fill(kv, t);
  EXPECT_EQ(a.committed, 2);
  EXPECT_TRUE(kv.cached(a.pages[0]) && kv.cached(a.pages[1]));
  EXPECT_FALSE(kv.cached(a.pages[2]));
}

TEST_F(KvCacheTest, MatchSharesFullPagesAndLeavesOneTokenToCompute) {
  auto t = iota(40);
  Sequence a = fill(kv, t);
  Sequence b;
  EXPECT_EQ(kv.match(b, t.data(), 40), 32);  // 2 whole pages; the partial third is never shared
  EXPECT_EQ(b.pages, (std::vector<int>{a.pages[0], a.pages[1]}));
  EXPECT_EQ(kv.refs(a.pages[0]), 2);
  Sequence c;
  EXPECT_EQ(kv.match(c, t.data(), 32), 16);  // exactly 2 pages long: the last page is recomputed for its logits
  auto other = iota(40, 1000);
  Sequence d;
  EXPECT_EQ(kv.match(d, other.data(), 40), 0);
  auto diverge = t;
  diverge[20] = -5;  // same first page, different second
  Sequence e;
  EXPECT_EQ(kv.match(e, diverge.data(), 40), 16);
}

TEST_F(KvCacheTest, ReleasedCachedPagesStayMatchableAndAllocatable) {
  auto t = iota(40);
  Sequence a = fill(kv, t);
  kv.release(a);
  EXPECT_EQ(kv.free_pages(), 7);         // everything allocatable again ...
  EXPECT_EQ(kv.idle_cached_pages(), 2);  // ... but 2 pages still hold a reusable prefix
  Sequence b;
  EXPECT_EQ(kv.match(b, t.data(), 40), 32);
  EXPECT_EQ(kv.idle_cached_pages(), 0);
  EXPECT_EQ(kv.free_pages(), 5);
}

TEST_F(KvCacheTest, EvictionIsLruLeavesFirstAndNeverTouchesPagesInUse) {
  auto t = iota(48);  // 3 full pages; match leaves the last one to compute
  Sequence a = fill(kv, t);
  const auto pa = a.pages;
  kv.release(a);  // 3 idle cached pages, 4 free
  Sequence big;
  ASSERT_TRUE(kv.reserve(big, 5 * 16));  // 4 free + 1 eviction: must take the deepest page (a leaf)
  EXPECT_FALSE(kv.cached(pa[2]));
  EXPECT_TRUE(kv.cached(pa[0]) && kv.cached(pa[1]));
  Sequence b;
  EXPECT_EQ(kv.match(b, t.data(), 48), 32);  // the surviving 2-page prefix still matches
  EXPECT_FALSE(kv.reserve(big, 7 * 16));      // b's pages are in use: not evictable
  kv.release(b);
  EXPECT_TRUE(kv.reserve(big, 7 * 16));
  EXPECT_EQ(kv.idle_cached_pages(), 0);
}

// Page ids get recycled. After the whole chain is evicted and its pages reused for other content, the old
// prefix must not match anything.
TEST_F(KvCacheTest, RecycledPagesNeverMatchStaleContent) {
  auto t = iota(48);
  Sequence a = fill(kv, t);
  kv.release(a);
  Sequence filler = fill(kv, iota(7 * 16, 5000));  // takes all 7 pages: evicts the old chain
  EXPECT_EQ(kv.idle_cached_pages(), 0);
  kv.release(filler);
  Sequence b;
  EXPECT_EQ(kv.match(b, t.data(), 48), 0);
}

// Two sequences with the same prompt computed side by side: the second can't register its (equal) pages, so it
// stops registering for good, and its pages are freed, not cached, when it ends.
TEST_F(KvCacheTest, DuplicateContentStopsTheChain) {
  auto t = iota(40);
  Sequence a, b;
  ASSERT_TRUE(kv.reserve(a, 40) && kv.reserve(b, 40));
  a.len = b.len = 40;
  EXPECT_EQ(kv.commit(a, t.data()), 2);
  EXPECT_EQ(kv.commit(b, t.data()), 0);
  EXPECT_FALSE(b.can_commit);
  kv.release(b);
  EXPECT_EQ(kv.idle_cached_pages(), 0);
  kv.release(a);
  EXPECT_EQ(kv.idle_cached_pages(), 2);
  EXPECT_EQ(kv.free_pages(), 7);
}

}  // namespace
}  // namespace pllm
