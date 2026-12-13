// KV cache. Attention for a new token needs the keys and values of all previous tokens of its sequence; caching them
// means each decode step only computes K/V for the one new token (O(1) projections instead of O(len)).
//
// The cache is paged: one pool of fixed-size pages shared by every sequence, like OS virtual memory. A Sequence owns
// a page table; its position j lives at row j % page_size of page pages[j / page_size]. Memory used is proportional
// to the tokens stored, and a finished sequence's pages are reusable at once.
//
// Prefix cache: the K/V of a token depends only on that token and the ones before it, so a full page is a pure function
// of (everything before it, its 16 tokens). Full pages are registered in an index keyed by (parent page, tokens), a
// radix tree whose edges are 16-token blocks, and stay there after their sequence finishes. A new sequence starting
// with the same tokens maps those pages into its page table. They are reference-counted and read-only: a sequence only
// ever writes positions >= its len, which lie past them.
#pragma once
#include <algorithm>
#include <cstdint>
#include <unordered_map>
#include <vector>

#include "core/weights.h"

namespace pllm {

struct Sequence {
  std::vector<int> pages;   // page table: physical page ids, in logical order
  int len = 0;              // tokens already in the cache (= position of the next token)
  int committed = 0;        // leading pages that are in the prefix index (matched or registered by commit)
  bool can_commit = true;   // false once a page couldn't be registered: later pages stay private
};

template <class B>
struct KvCache {
  static constexpr int kNotCached = -2;  // parent[p] of a page that is not in the index (-1 = a prompt's first page)

  int page_size = 16, num_pages = 0, layers = 0, kv_dim = 0;
  KvFormat format = KvFormat::kFp32;  // only the pools of this format are allocated
  // [layers][kv_heads][num_pages * page_size][head_dim]: head-major inside a layer; kv_dim = kv_heads * head_dim
  typename B::template Buffer<float> k, v;
  typename B::template Buffer<uint16_t> k16, v16;  // the same, bf16 bits

  KvCache(B& be, int layers_, int kv_dim_, int tokens, int page_size_ = 16, KvFormat format_ = KvFormat::kFp32)
      : page_size(page_size_), num_pages((tokens + page_size_ - 1) / page_size_), layers(layers_), kv_dim(kv_dim_),
        format(format_), ref_(size_t(num_pages), 0), parent_(size_t(num_pages), kNotCached),
        children_(size_t(num_pages), 0), last_use_(size_t(num_pages), 0), tokens_(size_t(num_pages) * size_t(page_size)) {
    size_t n = size_t(layers) * rows_per_layer() * size_t(kv_dim);
    if (format == KvFormat::kBf16) {
      k16 = be.template zeros<uint16_t>(n);
      v16 = be.template zeros<uint16_t>(n);
    } else {
      k = be.template zeros<float>(n);
      v = be.template zeros<float>(n);
    }
    for (int p = num_pages - 1; p >= 0; --p) free_.push_back(p);  // pops 0, 1, 2, ... first
  }
  size_t rows_per_layer() const { return size_t(num_pages) * size_t(page_size); }
  size_t layer_offset(int l) const { return size_t(l) * rows_per_layer() * size_t(kv_dim); }
  float* k_layer(int l) { return k.data() + layer_offset(l); }
  float* v_layer(int l) { return v.data() + layer_offset(l); }
  uint16_t* k16_layer(int l) { return k16.data() + layer_offset(l); }
  uint16_t* v16_layer(int l) { return v16.data() + layer_offset(l); }
  int capacity_tokens() const { return num_pages * page_size; }
  // Pages a reserve() can still hand out: never-used/freed ones plus cached pages nobody is using (evictable).
  int free_pages() const { return int(free_.size()) + idle_; }
  int idle_cached_pages() const { return idle_; }
  int refs(int page) const { return ref_[size_t(page)]; }
  bool cached(int page) const { return parent_[size_t(page)] != kNotCached; }

  // Maps the longest cached prefix of tokens[0..n) into the empty sequence s, whole pages only, leaving at least
  // one token to compute (its logits are needed). Returns the number of tokens matched (s.len).
  int match(Sequence& s, const int* tokens, int n) {
    int parent = -1;
    for (int i = 0; (i + 1) * page_size <= n - 1; ++i) {
      const int* t = tokens + size_t(i) * size_t(page_size);
      auto it = index_.find(key(parent, t));
      if (it == index_.end() || !same(it->second, parent, t)) break;
      const int p = it->second;
      if (ref_[size_t(p)]++ == 0) --idle_;
      s.pages.push_back(p);
      parent = p;
    }
    s.committed = int(s.pages.size());
    s.len = s.committed * page_size;
    return s.len;
  }

  // Grows s's page table to hold `len` tokens, evicting idle cached pages if the free list runs dry.
  // Returns false, changing nothing, if there aren't enough pages.
  bool can_reserve(const Sequence& s, int len) const {
    const size_t need = (size_t(len) + size_t(page_size) - 1) / size_t(page_size);
    return need <= s.pages.size() + size_t(free_pages());
  }
  bool reserve(Sequence& s, int len) {
    if (!can_reserve(s, len)) return false;
    const size_t need = (size_t(len) + size_t(page_size) - 1) / size_t(page_size);
    while (s.pages.size() < need) {
      int p;
      if (!free_.empty()) {
        p = free_.back();
        free_.pop_back();
      } else {
        p = evict();
      }
      ref_[size_t(p)] = 1;
      s.pages.push_back(p);
    }
    return true;
  }

  // Registers s's pages that have become full since the last call (tokens = the sequence's tokens from 0).
  // Returns how many pages were registered.
  int commit(Sequence& s, const int* tokens) {
    int added = 0;
    for (int i = s.committed; s.can_commit && (i + 1) * page_size <= s.len; ++i) {
      const int p = s.pages[size_t(i)], parent = i == 0 ? -1 : s.pages[size_t(i) - 1];
      const int* t = tokens + size_t(i) * size_t(page_size);
      if (!index_.try_emplace(key(parent, t), p).second) {  // equal content already cached (or a hash collision)
        s.can_commit = false;
        break;
      }
      parent_[size_t(p)] = parent;
      if (parent >= 0) ++children_[size_t(parent)];
      std::copy_n(t, page_size, tokens_.begin() + std::ptrdiff_t(p) * page_size);
      s.committed = i + 1;
      ++added;
    }
    return added;
  }

  // Drops s's references and empties it. Pages nobody uses any more go back to the free list, unless they are
  // cached: those stay matchable until evicted. Deepest page first, so a prefix's root is evicted last.
  void release(Sequence& s) {
    for (auto it = s.pages.rbegin(); it != s.pages.rend(); ++it) {
      const auto p = size_t(*it);
      if (--ref_[p] > 0) continue;
      if (parent_[p] == kNotCached) free_.push_back(int(p));
      else {
        ++idle_;
        last_use_[p] = ++tick_;
      }
    }
    s = Sequence{};
  }

 private:
  static uint64_t mix(uint64_t h) {  // splitmix64 finalizer
    h ^= h >> 30; h *= 0xbf58476d1ce4e5b9ULL;
    h ^= h >> 27; h *= 0x94d049bb133111ebULL;
    return h ^ (h >> 31);
  }
  uint64_t key(int parent, const int* t) const {
    uint64_t h = mix(uint64_t(int64_t(parent)) + 0x9e3779b97f4a7c15ULL);
    for (int i = 0; i < page_size; ++i) h = mix(h ^ uint32_t(t[i]));
    return h;
  }
  // Exact check behind every index hit: a hash collision is a miss, never someone else's K/V.
  bool same(int p, int parent, const int* t) const {
    return parent_[size_t(p)] == parent &&
           std::equal(t, t + page_size, tokens_.begin() + std::ptrdiff_t(p) * page_size);
  }
  // Least recently used idle cached page with no cached children. Leaves only: a child's key names its parent's
  // page id, so evicting a parent first could let a recycled id resurrect the stale child. Precondition: idle_ > 0
  // (some leaf then always exists: ref[parent] >= ref[child], so an idle page's descendants are all idle).
  int evict() {
    int best = -1;
    for (int p = 0; p < num_pages; ++p)
      if (ref_[size_t(p)] == 0 && parent_[size_t(p)] != kNotCached && children_[size_t(p)] == 0 &&
          (best < 0 || last_use_[size_t(p)] < last_use_[size_t(best)]))
        best = p;
    const auto b = size_t(best);
    index_.erase(key(parent_[b], tokens_.data() + b * size_t(page_size)));
    if (parent_[b] >= 0) --children_[size_t(parent_[b])];
    parent_[b] = kNotCached;
    --idle_;
    return best;
  }

  std::vector<int> free_;  // unused, uncached page ids, used as a LIFO stack (recently freed = cache-warm)
  std::vector<int> ref_, parent_, children_;
  std::vector<uint64_t> last_use_;
  std::vector<int> tokens_;  // [num_pages * page_size] token ids of cached pages
  std::unordered_map<uint64_t, int> index_;
  int idle_ = 0;
  uint64_t tick_ = 0;
};

}  // namespace pllm
