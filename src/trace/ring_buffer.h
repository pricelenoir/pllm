// Lock-free single-producer / single-consumer ring buffer.
//
// Exactly one thread calls try_push and exactly one (other) thread calls try_pop. `head_` is written
// only by the producer and `tail_` only by the consumer, so no compare-and-swap is needed:
//   producer: write slot[head % N], then head.store(release), which publishes the slot contents
//   consumer: head.load(acquire) to see the slot contents; read it; then tail.store(release)
// Indices grow forever (uint64 won't wrap) and are reduced mod N when indexing; N is a power of two.
// try_push on a full ring returns false immediately: the producer never blocks.
#pragma once
#include <atomic>
#include <cstddef>
#include <cstdint>

namespace pllm::trace {

template <class T, size_t N>
class SpscRing {
  static_assert(N > 0 && (N & (N - 1)) == 0, "capacity must be a power of two");

 public:
  bool try_push(const T& item) {
    uint64_t h = head_.load(std::memory_order_relaxed);   // only we write head
    if (h - cached_tail_ == N) {                          // looks full: refresh our view of tail
      cached_tail_ = tail_.load(std::memory_order_acquire);
      if (h - cached_tail_ == N) return false;
    }
    slots_[h & (N - 1)] = item;
    head_.store(h + 1, std::memory_order_release);
    return true;
  }

  bool try_pop(T& item) {
    uint64_t t = tail_.load(std::memory_order_relaxed);   // only we write tail
    if (t == head_.load(std::memory_order_acquire)) return false;  // empty
    item = slots_[t & (N - 1)];
    tail_.store(t + 1, std::memory_order_release);
    return true;
  }


 private:
  // head_ and tail_ live on separate cache lines so the two threads don't false-share.
  alignas(64) std::atomic<uint64_t> head_{0};
  uint64_t cached_tail_ = 0;  // producer-private copy of tail_, avoids touching its line every push
  alignas(64) std::atomic<uint64_t> tail_{0};
  alignas(64) T slots_[N];
};

}  // namespace pllm::trace
