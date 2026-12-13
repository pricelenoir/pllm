// Fixed-size thread pool with a blocking parallel_for.
//
// How it works:
//  - A "job" is (fn, n, grain). parallel_for publishes it and bumps `epoch_`.
//  - Workers wait for `epoch_` to change: first by spinning (wake-up in ~1 µs while the engine is
//    issuing ops back to back), then by sleeping in std::atomic::wait (no CPU burned when idle).
//  - Everyone, including the calling thread, claims chunks of `grain` indices from an atomic
//    counter until none are left (dynamic scheduling: fast cores take more chunks).
//  - The caller waits until every worker has checked out of this epoch, so `fn` can safely refer
//    to stack variables of the caller.
#pragma once
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <thread>
#include <vector>

namespace pllm {

class ThreadPool {
 public:
  // `threads` counts the calling thread too, so ThreadPool(1) runs everything inline.
  explicit ThreadPool(int threads);
  ~ThreadPool();
  ThreadPool(const ThreadPool&) = delete;
  ThreadPool& operator=(const ThreadPool&) = delete;

  int threads() const { return int(workers_.size()) + 1; }

  // Calls fn(begin, end) on disjoint chunks covering [0, n). Blocks until all chunks are done.
  // Not re-entrant: fn must not call parallel_for.
  template <class Fn>
  void parallel_for(size_t n, size_t grain, Fn&& fn) {
    if (n == 0) return;
    if (grain == 0) grain = 1;
    if (workers_.empty() || n <= grain) { fn(size_t(0), n); return; }
    run(n, grain, [](void* ctx, size_t b, size_t e) { (*static_cast<Fn*>(ctx))(b, e); }, &fn);
  }

  // The number of performance cores on this machine (falls back to hardware_concurrency).
  static int default_threads();

 private:
  using Trampoline = void (*)(void*, size_t, size_t);
  void run(size_t n, size_t grain, Trampoline tramp, void* ctx);
  void worker_loop();
  void do_chunks();

  std::vector<std::thread> workers_;
  // Current job (written by the caller before bumping epoch_, read by workers after seeing it).
  Trampoline tramp_ = nullptr;
  void* ctx_ = nullptr;
  size_t n_ = 0, grain_ = 1;
  alignas(64) std::atomic<size_t> next_{0};       // next unclaimed index
  alignas(64) std::atomic<uint32_t> epoch_{0};    // bumped once per job
  alignas(64) std::atomic<int> active_{0};        // workers still inside the current job
  std::atomic<bool> stop_{false};
};

}  // namespace pllm
