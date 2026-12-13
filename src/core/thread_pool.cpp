#include "core/thread_pool.h"

#include <algorithm>
#include <cstdint>
#if defined(__APPLE__)
#include <sys/sysctl.h>
#endif

namespace pllm {

ThreadPool::ThreadPool(int threads) {
  for (int i = 1; i < threads; ++i) workers_.emplace_back([this] { worker_loop(); });
}

ThreadPool::~ThreadPool() {
  stop_.store(true);
  epoch_.fetch_add(1, std::memory_order_release);
  epoch_.notify_all();
  for (auto& t : workers_) t.join();
}

int ThreadPool::default_threads() {
#if defined(__APPLE__)
  // Apple silicon: perflevel0 = performance cores. Using efficiency cores too tends to hurt
  // memory-bound decode slightly.
  int n = 0;
  size_t len = sizeof(n);
  if (sysctlbyname("hw.perflevel0.physicalcpu", &n, &len, nullptr, 0) == 0 && n > 0) return n;
#endif
  return int(std::max(1u, std::thread::hardware_concurrency()));
}

void ThreadPool::do_chunks() {
  for (;;) {
    size_t b = next_.fetch_add(grain_, std::memory_order_relaxed);
    if (b >= n_) return;
    tramp_(ctx_, b, std::min(b + grain_, n_));
  }
}

void ThreadPool::run(size_t n, size_t grain, Trampoline tramp, void* ctx) {
  tramp_ = tramp;
  ctx_ = ctx;
  n_ = n;
  grain_ = grain;
  next_.store(0, std::memory_order_relaxed);
  active_.store(int(workers_.size()), std::memory_order_relaxed);
  // Release: the job fields above become visible to any worker that acquires the new epoch.
  epoch_.fetch_add(1, std::memory_order_release);
  epoch_.notify_all();
  do_chunks();
  // Wait for workers to leave this job (they may still be finishing their last chunk).
  while (active_.load(std::memory_order_acquire) != 0) {
  }
}

void ThreadPool::worker_loop() {
  uint32_t seen = 0;
  for (;;) {
    // Spin for a while (cheap wake-up between back-to-back ops), then sleep.
    uint32_t e;
    int spins = 0;
    while ((e = epoch_.load(std::memory_order_acquire)) == seen) {
      if (++spins < 20000) continue;
      epoch_.wait(seen, std::memory_order_acquire);
    }
    seen = e;
    if (stop_.load()) return;
    do_chunks();
    active_.fetch_sub(1, std::memory_order_release);
  }
}

}  // namespace pllm
