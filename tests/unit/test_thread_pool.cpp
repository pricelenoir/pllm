#include "core/thread_pool.h"

#include <gtest/gtest.h>

#include <atomic>
#include <chrono>
#include <vector>

namespace pllm {
namespace {

TEST(ThreadPool, CoversEveryIndexExactlyOnce) {
  for (int threads : {1, 2, 4, 8}) {
    ThreadPool pool(threads);
    for (size_t n : {size_t(1), size_t(7), size_t(64), size_t(1000), size_t(4097)}) {
      for (size_t grain : {size_t(1), size_t(3), size_t(16), size_t(5000)}) {
        std::vector<std::atomic<int>> hits(n);
        pool.parallel_for(n, grain, [&](size_t b, size_t e) {
          ASSERT_LE(e, n);
          ASSERT_LT(b, e);
          for (size_t i = b; i < e; ++i) hits[i].fetch_add(1);
        });
        for (size_t i = 0; i < n; ++i) ASSERT_EQ(hits[i].load(), 1) << "threads " << threads << " n " << n << " i " << i;
      }
    }
  }
}

TEST(ThreadPool, ManyBackToBackJobsAndSleepWake) {
  ThreadPool pool(4);
  std::atomic<long> sum{0};
  for (int j = 0; j < 2000; ++j) {
    pool.parallel_for(100, 10, [&](size_t b, size_t e) { sum.fetch_add(long(e - b)); });
    if (j % 500 == 0) std::this_thread::sleep_for(std::chrono::milliseconds(5));  // workers go to sleep
  }
  EXPECT_EQ(sum.load(), 2000L * 100);
}

TEST(ThreadPool, DispatchLatency) {
  ThreadPool pool(ThreadPool::default_threads());
  constexpr int kJobs = 5000;
  auto t0 = std::chrono::steady_clock::now();
  for (int j = 0; j < kJobs; ++j) pool.parallel_for(64, 1, [](size_t, size_t) {});
  double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / kJobs;
  std::printf("  parallel_for dispatch: %.2f us/job with %d threads\n", us, pool.threads());
  // Very loose, to catch only a broken wake-up: emulated x86 takes ~270 us and ThreadSanitizer ~560 us. The target is
  // < 10 us in release.
  EXPECT_LT(us, 2000.0);
}

}  // namespace
}  // namespace pllm
