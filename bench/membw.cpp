// Practical memory-bandwidth ceiling for the CPU: read a large fp32 array with N threads.
// Build/run: c++ -O3 -std=c++20 -Isrc bench/membw.cpp src/core/thread_pool.cpp -o build/membw && build/membw
#include <chrono>
#include <cstdio>
#include <vector>

#include "core/thread_pool.h"

int main() {
  const size_t n = size_t(1) << 28;  // 256M floats = 1 GiB (far larger than any cache)
  std::vector<float> a(n, 1.0f);
  for (int threads : {1, 2, 4, 6, 8}) {
    pllm::ThreadPool pool(threads);
    double best = 0;
    for (int rep = 0; rep < 5; ++rep) {
      std::vector<double> partial(n / (1 << 16) + 1);
      auto t0 = std::chrono::steady_clock::now();
      pool.parallel_for(n / (1 << 16), 16, [&](size_t b, size_t e) {
        for (size_t c = b; c < e; ++c) {
          const float* p = a.data() + c * (1 << 16);
          float acc[16] = {};
          for (size_t i = 0; i < (1 << 16); i += 16)
            for (int j = 0; j < 16; ++j) acc[j] += p[i + size_t(j)];
          float s = 0;
          for (float v : acc) s += v;
          partial[c] = s;
        }
      });
      double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
      double sum = 0;
      for (double v : partial) sum += v;
      if (sum != double(n)) std::printf("checksum mismatch\n");
      best = std::max(best, double(n) * 4 / sec / 1e9);
    }
    std::printf("threads=%d read_bw=%.1f GB/s\n", threads, best);
  }
}
