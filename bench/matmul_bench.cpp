// Matmuls at Qwen3-0.6B's shapes: bf16 vs int8 vs int4, best of 30 calls.
// Build: part of every CPU preset (target `matmul_bench`). Run: ./build/cpu/matmul_bench [threads=6] [n=1]
//   n = 1: decode, reported as effective GB/s (memory-bound).
//   n > 1: a batch of n tokens (prefill chunk / batched decode), reported as G multiply-adds/s (compute-bound).
//
// int8 runs on two activation sets because its speed depends on the values of x as well as its shape. Groups of 64
// activations holding any |x| > cpu::kOutlier take a second int8 `sdot` pass on the residual. N(0,1) inputs almost
// never contain such groups, so a benchmark or test with random inputs never runs that path, while 1-13% of the groups
// in real Qwen3 activations do. "outliers" plants one |x| = 100 in 15% of the groups, roughly the qkv/lm_head inputs.
// The positions are random; real outliers sit in the same channels for every token.
#include <algorithm>
#include <bit>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

#include "kernels/cpu/kernels.h"

using namespace pllm;

namespace {
template <class F>
double best_us(F f, int reps = 30) {
  double best = 1e30;
  for (int i = 0; i < reps; ++i) {
    auto t0 = std::chrono::steady_clock::now();
    f();
    best = std::min(best, std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count());
  }
  return best;
}
}  // namespace

int main(int argc, char** argv) {
  ThreadPool pool(argc > 1 ? std::atoi(argv[1]) : 6);
  const int n = argc > 2 ? std::max(1, std::atoi(argv[2])) : 1;
  const char* unit = n == 1 ? "GB/s" : "GMAC/s";
  std::mt19937 rng(1);
  std::normal_distribution<float> normal(0.0f, 1.0f);
  struct Shape { const char* name; int k, rows; };
  const Shape shapes[] = {{"qkv", 1024, 4096}, {"o_proj", 2048, 1024}, {"gate_up", 1024, 6144},
                          {"down", 3072, 1024}, {"lm_head", 1024, 151936}};
  std::printf("n = %d tokens, %d threads, %s\n", n, pool.threads(), unit);
  std::printf("%-8s %6s %7s | %-20s | %-20s | %-20s | %-20s\n", "matmul", "k", "rows", "bf16", "int8, N(0,1) x",
              "int8, 15% outliers", "int4, N(0,1) x");
  for (const Shape& s : shapes) {
    if (n > 1 && s.rows > 100000) continue;  // batches only need the lm_head for their last tokens
    const size_t nw = size_t(s.k) * size_t(s.rows);
    std::vector<uint16_t> w(nw);
    for (auto& v : w) v = uint16_t(std::bit_cast<uint32_t>(normal(rng) * 0.05f) >> 16);
    std::vector<uint16_t> wi(size_t((s.rows + 31) / 32 * 32) * size_t(s.k));
    cpu::interleave_bf16(w.data(), s.rows, s.k, wi.data());
    std::vector<int8_t> q(nw);
    std::vector<float> scale(nw / kQuantGroup);
    cpu::quantize_int8(w.data(), s.rows, s.k, q.data(), scale.data());
    {  // the CPU kernel's layout
      std::vector<int8_t> qi(q.size());
      std::vector<float> si(scale.size());
      cpu::interleave_int8(q.data(), scale.data(), s.rows, s.k, qi.data(), si.data());
      q = std::move(qi);
      scale = std::move(si);
    }
    std::vector<uint8_t> q4(nw / 2);
    std::vector<float> scale4(nw / kQuant4Group);
    cpu::quantize_int4(w.data(), s.rows, s.k, q4.data(), scale4.data());
    {  // the CPU kernel's layout
      std::vector<uint8_t> qi(q4.size());
      std::vector<float> si(scale4.size());
      cpu::interleave_int4(q4.data(), scale4.data(), s.rows, s.k, qi.data(), si.data());
      q4 = std::move(qi);
      scale4 = std::move(si);
    }

    std::vector<float> x(size_t(n) * size_t(s.k)), x_out, y(size_t(n) * size_t(s.rows));
    for (auto& v : x) v = normal(rng);
    x_out = x;
    for (int g = 0; g < n * s.k / kQuantGroup; ++g)
      if (rng() % 100 < 15) x_out[size_t(g * kQuantGroup + 7)] = 100.0f;

    const double b = best_us([&] { cpu::matmul(y.data(), x.data(), wi.data(), n, s.k, s.rows, pool); });
    const double i8 = best_us([&] { cpu::matmul(y.data(), x.data(), q.data(), scale.data(), n, s.k, s.rows, pool); });
    const double i8o = best_us([&] { cpu::matmul(y.data(), x_out.data(), q.data(), scale.data(), n, s.k, s.rows, pool); });
    const double i4 = best_us([&] { cpu::matmul(y.data(), x.data(), q4.data(), scale4.data(), n, s.k, s.rows, pool); });
    // n = 1: bytes moved per us / 1e3 = GB/s. n > 1: multiply-adds per us / 1e3 = G/s.
    const double per16 = n == 1 ? double(nw) * 2 : double(nw) * n;
    const double per8 = n == 1 ? double(nw) * bytes_per_weight(WeightFormat::kInt8) : double(nw) * n;
    const double per4 = n == 1 ? double(nw) * bytes_per_weight(WeightFormat::kInt4) : double(nw) * n;
    std::printf("%-8s %6d %7d | %8.1f us %6.1f | %8.1f us %6.1f | %8.1f us %6.1f | %8.1f us %6.1f\n", s.name, s.k,
                s.rows, b, per16 / b / 1e3, i8, per8 / i8 / 1e3, i8o, per8 / i8o / 1e3, i4, per4 / i4 / 1e3);
  }
  std::printf("(practical CPU bandwidth on an M1 Pro: ~117 GB/s, bench/membw.cpp. Small matrices can exceed it: part of\n"
              " them stays in the on-chip caches between the 30 timed calls. lm_head, 165-311 MB, cannot.)\n");
  if (n > 1) return 0;

  // Decode's fixed costs per matmul call. The table above repeats one matrix 30 times, so small matrices
  // partly stay in the 12 MB L2 and look faster than they are in the model, where every matmul's weights come from
  // DRAM. "cold" cycles through enough copies (> 64 MB) that each call streams from DRAM, as in a decode step.
  std::printf("\ndecode fixed costs (n = 1), median of 200 calls:\n");
  auto median_us = [](auto f, int reps = 200) {
    std::vector<double> t;
    for (int i = 0; i < reps; ++i) {
      auto t0 = std::chrono::steady_clock::now();
      f(i);
      t.push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count());
    }
    std::nth_element(t.begin(), t.begin() + reps / 2, t.end());
    return t[size_t(reps / 2)];
  };
  for (int k : {1024, 2048, 3072}) {
    const size_t kk = static_cast<size_t>(k);
    std::vector<float> x(kk), s(kk / kQuantGroup), s2(s.size());
    std::vector<int8_t> q(kk), q2(kk);
    for (auto& v : x) v = normal(rng);
    x[3] = 100.0f;  // one outlier group (residual pass)
    std::printf("  quantize_rows k=%-5d %6.2f us\n", k,
                median_us([&](int) { cpu::quantize_rows(x.data(), 1, k, q.data(), s.data(), q2.data(), s2.data()); }));
  }
  std::printf("  empty parallel_for    %6.2f us  (fork/join with spinning workers)\n",
              median_us([&](int) { pool.parallel_for(4096, 64, [](size_t, size_t) {}); }));
  for (const Shape& s : shapes) {
    if (s.rows > 100000) continue;
    const size_t nw = size_t(s.k) * size_t(s.rows);
    const int copies = int(std::max<size_t>(2, (size_t(64) << 20) / (nw / 2 + nw / 8)));
    std::vector<std::vector<uint8_t>> q4(size_t(copies), std::vector<uint8_t>(nw / 2, 0x35));
    std::vector<std::vector<float>> sc(size_t(copies), std::vector<float>(nw / kQuant4Group, 0.01f));
    std::vector<float> x(size_t(s.k)), y(size_t(s.rows));
    for (auto& v : x) v = normal(rng);
    const double cold = median_us([&](int i) {
      cpu::matmul(y.data(), x.data(), q4[size_t(i % copies)].data(), sc[size_t(i % copies)].data(), 1, s.k, s.rows, pool);
    });
    const double bytes = double(nw) * bytes_per_weight(WeightFormat::kInt4);
    std::printf("  int4 %-8s cold     %6.1f us = %5.1f GB/s  (at 117 GB/s: %5.1f us)\n", s.name, cold, bytes / cold / 1e3,
                bytes / 117e3);
  }
}
