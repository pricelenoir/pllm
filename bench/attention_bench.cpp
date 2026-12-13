// Decode attention at Qwen3-0.6B's shapes (16 query heads, 8 KV heads, head_dim 128), one token against `ctx`
// cached positions, fp32 vs bf16 K/V. Reports one decode step's attention (all 28 layers) and the K/V bandwidth it
// reaches. Each layer has its own pool, as in the engine, so K/V comes from DRAM, not a cache warmed by the last call.
// Build: part of every CPU preset (target `attention_bench`). Run: ./build/cpu/attention_bench [threads=6] [ctx=1700]
#include <algorithm>
#include <bit>
#include <cstdint>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <random>
#include <vector>

#include "core/bf16.h"
#include "kernels/cpu/kernels.h"

using namespace pllm;

int main(int argc, char** argv) {
  ThreadPool pool(argc > 1 ? std::atoi(argv[1]) : 6);
  const int ctx = argc > 2 ? std::max(1, std::atoi(argv[2])) : 1700;
  constexpr int layers = 28, hq = 16, hkv = 8, d = 128, P = 16, kv_dim = hkv * d, stride = (hq + 2 * hkv) * d;
  const int pages_n = (ctx + P - 1) / P;
  const size_t pool_n = size_t(pages_n) * P * kv_dim;

  std::mt19937 rng(1);
  std::normal_distribution<float> nd(0.f, 1.f);
  std::vector<float> qkv(stride);
  for (auto& x : qkv) x = nd(rng);
  std::vector<int> pages(static_cast<size_t>(pages_n));
  std::iota(pages.begin(), pages.end(), 0);  // one request: pages 0, 1, 2, ... as the free list hands them out
  const int pos = ctx - 1, off = 0;
  const KvLayout kv{&pos, nullptr, &off, pages.data(), P, ctx, pages_n * P};
  std::vector<float> out(size_t(hq) * d), scratch(size_t(hq) * size_t(ctx));

  std::vector<std::vector<float>> k32(layers), v32(layers);
  std::vector<std::vector<uint16_t>> k16(layers), v16(layers);
  for (int l = 0; l < layers; ++l) {
    k32[size_t(l)].resize(pool_n), v32[size_t(l)].resize(pool_n), k16[size_t(l)].resize(pool_n), v16[size_t(l)].resize(pool_n);
    for (size_t i = 0; i < pool_n; ++i) {
      k32[size_t(l)][i] = nd(rng), v32[size_t(l)][i] = nd(rng);
      k16[size_t(l)][i] = f32_to_bf16(k32[size_t(l)][i]), v16[size_t(l)][i] = f32_to_bf16(v32[size_t(l)][i]);
    }
  }

  auto bench = [&](const char* name, double bytes_per_value, auto&& one_layer) {
    double best = 1e30;
    for (int rep = 0; rep < 20; ++rep) {
      auto t0 = std::chrono::steady_clock::now();
      for (int l = 0; l < layers; ++l) one_layer(l);
      best = std::min(best, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
    }
    const double bytes = double(layers) * 2 * ctx * kv_dim * bytes_per_value;
    uint64_t h = 1469598103934665603u;  // FNV-1a of the last layer's output bits: a kernel change that keeps the
    for (float x : out) h = (h ^ std::bit_cast<uint32_t>(x)) * 1099511628211u;  // summation order keeps this
    std::printf("  %-5s %7.2f ms per step  %6.1f GB/s  (%3.0f%% of 117)  bits %016llx\n", name, best, bytes / best / 1e6,
                100 * bytes / best / 1e6 / 117, (unsigned long long)h);
  };
  std::printf("decode attention: ctx %d, %d layers, %d threads; K/V read once per step\n", ctx, layers, pool.threads());
  bench("fp32", 4, [&](int l) {
    cpu::attention(out.data(), qkv.data(), stride, k32[size_t(l)].data(), v32[size_t(l)].data(), 1, kv, hq, hkv, d,
                   scratch.data(), pool);
  });
  bench("bf16", 2, [&](int l) {
    cpu::attention(out.data(), qkv.data(), stride, k16[size_t(l)].data(), v16[size_t(l)].data(), 1, kv, hq, hkv, d,
                   scratch.data(), pool);
  });
}
