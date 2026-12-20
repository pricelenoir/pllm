// Each CUDA kernel on its own, at Qwen3-0.6B's shapes: where does a decode step's time go?
// Build: cuda preset only (target `cuda_bench`). Run: build/cuda_bench [spec GB/s of this GPU]   each kernel alone
//                                                    build/cuda_bench steps [model dir]        a real model's steps
//
// A launch is asynchronous: the CPU queues a kernel and moves on. So each kernel is launched many times back to back and
// the CPU waits once at the end; the average is what one kernel costs inside a busy step, launch gap included.
//   matmuls: effective GB/s = weight bytes / time, also as a % of the spec bandwidth (the decode limit).
//   others:  microseconds. Their data is tiny, so this is almost all launch overhead: the cost that fusing removes.
// "per token" adds up one decode step: 28 layers of everything, plus one lm_head, the final norm and the embedding.
#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <random>
#include <string_view>
#include <vector>

#include "core/weights.h"
#include "kernels/cuda/backend.h"
#include "model/qwen3.h"

using namespace pllm;

namespace {
constexpr int H = 1024, d = 128, hq = 16, hkv = 8, I = 3072, kQkv = (hq + 2 * hkv) * d, kLayers = 28, kVocab = 151936;

// Average microseconds of one launch of f, best of 5 rounds.
template <class F>
double us(CudaBackend& be, const DeviceBuffer<float>& any, F f, int reps) {
  float sink;
  double best = 1e30;
  for (int round = 0; round < 6; ++round) {  // round 0 warms up
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < reps; ++i) f();
    be.to_host(&sink, any.data(), 1);  // waits for every launch above
    const double t = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / reps;
    if (round > 0) best = std::min(best, t);
  }
  return best;
}
}  // namespace

// Waits for the GPU around every op, so each op's time is its own. The waits add a few microseconds per op: compare the
// shares, and take the total from the unobserved run.
struct WaitObserver {
  double ms[12] = {};
  template <class Fn>
  void op(Op op, int, Fn&& fn) {
    cuda::wait();
    const auto t0 = std::chrono::steady_clock::now();
    fn();
    cuda::wait();
    ms[int(op)] += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  }
  template <class B>
  void probe(B&, Probe, int, const float*, int, int, int) {}
};

// For each weight format: one decode step of n sequences with 100-200 tokens of context each, and one step that reads the
// second 256 tokens of a prompt.
int steps_main(const char* dir) {
  CudaBackend be;
  for (WeightFormat f : {WeightFormat::kBf16, WeightFormat::kInt8, WeightFormat::kInt4}) {
    auto model = Qwen3<CudaBackend>::load(dir, be, {.weights = f});
    if (!model) return std::printf("%s\n", model.error().c_str()), 1;
    struct Step { int n, tokens; KvFormat kv; };
    for (auto [n, tokens, kv] : {Step{1, 1, KvFormat::kBf16}, {16, 1, KvFormat::kBf16}, {64, 1, KvFormat::kFp32}, {64, 1, KvFormat::kBf16},
                                 {1, 256, KvFormat::kBf16}}) {
      auto cache = model->make_cache(n == 1 ? 1024 : n * 256, 16, kv);
      std::vector<Sequence> seq(static_cast<size_t>(n));
      std::vector<int> tok(256, 1000), top(64);
      NullObserver none;
      std::vector<Chunk> step;
      for (int i = 0; i < n; ++i) {
        model->forward(tok.data(), tokens > 1 ? 256 : 100 + (i * 37) % 100, seq[size_t(i)], cache, nullptr, none);
        step.push_back({&seq[size_t(i)], tok.data(), tokens, true});
      }
      auto run = [&](auto& obs) {
        for (auto& s : seq) cache.reserve(s, s.len + tokens);
        const auto t0 = std::chrono::steady_clock::now();
        model->forward(step.data(), n, cache, nullptr, obs, top.data());
        for (auto& s : seq) s.len -= tokens;  // every run does the same step
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
      };
      double best = 1e30;
      for (int i = 0; i < 20; ++i) best = std::min(best, run(none));
      WaitObserver w;
      for (int i = 0; i < 10; ++i) run(w);
      std::printf("%s, %s K/V, %2d x %3d tokens: step %.2f ms = %.0f tok/s | ms per op, timed alone:", format_name(f).data(),
                  kv == KvFormat::kBf16 ? "bf16" : "fp32", n, tokens, best, n * tokens * 1e3 / best);
      for (int o = 0; o < 12; ++o) std::printf(" %s %.2f", op_name(Op(o)), w.ms[o] / 10);
      std::printf("\n");
    }
  }
  return 0;
}

int main(int argc, char** argv) {
  if (argc > 1 && std::string_view(argv[1]) == "steps") return steps_main(argc > 2 ? argv[2] : "models/Qwen3-0.6B");
  const double spec = argc > 1 ? std::atof(argv[1]) : 0;
  if (cuda::device_count() == 0) return std::puts("no CUDA device"), 1;
  CudaBackend be;
  std::mt19937 rng(1);
  std::normal_distribution<float> normal(0.0f, 1.0f);
  auto randn = [&](size_t n) {
    std::vector<float> v(n);
    for (auto& x : v) x = normal(rng);
    return v;
  };
  constexpr int kMaxN = 64;
  auto x = be.upload(randn(size_t(kMaxN) * I));
  auto y = be.zeros<float>(size_t(16) * kVocab);

  struct Shape { const char* name; int k, rows, per_token; };
  const Shape shapes[] = {{"qkv", H, kQkv, kLayers}, {"o_proj", hq * d, H, kLayers}, {"gate_up", H, 2 * I, kLayers},
                          {"down", I, H, kLayers}, {"lm_head", H, kVocab, 1}};
  std::printf("%-8s %6s %7s %3s | %-26s | %-26s | %-26s\n", "matmul", "k", "rows", "n", "bf16 us, GB/s", "int8 us, GB/s",
              "int4 us, GB/s");
  // Random bytes are valid weights in every format; speed doesn't depend on the values.
  constexpr size_t kBig = size_t(H) * kVocab;
  std::vector<uint16_t> w16(kBig);
  for (auto& v : w16) v = uint16_t(std::bit_cast<uint32_t>(normal(rng) * 0.05f) >> 16);
  std::vector<int8_t> w8(kBig);
  for (auto& v : w8) v = int8_t(rng());
  std::vector<uint8_t> w4(kBig / 2);
  for (auto& v : w4) v = uint8_t(rng());
  const auto dw = be.upload(std::move(w16));
  const auto d8 = be.upload(std::move(w8));
  const auto d4 = be.upload(std::move(w4));
  const auto ds8 = be.upload(std::vector<float>(kBig / kQuantGroup, 0.001f));
  const auto ds4 = be.upload(std::vector<float>(kBig / kQuant4Group, 0.01f));
  double step[3] = {};  // matmul microseconds of one decode step, per format
  for (const Shape& s : shapes) {
    const size_t nw = size_t(s.k) * size_t(s.rows), copies = kBig / nw;
    size_t at = 0;  // each launch takes the next matrix of the big buffer, so none is still in the GPU's L2 cache
    auto view = [&](int f) -> WeightView {
      const size_t o = (at++ % copies) * nw;
      if (f == 0) return {WeightFormat::kBf16, dw.data() + o, nullptr, nullptr};
      if (f == 1) return {WeightFormat::kInt8, nullptr, d8.data() + o, ds8.data() + o / kQuantGroup};
      return {WeightFormat::kInt4, nullptr, nullptr, ds4.data() + o / kQuant4Group, d4.data() + o / 2};
    };
    const double bytes[3] = {2.0 * double(nw), double(nw) * (1 + 4.0 / kQuantGroup), double(nw) * (0.5 + 4.0 / kQuant4Group)};
    for (int n : {1, 16, 64}) {
      if (n > 16 && s.rows == kVocab) continue;  // a step needs few logit rows
      std::printf("%-8s %6d %7d %3d |", s.name, s.k, s.rows, n);
      for (int f = 0; f < 3; ++f) {
        const double t = us(be, y, [&] { be.matmul(y.data(), x.data(), view(f), n, s.k, s.rows); }, s.rows == kVocab ? 20 : 200 / (n > 1 ? 4 : 1));
        if (n == 1) {
          step[f] += t * s.per_token;
          std::printf(" %8.1f %6.0f", t, bytes[f] / t / 1e3);
          if (spec > 0) std::printf(" (%3.0f%%)", 100 * bytes[f] / t / 1e3 / spec);
          else std::printf("       ");
        } else {
          std::printf(" %8.1f %6.0f GMAC/s", t, double(nw) * n / t / 1e3);
        }
        std::printf("  |");
      }
      std::printf("\n");
    }
  }

  // ---- everything else, one token at context L ----
  std::printf("\n%-14s %9s\n", "other, n = 1", "us");
  auto xs = be.upload(randn(size_t(H)));
  auto w = be.upload(randn(size_t(H)));
  auto qkv = be.upload(randn(size_t(kQkv)));
  auto ctx = be.zeros<float>(size_t(hq * d));
  auto act = be.zeros<float>(size_t(I));
  auto inv = be.upload(randn(size_t(d / 2)));
  auto cos = be.zeros<float>(size_t(d / 2)), sin = be.zeros<float>(size_t(d / 2));
  double small = 0;
  auto show = [&](const char* name, double t, double per_token) {
    std::printf("%-14s %9.2f\n", name, t);
    small += t * per_token;
  };
  show("rmsnorm", us(be, y, [&] { be.rmsnorm(y.data(), xs.data(), w.data(), 1, H, 1e-6f); }, 500), 2 * kLayers + 2);
  show("add", us(be, y, [&] { be.add(y.data(), xs.data(), size_t(H)); }, 500), 2 * kLayers);
  show("silu_mul", us(be, act, [&] { be.silu_mul(act.data(), x.data(), 1, I); }, 500), kLayers);
  show("head_rmsnorm", us(be, y, [&] { be.head_rmsnorm(qkv.data(), 1, kQkv, hq, hkv, d, w.data(), w.data(), 1e-6f); }, 500), kLayers);
  constexpr int P = 16;
  for (int L : {128, 1024, 4096}) {
    const int pages_n = L / P;
    std::vector<int> pages(static_cast<size_t>(pages_n));
    std::iota(pages.begin(), pages.end(), 0);
    auto dpages = be.upload(std::move(pages));
    auto pos = be.upload(std::vector<int>{L - 1}), slot = be.upload(std::vector<int>{L - 1}), off = be.upload(std::vector<int>{0});
    auto k = be.upload(randn(size_t(L) * hkv * d)), v = be.upload(randn(size_t(L) * hkv * d));
    const KvLayout kv{pos.data(), slot.data(), off.data(), dpages.data(), P, L, L};
    if (L == 128) {
      show("rope_angles", us(be, cos, [&] { be.rope_angles(cos.data(), sin.data(), inv.data(), pos.data(), 1, d / 2); }, 500), 1);
      show("rope_store", us(be, cos, [&] { be.rope_store(qkv.data(), 1, kQkv, hq, hkv, d, cos.data(), sin.data(), k.data(), v.data(), kv); }, 500), kLayers);
    }
    const double t = us(be, ctx, [&] { be.attention(ctx.data(), qkv.data(), kQkv, k.data(), v.data(), 1, kv, hq, hkv, d); }, 200);
    char name[32];
    std::snprintf(name, sizeof name, "attention %d", L);
    show(name, t, L == 128 ? kLayers : 0);
    std::printf("%-14s %9.0f GB/s of K and V\n", "", 2.0 * L * hkv * d * 4 / t / 1e3);
  }
  std::printf("\nper token, context 128: everything but matmuls %.2f ms; matmuls bf16 %.2f, int8 %.2f, int4 %.2f ms\n",
              small / 1e3, step[0] / 1e3, step[1] / 1e3, step[2] / 1e3);
  for (int f = 0; f < 3; ++f)
    std::printf("  %s: %.0f tok/s\n", f == 0 ? "bf16" : f == 1 ? "int8" : "int4", 1e6 / (small + step[f]));
  return 0;
}
