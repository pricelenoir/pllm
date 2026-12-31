// Every MetalBackend op must give the bits of the CpuBackend op. Built only with PLLM_METAL=ON; skips when there is no usable GPU.
#include <gtest/gtest.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <numeric>
#include <random>

#include "core/bf16.h"
#include "kernels/cpu/backend.h"
#include "kernels/metal/backend.h"

namespace pllm {
namespace {

struct MetalOps : ::testing::Test {
  void SetUp() override {
    if (!metal::available()) GTEST_SKIP() << "no Metal GPU";
    if (!gpu_) gpu_ = std::make_unique<MetalBackend>();
  }
  std::vector<float> randn(size_t n, float scale = 1.0f) {
    std::normal_distribution<float> d(0.0f, scale);
    std::vector<float> v(n);
    for (auto& x : v) x = d(rng_);
    return v;
  }
  std::vector<uint16_t> randn_bf16(size_t n) {
    std::vector<uint16_t> w(n);
    std::ranges::transform(randn(n), w.begin(), f32_to_bf16);
    return w;
  }
  template <class T> MetalBuffer<T> up(std::vector<T> v) { return gpu_->upload(std::move(v)); }
  template <class T>
  void expect_same(const MetalBuffer<T>& gpu, const std::vector<T>& cpu, const std::string& what) {
    metal::wait();
    ASSERT_EQ(gpu.size(), cpu.size()) << what;
    size_t differ = 0, first = 0;
    for (size_t i = cpu.size(); i-- > 0;)
      if (std::memcmp(&gpu.data()[i], &cpu[i], sizeof(T)) != 0) ++differ, first = i;
    EXPECT_EQ(differ, 0u) << what << ": of " << cpu.size() << ", first at " << first << ": " << gpu.data()[first] << " instead of "
                          << cpu[first];
  }

  static inline std::unique_ptr<MetalBackend> gpu_;
  ThreadPool pool_{4};
  CpuBackend cpu_{pool_};
  std::mt19937 rng_{1234};
};

// Qwen3-0.6B shapes
constexpr int H = 1024, d = 128, hq = 16, hkv = 8, I = 3072, qkv_dim = (hq + 2 * hkv) * d;

// One token and batches, partial tiles of tokens, rows that aren't a multiple of 32, small and large k. Every 7th activation group
// holds an outlier, which takes the second pass of int8 and int4.
TEST_F(MetalOps, Matmul) {
  for (WeightFormat f : {WeightFormat::kBf16, WeightFormat::kInt8, WeightFormat::kInt4})
    for (auto [n, k, rows] : {std::tuple{1, H, qkv_dim}, {3, H, 1000}, {13, I, H}, {1, I, H}, {2, 192, 8}, {1, 64, 4}, {1, 192, 4100}, {64, I, 12}, {61, H, 4096},
                               {5, 4096, 16400}}) {
      auto x = randn(size_t(n * k));
      for (size_t i = 5; i < x.size(); i += 7 * kQuantGroup) x[i] = 300.0f + float(i % 97);
      const auto w = randn_bf16(size_t(rows * k));
      std::vector<float> y(size_t(n * rows)), scale;
      WeightView cv{f}, gv{f};
      std::vector<uint16_t> c16 = w, g16 = w;
      std::vector<int8_t> c8(w.size());
      std::vector<uint8_t> c4(w.size() / 2);
      if (f == WeightFormat::kInt8) scale.resize(w.size() / kQuantGroup), cpu::quantize_int8(w.data(), rows, k, c8.data(), scale.data());
      if (f == WeightFormat::kInt4) scale.resize(w.size() / kQuant4Group), cpu::quantize_int4(w.data(), rows, k, c4.data(), scale.data());
      auto g8 = c8;
      auto g4 = c4;
      auto gs = scale;
      if (f == WeightFormat::kBf16) gpu_->prepare_bf16(g16, rows, k), cpu_.prepare_bf16(c16, rows, k);
      if (f == WeightFormat::kInt8) gpu_->prepare_int8(g8, gs, rows, k), cpu_.prepare_int8(c8, scale, rows, k);
      if (f == WeightFormat::kInt4) gpu_->prepare_int4(g4, gs, rows, k), cpu_.prepare_int4(c4, scale, rows, k);
      auto dx = up(x), ds = up(gs);
      auto d16 = up(g16);
      auto d8 = up(g8);
      auto d4 = up(g4);
      cv.bf16 = c16.data(), cv.q = c8.data(), cv.q4 = c4.data(), cv.scale = scale.data();
      gv.bf16 = d16.data(), gv.q = d8.data(), gv.q4 = d4.data(), gv.scale = ds.data();
      cpu_.matmul(y.data(), x.data(), cv, n, k, rows);
      auto dy = gpu_->zeros<float>(y.size());
      gpu_->matmul(dy.data(), dx.data(), gv, n, k, rows);
      expect_same(dy, y, std::format("{} n={} k={} rows={}", format_name(f), n, k, rows));
    }
}

TEST_F(MetalOps, EmbedNormsAddSiluMul) {
  const int n = 3, vocab = 50;
  auto table = randn_bf16(size_t(vocab * H));
  const std::vector<int> tokens = {7, 0, 49};
  std::vector<float> x(size_t(n * H)), y(size_t(n * H));
  auto cpu_table = table;
  cpu_.prepare_bf16(cpu_table, vocab, H);
  cpu_.embed(x.data(), cpu_table.data(), tokens.data(), n, H);
  gpu_->prepare_bf16(table, vocab, H);
  auto dtable = up(table);
  auto dx = gpu_->zeros<float>(x.size()), dy = gpu_->zeros<float>(y.size());
  gpu_->embed(dx.data(), dtable.data(), tokens.data(), n, H);
  expect_same(dx, x, "embed");

  const auto w = randn(H), other = randn(size_t(n * H));
  auto dw = up(w), dother = up(other);
  cpu_.rmsnorm(x.data(), x.data(), w.data(), n, H, 1e-6f);  // in place
  gpu_->rmsnorm(dx.data(), dx.data(), dw.data(), n, H, 1e-6f);
  expect_same(dx, x, "rmsnorm");
  cpu_.add(x.data(), other.data(), x.size());
  gpu_->add(dx.data(), dother.data(), x.size());
  expect_same(dx, x, "add");
  cpu_.add_rmsnorm(y.data(), x.data(), other.data(), w.data(), n, H, 1e-6f);
  gpu_->add_rmsnorm(dy.data(), dx.data(), dother.data(), dw.data(), n, H, 1e-6f);
  expect_same(dx, x, "add_rmsnorm's sum");
  expect_same(dy, y, "add_rmsnorm");
  for (const int dim : {256, 768, 4096}) {
    auto v = randn(size_t(n * dim)), out = std::vector<float>(v.size());
    const auto add = randn(v.size()), scale = randn(size_t(dim));
    auto gv = up(v), gadd = up(add), gscale = up(scale), gout = gpu_->zeros<float>(v.size());
    cpu_.add_rmsnorm(out.data(), v.data(), add.data(), scale.data(), n, dim, 1e-6f);
    gpu_->add_rmsnorm(gout.data(), gv.data(), gadd.data(), gscale.data(), n, dim, 1e-6f);
    expect_same(gv, v, std::format("the sum before a norm of {} values", dim));
    expect_same(gout, out, std::format("norm of {} values", dim));
  }

  auto gate_up = randn(size_t(n * 2 * I), 3.0f);
  gate_up[0] = 0.0f, gate_up[1] = -90.0f, gate_up[2] = 90.0f, gate_up[3] = -86.9f;  // the ends of exp's range
  std::vector<float> act(size_t(n * I));
  cpu_.silu_mul(act.data(), gate_up.data(), n, I);
  auto dgu = up(gate_up), dact = gpu_->zeros<float>(act.size());
  gpu_->silu_mul(dact.data(), dgu.data(), n, I);
  expect_same(dact, act, "silu_mul");
}

// An int8 matmul right after a norm or SwiGLU: that kernel then quantizes its own output. Outliers in two groups.
TEST_F(MetalOps, QuantizedByThePreviousKernel) {
  const int n = 3, rows = 64;
  for (const int dim : {H, 2560}) {
    auto x = randn(size_t(n * dim)), gate_up = randn(size_t(n * 2 * dim), 3.0f);
    x[70] = 900.0f, x[size_t(2 * dim - 1)] = -700.0f;
    gate_up[5] = 60.0f;
    const auto dx = randn(x.size()), norm = randn(size_t(dim), 3.0f);
    const auto w = randn_bf16(size_t(rows * dim));
    std::vector<int8_t> c8(w.size()), g8;
    std::vector<float> scale(w.size() / kQuantGroup), gs;
    cpu::quantize_int8(w.data(), rows, dim, c8.data(), scale.data());
    g8 = c8, gs = scale;
    gpu_->prepare_int8(g8, gs, rows, dim);
    cpu_.prepare_int8(c8, scale, rows, dim);
    auto d8 = up(g8);
    auto ds = up(gs), gx = up(x), gdx = up(dx), gnorm = up(norm), ggu = up(gate_up);
    const WeightView cv{.format = WeightFormat::kInt8, .q = c8.data(), .scale = scale.data()};
    const WeightView gv{.format = WeightFormat::kInt8, .q = d8.data(), .scale = ds.data()};
    std::vector<float> h(x.size()), y(size_t(n * rows));
    auto gh = gpu_->zeros<float>(h.size()), gy = gpu_->zeros<float>(y.size());
    cpu_.add_rmsnorm(h.data(), x.data(), dx.data(), norm.data(), n, dim, 1e-6f);
    gpu_->add_rmsnorm(gh.data(), gx.data(), gdx.data(), gnorm.data(), n, dim, 1e-6f);
    cpu_.matmul(y.data(), h.data(), cv, n, dim, rows);
    gpu_->matmul(gy.data(), gh.data(), gv, n, dim, rows);
    expect_same(gh, h, "norm");
    expect_same(gy, y, std::format("matmul after a norm of {} values", dim));
    cpu_.silu_mul(h.data(), gate_up.data(), n, dim);
    gpu_->silu_mul(gh.data(), ggu.data(), n, dim);
    cpu_.matmul(y.data(), h.data(), cv, n, dim, rows);
    gpu_->matmul(gy.data(), gh.data(), gv, n, dim, rows);
    expect_same(gy, y, "matmul after SwiGLU");
  }
}

// Head norms, RoPE, the cache and attention for tokens of three sequences with shuffled pages and contexts from 1 to 1300 tokens.
template <class T>
void check_attention(MetalOps& t, CpuBackend& cpu, MetalBackend& gpu, std::mt19937& rng, int q_heads, int kv_heads) {
  const std::vector<int> pos = {0, 1298, 1299, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46}, seq = {1, 0, 0, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2};
  const std::vector<int> run = {0, 1, 3, 11, 14};
  const int n = int(pos.size()), P = 16, L = 1300, per_seq = L / P + 1, rows = 3 * per_seq * P, half = d / 2;
  const int stride = (q_heads + 2 * kv_heads) * d;
  std::vector<int> pages(size_t(3 * per_seq)), off, slot;
  std::iota(pages.begin(), pages.end(), 0);
  std::shuffle(pages.begin(), pages.end(), rng);
  for (int i = 0; i < n; ++i) {
    off.push_back(seq[size_t(i)] * per_seq);
    slot.push_back(kv_row(pages.data(), off.back(), pos[size_t(i)], P));
  }
  std::vector<float> inv_freq;
  for (int i = 0; i < half; ++i) inv_freq.push_back(1.0f / std::pow(1e6f, float(2 * i) / float(d)));
  std::vector<T> k(size_t(kv_heads * rows * d)), v(k.size());
  for (auto* pool : {&k, &v})
    std::ranges::transform(t.randn(k.size()), pool->begin(), [](float f) {
      if constexpr (sizeof(T) == 2) return f32_to_bf16(f);
      else return f;
    });
  auto qkv = t.randn(size_t(n * stride));
  const auto qn = t.randn(d), kn = t.randn(d);
  auto dqkv = t.up(qkv), fused = t.up(qkv), dqn = t.up(qn), dkn = t.up(kn), dinv = t.up(inv_freq);
  auto dk = t.up(k), dv = t.up(v), fk = t.up(k), fv = t.up(v);
  auto dpages = t.up(pages), dpos = t.up(pos), doff = t.up(off), dslot = t.up(slot), drun = t.up(run);
  const KvLayout ckv{pos.data(), slot.data(), off.data(), pages.data(), P, L, rows};
  const KvLayout gkv{dpos.data(), dslot.data(), doff.data(), dpages.data(), P, L, rows};

  cpu.head_rmsnorm(qkv.data(), n, stride, q_heads, kv_heads, d, qn.data(), kn.data(), 1e-6f);
  gpu.head_rmsnorm(dqkv.data(), n, stride, q_heads, kv_heads, d, dqn.data(), dkn.data(), 1e-6f);
  t.expect_same(dqkv, qkv, "head_rmsnorm");
  std::vector<float> cos(size_t(n * half)), sin(cos.size()), ctx(size_t(n * q_heads * d));
  auto dcos = gpu.zeros<float>(cos.size()), dsin = gpu.zeros<float>(cos.size()), dctx = gpu.zeros<float>(ctx.size());
  cpu.rope_angles(cos.data(), sin.data(), inv_freq.data(), pos.data(), n, half);
  gpu.rope_angles(dcos.data(), dsin.data(), dinv.data(), dpos.data(), n, half);
  t.expect_same(dcos, cos, "cos");
  t.expect_same(dsin, sin, "sin");
  cpu.rope_store(qkv.data(), n, stride, q_heads, kv_heads, d, cos.data(), sin.data(), k.data(), v.data(), ckv);
  gpu.rope_store(dqkv.data(), n, stride, q_heads, kv_heads, d, dcos.data(), dsin.data(), dk.data(), dv.data(), gkv);
  t.expect_same(dqkv, qkv, "rope");
  t.expect_same(dk, k, "K cache");
  t.expect_same(dv, v, "V cache");
  // Nothing reads the norm's result before rope_store, so one kernel does both.
  gpu.head_rmsnorm(fused.data(), n, stride, q_heads, kv_heads, d, dqn.data(), dkn.data(), 1e-6f);
  gpu.rope_store(fused.data(), n, stride, q_heads, kv_heads, d, dcos.data(), dsin.data(), fk.data(), fv.data(), gkv);
  t.expect_same(fused, qkv, "norm and rope in one kernel");
  t.expect_same(fk, k, "K cache, one kernel");
  t.expect_same(fv, v, "V cache, one kernel");
  cpu.attention(ctx.data(), qkv.data(), stride, k.data(), v.data(), n, ckv, q_heads, kv_heads, d);
  gpu.attention(dctx.data(), dqkv.data(), stride, dk.data(), dv.data(), n, gkv, q_heads, kv_heads, d);
  t.expect_same(dctx, ctx, std::format("attention, {} query heads on {}", q_heads, kv_heads));
  KvLayout runs = gkv;  // tokens of one sequence share the reads of K and V
  runs.run = drun.data(), runs.runs = int(run.size()) - 1;
  dctx = gpu.zeros<float>(ctx.size());
  gpu.attention(dctx.data(), dqkv.data(), stride, dk.data(), dv.data(), n, runs, q_heads, kv_heads, d);
  t.expect_same(dctx, ctx, std::format("attention in runs, {} query heads on {}", q_heads, kv_heads));
  const int few = 6;  // more threads per token
  ctx.resize(size_t(few * q_heads * d));
  dctx = gpu.zeros<float>(ctx.size());
  gpu.attention(dctx.data(), dqkv.data(), stride, dk.data(), dv.data(), few, gkv, q_heads, kv_heads, d);
  t.expect_same(dctx, ctx, std::format("attention of few tokens, {} query heads on {}", q_heads, kv_heads));
}
TEST_F(MetalOps, AttentionFp32) {
  check_attention<float>(*this, cpu_, *gpu_, rng_, hq, hkv);
  check_attention<float>(*this, cpu_, *gpu_, rng_, 8, 2);
}
TEST_F(MetalOps, AttentionBf16) {
  check_attention<uint16_t>(*this, cpu_, *gpu_, rng_, hq, hkv);
  check_attention<uint16_t>(*this, cpu_, *gpu_, rng_, 3, 3);
}

TEST_F(MetalOps, DigestEqualsTheCpus) {
  for (const auto& [rows, dim] : {std::pair{3, 151936}, {2, 1000}}) {
    const auto x = randn(size_t(rows * dim));
    std::vector<uint64_t> cpu(size_t(rows), 1), gpu(size_t(rows), 2);
    cpu_.digest(cpu.data(), x.data(), rows, dim);
    const auto dx = up(x);
    gpu_->digest(gpu.data(), dx.data(), rows, dim);
    EXPECT_EQ(gpu, cpu);
  }
}

TEST_F(MetalOps, ArgmaxTakesTheFirstOfEqualValues) {
  const int rows = 5, dim = 151936;
  auto x = randn(size_t(rows * dim));
  x[size_t(2 * dim + 70000)] = x[size_t(2 * dim + 333)] = 9.0f;  // two equal maxima in row 2
  x[size_t(4 * dim - 1)] = 9.0f;                                 // the last element of row 3
  x[size_t(4 * dim)] = 9.0f;                                     // the first element of row 4
  std::vector<int> cpu(size_t(rows), -1), gpu(size_t(rows), -2);
  cpu_.argmax(cpu.data(), x.data(), rows, dim);
  auto dx = up(x);
  gpu_->argmax(gpu.data(), dx.data(), rows, dim);
  EXPECT_EQ(gpu, cpu);
  EXPECT_EQ(cpu[2], 333);
}

}  // namespace
}  // namespace pllm
