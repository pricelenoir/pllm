// Every CudaBackend op vs the CpuBackend op on random inputs at Qwen3-0.6B shapes, to localize a bug to one kernel
// before the end-to-end golden tests run.
// Built only with PLLM_CUDA=ON; skips when no CUDA device is present.
#include <gtest/gtest.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <numeric>
#include <random>

#include "core/bf16.h"
#include "kernels/cpu/backend.h"
#include "kernels/cuda/backend.h"
#include "test_util.h"

namespace pllm {
namespace {

constexpr double kTol = 1e-5;  // normalized max error; only summation order / libm ulps differ

struct CudaOps : ::testing::Test {
  void SetUp() override {
    if (cuda::device_count() == 0) GTEST_SKIP() << "no CUDA device";
    if (!gpu_) gpu_ = std::make_unique<CudaBackend>();
  }
  std::vector<float> randn(size_t n, float scale = 1.0f) {
    std::normal_distribution<float> d(0.0f, scale);
    std::vector<float> v(n);
    for (auto& x : v) x = d(rng_);
    return v;
  }
  std::vector<uint16_t> randn_bf16(size_t n) {
    auto f = randn(n);
    std::vector<uint16_t> w(n);
    for (size_t i = 0; i < n; ++i) w[i] = uint16_t(std::bit_cast<uint32_t>(f[i]) >> 16);
    return w;
  }
  template <class T> DeviceBuffer<T> up(std::vector<T> v) { return gpu_->upload(std::move(v)); }
  std::vector<float> down(const DeviceBuffer<float>& b) {
    std::vector<float> h(b.size());
    gpu_->to_host(h.data(), b.data(), b.size());
    return h;
  }
  void expect_close(const std::vector<float>& gpu, const std::vector<float>& cpu, const char* what, double tol = kTol) {
    ASSERT_EQ(gpu.size(), cpu.size()) << what;
    auto e = test::compare(gpu.data(), cpu.data(), cpu.size());
    std::printf("  %-14s normalized err %.3g\n", what, e.normalized());
    EXPECT_LE(e.normalized(), tol) << what;
  }

  static inline std::unique_ptr<CudaBackend> gpu_;
  ThreadPool pool_{4};
  CpuBackend cpu_{pool_};
  std::mt19937 rng_{1234};
};

// Qwen3-0.6B shapes
constexpr int H = 1024, d = 128, hq = 16, hkv = 8, I = 3072, qkv_dim = (hq + 2 * hkv) * d;

// A bf16 K or V pool [rows][d] in the order of a GPU with tiled_kv(): tiles of 16 rows x 16 values, as the tensor cores take
// them. For K a tile's matrix rows are the pool's rows (positions), for V they are the values.
std::vector<uint16_t> gpu_order(const CudaBackend& gpu, const std::vector<uint16_t>& pool, bool is_k) {
  if (!gpu.tiled_kv()) return pool;
  std::vector<uint16_t> out(pool.size());
  for (size_t at = 0; at < pool.size(); ++at) {
    const size_t row = at / d, i = at % d, tile = row / 16 * (d / 16) + i / 16;
    const size_t r = is_k ? row % 16 : i % 16, c = is_k ? i % 16 : row % 16;
    out[((tile * 32 + r % 8 * 4 + c % 8 / 2) * 4 + c / 8 * 2 + r / 8) * 2 + c % 2] = pool[at];
  }
  return out;
}

// The GPU rounds the activations to bf16, so both backends get inputs that are bf16 already. The batch's result must also have
// the same bits as each token alone: the two use different kernels, and a token sits at another place of the tile.
TEST_F(CudaOps, Bf16Matmul) {
  // Small and large numbers of tiles, partial tiles of tokens and rows, k of 3 to 256 pieces of 16 columns.
  for (auto [n, k, rows] : {std::tuple{3, H, 1000}, {2, 48, 5}, {9, H, 10}, {64, I, 12}, {61, H, 4096},
                             {17, 4096, 16400}, {64, 64, 24600}, {70, 48, 24600}}) {
    auto x = randn(size_t(n * k));
    for (size_t i = 3; i < x.size(); i += 501) x[i] *= 300.0f;
    for (float& v : x) v = bf16_to_f32(f32_to_bf16(v));
    std::copy_n(x.begin(), k, x.end() - k);  // the first token again, as the last
    auto w = randn_bf16(size_t(rows * k));
    std::vector<float> y_cpu(size_t(n * rows));
    auto cpu_w = w;
    cpu_.prepare_bf16(cpu_w, rows, k);
    cpu_.matmul(y_cpu.data(), x.data(), cpu_w.data(), n, k, rows);
    gpu_->prepare_bf16(w, rows, k);
    auto dx = up(x);
    auto dw = up(w);
    const WeightView view{WeightFormat::kBf16, dw.data()};
    auto batch = gpu_->zeros<float>(y_cpu.size()), alone = gpu_->zeros<float>(y_cpu.size());
    gpu_->matmul(batch.data(), dx.data(), view, n, k, rows);
    for (int t = 0; t < n; ++t) gpu_->matmul(alone.data() + t * rows, dx.data() + t * k, view, 1, k, rows);
    expect_close(down(batch), y_cpu, "bf16 matmul");
    EXPECT_EQ(down(batch), down(alone)) << "n=" << n << " k=" << k << " rows=" << rows;
  }
}

// int8 and int4 weights: the GPU computes the CPU's integer definition, so the results must be equal, not just close.
// Every 7th activation group holds an outlier (|x| > kOutlier), which takes the second pass.
TEST_F(CudaOps, IntegerMatmulEqualsCpu) {
  for (WeightFormat f : {WeightFormat::kInt8, WeightFormat::kInt4})
    // One token and batches, partial token tiles, rows that aren't a multiple of 16, k of 3, 16 and 48 groups. The kernel picks
    // its tile by the number of rows and tokens, so there are small and large ones, also with an odd number of row tiles.
    for (auto [n, k, rows] : {std::tuple{1, H, qkv_dim}, {3, H, 1000}, {1, I, H}, {2, 192, 8}, {1, 192, 8}, {64, I, 12}, {9, H, 64},
                               {61, H, 4096}, {64, 192, 4096}, {24, 192, 16400}, {61, 192, 24600}, {250, 192, 4104}}) {
      auto x = randn(size_t(n * k));
      // outliers in every other group only: the kernel has a path for groups where no token has one
      for (size_t i = 5; i < x.size(); i += 7 * kQuantGroup)
        if (i % size_t(k) / kQuantGroup % 2 == 0) x[i] = 300.0f + float(i % 97);
      auto w = randn_bf16(size_t(rows * k));
      std::vector<float> y(size_t(n * rows)), s(size_t(rows * k / (f == WeightFormat::kInt8 ? kQuantGroup : kQuant4Group)));
      WeightView cv{f}, gv{f};
      DeviceBuffer<int8_t> d8;
      DeviceBuffer<uint8_t> d4;
      std::vector<int8_t> c8;
      std::vector<uint8_t> c4;
      std::vector<float> gs;
      if (f == WeightFormat::kInt8) {
        c8.resize(w.size());
        cpu::quantize_int8(w.data(), rows, k, c8.data(), s.data());
        auto g8 = c8;
        gs = s;
        gpu_->prepare_int8(g8, gs, rows, k);
        cpu_.prepare_int8(c8, s, rows, k);
        d8 = up(g8);
      } else {
        c4.resize(w.size() / 2);
        cpu::quantize_int4(w.data(), rows, k, c4.data(), s.data());
        auto g4 = c4;
        gs = s;
        gpu_->prepare_int4(g4, gs, rows, k);
        cpu_.prepare_int4(c4, s, rows, k);
        d4 = up(g4);
      }
      auto dx = up(x), ds = up(gs);
      cv.q = c8.data(), cv.q4 = c4.data(), cv.scale = s.data();
      gv.q = d8.data(), gv.q4 = d4.data(), gv.scale = ds.data();
      cpu_.matmul(y.data(), x.data(), cv, n, k, rows);
      auto dy = gpu_->zeros<float>(y.size());
      gpu_->matmul(dy.data(), dx.data(), gv, n, k, rows);
      const auto got = down(dy);
      size_t differ = 0;
      for (size_t i = 0; i < y.size(); ++i) differ += std::bit_cast<uint32_t>(got[i]) != std::bit_cast<uint32_t>(y[i]);
      EXPECT_EQ(differ, 0u) << format_name(f) << " n=" << n << " k=" << k << " rows=" << rows << ", of " << y.size();
    }
}

TEST_F(CudaOps, EmbedRmsNormAddSiluMul) {
  const int n = 3, vocab = 50;
  auto table = randn_bf16(size_t(vocab * H));
  std::vector<int> tokens = {7, 0, 49};
  std::vector<float> x_cpu(size_t(n * H));
  auto cpu_table = table;
  cpu_.prepare_bf16(cpu_table, vocab, H);
  cpu_.embed(x_cpu.data(), cpu_table.data(), tokens.data(), n, H);
  gpu_->prepare_bf16(table, vocab, H);
  auto dtable = up(table);
  auto dx = gpu_->zeros<float>(size_t(n * H));
  gpu_->embed(dx.data(), dtable.data(), tokens.data(), n, H);
  expect_close(down(dx), x_cpu, "embed");

  auto w = randn(H);
  auto dw = up(w);
  cpu_.rmsnorm(x_cpu.data(), x_cpu.data(), w.data(), n, H, 1e-6f);  // in place, like the CPU allows
  gpu_->rmsnorm(dx.data(), dx.data(), dw.data(), n, H, 1e-6f);
  expect_close(down(dx), x_cpu, "rmsnorm");

  auto other = randn(size_t(n * H));
  auto dother = up(other);
  cpu_.add(x_cpu.data(), other.data(), x_cpu.size());
  gpu_->add(dx.data(), dother.data(), x_cpu.size());
  expect_close(down(dx), x_cpu, "add");

  auto gu = randn(size_t(n * 2 * I), 3.0f);
  std::vector<float> act_cpu(size_t(n * I));
  cpu_.silu_mul(act_cpu.data(), gu.data(), n, I);
  auto dgu = up(gu);
  auto dact = gpu_->zeros<float>(size_t(n * I));
  gpu_->silu_mul(dact.data(), dgu.data(), n, I);
  expect_close(down(dact), act_cpu, "silu_mul");
}

TEST_F(CudaOps, HeadNormRopeStoreAttention) {
  // Paged layout: sequence A has 37 tokens cached and adds 2; sequence B has 85 and adds 1.
  // The tables have several, shuffled pages: A = [5, 0, 7], B = [2, 6, 1, 4, 3, 8].
  const int n = 3, P = 16, num_pages = 9, half = d / 2, kv_dim = hkv * d;
  const std::vector<int> pages = {5, 0, 7, 2, 6, 1, 4, 3, 8}, pos = {37, 38, 85}, off = {0, 0, 3};
  std::vector<int> slot(n);
  for (int t = 0; t < n; ++t) slot[size_t(t)] = kv_row(pages.data(), off[size_t(t)], pos[size_t(t)], P);
  std::vector<float> inv_freq(half);
  for (int i = 0; i < half; ++i) inv_freq[size_t(i)] = 1.0f / std::pow(1e6f, float(2 * i) / float(d));
  auto qkv = randn(size_t(n * qkv_dim));
  auto qn = randn(d), kn = randn(d);
  auto kc = randn(size_t(num_pages * P * kv_dim)), vc = randn(size_t(num_pages * P * kv_dim));  // "old" tokens

  auto dinv = up(inv_freq);
  auto dqkv = up(qkv);
  auto dqn = up(qn), dkn = up(kn);
  auto dkc = up(kc), dvc = up(vc);
  auto dpages = up(pages), dpos = up(pos), doff = up(off), dslot = up(slot);
  const KvLayout cpu_kv{pos.data(), slot.data(), off.data(), pages.data(), P, 86, num_pages * P};
  const KvLayout gpu_kv{dpos.data(), dslot.data(), doff.data(), dpages.data(), P, 86, num_pages * P};

  cpu_.head_rmsnorm(qkv.data(), n, qkv_dim, hq, hkv, d, qn.data(), kn.data(), 1e-6f);
  gpu_->head_rmsnorm(dqkv.data(), n, qkv_dim, hq, hkv, d, dqn.data(), dkn.data(), 1e-6f);
  expect_close(down(dqkv), qkv, "head_rmsnorm");

  std::vector<float> cos(size_t(n * half)), sin(size_t(n * half));
  cpu_.rope_angles(cos.data(), sin.data(), inv_freq.data(), pos.data(), n, half);
  auto dcos = gpu_->zeros<float>(cos.size()), dsin = gpu_->zeros<float>(sin.size());
  gpu_->rope_angles(dcos.data(), dsin.data(), dinv.data(), gpu_kv.pos, n, half);
  expect_close(down(dcos), cos, "rope cos");
  expect_close(down(dsin), sin, "rope sin");

  cpu_.rope_store(qkv.data(), n, qkv_dim, hq, hkv, d, cos.data(), sin.data(), kc.data(), vc.data(), cpu_kv);
  gpu_->rope_store(dqkv.data(), n, qkv_dim, hq, hkv, d, dcos.data(), dsin.data(), dkc.data(), dvc.data(), gpu_kv);
  expect_close(down(dqkv), qkv, "rope qkv");
  expect_close(down(dkc), kc, "k cache");
  expect_close(down(dvc), vc, "v cache");

  // bf16 pools must hold exactly what the CPU's rounding makes of the fp32 values. cos = 1, sin = 0: no rotation, so a
  // second rope_store on the same q and k stores them unchanged.
  std::vector<float> one(cos.size(), 1.0f), nil(sin.size(), 0.0f);
  auto done = up(one), dnil = up(nil);
  auto dk16 = gpu_->zeros<uint16_t>(kc.size()), dv16 = gpu_->zeros<uint16_t>(vc.size());
  gpu_->rope_store(dqkv.data(), n, qkv_dim, hq, hkv, d, done.data(), dnil.data(), dk16.data(), dv16.data(), gpu_kv);
  std::vector<uint16_t> k16(kc.size()), v16(vc.size()), k16_want(kc.size()), v16_want(vc.size());
  cuda::copy_to_host(k16.data(), dk16.data(), k16.size() * 2);
  cuda::copy_to_host(v16.data(), dv16.data(), v16.size() * 2);
  const auto k32 = down(dkc), v32 = down(dvc);
  for (int h = 0; h < hkv; ++h)
    for (int t = 0; t < n; ++t)
      for (int i = 0; i < d; ++i) {
        const size_t at = (size_t(h) * size_t(num_pages * P) + size_t(slot[size_t(t)])) * size_t(d) + size_t(i);
        k16_want[at] = f32_to_bf16(k32[at]);
        v16_want[at] = f32_to_bf16(v32[at]);
      }
  EXPECT_EQ(k16, gpu_order(*gpu_, k16_want, true)) << "bf16 K";
  EXPECT_EQ(v16, gpu_order(*gpu_, v16_want, false)) << "bf16 V";

  std::vector<float> ctx(size_t(n * hq * d));
  cpu_.attention(ctx.data(), qkv.data(), qkv_dim, kc.data(), vc.data(), n, cpu_kv, hq, hkv, d);
  auto dctx = gpu_->zeros<float>(ctx.size());
  gpu_->attention(dctx.data(), dqkv.data(), qkv_dim, dkc.data(), dvc.data(), n, gpu_kv, hq, hkv, d);
  expect_close(down(dctx), ctx, "attention");
}

// Query heads per KV head: 1, 3 and 4 (Qwen3-8B's); the other tests use Qwen3-0.6B's 2. A batch uses another block size
// than one token, and must still give each token the same bits.
TEST_F(CudaOps, AttentionHeadGroups) {
  const int n = 9, P = 16, L = 640, kv_heads = 2;
  const std::vector<int> pos = {L - 1, 20, 0, 31, 32, 511, 512, 100, 333}, off(n, 0), slot = pos;
  std::vector<int> pages(L / P);
  std::iota(pages.begin(), pages.end(), 0);
  auto dpos = up(pos), doff = up(off), dslot = up(slot), dpages = up(pages);
  auto k = randn(size_t(kv_heads * L * d)), v = randn(size_t(kv_heads * L * d));
  auto dk = up(k), dv = up(v);
  for (int group : {1, 3, 4}) {
    const int q_heads = group * kv_heads, stride = (q_heads + 2 * kv_heads) * d, width = q_heads * d;
    auto qkv = randn(size_t(n * stride));
    auto dqkv = up(qkv);
    std::vector<float> ctx(size_t(n * width));
    cpu_.attention(ctx.data(), qkv.data(), stride, k.data(), v.data(), n,
                   {pos.data(), slot.data(), off.data(), pages.data(), P, L, L}, q_heads, kv_heads, d);
    auto batch = gpu_->zeros<float>(ctx.size()), alone = gpu_->zeros<float>(ctx.size());
    gpu_->attention(batch.data(), dqkv.data(), stride, dk.data(), dv.data(), n,
                    {dpos.data(), dslot.data(), doff.data(), dpages.data(), P, L, L}, q_heads, kv_heads, d);
    for (int t = 0; t < n; ++t)
      gpu_->attention(alone.data() + t * width, dqkv.data() + t * stride, stride, dk.data(), dv.data(), 1,
                      {dpos.data() + t, dslot.data() + t, doff.data() + t, dpages.data(), P, L, L}, q_heads, kv_heads, d);
    expect_close(down(batch), ctx, "attention group");
    EXPECT_EQ(down(batch), down(alone)) << "query heads per KV head: " << group;
  }
}

TEST_F(CudaOps, DigestEqualsTheCpus) {
  for (const auto& [rows, dim] : {std::pair{3, 151936}, {2, 1000}}) {
    const auto x = randn(size_t(rows * dim));
    std::vector<uint64_t> cpu(size_t(rows), 1), gpu(size_t(rows), 2);
    cpu_.digest(cpu.data(), x.data(), rows, dim);
    const auto dx = up(x);
    gpu_->digest(gpu.data(), dx.data(), rows, dim);
    EXPECT_EQ(gpu, cpu);
  }
}

TEST_F(CudaOps, ArgmaxTakesTheFirstOfEqualValues) {
  const int rows = 5, dim = 151936;
  auto x = randn(size_t(rows * dim));
  x[size_t(2 * dim + 70000)] = x[size_t(2 * dim + 333)] = 9.0f;  // two equal maxima in row 2
  x[size_t(4 * dim - 1)] = 9.0f;                                 // the last element of row 3
  x[size_t(4 * dim)] = 9.0f;                                     // the first element of row 4
  std::vector<int> cpu(size_t(rows), -1), gpu(size_t(rows), -2);
  cpu_.argmax(cpu.data(), x.data(), rows, dim);
  gpu_->argmax(gpu.data(), up(x).data(), rows, dim);
  EXPECT_EQ(gpu, cpu);
  EXPECT_EQ(cpu[2], 333);
}

// Contexts past one round of the attention kernel's 16 segments of 32 positions, and ones that end mid-segment.
TEST_F(CudaOps, AttentionLongContext) {
  const std::vector<int> pos = {1299, 511, 512, 30};
  const int n = int(pos.size()), P = 16, per_seq = 1300 / P + 1, rows = n * per_seq * P;
  std::vector<int> pages(size_t(n * per_seq)), off(static_cast<size_t>(n)), slot(static_cast<size_t>(n));
  std::iota(pages.begin(), pages.end(), 0);
  std::shuffle(pages.begin(), pages.end(), rng_);
  for (int t = 0; t < n; ++t) off[size_t(t)] = t * per_seq;
  auto qkv = randn(size_t(n * qkv_dim)), k = randn(size_t(rows * hkv * d)), v = randn(size_t(rows * hkv * d));
  auto dqkv = up(qkv), dk = up(k), dv = up(v);
  auto dpages = up(pages), dpos = up(pos), doff = up(off), dslot = up(slot);
  std::vector<float> ctx(size_t(n * hq * d));
  cpu_.attention(ctx.data(), qkv.data(), qkv_dim, k.data(), v.data(), n,
                 {pos.data(), slot.data(), off.data(), pages.data(), P, 1300, rows}, hq, hkv, d);
  auto dctx = gpu_->zeros<float>(ctx.size());
  gpu_->attention(dctx.data(), dqkv.data(), qkv_dim, dk.data(), dv.data(), n,
                  {dpos.data(), dslot.data(), doff.data(), dpages.data(), P, 1300, rows}, hq, hkv, d);
  expect_close(down(dctx), ctx, "attention long");
}

// bf16 K/V: the GPU computes tokens of one sequence together, and a single token with another block. Every token must get the same
// bits each way. q and the softmax weights are rounded to bf16, so the result is only roughly the CPU's.
TEST_F(CudaOps, AttentionBf16) {
  const int kv_heads = 2, L = 1312;
  // A prompt that ends mid-page, the start of another, and two sequences with one token each (first position, long context).
  std::vector<int> pos, seq, run;
  for (auto [first, count] : {std::pair{300, 13}, {0, 3}, {0, 1}, {1299, 1}}) {
    for (int i = 0; i < count; ++i) {
      if (i % KvLayout::kMaxRun == 0) run.push_back(int(pos.size()));
      pos.push_back(first + i);
      seq.push_back(first + count);
    }
  }
  const int n = int(pos.size()), runs = int(run.size());
  run.push_back(n);
  for (int P : {16, 32})
    for (int group : {1, 2, 3, 4, 8}) {
      const int per_seq = L / P, rows = 4 * L, q_heads = group * kv_heads, stride = (q_heads + 2 * kv_heads) * d, width = q_heads * d;
      std::vector<int> pages(size_t(rows / P)), off;
      std::iota(pages.begin(), pages.end(), 0);
      std::shuffle(pages.begin(), pages.end(), rng_);
      for (int t = 0, s = 0; t < n; ++t) off.push_back((s += t > 0 && seq[size_t(t)] != seq[size_t(t - 1)]) * per_seq);
      const auto k = randn_bf16(size_t(kv_heads * rows * d)), v = randn_bf16(size_t(kv_heads * rows * d));
      const auto qkv = randn(size_t(n * stride));
      std::vector<float> ctx(size_t(n * width));
      cpu_.attention(ctx.data(), qkv.data(), stride, k.data(), v.data(), n,
                     {pos.data(), pos.data(), off.data(), pages.data(), P, L, rows}, q_heads, kv_heads, d);
      auto dqkv = up(qkv);
      auto dk = up(gpu_order(*gpu_, k, true)), dv = up(gpu_order(*gpu_, v, false));
      auto dpos = up(pos), doff = up(off), dpages = up(pages), drun = up(run);
      auto batch = gpu_->zeros<float>(ctx.size()), alone = gpu_->zeros<float>(ctx.size());
      gpu_->attention(batch.data(), dqkv.data(), stride, dk.data(), dv.data(), n,
                      {dpos.data(), dpos.data(), doff.data(), dpages.data(), P, L, rows, drun.data(), runs}, q_heads, kv_heads, d);
      for (int t = 0; t < n; ++t)
        gpu_->attention(alone.data() + t * width, dqkv.data() + t * stride, stride, dk.data(), dv.data(), 1,
                        {dpos.data() + t, dpos.data() + t, doff.data() + t, dpages.data(), P, L, rows}, q_heads, kv_heads, d);
      expect_close(down(batch), ctx, "attention, bf16 K/V", 0.02);
      EXPECT_EQ(down(batch), down(alone)) << "query heads per KV head: " << group << ", page size " << P;
    }
}

}  // namespace
}  // namespace pllm
