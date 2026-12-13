// Every CudaBackend op vs the CpuBackend op on random inputs at Qwen3-0.6B shapes, to localize a bug to one kernel
// before the end-to-end golden tests run.
// UNTESTED (written without a GPU). Built only with PLLM_CUDA=ON; skips when no CUDA device is present.
#include <gtest/gtest.h>

#include <bit>
#include <cmath>
#include <random>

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
  void expect_close(const std::vector<float>& gpu, const std::vector<float>& cpu, const char* what) {
    ASSERT_EQ(gpu.size(), cpu.size()) << what;
    auto e = test::compare(gpu.data(), cpu.data(), cpu.size());
    std::printf("  %-14s normalized err %.3g\n", what, e.normalized());
    EXPECT_LE(e.normalized(), kTol) << what;
  }

  static inline std::unique_ptr<CudaBackend> gpu_;
  ThreadPool pool_{4};
  CpuBackend cpu_{pool_};
  std::mt19937 rng_{1234};
};

// Qwen3-0.6B shapes
constexpr int H = 1024, d = 128, hq = 16, hkv = 8, I = 3072, qkv_dim = (hq + 2 * hkv) * d;

TEST_F(CudaOps, Matmul) {
  // n=1 (decode, vectorized path), n=3 (prefill), k=37 (scalar fallback path), k=I (down_proj)
  for (auto [n, k, rows] : {std::tuple{1, H, qkv_dim}, {3, H, 1000}, {2, 37, 5}, {1, I, H}}) {
    auto x = randn(size_t(n * k));
    auto w = randn_bf16(size_t(rows * k));
    std::vector<float> y_cpu(size_t(n * rows));
    cpu_.matmul(y_cpu.data(), x.data(), w.data(), n, k, rows);
    auto dx = up(x);
    auto dw = up(w);
    auto dy = gpu_->zeros<float>(size_t(n * rows));
    gpu_->matmul(dy.data(), dx.data(), dw.data(), n, k, rows);
    expect_close(down(dy), y_cpu, "matmul");
  }
}

// int8 weights. The GPU is weight-only, so its exact definition is the fp32 matmul over
// the dequantized matrix float(q) * scale; only the summation order differs.
TEST_F(CudaOps, MatmulInt8) {
  // vectorized path (k % 512 == 0) for decode and a batch, down_proj's k, and the scalar path (k = 192)
  for (auto [n, k, rows] : {std::tuple{1, H, qkv_dim}, {3, H, 1000}, {1, I, H}, {2, 192, 5}}) {
    auto x = randn(size_t(n * k));
    auto w = randn_bf16(size_t(rows * k));
    std::vector<int8_t> q(w.size());
    std::vector<float> s(size_t(rows * (k / kQuantGroup)));
    cpu::quantize_int8(w.data(), rows, k, q.data(), s.data());
    std::vector<float> deq(w.size());
    for (size_t i = 0; i < deq.size(); ++i) deq[i] = float(q[i]) * s[i / kQuantGroup];  // rows*k/64 groups in order
    std::vector<float> y_cpu(size_t(n * rows));
    cpu::matmul(y_cpu.data(), x.data(), deq.data(), n, k, rows, pool_);
    auto dx = up(x);
    auto dq = up(q);
    auto ds = up(s);
    auto dy = gpu_->zeros<float>(size_t(n * rows));
    gpu_->matmul(dy.data(), dx.data(), WeightView{WeightFormat::kInt8, nullptr, dq.data(), ds.data()}, n, k, rows);
    expect_close(down(dy), y_cpu, "matmul int8");
  }
}

// int4 weights: weight-only on the GPU, so again the reference is fp32 over float(q) * scale.
TEST_F(CudaOps, MatmulInt4) {
  // vectorized path (k % 1024 == 0) for decode, a batch and down_proj's k; the scalar path (k = 192)
  for (auto [n, k, rows] : {std::tuple{1, H, qkv_dim}, {3, H, 1000}, {1, I, H}, {2, 192, 5}}) {
    auto x = randn(size_t(n * k));
    auto w = randn_bf16(size_t(rows * k));
    std::vector<uint8_t> q(w.size() / 2);
    std::vector<float> s(size_t(rows * (k / kQuant4Group)));
    cpu::quantize_int4(w.data(), rows, k, q.data(), s.data());
    std::vector<int8_t> unpacked(w.size());
    cpu::unpack_int4(q.data(), rows, k, unpacked.data());
    std::vector<float> deq(w.size());
    for (size_t i = 0; i < deq.size(); ++i) deq[i] = float(unpacked[i]) * s[i / kQuant4Group];
    std::vector<float> y_cpu(size_t(n * rows));
    cpu::matmul(y_cpu.data(), x.data(), deq.data(), n, k, rows, pool_);
    auto dx = up(x);
    auto dq = up(q);
    auto ds = up(s);
    auto dy = gpu_->zeros<float>(size_t(n * rows));
    WeightView v{WeightFormat::kInt4};
    v.q4 = dq.data();
    v.scale = ds.data();
    gpu_->matmul(dy.data(), dx.data(), v, n, k, rows);
    expect_close(down(dy), y_cpu, "matmul int4");
  }
}

TEST_F(CudaOps, EmbedRmsNormAddSiluMul) {
  const int n = 3, vocab = 50;
  auto table = randn_bf16(size_t(vocab * H));
  std::vector<int> tokens = {7, 0, 49};
  std::vector<float> x_cpu(size_t(n * H));
  cpu_.embed(x_cpu.data(), table.data(), tokens.data(), n, H);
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
  // Paged layout: sequence A has 9 tokens cached and adds 2; sequence B has 20 and adds 1.
  // Page size 4 so the tables have several, shuffled pages: A = [5, 0, 7], B = [2, 6, 1, 4, 3, 8].
  const int n = 3, P = 4, num_pages = 9, half = d / 2, kv_dim = hkv * d;
  const std::vector<int> pages = {5, 0, 7, 2, 6, 1, 4, 3, 8}, pos = {9, 10, 20}, off = {0, 0, 3};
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
  const KvLayout cpu_kv{pos.data(), slot.data(), off.data(), pages.data(), P, 21, num_pages * P};
  const KvLayout gpu_kv{dpos.data(), dslot.data(), doff.data(), dpages.data(), P, 21, num_pages * P};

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

  std::vector<float> ctx(size_t(n * hq * d));
  cpu_.attention(ctx.data(), qkv.data(), qkv_dim, kc.data(), vc.data(), n, cpu_kv, hq, hkv, d);
  auto dctx = gpu_->zeros<float>(ctx.size());
  gpu_->attention(dctx.data(), dqkv.data(), qkv_dim, dkc.data(), dvc.data(), n, gpu_kv, hq, hkv, d);
  expect_close(down(dctx), ctx, "attention");
}

}  // namespace
}  // namespace pllm
