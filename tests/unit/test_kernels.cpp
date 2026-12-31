#include "kernels/cpu/kernels.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <numeric>
#include <random>
#include <vector>

#include "core/bf16.h"

namespace pllm {
namespace {

std::vector<float> randn(size_t n, uint32_t seed, float scale = 1.0f) {
  std::mt19937 rng(seed);
  std::normal_distribution<float> d(0.0f, scale);
  std::vector<float> v(n);
  for (auto& x : v) x = d(rng);
  return v;
}

double max_rel_err(const std::vector<float>& a, const std::vector<double>& ref) {
  double mx = 0, scale = 0;
  for (size_t i = 0; i < a.size(); ++i) {
    mx = std::max(mx, std::fabs(a[i] - ref[i]));
    scale = std::max(scale, std::fabs(ref[i]));
  }
  return mx / std::max(scale, 1e-30);
}

TEST(Kernels, DotHandlesTails) {
  for (int k : {1, 15, 16, 17, 100, 1024}) {
    auto a = randn(size_t(k), 1), b = randn(size_t(k), 2);
    double ref = 0;
    for (int i = 0; i < k; ++i) ref += double(a[size_t(i)]) * b[size_t(i)];
    EXPECT_NEAR(cpu::dot(a.data(), b.data(), k), ref, 1e-4 * std::sqrt(double(k))) << k;
  }
}

// Random bf16 weights: truncate random fp32 values to their top 16 bits.
std::vector<uint16_t> randn_bf16(size_t n, uint32_t seed) {
  auto f = randn(n, seed);
  std::vector<uint16_t> w(n);
  for (size_t i = 0; i < n; ++i) w[i] = uint16_t(std::bit_cast<uint32_t>(f[i]) >> 16);
  return w;
}

std::vector<uint16_t> interleaved(const std::vector<uint16_t>& w, int rows, int k) {
  std::vector<uint16_t> out(size_t((rows + 31) / 32 * 32 * k));
  cpu::interleave_bf16(w.data(), rows, k, out.data());
  return out;
}

TEST(Kernels, MatmulBf16MatchesDoubleReference) {
  ThreadPool pool(4);
  // One token and batches, rows that aren't a multiple of 32, and columns that aren't a multiple of 4.
  for (auto [n, k, rows] : {std::tuple{1, 1024, 4096}, {5, 1024, 1000}, {3, 37, 17}, {64, 128, 33}, {1, 37, 5}}) {
    auto x = randn(size_t(n * k), 3);
    auto w = randn_bf16(size_t(rows * k), 4);
    std::vector<float> y(size_t(n * rows));
    cpu::matmul(y.data(), x.data(), interleaved(w, rows, k).data(), n, k, rows, pool);
    std::vector<double> ref(y.size());
    for (int t = 0; t < n; ++t)
      for (int r = 0; r < rows; ++r) {
        double s = 0;
        for (int i = 0; i < k; ++i) s += double(x[size_t(t * k + i)]) * bf16_to_f32(w[size_t(r * k + i)]);
        ref[size_t(t * rows + r)] = s;
      }
    EXPECT_LT(max_rel_err(y, ref), 1e-5) << n << "x" << k << "x" << rows;
  }
}

// The definition, bit for bit: sections of 64 columns, each a chain of fused steps from 0, added in order. Every tile shape.
TEST(Kernels, MatmulBf16AddsInSections) {
  ThreadPool pool(4);
  for (auto [k, rows] : {std::pair{1024, 96}, {1024 + 7, 64 + 3}, {64, 41}, {3072, 8}, {37, 17}})
    for (int n : {1, 2, 3, 4, 7, 8, 15, 64}) {
      auto x = randn(size_t(n * k), 8);
      auto w = randn_bf16(size_t(rows * k), 9);
      std::vector<float> y(size_t(n * rows));
      cpu::matmul(y.data(), x.data(), interleaved(w, rows, k).data(), n, k, rows, pool);
      for (int t = 0; t < n; ++t)
        for (int r = 0; r < rows; ++r) {
          float total = 0;
          for (int s = 0; s < k; s += 64) {
            float sum = 0;
            for (int i = s; i < std::min(s + 64, k); ++i) sum = std::fma(x[size_t(t * k + i)], bf16_to_f32(w[size_t(r * k + i)]), sum);
            total += sum;
          }
          ASSERT_EQ(y[size_t(t * rows + r)], total) << n << "x" << k << "x" << rows << ": " << t << "," << r;
        }
    }
}

// Batch invariance: a token's matmul output is bit-identical whether it is computed alone, in a batch of 7 (tiles
// of 4, 2 and 1 tokens), or with a different thread count (different row splits).
TEST(Kernels, MatmulIsBatchInvariant) {
  ThreadPool pool4(4), pool3(3);
  const int n = 7, k = 1024 + 5, rows = 333;
  auto x = randn(size_t(n * k), 15);
  auto w = interleaved(randn_bf16(size_t(rows * k), 16), rows, k);
  std::vector<float> batch(size_t(n * rows)), batch3(batch.size()), one(static_cast<size_t>(rows));
  cpu::matmul(batch.data(), x.data(), w.data(), n, k, rows, pool4);
  cpu::matmul(batch3.data(), x.data(), w.data(), n, k, rows, pool3);
  EXPECT_EQ(batch, batch3);
  for (int t = 0; t < n; ++t) {
    cpu::matmul(one.data(), x.data() + size_t(t * k), w.data(), 1, k, rows, pool4);
    for (int r = 0; r < rows; ++r) ASSERT_EQ(batch[size_t(t * rows + r)], one[size_t(r)]) << t << " " << r;
  }
}

TEST(Kernels, RmsNorm) {
  const int dim = 1024;
  auto x = randn(dim, 5, 3.0f), w = randn(dim, 6);
  std::vector<float> y(dim);
  cpu::rmsnorm(y.data(), x.data(), w.data(), dim, 1e-6f);
  double ss = 0;
  for (float v : x) ss += double(v) * v;
  double inv = 1.0 / std::sqrt(ss / dim + 1e-6);
  std::vector<double> ref(dim);
  for (int i = 0; i < dim; ++i) ref[size_t(i)] = w[size_t(i)] * x[size_t(i)] * inv;
  EXPECT_LT(max_rel_err(y, ref), 1e-5);
  cpu::rmsnorm(x.data(), x.data(), w.data(), dim, 1e-6f);  // in place
  EXPECT_EQ(x, y);
}

TEST(Kernels, RopeRotateHalf) {
  const int d = 128, half = d / 2;
  auto x = randn(d, 7);
  auto orig = x;
  std::vector<float> c(half), s(half);
  const int pos = 37;
  for (int i = 0; i < half; ++i) {
    float a = float(pos) / std::pow(1e6f, float(2 * i) / float(d));
    c[size_t(i)] = std::cos(a);
    s[size_t(i)] = std::sin(a);
  }
  cpu::rope(x.data(), c.data(), s.data(), d);
  for (int i = 0; i < half; ++i) {
    // Pair (i, i + d/2) rotated as a 2-D vector: [x1, x2] -> [x1 c - x2 s, x2 c + x1 s]
    float x1 = orig[size_t(i)], x2 = orig[size_t(i + half)];
    EXPECT_NEAR(x[size_t(i)], x1 * c[size_t(i)] - x2 * s[size_t(i)], 1e-6);
    EXPECT_NEAR(x[size_t(i + half)], x2 * c[size_t(i)] + x1 * s[size_t(i)], 1e-6);
    // Rotation preserves the length of each pair.
    EXPECT_NEAR(std::hypot(x[size_t(i)], x[size_t(i + half)]), std::hypot(x1, x2), 1e-5);
  }
  // Position 0 is the identity rotation.
  auto y = orig;
  std::vector<float> one(half, 1.0f), zero(half, 0.0f);
  cpu::rope(y.data(), one.data(), zero.data(), d);
  EXPECT_EQ(y, orig);
}

TEST(Kernels, SoftmaxStableAndNormalized) {
  std::vector<float> x = {1000.0f, 1001.0f, 999.0f, -1e30f};  // would overflow expf without max-subtraction
  cpu::softmax(x.data(), int(x.size()));
  double e0 = std::exp(-1.0), e2 = std::exp(-2.0), z = e0 + 1 + e2;
  EXPECT_NEAR(x[0], e0 / z, 1e-6);
  EXPECT_NEAR(x[1], 1 / z, 1e-6);
  EXPECT_NEAR(x[2], e2 / z, 1e-6);
  EXPECT_EQ(x[3], 0.0f);
}

TEST(Kernels, SiluMulAddArgmax) {
  std::vector<float> g = {-2.0f, 0.0f, 3.0f}, u = {1.0f, 5.0f, 2.0f}, out(3);
  cpu::silu_mul(out.data(), g.data(), u.data(), 3);
  for (int i = 0; i < 3; ++i) {
    double gi = g[size_t(i)];
    EXPECT_NEAR(out[size_t(i)], gi / (1 + std::exp(-gi)) * u[size_t(i)], 1e-6);
  }
  cpu::add(out.data(), u.data(), 3);
  EXPECT_NEAR(out[1], 5.0f, 1e-6);
  std::vector<float> a = {0.1f, 3.0f, -1.0f, 3.0f};
  EXPECT_EQ(cpu::argmax(a.data(), 4), 1);  // first maximum on ties
}

// Paged attention: K/V scattered over shuffled pages of a shared pool give bit-identical results
// to the same K/V stored contiguously. Batch: sequence A (40 tokens on pages [4, 1, 5]) contributes queries at
// positions 38 and 39; sequence B (20 tokens on pages [0, 3]) one query at position 19.
TEST(Kernels, PagedAttentionMatchesContiguous) {
  ThreadPool pool(4);
  constexpr int P = 16, hq = 4, hkv = 2, d = 32, kv_dim = hkv * d, stride = (hq + 2 * hkv) * d;
  const int lenA = 40, lenB = 20;
  const std::vector<int> pagesA = {4, 1, 5}, pagesB = {0, 3};
  auto kA = randn(size_t(lenA * kv_dim), 10), vA = randn(size_t(lenA * kv_dim), 11);
  auto kB = randn(size_t(lenB * kv_dim), 12), vB = randn(size_t(lenB * kv_dim), 13);
  auto qkv = randn(size_t(3 * stride), 14);  // only the q part of each row is read

  // Copy rows [len][kv_dim] into a head-major pool of `rows` rows per head, per a page table.
  auto scatter = [&](const std::vector<float>& src, std::vector<float>& dst, const std::vector<int>& pages, int len, int rows) {
    for (int j = 0; j < len; ++j)
      for (int h = 0; h < hkv; ++h)
        std::copy_n(src.data() + size_t(j * kv_dim + h * d), d,
                    dst.data() + size_t((h * rows + kv_row(pages.data(), 0, j, P)) * d));
  };
  // The shared pool: 6 pages, sequence rows scattered per their page tables.
  constexpr int rows = 6 * P;
  std::vector<float> kp(size_t(rows * kv_dim)), vp(kp.size());
  scatter(kA, kp, pagesA, lenA, rows), scatter(vA, vp, pagesA, lenA, rows);
  scatter(kB, kp, pagesB, lenB, rows), scatter(vB, vp, pagesB, lenB, rows);
  const std::vector<int> pos = {38, 39, 19}, off = {0, 0, 3}, pages = {4, 1, 5, 0, 3};
  std::vector<float> ctx(size_t(3 * hq * d)), scratch(size_t(3 * hq * lenA));
  const KvLayout shared{pos.data(), nullptr, off.data(), pages.data(), P, lenA, rows};
  cpu::attention(ctx.data(), qkv.data(), stride, kp.data(), vp.data(), 3, shared, hq, hkv, d, scratch.data(), pool);

  // Reference: each sequence alone in its own pool, pages in order (identity page table).
  const std::vector<int> ident = {0, 1, 2}, zero = {0, 0};
  std::vector<float> kA1(size_t(3 * P * kv_dim)), vA1(kA1.size()), kB1(size_t(2 * P * kv_dim)), vB1(kB1.size());
  scatter(kA, kA1, ident, lenA, 3 * P), scatter(vA, vA1, ident, lenA, 3 * P);
  scatter(kB, kB1, ident, lenB, 2 * P), scatter(vB, vB1, ident, lenB, 2 * P);
  std::vector<float> refA(size_t(2 * hq * d)), refB(size_t(hq * d));
  cpu::attention(refA.data(), qkv.data(), stride, kA1.data(), vA1.data(), 2,
                 KvLayout{pos.data(), nullptr, zero.data(), ident.data(), P, lenA, 3 * P}, hq, hkv, d, scratch.data(), pool);
  cpu::attention(refB.data(), qkv.data() + 2 * stride, stride, kB1.data(), vB1.data(), 1,
                 KvLayout{pos.data() + 2, nullptr, zero.data(), ident.data(), P, lenB, 2 * P}, hq, hkv, d, scratch.data(), pool);
  for (size_t i = 0; i < refA.size(); ++i) ASSERT_EQ(ctx[i], refA[i]) << i;
  for (size_t i = 0; i < refB.size(); ++i) ASSERT_EQ(ctx[refA.size() + i], refB[i]) << i;

  // One (token, KV head) per work item, so 1 thread gives the same bits as 4.
  ThreadPool one(1);
  std::vector<float> ctx1(ctx.size());
  cpu::attention(ctx1.data(), qkv.data(), stride, kp.data(), vp.data(), 3, shared, hq, hkv, d, scratch.data(), one);
  EXPECT_EQ(ctx1, ctx);
}

// The sums run over blocks of 64 positions, which don't have to coincide with pages: the page size never changes the bits.
TEST(Kernels, AttentionDoesNotDependOnThePageSize) {
  ThreadPool pool(3);
  constexpr int hq = 4, hkv = 2, d = 32, stride = (hq + 2 * hkv) * d, len = 1000, rows = 1200;
  const auto k = randn(size_t(rows * hkv * d), 50), v = randn(k.size(), 51), qkv = randn(size_t(stride), 52);
  std::vector<int> pages(rows);
  std::iota(pages.begin(), pages.end(), 0);
  const int pos = len - 1, off = 0;
  std::vector<float> ctx[3], scratch(size_t(hq * len));
  int i = 0;
  for (const int P : {16, 24, 100}) {
    ctx[i].resize(size_t(hq * d));
    cpu::attention(ctx[i++].data(), qkv.data(), stride, k.data(), v.data(), 1, KvLayout{&pos, nullptr, &off, pages.data(), P, len, rows}, hq, hkv, d,
                   scratch.data(), pool);
  }
  EXPECT_EQ(ctx[1], ctx[0]);
  EXPECT_EQ(ctx[2], ctx[0]);
}

// Attention against a double-precision reference, with groups of 3 query heads per KV head (Qwen3-14B has 5), so the
// work item runs one 2-head pass and one 1-head pass (attn_v<2> and attn_v<1>). Two tokens of one sequence on shuffled
// pages of a head-major pool.
TEST(Kernels, AttentionOddGroupMatchesReference) {
  ThreadPool pool(3);
  constexpr int P = 16, hq = 6, hkv = 2, d = 32, group = hq / hkv, stride = (hq + 2 * hkv) * d, len = 1100;
  constexpr int rows = 70 * P;
  std::vector<int> pages(70);
  std::iota(pages.rbegin(), pages.rend(), 0);  // in reverse
  const std::vector<int> pos = {36, len - 1}, off = {0, 0};
  auto kp = randn(size_t(rows * hkv * d), 40), vp = randn(kp.size(), 41), qkv = randn(size_t(2 * stride), 42);
  std::vector<float> ctx(size_t(2 * hq * d)), scratch(size_t(2 * hq * len));
  cpu::attention(ctx.data(), qkv.data(), stride, kp.data(), vp.data(), 2,
                 KvLayout{pos.data(), nullptr, off.data(), pages.data(), P, len, rows}, hq, hkv, d, scratch.data(), pool);
  for (int t = 0; t < 2; ++t)
    for (int h = 0; h < hq; ++h) {
      const int kvh = h / group, n = pos[size_t(t)] + 1;
      auto at = [&](const std::vector<float>& pool_, int p, int i) {
        return double(pool_[size_t((kvh * rows + kv_row(pages.data(), 0, p, P)) * d + i)]);
      };
      std::vector<double> w(static_cast<size_t>(n));
      double mx = -1e300, sum = 0;
      for (int p = 0; p < n; ++p) {
        double dot = 0;
        for (int i = 0; i < d; ++i) dot += double(qkv[size_t(t * stride + h * d + i)]) * at(kp, p, i);
        w[size_t(p)] = dot / std::sqrt(double(d)), mx = std::max(mx, w[size_t(p)]);
      }
      for (auto& x : w) sum += (x = std::exp(x - mx));
      std::vector<double> ref(static_cast<size_t>(d));
      for (int i = 0; i < d; ++i) {
        for (int p = 0; p < n; ++p) ref[size_t(i)] += w[size_t(p)] / sum * at(vp, p, i);
      }
      const std::vector<float> got(ctx.begin() + (t * hq + h) * d, ctx.begin() + (t * hq + h + 1) * d);
      EXPECT_LT(max_rel_err(got, ref), 1e-5) << "token " << t << " head " << h;
    }
}

// bf16 K/V. Rounding: f32_to_bf16 must pick the nearer of the two bf16 neighbours, ties to the even one (PyTorch's
// rule), checked against a reference that measures both distances in double. Storage and attention: rope_store into a
// bf16 pool stores exactly the rounded fp32 values, and attention over that pool gives the same bits as fp32 attention
// over a pool holding the rounded values (widening is exact; the arithmetic is shared).
TEST(Kernels, Bf16KvRoundingAndAttention) {
  auto ref_bf16 = [](float x) {
    const uint16_t lo = uint16_t(std::bit_cast<uint32_t>(x) >> 16), hi = uint16_t(lo + 1);  // toward zero, away
    const double dl = std::fabs(double(bf16_to_f32(lo)) - x), dh = std::fabs(double(bf16_to_f32(hi)) - x);
    return dl < dh ? lo : dh < dl ? hi : (lo % 2 == 0 ? lo : hi);
  };
  for (float x : randn(100000, 31, 100.0f)) ASSERT_EQ(f32_to_bf16(x), ref_bf16(x)) << x;
  EXPECT_EQ(f32_to_bf16(1.0f + 0x1p-8f), 0x3f80);       // tie between 1 and 1 + 2^-7: to the even (1)
  EXPECT_EQ(f32_to_bf16(1.0f + 3 * 0x1p-8f), 0x3f82);   // tie: to the even (1 + 2^-6)
  EXPECT_EQ(f32_to_bf16(-1.0f - 0x1p-8f), 0xbf80);
  EXPECT_EQ(f32_to_bf16(2.0f - 0x1p-9f), 0x4000);       // rounds up into the next binade
  EXPECT_EQ(f32_to_bf16(3.4028235e38f), 0x7f80);        // FLT_MAX rounds to inf, like PyTorch
  EXPECT_EQ(f32_to_bf16(-0.0f), 0x8000);
  EXPECT_TRUE(std::isnan(bf16_to_f32(f32_to_bf16(std::nanf("")))));

  ThreadPool pool(4);
  constexpr int P = 16, hq = 4, hkv = 2, d = 32, kv_dim = hkv * d, stride = (hq + 2 * hkv) * d, n = 3, len = 40;
  const std::vector<int> pages = {2, 0, 1}, slot = {37, 38, 39}, pos = {37, 38, 39}, off = {0, 0, 0};
  // Positions 0..36 already in the pool; rope_store writes the 3 new tokens at 37..39 (page 1, rows 5..7).
  auto qkv = randn(size_t(n * stride), 32, 3.0f);
  std::vector<float> cos(size_t(n * d / 2)), sin(cos.size());
  for (size_t i = 0; i < cos.size(); ++i) cos[i] = std::cos(0.1f * float(i)), sin[i] = std::sin(0.1f * float(i));
  auto k32 = randn(size_t(3 * P * kv_dim), 33), v32 = randn(k32.size(), 34);
  std::vector<uint16_t> k16(k32.size()), v16(k32.size());
  for (size_t i = 0; i < k32.size(); ++i) {
    k16[i] = f32_to_bf16(k32[i]), v16[i] = f32_to_bf16(v32[i]);
    k32[i] = bf16_to_f32(k16[i]), v32[i] = bf16_to_f32(v16[i]);  // the fp32 pool holds the rounded values
  }
  std::vector<int> rows(n);
  for (int t = 0; t < n; ++t) rows[size_t(t)] = kv_row(pages.data(), 0, slot[size_t(t)], P);
  const KvLayout kv{pos.data(), rows.data(), off.data(), pages.data(), P, len, 3 * P};
  auto qkv32 = qkv, qkv16 = qkv;
  cpu::rope_store(qkv32.data(), n, stride, hq, hkv, d, cos.data(), sin.data(), k32.data(), v32.data(), kv);
  cpu::rope_store(qkv16.data(), n, stride, hq, hkv, d, cos.data(), sin.data(), k16.data(), v16.data(), kv);
  ASSERT_EQ(qkv16, qkv32);
  for (int t = 0; t < n; ++t)
    for (int h = 0; h < hkv; ++h)
      for (int i = 0; i < d; ++i) {
        const size_t at = size_t((h * kv.rows + rows[size_t(t)]) * d + i);  // head-major pool
        ASSERT_EQ(k32[at], qkv32[size_t(t * stride + (hq + h) * d + i)]) << t << "," << h << "," << i;
        ASSERT_EQ(v32[at], qkv32[size_t(t * stride + (hq + hkv + h) * d + i)]) << t << "," << h << "," << i;
        ASSERT_EQ(k16[at], f32_to_bf16(k32[at])) << t << "," << i;
        ASSERT_EQ(v16[at], f32_to_bf16(v32[at])) << t << "," << i;
        k32[at] = bf16_to_f32(k16[at]), v32[at] = bf16_to_f32(v16[at]);  // fp32 pool: rounded, for the comparison
      }
  std::vector<float> ctx32(size_t(n * hq * d)), ctx16(ctx32.size()), scratch(size_t(n * hq * len));
  cpu::attention(ctx32.data(), qkv32.data(), stride, k32.data(), v32.data(), n, kv, hq, hkv, d, scratch.data(), pool);
  cpu::attention(ctx16.data(), qkv16.data(), stride, k16.data(), v16.data(), n, kv, hq, hkv, d, scratch.data(), pool);
  EXPECT_EQ(ctx16, ctx32);
}

// softmax uses a hand-vectorized exp (kernels.cpp exp4): it must match a double-precision softmax to ~1e-6,
// including scores far below the max (clamped, ~0), a vocabulary-sized row, and lengths that aren't a multiple of 4.
TEST(Kernels, SoftmaxMatchesDouble) {
  for (int n : {1, 3, 7, 130, 151936}) {
    std::vector<float> x(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i) x[size_t(i)] = float(i % 97) * -0.37f + (i % 5 == 0 ? -150.0f : 0.0f) + (i == n / 2 ? 9.0f : 0.0f);
    std::vector<double> ref(x.begin(), x.end());
    const double mx = *std::max_element(ref.begin(), ref.end());
    double sum = 0;
    for (double& v : ref) sum += (v = std::exp(v - mx));
    cpu::softmax(x.data(), n);
    double worst = 0;
    for (int i = 0; i < n; ++i) worst = std::max(worst, std::abs(double(x[size_t(i)]) - ref[size_t(i)] / sum));
    EXPECT_LE(worst, 1e-6) << "n=" << n;
  }
}

// int8 weights: quantization error is at most half a step per weight, and an outlier coarsens only its
// own 64-weight group. k = 192 gives 3 groups per row.
TEST(Kernels, Int8QuantizeRoundTrip) {
  const int rows = 5, k = 192;
  std::mt19937 rng(3);
  std::normal_distribution<float> d(0.0f, 0.05f);
  std::vector<uint16_t> w(size_t(rows * k));
  for (auto& v : w) v = uint16_t(std::bit_cast<uint32_t>(d(rng)) >> 16);  // fp32 -> bf16 by truncation
  w[7] = uint16_t(std::bit_cast<uint32_t>(3.0f) >> 16);                  // an outlier only affects its group
  std::vector<int8_t> q(w.size());
  std::vector<float> s(size_t(rows * k / kQuantGroup));
  cpu::quantize_int8(w.data(), rows, k, q.data(), s.data());
  for (int r = 0; r < rows; ++r)
    for (int i = 0; i < k; ++i) {
      const float sc = s[size_t(r * (k / kQuantGroup) + i / kQuantGroup)];
      const float back = float(q[size_t(r * k + i)]) * sc;
      EXPECT_LE(std::abs(back - bf16_to_f32(w[size_t(r * k + i)])), sc * 0.5f + 1e-7f) << r << "," << i;
    }
  EXPECT_GT(s[0], 10 * s[1]);  // group 0 of row 0 holds the outlier; group 1 doesn't
}

// The CPU int8 path (W8A8): quantize activations per group, int dot products, groups added with fma in order, and
// for outlier groups a second int dot on the residual block. It must equal a plain reference of exactly those steps
// bit for bit, be batch-invariant, and stay close to the fp32 product (quantization error only).
// The kernel reads the blocks4x4 layout, the reference the row-major one, so this also checks interleave_int8.
// rows = 36: 9 blocks split unevenly over 3 threads.
TEST(Kernels, Int8MatmulMatchesReferenceAndIsBatchInvariant) {
  const int rows = 36, k = 192, groups = k / kQuantGroup;
  ThreadPool pool(3);
  std::mt19937 rng(9);
  std::normal_distribution<float> d(0.0f, 1.0f);
  std::vector<uint16_t> w(size_t(rows * k));
  for (auto& v : w) v = uint16_t(std::bit_cast<uint32_t>(d(rng) * 0.1f) >> 16);
  std::vector<int8_t> q(w.size());
  std::vector<float> s(size_t(rows * groups));
  cpu::quantize_int8(w.data(), rows, k, q.data(), s.data());
  std::vector<int8_t> qi(q.size());
  std::vector<float> si(s.size());
  cpu::interleave_int8(q.data(), s.data(), rows, k, qi.data(), si.data());
  // n = 9: two full 4-token tiles + a 1-token tail; n = 2 and 5: 2- and 1-token tails.
  for (int n : {1, 2, 5, 9}) {
    std::vector<float> x(size_t(n * k)), y(size_t(n * rows)), ref(size_t(n * rows)), exact(size_t(n * rows));
    for (auto& v : x) v = d(rng);
    x[size_t(k - 3)] = 40.0f;  // a "massive activation" in token 0's last group: that group gets a residual pass
    if (n > 2) x[size_t(2 * k + 70)] = -55.0f;  // token 2, group 1: a tile with outlier and normal lanes
    cpu::matmul(y.data(), x.data(), qi.data(), si.data(), n, k, rows, pool);
    std::vector<int8_t> xq(x.size()), xq2(x.size());
    std::vector<float> xs(size_t(n * groups)), xs2(xs.size());
    cpu::quantize_rows(x.data(), n, k, xq.data(), xs.data(), xq2.data(), xs2.data());
    EXPECT_GT(xs2[size_t(groups - 1)], 0.0f);  // the residual pass is exercised
    for (int t = 0; t < n; ++t)
      for (int r = 0; r < rows; ++r) {
        float acc = 0;
        double e = 0;
        for (int g = 0; g < groups; ++g) {
          int32_t d1 = 0, d2 = 0;
          for (int i = g * kQuantGroup; i < (g + 1) * kQuantGroup; ++i) {
            d1 += int32_t(xq[size_t(t * k + i)]) * q[size_t(r * k + i)];
            d2 += int32_t(xq2[size_t(t * k + i)]) * q[size_t(r * k + i)];
          }
          const float ws = s[size_t(r * groups + g)], a1 = xs[size_t(t * groups + g)], a2 = xs2[size_t(t * groups + g)];
          acc = std::fma(float(d1), a1 * ws, acc);
          if (a2 > 0) acc = std::fma(float(d2), a2 * ws, acc);
        }
        for (int i = 0; i < k; ++i) e += double(x[size_t(t * k + i)]) * bf16_to_f32(w[size_t(r * k + i)]);
        ref[size_t(t * rows + r)] = acc;
        exact[size_t(t * rows + r)] = float(e);
      }
    EXPECT_EQ(y, ref) << "n=" << n;
    double worst = 0, mag = 0;
    for (size_t i = 0; i < y.size(); ++i) { worst = std::max(worst, double(std::abs(y[i] - exact[i]))); mag = std::max(mag, double(std::abs(exact[i]))); }
    EXPECT_LE(worst / mag, 0.03) << "n=" << n;  // int8 x int8 vs fp32: quantization error only
    if (n > 1) {
      std::vector<float> one(static_cast<size_t>(rows));
      cpu::matmul(one.data(), x.data() + k, qi.data(), si.data(), 1, k, rows, pool);
      EXPECT_TRUE(std::equal(one.begin(), one.end(), y.begin() + rows)) << "n=" << n;
    }
  }
}

// Activation quantization: a group with a massive value gets a residual block, and the two passes
// together reconstruct every value to within max|x| / 64,516 (one pass alone: max|x| / 254). Ordinary groups have
// scale2 = 0 and an all-zero residual block.
TEST(Kernels, ActivationResidualQuantization) {
  const int k = 128;
  std::mt19937 rng(21);
  std::normal_distribution<float> d(0.0f, 1.0f);
  std::vector<float> x(k);
  for (auto& v : x) v = d(rng);
  x[5] = 3658.0f;  // Qwen3's largest massive activation (down_proj input), in group 0
  std::vector<int8_t> q(k), q2(k);
  std::vector<float> s(2), s2(2);
  cpu::quantize_rows(x.data(), 1, k, q.data(), s.data(), q2.data(), s2.data());
  ASSERT_GT(s2[0], 0.0f);
  EXPECT_EQ(s2[1], 0.0f);
  for (int i = kQuantGroup; i < k; ++i) EXPECT_EQ(q2[size_t(i)], 0);
  float worst = 0, worst1 = 0;
  for (int i = 0; i < kQuantGroup; ++i) {
    const float one = float(q[size_t(i)]) * s[0], two = one + float(q2[size_t(i)]) * s2[0];
    worst = std::max(worst, std::abs(two - x[size_t(i)]));
    worst1 = std::max(worst1, std::abs(one - x[size_t(i)]));
  }
  EXPECT_LE(worst, 3658.0f / 64516.0f * 1.01f);
  EXPECT_GT(worst1, 100 * worst);  // what the second pass buys
}

// quantize_rows is NEON-vectorized; it must give exactly the scalar definition's bits: rows of normal
// values, planted outliers of every size (residual pass), an all-zero group, and values that land on .5 after scaling.
TEST(Kernels, QuantizeRowsMatchesScalarDefinition) {
  const int n = 7, k = 512, groups = k / kQuantGroup;
  std::mt19937 rng(22);
  std::normal_distribution<float> d(0.0f, 1.0f);
  std::vector<float> x(size_t(n * k));
  for (auto& v : x) v = d(rng) * 3.0f;
  for (int i = 0; i < 40; ++i) x[rng() % x.size()] = (rng() % 2 ? 1.0f : -1.0f) * float(21 + rng() % 4000);
  std::fill_n(x.begin() + 2 * kQuantGroup, kQuantGroup, 0.0f);
  for (int i = 0; i < kQuantGroup; ++i) x[size_t(3 * kQuantGroup + i)] = float(i - 32) * 0.5f;  // ties at x * inv
  std::vector<int8_t> q(x.size()), q2(x.size()), rq(x.size()), rq2(x.size());
  std::vector<float> s(size_t(n * groups)), s2(s.size()), rs(s.size()), rs2(s.size());
  cpu::quantize_rows(x.data(), n, k, q.data(), s.data(), q2.data(), s2.data());
  cpu::quantize_rows_reference(x.data(), n, k, rq.data(), rs.data(), rq2.data(), rs2.data());
  EXPECT_EQ(q, rq);
  EXPECT_EQ(s, rs);
  EXPECT_EQ(q2, rq2);
  EXPECT_EQ(s2, rs2);
  EXPECT_GT(std::count_if(s2.begin(), s2.end(), [](float v) { return v > 0; }), 10);
}

// int4: levels stay in [-8, 7], the packed layout round-trips, and the clipping search
// never has more squared error than plain 16-level rounding (its a = 1 candidate), group by group (32 weights).
TEST(Kernels, Int4QuantizeRoundTrip) {
  const int rows = 5, k = 192, groups = k / kQuant4Group;
  std::mt19937 rng(4);
  std::normal_distribution<float> d(0.0f, 0.05f);
  std::vector<uint16_t> w(size_t(rows * k));
  for (auto& v : w) v = uint16_t(std::bit_cast<uint32_t>(d(rng)) >> 16);
  w[9] = uint16_t(std::bit_cast<uint32_t>(0.6f) >> 16);  // an outlier: worth clipping
  std::vector<uint8_t> q(w.size() / 2);
  std::vector<float> s(size_t(rows * groups));
  cpu::quantize_int4(w.data(), rows, k, q.data(), s.data());
  std::vector<int8_t> u(w.size());
  cpu::unpack_int4(q.data(), rows, k, u.data());
  for (int r = 0; r < rows; ++r)
    for (int g = 0; g < groups; ++g) {
      const float sc = s[size_t(r * groups + g)];
      float m = 0, err = 0, err_rtn = 0;
      for (int i = 0; i < kQuant4Group; ++i) {
        const float v = bf16_to_f32(w[size_t(r * k + g * kQuant4Group + i)]);
        if (std::abs(v) > std::abs(m)) m = v;
      }
      for (int i = 0; i < kQuant4Group; ++i) {
        const size_t at = size_t(r * k + g * kQuant4Group + i);
        const float v = bf16_to_f32(w[at]), rtn_s = m / -8.0f;
        ASSERT_GE(u[at], -8);
        ASSERT_LE(u[at], 7);
        err += (v - float(u[at]) * sc) * (v - float(u[at]) * sc);
        const float rq = std::clamp(std::nearbyint(v / rtn_s), -8.0f, 7.0f);
        err_rtn += (v - rq * rtn_s) * (v - rq * rtn_s);
      }
      EXPECT_LE(err, err_rtn * (1 + 1e-5f)) << r << "," << g;
    }
}

// The int4 matmul (W4A8) must equal a plain reference of exactly its steps bit for bit: per 64-activation group, two
// exact int dots (one per 32-weight group) each added with fma and its own scale, each followed, for outlier groups,
// by the residual block's dot. It must also be batch-invariant. The reference reads the row-major layout and the kernel
// the blocks4x4 layout, so this also checks interleave_int4. rows = 36: 9 blocks of 4, split unevenly over 3 threads;
// n = 1, 2, 5, 9 cover full 4-token tiles and 1- and 2-token tails.
TEST(Kernels, Int4MatmulMatchesReferenceAndIsBatchInvariant) {
  const int rows = 36, k = 192, ag = k / kQuantGroup, wg = k / kQuant4Group;
  ThreadPool pool(3);
  std::mt19937 rng(11);
  std::normal_distribution<float> d(0.0f, 1.0f);
  std::vector<uint16_t> w(size_t(rows * k));
  for (auto& v : w) v = uint16_t(std::bit_cast<uint32_t>(d(rng) * 0.1f) >> 16);
  std::vector<uint8_t> q4(w.size() / 2);
  std::vector<float> s(size_t(rows * wg));
  cpu::quantize_int4(w.data(), rows, k, q4.data(), s.data());
  std::vector<int8_t> q(w.size());
  cpu::unpack_int4(q4.data(), rows, k, q.data());
  std::vector<uint8_t> q4i(q4.size());
  std::vector<float> si(s.size());
  cpu::interleave_int4(q4.data(), s.data(), rows, k, q4i.data(), si.data());
  for (int n : {1, 2, 5, 9}) {
    std::vector<float> x(size_t(n * k)), y(size_t(n * rows)), ref(size_t(n * rows));
    for (auto& v : x) v = d(rng);
    x[size_t(k - 3)] = 40.0f;  // > kOutlier: token 0's last activation group gets a residual pass
    if (n > 2) x[size_t(2 * k + 70)] = -55.0f;
    cpu::matmul(y.data(), x.data(), q4i.data(), si.data(), n, k, rows, pool);
    std::vector<int8_t> xq(x.size()), xq2(x.size());
    std::vector<float> xs(size_t(n * ag)), xs2(xs.size());
    cpu::quantize_rows(x.data(), n, k, xq.data(), xs.data(), xq2.data(), xs2.data());
    for (int t = 0; t < n; ++t)
      for (int r = 0; r < rows; ++r) {
        float acc = 0;
        for (int g = 0; g < ag; ++g)
          for (int h = 0; h < 2; ++h) {  // the two 32-weight groups under activation group g
            const int base = g * kQuant4Group * 2 + h * kQuant4Group;
            const float ws = s[size_t(r * wg + 2 * g + h)], a = xs[size_t(t * ag + g)], a2 = xs2[size_t(t * ag + g)];
            int32_t d1 = 0, d2 = 0;
            for (int i = 0; i < kQuant4Group; ++i) {
              d1 += int32_t(xq[size_t(t * k + base + i)]) * q[size_t(r * k + base + i)];
              d2 += int32_t(xq2[size_t(t * k + base + i)]) * q[size_t(r * k + base + i)];
            }
            acc = std::fma(float(d1), a * ws, acc);
            if (a2 > 0) acc = std::fma(float(d2), a2 * ws, acc);
          }
        ref[size_t(t * rows + r)] = acc;
      }
    EXPECT_EQ(y, ref) << "n=" << n;
    if (n > 1) {
      std::vector<float> one(static_cast<size_t>(rows));
      cpu::matmul(one.data(), x.data() + k, q4i.data(), si.data(), 1, k, rows, pool);
      EXPECT_TRUE(std::equal(one.begin(), one.end(), y.begin() + rows)) << "n=" << n;
    }
  }
}

// AWQ's column scale: quantizing w with col_scale s must equal quantizing the pre-scaled matrix w * s.
// Powers of two keep w * s exact in bf16, so the results must match bit for bit (this pins the column indexing).
TEST(Kernels, QuantizeColumnScaleEqualsPrescaledWeights) {
  const int rows = 6, k = 128;
  std::mt19937 rng(5);
  std::normal_distribution<float> d(0.0f, 0.05f);
  std::vector<uint16_t> w(size_t(rows * k)), ws(w.size());
  std::vector<float> col(static_cast<size_t>(k));
  for (int j = 0; j < k; ++j) col[size_t(j)] = std::ldexp(1.0f, int(rng() % 5) - 2);  // 1/4 .. 4
  for (int r = 0; r < rows; ++r)
    for (int j = 0; j < k; ++j) {
      const size_t i = size_t(r * k + j);
      w[i] = uint16_t(std::bit_cast<uint32_t>(d(rng)) >> 16);
      ws[i] = uint16_t(std::bit_cast<uint32_t>(bf16_to_f32(w[i]) * col[size_t(j)]) >> 16);  // exact: power of two
    }
  const size_t groups = size_t(rows * k / kQuantGroup), groups4 = size_t(rows * k / kQuant4Group);
  std::vector<int8_t> q8a(w.size()), q8b(w.size());
  std::vector<float> s8a(groups), s8b(groups);
  cpu::quantize_int8(w.data(), rows, k, q8a.data(), s8a.data(), col.data());
  cpu::quantize_int8(ws.data(), rows, k, q8b.data(), s8b.data());
  EXPECT_EQ(q8a, q8b);
  EXPECT_EQ(s8a, s8b);
  std::vector<uint8_t> q4a(w.size() / 2), q4b(w.size() / 2);
  std::vector<float> s4a(groups4), s4b(groups4);
  cpu::quantize_int4(w.data(), rows, k, q4a.data(), s4a.data(), col.data());
  cpu::quantize_int4(ws.data(), rows, k, q4b.data(), s4b.data());
  EXPECT_EQ(q4a, q4b);
  EXPECT_EQ(s4a, s4b);
}

// RoPE's angles must not depend on the system's math library. Libraries differ in the last bits of a double. That can only show after
// rounding to fp32 if a value is that close to the middle between two fp32 numbers. None is, for any position and frequency of
// Qwen3 (40,960 positions, head_dim 128, theta 1e6), so every library that is right to within 8 units in the last place agrees.
TEST(Kernels, RopeAnglesDontDependOnTheMathLibrary) {
  auto safe = [](double v) {
    double lo = v, hi = v;
    for (int i = 0; i < 8; ++i) lo = std::nextafter(lo, -INFINITY), hi = std::nextafter(hi, INFINITY);
    return float(lo) == float(hi) || v == 0 || v == 1;  // exact at 0 and 1
  };
  int unsafe = 0;
  for (int i = 0; i < 64; ++i) {
    const double power = std::pow(1e6, double(2 * i) / 128.0);
    unsafe += !safe(power);
    const float inv_freq = 1.0f / float(power);
    for (int pos = 0; pos < 40960; ++pos) {
      const double a = double(float(pos) * inv_freq);
      unsafe += !safe(std::cos(a)) + !safe(std::sin(a));
    }
  }
  EXPECT_EQ(unsafe, 0);
}

}  // namespace
}  // namespace pllm
