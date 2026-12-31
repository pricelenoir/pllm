// CPU backend for Qwen3<Backend>. Memory is ordinary host memory, and every op is a thin call into kernels.h.
// This file is also the reference list of ops a CUDA backend must provide.
#pragma once
#include <atomic>
#include <bit>
#include <cstdint>
#include <cstring>
#include <utility>
#include <vector>

#include "core/digest.h"
#include "core/thread_pool.h"
#include "kernels/cpu/kernels.h"

namespace pllm {

class CpuBackend {
 public:
  static constexpr const char* kName = "cpu";
  static constexpr bool kHostMemory = true;  // buffers are directly readable by the caller
  static constexpr int kMaxChunk = 64;       // tokens per forward pass
  static constexpr bool kBf16Kv = true;      // KV cache can be bf16
  static constexpr int kWidthMultiple = 1;   // a bf16 matrix can have any k
  template <class T> using Buffer = std::vector<T>;

  explicit CpuBackend(ThreadPool& pool) : pool_(pool) {}

  // ---- memory ----
  template <class T> Buffer<T> upload(std::vector<T>&& host) { return std::move(host); }  // no copy
  template <class T> Buffer<T> zeros(size_t n) { return Buffer<T>(n, T{}); }
  // Weights arrive row-major. The CPU kernels read bf16 with 32 rows side by side, and int8/int4 in 4-row blocks interleaved 4 bytes at a time.
  void prepare_bf16(std::vector<uint16_t>& w, int rows, int k) {
    std::vector<uint16_t> out((size_t(rows) + 31) / 32 * 32 * size_t(k));
    cpu::interleave_bf16(w.data(), rows, k, out.data());
    w = std::move(out);
  }
  void prepare_int8(std::vector<int8_t>& q8, std::vector<float>& scale, int rows, int k) {
    std::vector<int8_t> q(q8.size());
    std::vector<float> s(scale.size());
    cpu::interleave_int8(q8.data(), scale.data(), rows, k, q.data(), s.data());
    q8 = std::move(q);
    scale = std::move(s);
  }
  void prepare_int4(std::vector<uint8_t>& q4, std::vector<float>& scale, int rows, int k) {
    std::vector<uint8_t> q(q4.size());
    std::vector<float> s(scale.size());
    cpu::interleave_int4(q4.data(), scale.data(), rows, k, q.data(), s.data());
    q4 = std::move(q);
    scale = std::move(s);
  }
  void to_host(float* dst, const float* src, size_t n) const { std::memcpy(dst, src, n * sizeof(float)); }
  void write(int* dst, const int* src, size_t n) const { std::memcpy(dst, src, n * sizeof(int)); }  // host -> backend

  // ---- ops (shapes: kernels.h) ----
  void embed(float* x, const uint16_t* table, const int* tokens, int n, int dim) { cpu::embed(x, table, tokens, n, dim); }
  void rmsnorm(float* y, const float* x, const float* w, int rows, int dim, float eps) {
    for (int r = 0; r < rows; ++r) cpu::rmsnorm(y + size_t(r) * size_t(dim), x + size_t(r) * size_t(dim), w, dim, eps);
  }
  void matmul(float* y, const float* x, const uint16_t* w, int n, int k, int rows) { cpu::matmul(y, x, w, n, k, rows, pool_); }
  void matmul(float* y, const float* x, const WeightView& w, int n, int k, int rows) {  // by format
    switch (w.format) {
      case WeightFormat::kInt8: return cpu::matmul(y, x, w.q, w.scale, n, k, rows, pool_);
      case WeightFormat::kInt4: return cpu::matmul(y, x, w.q4, w.scale, n, k, rows, pool_);
      case WeightFormat::kBf16: return cpu::matmul(y, x, w.bf16, n, k, rows, pool_);
    }
  }
  void head_rmsnorm(float* qkv, int n, int stride, int hq, int hk, int d, const float* qn, const float* kn, float eps) {
    cpu::head_rmsnorm(qkv, n, stride, hq, hk, d, qn, kn, eps);
  }
  void rope_angles(float* cos, float* sin, const float* inv_freq, const int* pos, int n, int half) {
    cpu::rope_angles(cos, sin, inv_freq, pos, n, half);
  }
  template <class T>  // T: float or uint16_t (bf16) K/V pools
  void rope_store(float* qkv, int n, int stride, int hq, int hkv, int d, const float* cos, const float* sin,
                  T* k_pool, T* v_pool, const KvLayout& kv) {
    cpu::rope_store(qkv, n, stride, hq, hkv, d, cos, sin, k_pool, v_pool, kv);
  }
  template <class T>
  void attention(float* ctx, const float* qkv, int stride, const T* k_pool, const T* v_pool, int n,
                 const KvLayout& kv, int hq, int hkv, int d) {
    size_t need = size_t(n) * size_t(hq) * size_t(kv.max_len);
    if (scratch_.size() < need) scratch_.resize(need);  // grows to its maximum once, then rarely reallocates
    cpu::attention(ctx, qkv, stride, k_pool, v_pool, n, kv, hq, hkv, d, scratch_.data(), pool_);
  }
  void silu_mul(float* act, const float* gate_up, int n, int inter) {
    // Tokens in parallel for batches (elementwise, so no bits change); one token isn't worth a fork/join.
    pool_.parallel_for(size_t(n), 1, [&](size_t b, size_t e) {
      for (size_t t = b; t < e; ++t) {
        const float* gu = gate_up + t * size_t(2 * inter);  // [gate (inter) | up (inter)]
        cpu::silu_mul(act + t * size_t(inter), gu, gu + inter, inter);
      }
    });
  }
  // x += dx, then y = rmsnorm(x): one kernel launch on a GPU.
  void add_rmsnorm(float* y, float* x, const float* dx, const float* w, int rows, int dim, float eps) {
    add(x, dx, size_t(rows) * size_t(dim));
    rmsnorm(y, x, w, rows, dim, eps);
  }
  void add(float* y, const float* x, size_t count) { cpu::add(y, x, int(count)); }
  void argmax(int* out, const float* x, int rows, int dim) {
    for (int r = 0; r < rows; ++r) out[r] = cpu::argmax(x + size_t(r) * size_t(dim), dim);
  }
  void digest(uint64_t* out, const float* x, int rows, int dim) {  // core/digest.h, one per row
    for (int r = 0; r < rows; ++r) {
      std::atomic<uint64_t> total{0};
      pool_.parallel_for(size_t(dim), 8192, [&, row = x + size_t(r) * size_t(dim)](size_t b, size_t e) {
        uint64_t sum = 0;
        for (size_t i = b; i < e; ++i) sum += digest_term(uint32_t(i), std::bit_cast<uint32_t>(row[i]));
        total += sum;
      });
      out[r] = total;
    }
  }

 private:
  ThreadPool& pool_;
  std::vector<float> scratch_;  // attention scores
};

}  // namespace pllm
