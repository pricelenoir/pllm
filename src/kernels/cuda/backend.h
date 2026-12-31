// CUDA backend for Qwen3<Backend>.
//
// This header is plain C++ (no CUDA syntax), so the model, engine and CLI can be compiled by the host compiler; only
// backend.cu needs nvcc. It computes in fp32 like CpuBackend, except that bf16 matmuls round their activations to bf16, the
// tensor cores' input format. int8/int4 matmuls give the CPU's bits.
#pragma once
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

#include "core/kv_layout.h"
#include "core/weights.h"

namespace pllm {

namespace cuda {  // thin wrappers over the CUDA runtime, defined in backend.cu; they abort on error
void* alloc(size_t bytes);
void release(void* p);
void copy_to_device(void* dst, const void* src, size_t bytes);
void copy_to_host(void* dst, const void* src, size_t bytes);
void zero(void* p, size_t bytes);
void wait();          // until every kernel launched so far has finished
int device_count();  // 0 if there is no usable GPU (never aborts)
}  // namespace cuda

// Owning, move-only device allocation of n elements of T.
template <class T>
class DeviceBuffer {
 public:
  using value_type = T;
  DeviceBuffer() = default;
  explicit DeviceBuffer(size_t n) : p_(static_cast<T*>(cuda::alloc(n * sizeof(T)))), n_(n) {}
  ~DeviceBuffer() { if (p_) cuda::release(p_); }
  DeviceBuffer(DeviceBuffer&& o) noexcept : p_(std::exchange(o.p_, nullptr)), n_(std::exchange(o.n_, 0)) {}
  DeviceBuffer& operator=(DeviceBuffer&& o) noexcept {
    if (this != &o) {
      if (p_) cuda::release(p_);
      p_ = std::exchange(o.p_, nullptr);
      n_ = std::exchange(o.n_, 0);
    }
    return *this;
  }
  DeviceBuffer(const DeviceBuffer&) = delete;
  DeviceBuffer& operator=(const DeviceBuffer&) = delete;
  T* data() const { return p_; }
  size_t size() const { return n_; }

 private:
  T* p_ = nullptr;
  size_t n_ = 0;
};

class CudaBackend {
 public:
  static constexpr const char* kName = "cuda";
  static constexpr bool kHostMemory = false;
  // Tokens per forward pass. More than the CPU's 64, so that 64 decoding requests leave room for prompts.
  static constexpr int kMaxChunk = 256;
  static constexpr bool kBf16Kv = true;  // KV cache can be bf16
  static constexpr int kWidthMultiple = 16;  // a bf16 matrix's k must be a multiple of this
  template <class T> using Buffer = DeviceBuffer<T>;

  CudaBackend();  // selects device 0 and prints its name; aborts if there is none

  // ---- memory ----
  template <class T> Buffer<T> upload(std::vector<T>&& host) {
    Buffer<T> b(host.size());
    cuda::copy_to_device(b.data(), host.data(), host.size() * sizeof(T));
    return b;
  }
  // Weights arrive row-major; the matmul kernels read them in the order their tensor-core instructions want.
  void prepare_bf16(std::vector<uint16_t>& w, int rows, int k) { interleave_16_rows(w, rows, size_t(k), 2, 4, 2); }
  void prepare_int8(std::vector<int8_t>& q, std::vector<float>& scale, int rows, int k) {
    interleave_16_rows(q, rows, size_t(k), 4, 4, 2);
    interleave_16_rows(scale, rows, size_t(k / kQuantGroup), 1, 1, 1);
  }
  void prepare_int4(std::vector<uint8_t>& q4, std::vector<float>& scale, int rows, int k) {
    interleave_16_rows(q4, rows, size_t(k / 2), 4, 4, 1);
    interleave_16_rows(scale, rows, size_t(k / kQuant4Group), 1, 1, 1);
  }
  template <class T> Buffer<T> zeros(size_t n) {
    Buffer<T> b(n);
    cuda::zero(b.data(), n * sizeof(T));
    return b;
  }
  void to_host(float* dst, const float* src, size_t n) const { cuda::copy_to_host(dst, src, n * sizeof(float)); }
  void write(int* dst, const int* src, size_t n) const { cuda::copy_to_device(dst, src, n * sizeof(int)); }

  // ---- ops: same contract as CpuBackend; every pointer except `tokens` is device memory ----
  void embed(float* x, const uint16_t* table, const int* tokens, int n, int dim);  // table: from prepare_bf16
  void rmsnorm(float* y, const float* x, const float* w, int rows, int dim, float eps);
  void add_rmsnorm(float* y, float* x, const float* dx, const float* w, int rows, int dim, float eps);
  // The weights must come from prepare_*. bf16: k is a multiple of 16. int8/int4: k is a multiple of 64, the activations are
  // quantized too, and the result has the same bits as the CPU's.
  void matmul(float* y, const float* x, const WeightView& w, int n, int k, int rows);
  void head_rmsnorm(float* qkv, int n, int stride, int hq, int hk, int d, const float* qn, const float* kn, float eps);
  void rope_angles(float* cos, float* sin, const float* inv_freq, const int* pos, int n, int half);
  template <class T>  // T: float or uint16_t (bf16) K/V pools, which have different layouts; both are instantiated in backend.cu
  void rope_store(float* qkv, int n, int stride, int hq, int hkv, int d, const float* cos, const float* sin,
                  T* k_pool, T* v_pool, const KvLayout& kv);  // kv's pointers are device memory
  // With tiled_kv() the bf16 form runs on the tensor cores: it computes the tokens of one run together (KvLayout::run), and
  // rounds q and the softmax weights to bf16 as well.
  void attention(float* ctx, const float* qkv, int stride, const float* k_pool, const float* v_pool, int n,
                 const KvLayout& kv, int hq, int hkv, int d);  // kv's pointers are device memory
  void attention(float* ctx, const float* qkv, int stride, const uint16_t* k_pool, const uint16_t* v_pool, int n,
                 const KvLayout& kv, int hq, int hkv, int d);
  // Are bf16 K/V pools stored in 16 x 16 tiles for the tensor cores? Otherwise they are plain rows, like the fp32 ones.
  bool tiled_kv() const { return tiled_kv_; }
  void silu_mul(float* act, const float* gate_up, int n, int inter);
  void add(float* y, const float* x, size_t count);
  void argmax(int* out, const float* x, int rows, int dim);  // out is host memory: waits for the GPU
  void digest(uint64_t* out, const float* x, int rows, int dim);  // the same; core/digest.h, one per row

 private:
  // Reorders [rows][width] so that each of a warp's 32 lanes finds its part of a 16-row piece in consecutive elements. A row of a
  // piece is `parts` runs of `lanes` chunks; chunk j of every run belongs to lane j, for rows i and i + 8 (i < 8):
  //   [rows / 16][piece][i][lane j][run][row i, row i + 8][chunk], padded with zero rows to a multiple of 16.
  template <class T>
  static void interleave_16_rows(std::vector<T>& v, int rows, size_t width, size_t chunk, size_t lanes, size_t parts) {
    const size_t piece = parts * lanes * chunk;
    std::vector<T> out((size_t(rows) + 15) / 16 * 16 * width);
    for (size_t r = 0; r < size_t(rows); ++r)
      for (size_t c = 0; c < width / chunk; ++c) {
        const size_t p = c / (parts * lanes), run = c / lanes % parts, lane = r % 8 * lanes + c % lanes;
        const size_t at = (r / 16 * 16 * width + p * 16 * piece) + ((lane * parts + run) * 2 + r % 16 / 8) * chunk;
        std::copy_n(&v[r * width + c * chunk], chunk, &out[at]);
      }
    v = std::move(out);
  }

  unsigned sms_ = 1;          // the GPU's cores ("streaming multiprocessors")
  bool tiled_kv_ = false;
  DeviceBuffer<int8_t> xq_;   // matmul()'s activations: int8 values, then residuals; or bf16 values
  DeviceBuffer<float> xs_;    // the int8 values' scales
  DeviceBuffer<int> tokens_;  // device copy of the token ids for embed()
  DeviceBuffer<int> top_;     // argmax()'s result before it is copied back
  DeviceBuffer<uint64_t> sums_;  // digest()'s
};

}  // namespace pllm
