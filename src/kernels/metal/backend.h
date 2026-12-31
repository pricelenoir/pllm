// Metal backend for Qwen3<Backend>: Apple GPUs. It gives the CPU backend's results, bit for bit (kernels.metal).
//
// This header is plain C++, so that the model, engine and CLI don't need Objective-C; only backend.mm does. The CPU and the GPU share
// one memory: buffers are ordinary host pointers, and ops take them like the CPU's. The backend looks up their GPU addresses. Kernels
// run in the order of the calls, but later: the host may only touch a buffer after to_host, argmax or write, which wait.
#pragma once
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <utility>
#include <vector>

#include "core/kv_layout.h"
#include "core/weights.h"

namespace pllm {

namespace metal {  // defined in backend.mm; they abort on error
bool available();  // is there a GPU that can run the kernels? (never aborts)
void* alloc(size_t bytes);  // zero-filled
void release(void* p);
void wait();  // until every kernel launched so far has finished
}  // namespace metal

// Owning, move-only allocation of n elements of T, for both processors.
template <class T>
class MetalBuffer {
 public:
  using value_type = T;
  MetalBuffer() = default;
  explicit MetalBuffer(size_t n) : p_(static_cast<T*>(metal::alloc(n * sizeof(T)))), n_(n) {}
  ~MetalBuffer() { if (p_) metal::release(p_); }
  MetalBuffer(MetalBuffer&& o) noexcept : p_(std::exchange(o.p_, nullptr)), n_(std::exchange(o.n_, 0)) {}
  MetalBuffer& operator=(MetalBuffer&& o) noexcept {
    std::swap(p_, o.p_);
    std::swap(n_, o.n_);
    return *this;
  }
  T* data() const { return p_; }
  size_t size() const { return n_; }

 private:
  T* p_ = nullptr;
  size_t n_ = 0;
};

class MetalBackend {
 public:
  static constexpr const char* kName = "metal";
  static constexpr bool kHostMemory = false;  // the caller must wait before it reads a buffer
  static constexpr int kMaxChunk = 128;       // tokens per forward pass
  static constexpr bool kBf16Kv = true;       // KV cache can be bf16
  static constexpr int kWidthMultiple = 64;   // a bf16 matrix's k must be a multiple of this
  template <class T> using Buffer = MetalBuffer<T>;

  MetalBackend();  // prints the GPU's name; aborts if there is none that can run the kernels

  // ---- memory ----
  template <class T> Buffer<T> upload(std::vector<T>&& host) {
    Buffer<T> b(host.size());
    std::copy(host.begin(), host.end(), b.data());
    return b;
  }
  template <class T> Buffer<T> zeros(size_t n) { return Buffer<T>(n); }
  // Weights arrive row-major. bf16 kernels run 32 rows side by side, so these are stored in blocks, 16 elements in turn.
  // Integers get an offset that makes them positive (kernels.metal: from_offset).
  void prepare_bf16(std::vector<uint16_t>& w, int rows, int k) { interleave_rows(w, rows, size_t(k), 32, 16); }
  void prepare_int8(std::vector<int8_t>& q, std::vector<float>& scale, int rows, int k) {
    order_by_lane(q, rows, size_t(k / kQuantGroup), 64);
    interleave_rows(scale, rows, size_t(k / kQuantGroup), 8, 1);
    for (int8_t& b : q) b = int8_t(b ^ -128);  // w + 128
  }
  void prepare_int4(std::vector<uint8_t>& q4, std::vector<float>& scale, int rows, int k) {
    order_by_lane(q4, rows, size_t(k / kQuantGroup), 32);
    interleave_rows(scale, rows, size_t(k / kQuant4Group), 8, 1);
    for (uint8_t& b : q4) b ^= 0x88;  // both weights + 8
  }
  void to_host(float* dst, const float* src, size_t n) const {
    metal::wait();
    std::memcpy(dst, src, n * sizeof(float));
  }
  void write(int* dst, const int* src, size_t n) const {  // waits: a kernel may still be reading the last step's values
    metal::wait();
    std::memcpy(dst, src, n * sizeof(int));
  }

  // ---- ops: same contract as CpuBackend. Weights must come from prepare_*. ----
  void embed(float* x, const uint16_t* table, const int* tokens, int n, int dim);
  void rmsnorm(float* y, const float* x, const float* w, int rows, int dim, float eps);
  void add_rmsnorm(float* y, float* x, const float* dx, const float* w, int rows, int dim, float eps);
  void matmul(float* y, const float* x, const WeightView& w, int n, int k, int rows);
  void head_rmsnorm(float* qkv, int n, int stride, int hq, int hk, int d, const float* qn, const float* kn, float eps);
  void rope_angles(float* cos, float* sin, const float* inv_freq, const int* pos, int n, int half);
  template <class T>  // T: float or uint16_t (bf16) K/V pools; both are instantiated in backend.mm
  void rope_store(float* qkv, int n, int stride, int hq, int hkv, int d, const float* cos, const float* sin,
                  T* k_pool, T* v_pool, const KvLayout& kv);
  template <class T>
  void attention(float* ctx, const float* qkv, int stride, const T* k_pool, const T* v_pool, int n,
                 const KvLayout& kv, int hq, int hkv, int d);
  void silu_mul(float* act, const float* gate_up, int n, int inter);
  void add(float* y, const float* x, size_t count);
  void argmax(int* out, const float* x, int rows, int dim);  // out is host memory: waits for the GPU
  void digest(uint64_t* out, const float* x, int rows, int dim);  // the same; core/digest.h, one per row

 private:
  static constexpr size_t kPad = 32;  // rows are padded with zeros to a multiple of this
  // [rows][width] -> [rows / block][width / chunk][block][chunk]
  template <class T>
  static void interleave_rows(std::vector<T>& v, int rows, size_t width, size_t block, size_t chunk) {
    std::vector<T> out((size_t(rows) + kPad - 1) / kPad * kPad * width);
    for (size_t r = 0; r < size_t(rows); ++r)
      for (size_t c = 0; c < width / chunk; ++c)
        std::copy_n(&v[r * width + c * chunk], chunk, &out[r / block * block * width + (c * block + r % block) * chunk]);
    v = std::move(out);
  }
  // [rows][groups][steps][8 columns], `bytes` per group -> [rows / 8][groups][lane][steps][2 rows]: kernels.metal, matmul_int_n
  template <class T>
  static void order_by_lane(std::vector<T>& v, int rows, size_t groups, size_t bytes) {
    std::vector<T> out((size_t(rows) + kPad - 1) / kPad * kPad * groups * bytes);
    for (size_t r = 0; r < size_t(rows); ++r)
      for (size_t g = 0; g < groups; ++g)
        for (size_t i = 0; i < bytes; ++i) {
          const size_t step = i / 8, column = i % 8, row = r % 8;
          const size_t lane = (column & 4) * 4 + column % 4 * 2 + (row & 4) * 2 + row / 2 % 2;  // lane_row(lane) = column, lane_col(lane) = row & 6
          out[((r / 8 * groups + g) * 32 + lane) * (bytes / 4) + step * 2 + row % 2] = v[(r * groups + g) * bytes + i];
        }
    v = std::move(out);
  }

  struct { uint64_t qn = 0, kn = 0; float eps = 0; } head_norm_;  // the arguments of the last head_rmsnorm
  MetalBuffer<uint16_t> q_, q2_;  // matmul()'s activations as integers in half precision, and their residuals
  MetalBuffer<float> s_;          // their scales
  MetalBuffer<float> score_;      // attention's table
  struct Top { float value; int at; };
  MetalBuffer<Top> top_;          // argmax()'s result per part of a row
  MetalBuffer<uint64_t> sums_;    // digest()'s
};

}  // namespace pllm
