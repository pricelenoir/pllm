// CUDA backend for Qwen3<Backend>.
// UNTESTED: written without access to an NVIDIA GPU. It has only been type-checked with clang's CUDA front end against
// stub SDK headers (scripts/check_cuda.sh); it has never been compiled by nvcc or run.
//
// This header is plain C++ (no CUDA syntax), so the model, engine and CLI can be compiled by the host compiler; only
// backend.cu needs nvcc. Like CpuBackend it computes in fp32 with bf16 weights widened in registers, so it is tested
// against the same fp32 golden data.
#pragma once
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
  static constexpr bool kBf16Kv = false;  // fp32 K/V only until the attention kernel supports bf16
  template <class T> using Buffer = DeviceBuffer<T>;

  CudaBackend();  // selects device 0 and prints its name; aborts if there is none

  // ---- memory ----
  template <class T> Buffer<T> upload(std::vector<T>&& host) {
    Buffer<T> b(host.size());
    cuda::copy_to_device(b.data(), host.data(), host.size() * sizeof(T));
    return b;
  }
  // Quantized weights stay row-major on the GPU (the kernels read quantize_int8/int4's layout); the CPU repacks.
  void prepare_int8(std::vector<int8_t>&, std::vector<float>&, int, int) {}
  void prepare_int4(std::vector<uint8_t>&, std::vector<float>&, int, int) {}
  template <class T> Buffer<T> zeros(size_t n) {
    Buffer<T> b(n);
    cuda::zero(b.data(), n * sizeof(T));
    return b;
  }
  void to_host(float* dst, const float* src, size_t n) const { cuda::copy_to_host(dst, src, n * sizeof(float)); }
  void write(int* dst, const int* src, size_t n) const { cuda::copy_to_device(dst, src, n * sizeof(int)); }

  // ---- ops: same contract as CpuBackend; every pointer except `tokens` is device memory ----
  void embed(float* x, const uint16_t* table, const int* tokens, int n, int dim);
  void rmsnorm(float* y, const float* x, const float* w, int rows, int dim, float eps);
  void matmul(float* y, const float* x, const uint16_t* w, int n, int k, int rows);
  // int8/int4 are weight-only on the GPU: weights are widened to fp32 in registers and activations stay fp32 (the CPU
  // quantizes activations too). Dispatches on w.format.
  void matmul(float* y, const float* x, const WeightView& w, int n, int k, int rows);
  void head_rmsnorm(float* qkv, int n, int stride, int hq, int hk, int d, const float* qn, const float* kn, float eps);
  void rope_angles(float* cos, float* sin, const float* inv_freq, const int* pos, int n, int half);
  void rope_store(float* qkv, int n, int stride, int hq, int hkv, int d, const float* cos, const float* sin,
                  float* k_pool, float* v_pool, const KvLayout& kv);  // kv's pointers are device memory
  void attention(float* ctx, const float* qkv, int stride, const float* k_pool, const float* v_pool, int n,
                 const KvLayout& kv, int hq, int hkv, int d);  // kv's pointers are device memory
  void silu_mul(float* act, const float* gate_up, int n, int inter);
  void add(float* y, const float* x, size_t count);

 private:
  DeviceBuffer<int> tokens_;  // device copy of the token ids for embed()
};

}  // namespace pllm
