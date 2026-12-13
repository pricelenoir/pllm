// CUDA kernels for CudaBackend.
// UNTESTED: never compiled by nvcc nor run (no NVIDIA GPU on the dev machine). Type-checked only, with
// clang's CUDA front end against stub headers: scripts/check_cuda.sh.
//
// A kernel runs on a grid of thread blocks. Each block runs on one streaming multiprocessor (SM), and its threads can
// share fast on-chip `__shared__` memory and synchronize with `__syncthreads()`. Threads execute in lockstep groups of
// 32 (warps); lanes of a warp can exchange registers directly with shuffles (`__shfl_xor_sync`). Global memory is fast
// only when a warp's 32 loads hit consecutive addresses ("coalesced"). CUDA C++ Programming Guide:
// https://docs.nvidia.com/cuda/cuda-c-programming-guide/#device-memory-accesses and #warp-shuffle-functions
#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>

#include "kernels/cuda/backend.h"

#define PLLM_CUDA_CHECK(expr)                                                               \
  do {                                                                                        \
    cudaError_t e_ = (expr);                                                                  \
    if (e_ != cudaSuccess) {                                                                  \
      std::fprintf(stderr, "CUDA error at %s:%d: %s: %s\n", __FILE__, __LINE__, #expr,        \
                   cudaGetErrorString(e_));                                                   \
      std::abort();                                                                           \
    }                                                                                         \
  } while (0)
// Kernel launches don't return errors; check right after each one.
#define PLLM_CUDA_LAUNCHED() PLLM_CUDA_CHECK(cudaGetLastError())

namespace pllm {

// ---- runtime wrappers ---------------------------------------------------------------------------
namespace cuda {
void* alloc(size_t bytes) {
  void* p = nullptr;
  if (bytes) PLLM_CUDA_CHECK(cudaMalloc(&p, bytes));  // >= 256-byte aligned (guide: #device-memory-accesses)
  return p;
}
void release(void* p) { cudaFree(p); }
void copy_to_device(void* dst, const void* src, size_t bytes) {
  if (bytes) PLLM_CUDA_CHECK(cudaMemcpy(dst, src, bytes, cudaMemcpyHostToDevice));
}
// cudaMemcpy on the default stream waits for all previously launched kernels, so this is also our sync point.
void copy_to_host(void* dst, const void* src, size_t bytes) {
  if (bytes) PLLM_CUDA_CHECK(cudaMemcpy(dst, src, bytes, cudaMemcpyDeviceToHost));
}
void zero(void* p, size_t bytes) {
  if (bytes) PLLM_CUDA_CHECK(cudaMemset(p, 0, bytes));
}
int device_count() {
  int n = 0;
  return cudaGetDeviceCount(&n) == cudaSuccess ? n : 0;
}
}  // namespace cuda

namespace {

constexpr int kWarp = 32;

// bf16 -> fp32 is exact: put the 16 bits in the high half (same as src/core/bf16.h).
__device__ __forceinline__ float widen(uint16_t b) { return __uint_as_float(uint32_t(b) << 16); }
__device__ __forceinline__ float widen_lo(uint32_t two) { return __uint_as_float(two << 16); }          // element 0
__device__ __forceinline__ float widen_hi(uint32_t two) { return __uint_as_float(two & 0xFFFF0000u); }  // element 1

// Butterfly reduction: after 5 xor-shuffles every lane holds the warp-wide result.
__device__ __forceinline__ float warp_sum(float v) {
  for (int o = kWarp / 2; o > 0; o >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, o);
  return v;
}
__device__ __forceinline__ float warp_max(float v) {
  for (int o = kWarp / 2; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, o));
  return v;
}
// Block-wide reductions (blockDim.x a multiple of 32). Every thread gets the result.
__device__ float block_sum(float v) {
  __shared__ float partial[kWarp];
  v = warp_sum(v);
  int lane = threadIdx.x % kWarp, warp = threadIdx.x / kWarp, warps = blockDim.x / kWarp;
  if (lane == 0) partial[warp] = v;
  __syncthreads();
  v = warp_sum(lane < warps ? partial[lane] : 0.0f);
  __syncthreads();  // `partial` may be reused by the next call
  return v;
}
__device__ float block_max(float v) {
  __shared__ float partial[kWarp];
  v = warp_max(v);
  int lane = threadIdx.x % kWarp, warp = threadIdx.x / kWarp, warps = blockDim.x / kWarp;
  if (lane == 0) partial[warp] = v;
  __syncthreads();
  v = warp_max(lane < warps ? partial[lane] : -INFINITY);
  __syncthreads();
  return v;
}

// ---- kernels --------------------------------------------------------------------------------------

// grid n, block 256: x[t] = widen(table[tokens[t]])
__global__ void embed_kernel(float* x, const uint16_t* table, const int* tokens, int dim) {
  const uint16_t* e = table + size_t(tokens[blockIdx.x]) * dim;
  for (int i = threadIdx.x; i < dim; i += blockDim.x) x[size_t(blockIdx.x) * dim + i] = widen(e[i]);
}

// grid rows, block 256: one row per block. y may alias x (each element is read before it is written by the
// same thread, and block_sum's __syncthreads orders all reads of the row before any write).
__global__ void rmsnorm_kernel(float* y, const float* x, const float* w, int dim, float eps) {
  const float* xr = x + size_t(blockIdx.x) * dim;
  float* yr = y + size_t(blockIdx.x) * dim;
  float ss = 0;
  for (int i = threadIdx.x; i < dim; i += blockDim.x) ss += xr[i] * xr[i];
  float inv = 1.0f / sqrtf(block_sum(ss) / float(dim) + eps);
  for (int i = threadIdx.x; i < dim; i += blockDim.x) yr[i] = w[i] * (xr[i] * inv);
}

// grid (n, hq+hk), block 32: one warp normalizes one head of one token, in place (Qwen3 q_norm / k_norm).
__global__ void head_rmsnorm_kernel(float* qkv, int stride, int hq, int d, const float* qn, const float* kn, float eps) {
  float* x = qkv + size_t(blockIdx.x) * stride + size_t(blockIdx.y) * d;
  const float* w = int(blockIdx.y) < hq ? qn : kn;
  float ss = 0;
  for (int i = threadIdx.x; i < d; i += kWarp) ss += x[i] * x[i];
  float inv = 1.0f / sqrtf(warp_sum(ss) / float(d) + eps);
  for (int i = threadIdx.x; i < d; i += kWarp) x[i] = w[i] * (x[i] * inv);
}

// one thread per (token, frequency): angle = pos[t] * inv_freq[i]
__global__ void rope_angles_kernel(float* cos, float* sin, const float* inv_freq, const int* pos, int n, int half) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n * half) return;
  float a = float(pos[i / half]) * inv_freq[i % half];
  sincosf(a, &sin[i], &cos[i]);  // full-precision sincosf (we don't build with --use_fast_math)
}

// grid (n, hq+hkv), block d/2: thread i rotates the pair (i, i + d/2) of one head (rotate-half RoPE).
// k heads also write the rotated k, and the matching v head, into this token's page slot of the cache.
__global__ void rope_store_kernel(float* qkv, int stride, int hq, int hkv, int d, const float* cos,
                                  const float* sin, float* k_pool, float* v_pool, const int* slot, int rows) {
  const int t = blockIdx.x, h = blockIdx.y, i = threadIdx.x, half = d / 2;
  float* row = qkv + size_t(t) * stride;
  float* x = row + size_t(h) * d;
  const float c = cos[t * half + i], s = sin[t * half + i];
  const float x1 = x[i], x2 = x[i + half];
  const float r1 = x1 * c - x2 * s, r2 = x2 * c + x1 * s;
  x[i] = r1;
  x[i + half] = r2;
  if (h >= hq) {
    const int kvh = h - hq;  // head-major pool: head kvh's rows are a [rows][d] block
    float* kdst = k_pool + (size_t(kvh) * rows + size_t(slot[t])) * d;
    float* vdst = v_pool + (size_t(kvh) * rows + size_t(slot[t])) * d;
    const float* v = row + size_t(hq + hkv) * d + size_t(kvh) * d;
    kdst[i] = r1;
    kdst[i + half] = r2;
    vdst[i] = v[i];
    vdst[i + half] = v[i + half];
  }
}

// GEMV/GEMM with bf16 weights: y[t, r] = dot(x[t, :], w[r, :]).
// One warp per output row, 4 warps per block. Decode is memory-bound, so the goal is to read w at full bandwidth:
// when k % 256 == 0 each lane loads 16 bytes (8 bf16) per step, so a warp reads 512 contiguous bytes per load
// instruction (fully coalesced). x (<= 12 KB) is re-read by every warp and stays in L1/L2.
// Hardware limit: rows*k*2 bytes / DRAM bandwidth.
constexpr int kMatmulWarps = 4;
__global__ void matmul_kernel(float* y, const float* x, const uint16_t* w, int n, int k, int rows) {
  const int lane = threadIdx.x % kWarp;
  const int r = blockIdx.x * kMatmulWarps + threadIdx.x / kWarp;
  if (r >= rows) return;  // the whole warp leaves together; no block-wide sync below
  const uint16_t* wr = w + size_t(r) * k;
  for (int t = 0; t < n; ++t) {
    const float* xt = x + size_t(t) * k;
    float acc = 0;
    if (k % (8 * kWarp) == 0) {
      // Alignment: cudaMalloc is 256-B aligned and k*2 bytes per row is a multiple of 512, so wr is 16-B aligned;
      // likewise xt (k*4 bytes per row).
      const uint4* w8 = reinterpret_cast<const uint4*>(wr);
      for (int i = lane; i < k / 8; i += kWarp) {
        const uint4 p = w8[i];  // 8 bf16 weights
        const float4 a = reinterpret_cast<const float4*>(xt)[2 * i];
        const float4 b = reinterpret_cast<const float4*>(xt)[2 * i + 1];
        acc = fmaf(a.x, widen_lo(p.x), acc);
        acc = fmaf(a.y, widen_hi(p.x), acc);
        acc = fmaf(a.z, widen_lo(p.y), acc);
        acc = fmaf(a.w, widen_hi(p.y), acc);
        acc = fmaf(b.x, widen_lo(p.z), acc);
        acc = fmaf(b.y, widen_hi(p.z), acc);
        acc = fmaf(b.z, widen_lo(p.w), acc);
        acc = fmaf(b.w, widen_hi(p.w), acc);
      }
    } else {
      for (int i = lane; i < k; i += kWarp) acc = fmaf(xt[i], widen(wr[i]), acc);
    }
    acc = warp_sum(acc);
    if (lane == 0) y[size_t(t) * rows + r] = acc;
  }
}

// The same GEMV with int8 weights + one fp32 scale per 64 weights of a row, weight-only: each int8 is widened to fp32
// in registers, multiplied with fp32 x, and each 16-weight piece is scaled once. The CPU quantizes activations too, but
// a GPU has ~100x more FLOP/s per byte of bandwidth than the M1's cores, so dequantizing in registers is free, decode
// stays bandwidth-bound, and int8 only has to buy fewer bytes. When k % 512 == 0 each lane loads 16 bytes = 16 weights
// per step (a warp reads 512 contiguous bytes), and a 16-weight piece never straddles two 64-weight scale groups.
// Hardware limit: rows * k * (1 + 4/64) bytes / DRAM bandwidth.
static_assert(kQuantGroup % 16 == 0, "a 16-weight load must not straddle two scale groups");
__device__ __forceinline__ float sbyte(uint32_t v, int j) { return float(int8_t(uint8_t(v >> (8 * j)))); }  // exact
__device__ __forceinline__ float dot4_i8(const float4 a, uint32_t q) {
  return a.x * sbyte(q, 0) + a.y * sbyte(q, 1) + a.z * sbyte(q, 2) + a.w * sbyte(q, 3);
}
__global__ void matmul_i8_kernel(float* y, const float* x, const int8_t* q, const float* scale, int n, int k, int rows) {
  const int lane = threadIdx.x % kWarp;
  const int r = blockIdx.x * kMatmulWarps + threadIdx.x / kWarp;
  if (r >= rows) return;
  const int8_t* wr = q + size_t(r) * k;
  const float* sr = scale + size_t(r) * (k / kQuantGroup);
  for (int t = 0; t < n; ++t) {
    const float* xt = x + size_t(t) * k;
    float acc = 0;
    if (k % (16 * kWarp) == 0) {
      // Alignment: rows are k bytes, a multiple of 512, so wr is 16-B aligned (cudaMalloc is 256-B aligned).
      const uint4* w16 = reinterpret_cast<const uint4*>(wr);
      const float4* x4 = reinterpret_cast<const float4*>(xt);
      for (int i = lane; i < k / 16; i += kWarp) {
        const uint4 p = w16[i];  // 16 int8 weights: elements 16i .. 16i+15, all in scale group 16i / kQuantGroup
        const float part = dot4_i8(x4[4 * i], p.x) + dot4_i8(x4[4 * i + 1], p.y) + dot4_i8(x4[4 * i + 2], p.z) +
                           dot4_i8(x4[4 * i + 3], p.w);
        acc = fmaf(part, sr[i / (kQuantGroup / 16)], acc);
      }
    } else {
      for (int i = lane; i < k; i += kWarp) acc = fmaf(xt[i] * float(wr[i]), sr[i / kQuantGroup], acc);
    }
    acc = warp_sum(acc);
    if (lane == 0) y[size_t(t) * rows + r] = acc;
  }
}

// int4 weights, weight-only like int8. A 32-weight group is 16 bytes: byte j holds weight j in its low nibble and
// weight j + 16 in its high nibble (4-bit two's complement, values -8..7), with one fp32 scale. When k % 1024 == 0 each
// lane loads 16 bytes = one whole group per step (a warp reads 512 contiguous bytes, coalesced) and scales it once.
__device__ __forceinline__ float nib_lo(uint32_t v, int j) { return float(int8_t(uint8_t(v >> (8 * j)) << 4) >> 4); }
__device__ __forceinline__ float nib_hi(uint32_t v, int j) { return float(int8_t(uint8_t(v >> (8 * j))) >> 4); }
__global__ void matmul_i4_kernel(float* y, const float* x, const uint8_t* q, const float* scale, int n, int k, int rows) {
  const int lane = threadIdx.x % kWarp;
  const int r = blockIdx.x * kMatmulWarps + threadIdx.x / kWarp;
  if (r >= rows) return;
  const uint8_t* wr = q + size_t(r) * (k / 2);
  const float* sr = scale + size_t(r) * (k / kQuant4Group);
  for (int t = 0; t < n; ++t) {
    const float* xt = x + size_t(t) * k;
    float acc = 0;
    if (k % (kQuant4Group * kWarp) == 0) {
      // Alignment: rows are k/2 bytes, a multiple of 512, so wr is 16-B aligned; x offsets are multiples of 16 floats.
      const uint4* w16 = reinterpret_cast<const uint4*>(wr);
      for (int g = lane; g < k / kQuant4Group; g += kWarp) {
        const uint4 p = w16[g];  // group g: weights 32g + b (low nibbles) and 32g + 16 + b (high nibbles), b < 16
        const float4* xl = reinterpret_cast<const float4*>(xt + g * kQuant4Group);
        const float4* xh = xl + 4;
        const uint32_t word[4] = {p.x, p.y, p.z, p.w};
        float part = 0;
        for (int b4 = 0; b4 < 4; ++b4) {  // 4 bytes per word -> 4 low and 4 high weights
          const float4 a = xl[b4], c = xh[b4];
          const uint32_t v = word[b4];
          part += a.x * nib_lo(v, 0) + a.y * nib_lo(v, 1) + a.z * nib_lo(v, 2) + a.w * nib_lo(v, 3);
          part += c.x * nib_hi(v, 0) + c.y * nib_hi(v, 1) + c.z * nib_hi(v, 2) + c.w * nib_hi(v, 3);
        }
        acc = fmaf(part, sr[g], acc);
      }
    } else {
      for (int i = lane; i < k; i += kWarp) {
        const int g = i / kQuant4Group, j = i % kQuant4Group;
        const uint8_t b = wr[size_t(g) * (kQuant4Group / 2) + size_t(j % (kQuant4Group / 2))];
        const float v = j < kQuant4Group / 2 ? float(int8_t(uint8_t(b << 4)) >> 4) : float(int8_t(b) >> 4);
        acc = fmaf(xt[i] * v, sr[g], acc);
      }
    }
    acc = warp_sum(acc);
    if (lane == 0) y[size_t(t) * rows + r] = acc;
  }
}

// Causal GQA attention, grid (n, hq), block 128, dynamic shared memory = kv.max_len floats of scores.
// Token t attends to positions 0..kv.pos[t] of its own sequence, found through its page table (kv_layout.h).
// 1. each warp scores a strided subset of positions (lanes split the d dims, then warp_sum);
// 2. block-wide softmax over the scores; 3. thread j accumulates output dim j over all positions
//    (consecutive threads read consecutive v elements: coalesced).
// Meant for short contexts: the scores must fit in shared memory. Longer ones need the sequence split across blocks.
__device__ __forceinline__ size_t pool_row(const KvLayout& kv, int off, int p) {
  return size_t(kv.pages[off + p / kv.page_size]) * kv.page_size + p % kv.page_size;  // = kv_row() on the host
}
// Element offset of (KV head kvh, logical position p): the pool is head-major, [kv_head][rows][d].
__device__ __forceinline__ size_t pool_at(const KvLayout& kv, int off, int p, int kvh, int d) {
  return (size_t(kvh) * kv.rows + pool_row(kv, off, p)) * d;
}
__global__ void attention_kernel(float* ctx, const float* qkv, int stride, const float* k_pool,
                                 const float* v_pool, KvLayout kv, int hq, int hkv, int d, float scale) {
  extern __shared__ float scores[];
  const int t = blockIdx.x, h = blockIdx.y, kvh = h / (hq / hkv), len = kv.pos[t] + 1;
  const int off = kv.page_off[t];
  const int lane = threadIdx.x % kWarp, warp = threadIdx.x / kWarp, warps = blockDim.x / kWarp;
  const float* q = qkv + size_t(t) * stride + size_t(h) * d;
  for (int p = warp; p < len; p += warps) {
    const float* kp = k_pool + pool_at(kv, off, p, kvh, d);
    float s = 0;
    for (int j = lane; j < d; j += kWarp) s += q[j] * kp[j];
    s = warp_sum(s);
    if (lane == 0) scores[p] = s * scale;
  }
  __syncthreads();
  float mx = -INFINITY;
  for (int p = threadIdx.x; p < len; p += blockDim.x) mx = fmaxf(mx, scores[p]);
  mx = block_max(mx);
  float sum = 0;
  for (int p = threadIdx.x; p < len; p += blockDim.x) {
    float e = expf(scores[p] - mx);
    scores[p] = e;
    sum += e;
  }
  const float inv = 1.0f / block_sum(sum);  // block_sum's __syncthreads also publishes scores[]
  for (int j = threadIdx.x; j < d; j += blockDim.x) {
    float o = 0;
    for (int p = 0; p < len; ++p) o += scores[p] * v_pool[pool_at(kv, off, p, kvh, d) + j];
    ctx[size_t(t) * hq * d + size_t(h) * d + j] = o * inv;
  }
}

// one thread per (token, j): act = silu(gate) * up, gate_up rows = [gate (inter) | up (inter)]
__global__ void silu_mul_kernel(float* act, const float* gate_up, int n, int inter) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n * inter) return;
  const float* gu = gate_up + size_t(i / inter) * 2 * inter;
  float g = gu[i % inter];
  act[i] = g / (1.0f + expf(-g)) * gu[inter + i % inter];
}

__global__ void add_kernel(float* y, const float* x, size_t count) {
  size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < count) y[i] += x[i];
}

unsigned blocks_for(size_t count, unsigned block) { return unsigned((count + block - 1) / block); }

}  // namespace

// ---- CudaBackend ----------------------------------------------------------------------------------
CudaBackend::CudaBackend() {
  if (cuda::device_count() == 0) {
    std::fprintf(stderr, "pllm: no CUDA device found\n");
    std::abort();
  }
  PLLM_CUDA_CHECK(cudaSetDevice(0));
  cudaDeviceProp prop{};
  PLLM_CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
  std::fprintf(stderr, "[pllm] CUDA device 0: %s (sm_%d%d, %.1f GB)\n", prop.name, prop.major, prop.minor,
               double(prop.totalGlobalMem) / 1e9);
}

void CudaBackend::embed(float* x, const uint16_t* table, const int* tokens, int n, int dim) {
  if (tokens_.size() < size_t(n)) tokens_ = DeviceBuffer<int>(size_t(n));
  cuda::copy_to_device(tokens_.data(), tokens, size_t(n) * sizeof(int));
  embed_kernel<<<n, 256>>>(x, table, tokens_.data(), dim);
  PLLM_CUDA_LAUNCHED();
}

void CudaBackend::rmsnorm(float* y, const float* x, const float* w, int rows, int dim, float eps) {
  rmsnorm_kernel<<<rows, 256>>>(y, x, w, dim, eps);
  PLLM_CUDA_LAUNCHED();
}

void CudaBackend::matmul(float* y, const float* x, const uint16_t* w, int n, int k, int rows) {
  matmul_kernel<<<blocks_for(size_t(rows), kMatmulWarps), kMatmulWarps * kWarp>>>(y, x, w, n, k, rows);
  PLLM_CUDA_LAUNCHED();
}

void CudaBackend::matmul(float* y, const float* x, const WeightView& w, int n, int k, int rows) {
  if (w.format == WeightFormat::kBf16) return matmul(y, x, w.bf16, n, k, rows);
  const unsigned grid = blocks_for(size_t(rows), kMatmulWarps), block = kMatmulWarps * kWarp;
  if (w.format == WeightFormat::kInt4) matmul_i4_kernel<<<grid, block>>>(y, x, w.q4, w.scale, n, k, rows);
  else matmul_i8_kernel<<<grid, block>>>(y, x, w.q, w.scale, n, k, rows);
  PLLM_CUDA_LAUNCHED();
}

void CudaBackend::head_rmsnorm(float* qkv, int n, int stride, int hq, int hk, int d, const float* qn,
                               const float* kn, float eps) {
  head_rmsnorm_kernel<<<dim3(unsigned(n), unsigned(hq + hk)), kWarp>>>(qkv, stride, hq, d, qn, kn, eps);
  PLLM_CUDA_LAUNCHED();
}

void CudaBackend::rope_angles(float* cos, float* sin, const float* inv_freq, const int* pos, int n, int half) {
  rope_angles_kernel<<<blocks_for(size_t(n * half), 256), 256>>>(cos, sin, inv_freq, pos, n, half);
  PLLM_CUDA_LAUNCHED();
}

void CudaBackend::rope_store(float* qkv, int n, int stride, int hq, int hkv, int d, const float* cos,
                             const float* sin, float* k_pool, float* v_pool, const KvLayout& kv) {
  rope_store_kernel<<<dim3(unsigned(n), unsigned(hq + hkv)), unsigned(d / 2)>>>(qkv, stride, hq, hkv, d, cos, sin,
                                                                                 k_pool, v_pool, kv.slot, kv.rows);
  PLLM_CUDA_LAUNCHED();
}

void CudaBackend::attention(float* ctx, const float* qkv, int stride, const float* k_pool, const float* v_pool,
                            int n, const KvLayout& kv, int hq, int hkv, int d) {
  const size_t smem = size_t(kv.max_len) * sizeof(float);
  if (smem > 48 * 1024) {  // default dynamic shared-memory limit without opt-in (CUDA guide, "Shared Memory")
    std::fprintf(stderr, "pllm: context %d exceeds the CUDA attention kernel's limit (12288 tokens)\n", kv.max_len);
    std::abort();
  }
  attention_kernel<<<dim3(unsigned(n), unsigned(hq)), 128, smem>>>(ctx, qkv, stride, k_pool, v_pool, kv, hq, hkv,
                                                                   d, 1.0f / sqrtf(float(d)));
  PLLM_CUDA_LAUNCHED();
}

void CudaBackend::silu_mul(float* act, const float* gate_up, int n, int inter) {
  silu_mul_kernel<<<blocks_for(size_t(n * inter), 256), 256>>>(act, gate_up, n, inter);
  PLLM_CUDA_LAUNCHED();
}

void CudaBackend::add(float* y, const float* x, size_t count) {
  add_kernel<<<blocks_for(count, 256), 256>>>(y, x, count);
  PLLM_CUDA_LAUNCHED();
}

}  // namespace pllm
