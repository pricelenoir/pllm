// CUDA kernels for CudaBackend.
//
// A kernel runs on a grid of thread blocks. Each block runs on one streaming multiprocessor (SM), and its threads can
// share fast on-chip `__shared__` memory and synchronize with `__syncthreads()`. Threads execute in lockstep groups of
// 32 (warps); lanes of a warp can exchange registers directly with shuffles (`__shfl_xor_sync`). Global memory is fast
// only when a warp's 32 loads hit consecutive addresses ("coalesced"). CUDA C++ Programming Guide:
// https://docs.nvidia.com/cuda/cuda-c-programming-guide/#device-memory-accesses and #warp-shuffle-functions
#include <cuda_runtime.h>

#include <bit>
#include <cmath>
#include <cfloat>
#include <cstdio>
#include <cstdlib>
#include <type_traits>

#include "core/digest.h"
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
void wait() { PLLM_CUDA_CHECK(cudaDeviceSynchronize()); }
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

// fp32 -> bf16, to nearest with ties to even: the same bits as f32_to_bf16 in src/core/bf16.h, which explains it.
__device__ __forceinline__ uint16_t narrow(float f) {
  const uint32_t u = __float_as_uint(f);
  if ((u & 0x7fffffffu) > 0x7f800000u) return uint16_t((u >> 16) | 0x40u);
  return uint16_t((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

// Butterfly reduction: after 5 xor-shuffles every lane holds the warp-wide result.
__device__ __forceinline__ float warp_sum(float v) {
  for (int o = kWarp / 2; o > 0; o >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, o);
  return v;
}
__device__ __forceinline__ float warp_max(float v) {
  for (int o = kWarp / 2; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, o));
  return v;
}
// Block-wide sum (blockDim.x a multiple of 32). Every thread gets the result.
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

// ---- kernels --------------------------------------------------------------------------------------

// grid n, block 256: x[t] = widen(row tokens[t] of the table). The table is also the tied lm_head, so it is in mma_bf16's order
// (CudaBackend::interleave_16_rows): pieces of 16 rows x 16 columns, where `lane` holds columns 2j, 2j + 1, 2j + 8 and 2j + 9.
__global__ void embed_kernel(float* x, const uint16_t* table, const int* tokens, int dim) {
  const int row = tokens[blockIdx.x];
  const uint16_t* pieces = table + size_t(row / 16) * 16 * dim;
  for (int i = threadIdx.x; i < dim; i += blockDim.x) {
    const int lane = row % 8 * 4 + i % 8 / 2, at = (lane * 4 + i % 16 / 8 * 2 + row % 16 / 8) * 2 + i % 2;
    x[size_t(blockIdx.x) * dim + i] = widen(pieces[i / 16 * 256 + at]);
  }
}

// grid rows, block 512: y = rmsnorm(x + dx), one row per block. The residual add comes right before a norm, so they share a
// launch: x also gets the sum. dx = nullptr: no add, and x is only read. y may alias x: block_sum waits for all reads of the row.
// A thread takes 4 values at a time. A row is then 1 to 3 loads per thread, and the time of a norm is mostly waiting for loads.
__global__ void rmsnorm_kernel(float* y, float* x, const float* dx, const float* w, int dim, float eps) {
  const size_t row = size_t(blockIdx.x) * dim;
  float4* xr = reinterpret_cast<float4*>(x + row);
  const float4 *add = reinterpret_cast<const float4*>(dx + row), *weight = reinterpret_cast<const float4*>(w);
  float ss = 0;
  for (int i = threadIdx.x; i < dim / 4; i += blockDim.x) {
    float4 v = xr[i];
    if (dx) {
      const float4 a = add[i];
      v = {v.x + a.x, v.y + a.y, v.z + a.z, v.w + a.w};
      xr[i] = v;
    }
    ss = fmaf(v.w, v.w, fmaf(v.z, v.z, fmaf(v.y, v.y, fmaf(v.x, v.x, ss))));
  }
  const float inv = 1.0f / sqrtf(block_sum(ss) / float(dim) + eps);
  for (int i = threadIdx.x; i < dim / 4; i += blockDim.x) {
    const float4 v = xr[i], g = weight[i];
    reinterpret_cast<float4*>(y + row)[i] = {g.x * (v.x * inv), g.y * (v.y * inv), g.z * (v.z * inv), g.w * (v.w * inv)};
  }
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
// fp32 pools are plain: [kv_head][row][d]. So are bf16 pools (rounded here, once) on cards whose tensor cores don't take bf16.
// On the others (CudaBackend::tiled_kv) they are in the order in which mma_bf16 takes its weights:
// [kv_head][row / 16][16-value piece][lane]. K is stored with positions as mma's rows and values as its columns, V the other way
// round (see attention_bf16_kernel). A row is d elements in either form, so a page is the same stretch of memory.
#if __CUDA_ARCH__ >= 800
__device__ __forceinline__ size_t mma_place(size_t tile, int mma_row, int mma_col) {
  return ((tile * kWarp + mma_row % 8 * 4 + mma_col % 8 / 2) * 4 + mma_col / 8 * 2 + mma_row / 8) * 2 + mma_col % 2;
}
#endif
__device__ __forceinline__ void store_kv(float* k, float* v, size_t row, int i, int d, float kx, float vx) {
  k[row * d + i] = kx;
  v[row * d + i] = vx;
}
__device__ __forceinline__ void store_kv(uint16_t* k, uint16_t* v, size_t row, int i, int d, float kx, float vx) {
#if __CUDA_ARCH__ >= 800
  const size_t tile = row / 16 * (d / 16) + i / 16;
  k[mma_place(tile, row % 16, i % 16)] = narrow(kx);
  v[mma_place(tile, i % 16, row % 16)] = narrow(vx);
#else
  k[row * d + i] = narrow(kx);
  v[row * d + i] = narrow(vx);
#endif
}
template <class T>  // T: float, or uint16_t for bf16 K/V
__global__ void rope_store_kernel(float* qkv, int stride, int hq, int hkv, int d, const float* cos,
                                  const float* sin, T* k_pool, T* v_pool, const int* slot, int rows) {
  const int t = blockIdx.x, h = blockIdx.y, i = threadIdx.x, half = d / 2;
  float* row = qkv + size_t(t) * stride;
  float* x = row + size_t(h) * d;
  const float c = cos[t * half + i], s = sin[t * half + i];
  const float x1 = x[i], x2 = x[i + half];
  const float r1 = x1 * c - x2 * s, r2 = x2 * c + x1 * s;
  x[i] = r1;
  x[i + half] = r2;
  if (h >= hq) {
    const int kvh = h - hq;  // head-major pool: head kvh's rows are together
    const size_t dst = size_t(kvh) * rows + size_t(slot[t]);
    const float* v = row + size_t(hq + hkv) * d + size_t(kvh) * d;
    store_kv(k_pool, v_pool, dst, i, d, r1, v[i]);
    store_kv(k_pool, v_pool, dst, i + half, d, r2, v[i + half]);
  }
}

// ---- bf16 matmul: y[t, r] = dot(x[t, :], w[r, :]), x rounded to bf16, sums in fp32 ----
// The tensor cores multiply whole tiles: one warp-wide `mma.sync` takes 16 rows x 16 columns of weights and 16 columns x 8 tokens,
// and adds the products to a 16 x 8 tile of fp32 sums. PTX ISA, "mma.sync":
// https://docs.nvidia.com/cuda/parallel-thread-execution/#warp-level-matrix-instructions-mma-sync
// Each lane holds a fixed piece of each matrix. With i = lane / 4 and j = lane % 4:
//   weights     x: row i, columns 2j and 2j + 1   y: row i + 8, the same columns   z, w: the same rows, columns + 8
//   activations x: token i, columns 2j and 2j + 1   y: columns + 8
//   result      c[0], c[1]: row i, tokens 2j and 2j + 1   c[2], c[3]: row i + 8
#if __CUDA_ARCH__ >= 800
using RowPiece = uint4;
using TokenPiece = uint2;
__device__ __forceinline__ RowPiece gather_rows(const uint4 v, int) { return v; }
__device__ __forceinline__ TokenPiece gather_tokens(const uint2 v, int) { return v; }
__device__ __forceinline__ void mma_bf16(float (&c)[4], const RowPiece& a, const TokenPiece& b) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
               : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b.x), "r"(b.y));
}
#else  // Turing's tensor cores don't take bf16. A lane collects all it needs for its 4 results and computes them in fp32.
struct RowPiece { uint4 part[4]; };         // all 16 columns of rows i and i + 8, as held by lanes 4i .. 4i + 3
struct TokenPiece { float v[2][4][4]; };  // [token 2j, 2j + 1][part][its columns], widened
__device__ __forceinline__ RowPiece gather_rows(const uint4 v, int lane) {
  RowPiece a;
#pragma unroll
  for (int p = 0; p < 4; ++p) {
    const int from = lane / 4 * 4 + p;
    a.part[p] = {__shfl_sync(0xFFFFFFFFu, v.x, from), __shfl_sync(0xFFFFFFFFu, v.y, from),
                 __shfl_sync(0xFFFFFFFFu, v.z, from), __shfl_sync(0xFFFFFFFFu, v.w, from)};
  }
  return a;
}
__device__ __forceinline__ TokenPiece gather_tokens(const uint2 v, int lane) {
  TokenPiece b;
#pragma unroll
  for (int e = 0; e < 2; ++e)
#pragma unroll
    for (int p = 0; p < 4; ++p) {
      const int from = (lane % 4 * 2 + e) * 4 + p;
      const uint32_t lo = __shfl_sync(0xFFFFFFFFu, v.x, from), hi = __shfl_sync(0xFFFFFFFFu, v.y, from);
      b.v[e][p][0] = widen_lo(lo), b.v[e][p][1] = widen_hi(lo), b.v[e][p][2] = widen_lo(hi), b.v[e][p][3] = widen_hi(hi);
    }
  return b;
}
__device__ __forceinline__ void mma_bf16(float (&c)[4], const RowPiece& a, const TokenPiece& b) {
#pragma unroll
  for (int p = 0; p < 4; ++p) {
    const uint4 v = a.part[p];
    const float rows[2][4] = {{widen_lo(v.x), widen_hi(v.x), widen_lo(v.z), widen_hi(v.z)},
                              {widen_lo(v.y), widen_hi(v.y), widen_lo(v.w), widen_hi(v.w)}};
#pragma unroll
    for (int o = 0; o < 4; ++o)
#pragma unroll
      for (int q = 0; q < 4; ++q) c[o] = fmaf(rows[o / 2][q], b.v[o % 2][p][q], c[o]);
  }
}
#endif

// A batch's activations to bf16, 8 tokens at a time, as mma_bf16 takes them: [n / 8][k / 16][lane]. So one warp's load is 256
// adjacent bytes. One token is rounded where it is used: a launch would cost more.
// Grid (k / 256, n), block 256.
__global__ void round_kernel(uint16_t* out, const float* x, int k) {
  const int col = blockIdx.x * blockDim.x + threadIdx.x, t = blockIdx.y;
  if (col >= k) return;
  const size_t lane_at = (size_t(t / 8) * (k / 16) + col / 16) * kWarp + t % 8 * 4 + col % 8 / 2;
  out[lane_at * 4 + col % 16 / 8 * 2 + col % 2] = narrow(x[size_t(t) * k + col]);
}

// Determinism: the k columns are cut into 16 segments. A segment's sum is one chain of mma, and the 16 sums are added in order,
// so the bits depend only on k and the token's own values, not on the tile or on which warp computes which segment.
constexpr int kSegments = 16;

// Writes one warp's 16 x 8 tile of results (laid out like mma_bf16's c), whose first row and token are row0 and t0.
__device__ __forceinline__ void write_tile(float* y, const float (&v)[4], int row0, int t0, int n, int rows, int lane) {
#pragma unroll
  for (int c = 0; c < 4; ++c) {
    const int row = row0 + lane / 4 + c / 2 * 8, t = t0 + lane % 4 * 2 + c % 2;
    if (row < rows && t < n) y[size_t(t) * rows + row] = v[c];
  }
}

// For a single token (T = 1, x: fp32), where memory is the limit, and for small batches or matrices, which have too few tiles to
// fill the GPU (T = 2, x: from round_kernel). The W warps of a block compute different segments of the same 32 rows x 8T tokens
// and meet in shared memory. Grid (tokens / 8T, rows / 32), block 32W.
template <int T, int W>
__global__ void matmul_split_kernel(float* y, const void* x, const uint16_t* w, int n, int k, int rows) {
  constexpr int R = 2, P = 2;  // row tiles; 16-column pieces loaded together, so that their trips to memory overlap
  static_assert(W >= R * T);   // merging: one warp per 16 x 8 tile
  __shared__ float4 part[kSegments][R * T][kWarp];
  const int lane = threadIdx.x % kWarp, warp = threadIdx.x / kWarp;
  const int pieces = k / 16, segment = (pieces + kSegments - 1) / kSegments, row_tiles = (rows + 15) / 16;
  const uint4* row_tile[R];  // past the end: repeat the last one
#pragma unroll
  for (int r = 0; r < R; ++r)
    row_tile[r] = reinterpret_cast<const uint4*>(w) + size_t(min(int(blockIdx.y) * R + r, row_tiles - 1)) * pieces * kWarp + lane;
  auto tokens = [&](int t, int p) -> uint2 {  // piece p of token tile t
    if constexpr (T > 1)
      return static_cast<const uint2*>(x)[(size_t(min(int(blockIdx.x) * T + t, (n - 1) / 8)) * pieces + p) * kWarp + lane];
    const float2* v = static_cast<const float2*>(x) + size_t(p) * 8 + lane % 4;
    return {narrow(v[0].x) | uint32_t(narrow(v[0].y)) << 16, narrow(v[4].x) | uint32_t(narrow(v[4].y)) << 16};
  };

  for (int s = warp; s < kSegments; s += W) {
    float acc[R][T][4] = {};
    const int end = min(pieces, (s + 1) * segment);
    for (int p0 = s * segment; p0 < end; p0 += P) {
      uint4 a[P][R];
      uint2 b[P][T];
#pragma unroll
      for (int p = 0; p < P; ++p) {
        if (p0 + p >= end) break;
#pragma unroll
        for (int r = 0; r < R; ++r) a[p][r] = row_tile[r][size_t(p0 + p) * kWarp];
#pragma unroll
        for (int t = 0; t < T; ++t) b[p][t] = tokens(t, p0 + p);
      }
#pragma unroll
      for (int p = 0; p < P; ++p) {
        if (p0 + p >= end) break;
        RowPiece row_piece[R];
#pragma unroll
        for (int r = 0; r < R; ++r) row_piece[r] = gather_rows(a[p][r], lane);
#pragma unroll
        for (int t = 0; t < T; ++t) {
          const TokenPiece token_piece = gather_tokens(b[p][t], lane);
#pragma unroll
          for (int r = 0; r < R; ++r) mma_bf16(acc[r][t], row_piece[r], token_piece);
        }
      }
    }
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
      for (int t = 0; t < T; ++t) part[s][r * T + t][lane] = {acc[r][t][0], acc[r][t][1], acc[r][t][2], acc[r][t][3]};
  }
  __syncthreads();
  if (warp >= R * T) return;
  float v[4] = {};
#pragma unroll
  for (int s = 0; s < kSegments; ++s) {
    const float4 q = part[s][warp][lane];
    v[0] += q.x, v[1] += q.y, v[2] += q.z, v[3] += q.w;
  }
  write_tile(y, v, (blockIdx.y * R + warp / T) * 16, (blockIdx.x * T + warp % T) * 8, n, rows, lane);
}

// For big batches. A block computes 128 rows x 64 tokens with 2 x 4 warps of 4 x 2 tiles each. Reading the inputs is the limit
// here, so the block reads every value once, 32 columns at a time, into shared memory, and all its warps compute from there.
// There are two buffers: while the warps compute from one, the next columns are on their way to the other.
// Grid (tokens / 64, rows / 128), block 256.
__global__ void matmul_batch_kernel(float* y, const uint2* x, const uint4* w, int n, int k, int rows) {
  constexpr int R = 4, T = 2, VR = 2, VT = 4, kWarps = VR * VT, P = 2;  // tiles per warp, warps per block, pieces per buffer
  constexpr int kRowLoads = VR * R * P / kWarps, kTokenLoads = VT * T * P / kWarps;  // per warp and buffer
  __shared__ uint4 row_buf[2][VR * R * P][kWarp];
  __shared__ uint2 token_buf[2][VT * T * P][kWarp];
  const int lane = threadIdx.x % kWarp, warp = threadIdx.x / kWarp;
  const int pieces = k / 16, segment = (pieces + kSegments - 1) / kSegments, steps = (pieces + P - 1) / P;
  const int row_tiles = (rows + 15) / 16, token_tiles = (n + 7) / 8, r0 = blockIdx.y * VR * R, t0 = blockIdx.x * VT * T;

  // Slot i of a buffer holds piece i % P of tile i / P. A warp fills slots warp, warp + kWarps, ...
  const uint4* row_from[kRowLoads];
  const uint2* token_from[kTokenLoads];
#pragma unroll
  for (int i = 0; i < kRowLoads; ++i) {
    const int slot = warp + i * kWarps, tile = min(r0 + slot / P, row_tiles - 1);  // past the end: repeat the last tile
    row_from[i] = w + (size_t(tile) * pieces + slot % P) * kWarp + lane;
  }
#pragma unroll
  for (int i = 0; i < kTokenLoads; ++i) {
    const int slot = warp + i * kWarps, tile = min(t0 + slot / P, token_tiles - 1);
    token_from[i] = x + (size_t(tile) * pieces + slot % P) * kWarp + lane;
  }
  uint4 a[kRowLoads];
  uint2 b[kTokenLoads];
  auto load = [&](int step) {
    if (step * P + warp % P >= pieces) return;  // kWarps is a multiple of P, so all of a warp's slots hold the same piece
#pragma unroll
    for (int i = 0; i < kRowLoads; ++i) a[i] = row_from[i][size_t(step) * P * kWarp];
#pragma unroll
    for (int i = 0; i < kTokenLoads; ++i) b[i] = token_from[i][size_t(step) * P * kWarp];
  };
  auto store = [&](int buf) {
#pragma unroll
    for (int i = 0; i < kRowLoads; ++i) row_buf[buf][warp + i * kWarps][lane] = a[i];
#pragma unroll
    for (int i = 0; i < kTokenLoads; ++i) token_buf[buf][warp + i * kWarps][lane] = b[i];
  };

  const int my_r = warp / VT * R, my_t = warp % VT * T;
  const bool idle = r0 + my_r >= row_tiles || t0 + my_t >= token_tiles;  // nothing to compute: only help with the copying
  float acc[R][T][4] = {}, total[R][T][4] = {};
  auto end_segment = [&] {
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
      for (int t = 0; t < T; ++t)
#pragma unroll
        for (int c = 0; c < 4; ++c) total[r][t][c] += acc[r][t][c], acc[r][t][c] = 0;
  };
  int left = segment;
  load(0);
  store(0);
  load(1);
  for (int step = 0; step < steps; ++step) {
    __syncthreads();  // this step's buffer is full, and nobody reads the other one any more
    const int buf = step % 2;
    store(1 - buf);
    load(step + 2);
#pragma unroll
    for (int p = 0; p < P; ++p) {
      if (idle || step * P + p >= pieces) break;
      if (left == 0) end_segment(), left = segment;
      --left;
      TokenPiece token_piece[T];
#pragma unroll
      for (int t = 0; t < T; ++t) token_piece[t] = gather_tokens(token_buf[buf][(my_t + t) * P + p][lane], lane);
#pragma unroll
      for (int r = 0; r < R; ++r) {
        const RowPiece row_piece = gather_rows(row_buf[buf][(my_r + r) * P + p][lane], lane);
#pragma unroll
        for (int t = 0; t < T; ++t) mma_bf16(acc[r][t], row_piece, token_piece[t]);
      }
    }
  }
  end_segment();
#pragma unroll
  for (int r = 0; r < R; ++r)
#pragma unroll
    for (int t = 0; t < T; ++t) write_tile(y, total[r][t], (r0 + my_r + r) * 16, (t0 + my_t + t) * 8, n, rows, lane);
}

// ---- integer matmul with int8 or int4 weights ----
// The same function as the CPU's, to the last bit (block_row_scalar in kernels/cpu/kernels.cpp): activations become int8 per
// group of 64 (scale s; groups with an outlier add a second block q2 with scale s2), and then, for each weight scale group u:
//   acc = fma(float(dot(q, w)), s * ws[u], acc);  if (s2 > 0) acc = fma(float(dot(q2, w)), s2 * ws[u], acc)
// The dots are exact integers, so they can be computed in any order and tile. Only the fma chain has an order, and it is the
// order of the groups. That is why every tile size gives the same bits.
//
// The dots run on the tensor cores: one warp-wide `mma.sync` multiplies 16 rows x 32 columns of weights by 32 columns x 8 tokens
// and adds the exact int32 results to a 16 x 8 tile. PTX ISA, "mma.sync":
// https://docs.nvidia.com/cuda/parallel-thread-execution/#warp-level-matrix-instructions-mma-sync
// Each lane holds a fixed piece of each matrix. With i = lane / 4 and j = lane % 4:
//   weights     a.x: row i, columns 4j..4j+3   a.y: row i + 8, the same columns   a.z, a.w: the same rows, columns + 16
//   activations b0: token i, columns 4j..4j+3   b1: columns + 16
//   result      c[0], c[1]: row i, tokens 2j and 2j + 1   c[2], c[3]: row i + 8
__device__ __forceinline__ void mma_s8(int (&c)[4], const uint4 a, uint32_t b0, uint32_t b1) {
#if __CUDA_ARCH__ >= 800
  asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
               : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1));
#else  // Turing only has 8 rows x 16 columns x 8 tokens: four of them, on the same pieces
  auto quarter = [](int& c0, int& c1, uint32_t a, uint32_t b) {
    asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0,%1}, {%2}, {%3}, {%0,%1};"
                 : "+r"(c0), "+r"(c1) : "r"(a), "r"(b));
  };
  quarter(c[0], c[1], a.x, b0);
  quarter(c[0], c[1], a.z, b1);
  quarter(c[2], c[3], a.y, b0);
  quarter(c[2], c[3], a.w, b1);
#endif
}

// n tokens of k activations (device memory), 8 tokens at a time, as mma_s8 takes them: [n / 8][group][token][64 bytes]. So one
// warp's load is 512 adjacent bytes, and the 8 tokens' scales share a cache line. The 64 bytes are 4 x 16: part j is for
// lane % 4 = j.
struct QuantizedRows {
  int8_t *q, *q2;  // values and residuals
  float2* s;       // [n / 8][group][token]: x = the scale of q, y = the scale of q2, 0 if the group has no outlier
};

// One warp: 64 fp32 activations v -> int8 block q with scale s, and for outlier groups the residual's block q2 with scale s2.
// quantize_group_scalar in kernels/cpu/kernels.cpp is the definition. q2 is left unwritten when s2 = 0: nobody reads it then.
__device__ __forceinline__ void quantize_group(const float* v, int lane, int8_t* q, float& s, int8_t* q2, float& s2) {
  static_assert(kQuantGroup == 2 * kWarp);
  auto round8 = [](float a) { return fminf(fmaxf(rintf(a), -127.0f), 127.0f); };
  const int at = lane % 16 / 4 * 16 + lane / 16 * 4 + lane % 4;  // where column `lane` goes; column lane + 32 is 8 bytes later
  const float a = v[lane], b = v[lane + kWarp];
  const float mx = warp_max(fmaxf(fabsf(a), fabsf(b)));
  s = mx / 127.0f;
  const float inv = s > 0 ? 1.0f / s : 0.0f, qa = round8(a * inv), qb = round8(b * inv);
  q[at] = int8_t(qa);
  q[at + 8] = int8_t(qb);
  s2 = 0;
  if (!(mx > kOutlier)) return;
  const float ra = fmaf(-qa, s, a), rb = fmaf(-qb, s, b);
  s2 = warp_max(fmaxf(fabsf(ra), fabsf(rb))) / 127.0f;
  const float inv2 = s2 > 0 ? 1.0f / s2 : 0.0f;
  q2[at] = int8_t(round8(ra * inv2));
  q2[at + 8] = int8_t(round8(rb * inv2));
}

// grid (groups / 4, n), block 128: one warp per activation group of one token.
__global__ void quantize_rows_kernel(QuantizedRows out, const float* x, int groups) {
  const int group = blockIdx.x * (blockDim.x / kWarp) + threadIdx.x / kWarp, lane = threadIdx.x % kWarp, t = blockIdx.y;
  if (group >= groups) return;
  const size_t at = (size_t(t / 8) * groups + group) * 8 + t % 8;
  float2 s;
  quantize_group(x + (size_t(t) * groups + group) * kQuantGroup, lane, out.q + at * kQuantGroup, s.x,
                 out.q2 + at * kQuantGroup, s.y);
  if (lane == 0) out.s[at] = s;
}

// Four int4 weights (one nibble of each byte) as int8. -8..7 is stored in two's complement, so (nibble ^ 8) - 8 extends the
// sign; setting bit 7 first keeps a byte's borrow out of its neighbour.
__device__ __forceinline__ uint32_t nibbles(uint32_t v, bool high) {
  const uint32_t a = ((high ? v >> 4 : v) & 0x0F0F0F0Fu) ^ 0x08080808u;
  return ((a | 0x80808080u) - 0x08080808u) ^ 0x80808080u;
}
// int -> fp32 for |d| < 2^22 without a conversion instruction (those run at a fraction of the add rate): the float
// 2^23 + 2^22 counts in ones, so adding d to its bits adds d to its value. A dot that starts at kDotStart is already in that
// form. Ours are at most 64 x 127 x 127 < 2^20.
constexpr int kDotStart = 0x4B400000;
__device__ __forceinline__ float dot_to_float(int d) { return __int_as_float(d) - 12582912.0f; }

// A lane's part of a 16-row x 32-column tile of weights: 16 bytes of int8, or 8 of int4, unpacked when used. The tiles are in
// prepare_int8/int4's order: all k columns of the first 16 rows, then the next 16 rows.
template <WeightFormat F> using LaneWeights = std::conditional_t<F == WeightFormat::kInt8, uint4, uint2>;
__device__ __forceinline__ uint4 unpack(const uint4 v) { return v; }
__device__ __forceinline__ uint4 unpack(const uint2 v) {
  return {nibbles(v.x, false), nibbles(v.y, false), nibbles(v.x, true), nibbles(v.y, true)};
}
template <WeightFormat F> constexpr int kScaleGroups = F == WeightFormat::kInt4 ? 2 : 1;  // per activation group

// A batch. One warp computes 16R rows x 8T tokens alone, so results stay in registers. A bigger tile loads less per multiply-add,
// but makes fewer warps, and each one goes through all k columns by itself. The warps of a block take VT different token tiles and
// VR different row tiles, so they share weights and activations through L1. launch_int_matmul picks the shape.
// P activation groups are loaded together, so that their trips to memory overlap.
// Grid (n / (8 T VT), rows / (16 R VR)), block 32 x VT x VR.
template <WeightFormat F, int R, int T, int P, int VT, int VR>
__global__ void int_matmul_kernel(float* y, QuantizedRows xq, const void* w, const float* scale, int n, int k, int rows) {
  constexpr int U = kScaleGroups<F>;
  const int lane = threadIdx.x % kWarp, warp = threadIdx.x / kWarp, i = lane / 4, j = lane % 4, groups = k / kQuantGroup;
  const int t0 = (blockIdx.x * VT + warp % VT) * T, r0 = (blockIdx.y * VR + warp / VT) * R;  // first token tile, first row tile
  const int token_tiles = (n + 7) / 8, row_tiles = (rows + 15) / 16;
  if (t0 >= token_tiles || r0 >= row_tiles) return;  // the whole warp: there is no block-wide sync below
  // This lane's data in group 0 of each tile. The loop only adds offsets: computing 64-bit addresses there is slow.
  // Past the end: the last tile again.
  const uint4 *q_at[T], *q2_at[T];
  const float2 *s_at[T], *ws_at[R];
  const LaneWeights<F>* w_at[R];
#pragma unroll
  for (int t = 0; t < T; ++t) {
    const size_t first = size_t(min(t0 + t, token_tiles - 1)) * groups;
    q_at[t] = reinterpret_cast<const uint4*>(xq.q) + first * kWarp + lane;
    q2_at[t] = reinterpret_cast<const uint4*>(xq.q2) + first * kWarp + lane;
    s_at[t] = xq.s + first * 8 + 2 * j;
  }
#pragma unroll
  for (int r = 0; r < R; ++r) {
    const size_t first = size_t(min(r0 + r, row_tiles - 1)) * groups;
    w_at[r] = static_cast<const LaneWeights<F>*>(w) + first * 2 * kWarp + lane;
    ws_at[r] = reinterpret_cast<const float2*>(scale) + first * U * 8 + i;
  }
  float acc[R][T][4] = {};  // laid out like mma_s8's c

  for (int g0 = 0; g0 < groups; g0 += P) {
    uint4 q[P][T];
    float2 s[P][T][2];                // of tokens 2j and 2j + 1
    LaneWeights<F> weights[P][R][2];  // columns 0-31 and 32-63
    float2 ws[P][R][U];               // of rows i and i + 8
    bool outlier[P] = {};             // does any token of the tile have one in this group?
#pragma unroll
    for (int p = 0; p < P; ++p) {
      const int g = g0 + p;
      if (g >= groups) break;
#pragma unroll
      for (int r = 0; r < R; ++r) {
#pragma unroll
        for (int h = 0; h < 2; ++h) weights[p][r][h] = w_at[r][(g * 2 + h) * kWarp];
#pragma unroll
        for (int u = 0; u < U; ++u) ws[p][r][u] = ws_at[r][(g * U + u) * 8];
      }
      bool mine = false;
#pragma unroll
      for (int t = 0; t < T; ++t) {
        q[p][t] = q_at[t][g * kWarp];
#pragma unroll
        for (int e = 0; e < 2; ++e) {
          s[p][t][e] = s_at[t][g * 8 + e];
          mine |= s[p][t][e].y > 0;
        }
      }
      outlier[p] = __ballot_sync(0xFFFFFFFFu, mine) != 0;
    }
#pragma unroll
    for (int p = 0; p < P; ++p) {
      const int g = g0 + p;
      if (g >= groups) break;
      uint4 a[R][2];
#pragma unroll
      for (int r = 0; r < R; ++r)
#pragma unroll
        for (int h = 0; h < 2; ++h) a[r][h] = unpack(weights[p][r][h]);
      // Compiled twice: the code for outliers slows this down even where it is skipped, and most groups have none.
      auto add_group = [&]<bool kResidual>() {
#pragma unroll
        for (int t = 0; t < T; ++t) {
          uint4 residual = {0, 0, 0, 0};
          if constexpr (kResidual) {
            // Load it only for tokens with an outlier. This lane holds bytes of token i; lane 4i + i / 2 has its scale.
            const unsigned has = __ballot_sync(0xFFFFFFFFu, j == i / 2 && s[p][t][i % 2].y > 0);
            if (has >> (4 * i + i / 2) & 1) residual = q2_at[t][g * kWarp];
          }
#pragma unroll
          for (int r = 0; r < R; ++r) {
            constexpr int B = kDotStart;
            int d[2][4] = {{B, B, B, B}, {B, B, B, B}}, d2[2][4] = {{B, B, B, B}, {B, B, B, B}};
            mma_s8(d[0], a[r][0], q[p][t].x, q[p][t].y);  // one dot per weight scale group: int8 adds both halves into the first
            mma_s8(d[U - 1], a[r][1], q[p][t].z, q[p][t].w);
            if constexpr (kResidual) {
              mma_s8(d2[0], a[r][0], residual.x, residual.y);
              mma_s8(d2[U - 1], a[r][1], residual.z, residual.w);
            }
#pragma unroll
            for (int u = 0; u < U; ++u)
#pragma unroll
              for (int c = 0; c < 4; ++c) {
                float& sum = acc[r][t][c];
                const float row_scale = c < 2 ? ws[p][r][u].x : ws[p][r][u].y;
                const float2 token_scale = s[p][t][c % 2];
                sum = fmaf(dot_to_float(d[u][c]), token_scale.x * row_scale, sum);
                if (kResidual && token_scale.y > 0) sum = fmaf(dot_to_float(d2[u][c]), token_scale.y * row_scale, sum);
              }
          }
        }
      };
      if (outlier[p]) add_group.template operator()<true>();
      else add_group.template operator()<false>();
    }
  }
#pragma unroll
  for (int r = 0; r < R; ++r)
#pragma unroll
    for (int t = 0; t < T; ++t)
#pragma unroll
      for (int c = 0; c < 4; ++c) {
        const int out_row = (r0 + r) * 16 + i + c / 2 * 8, out_token = (t0 + t) * 8 + 2 * j + c % 2;
        if (out_row < rows && out_token < n) y[size_t(out_token) * rows + out_row] = acc[r][t][c];
      }
}

// One token. Memory is the limit here, and few rows make few blocks, so the warps of a block share out the groups of a window
// and leave the integer dots in shared memory. Then 32 threads run the fma chains of the block's 32 rows over the window, in
// group order. The warps quantize the token themselves: a launch of its own would cost more than the repeated work.
// Grid rows / 32, block 32 x kOneTokenWarps.
template <WeightFormat F> constexpr int kOneTokenWarps = F == WeightFormat::kInt4 ? 8 : 16;
template <WeightFormat F>
__global__ void int_matmul_one_token_kernel(float* y, const float* x, const void* w, const float* scale, int k, int rows) {
  constexpr int U = kScaleGroups<F>, kWarps = kOneTokenWarps<F>, kWindow = 16, R = 2;  // R: row tiles per block
  __shared__ uint4 q[2][kWarps][4];                  // a warp's current group: [first block | residual]
  __shared__ float s[2][kWindow], row_scale[kWindow][U][R * 16];
  __shared__ int dots[2][kWindow][U][R * 16];
  const int tid = threadIdx.x, lane = tid % kWarp, warp = tid / kWarp, i = lane / 4, j = lane % 4;
  const int groups = k / kQuantGroup, row_tiles = (rows + 15) / 16;
  const LaneWeights<F>* w_at[R];  // this lane's data in group 0 of each row tile; past the end: the last one again
  const float2* ws_at[R];
#pragma unroll
  for (int r = 0; r < R; ++r) {
    const size_t first = size_t(min(int(blockIdx.x) * R + r, row_tiles - 1)) * groups;
    w_at[r] = static_cast<const LaneWeights<F>*>(w) + first * 2 * kWarp + lane;
    ws_at[r] = reinterpret_cast<const float2*>(scale) + first * U * 8 + i;
  }
  float acc = 0;  // of row tid, in the first 32 threads

  for (int g0 = 0; g0 < groups; g0 += kWindow) {
    const int window = min(kWindow, groups - g0);
    for (int m = warp; m < window; m += kWarps) {
      const int g = g0 + m;
      LaneWeights<F> weights[R][2];
      float2 ws[R][U];
#pragma unroll
      for (int r = 0; r < R; ++r) {
#pragma unroll
        for (int h = 0; h < 2; ++h) weights[r][h] = w_at[r][(g * 2 + h) * kWarp];
#pragma unroll
        for (int u = 0; u < U; ++u) ws[r][u] = ws_at[r][(g * U + u) * 8];
      }
      float s1, s2;
      quantize_group(x + g * kQuantGroup, lane, reinterpret_cast<int8_t*>(q[0][warp]), s1,
                     reinterpret_cast<int8_t*>(q[1][warp]), s2);
      if (lane == 0) s[0][m] = s1, s[1][m] = s2;
      __syncwarp();
#pragma unroll
      for (int pass = 0; pass < 2; ++pass) {
        if (pass == 1 && !(s2 > 0)) break;  // no outlier (the usual case)
        const uint4 b = i == 0 ? q[pass][warp][j] : uint4{0, 0, 0, 0};  // mma_s8's token 0; the other 7 are zeros
#pragma unroll
        for (int r = 0; r < R; ++r) {
          constexpr int B = kDotStart;
          int d[2][4] = {{B, B, B, B}, {B, B, B, B}};
          mma_s8(d[0], unpack(weights[r][0]), b.x, b.y);
          mma_s8(d[U - 1], unpack(weights[r][1]), b.z, b.w);
          if (j != 0) continue;  // token 0 is in c[0] and c[2] of these lanes
#pragma unroll
          for (int u = 0; u < U; ++u) {
            dots[pass][m][u][r * 16 + i] = d[u][0], dots[pass][m][u][r * 16 + i + 8] = d[u][2];
            row_scale[m][u][r * 16 + i] = ws[r][u].x, row_scale[m][u][r * 16 + i + 8] = ws[r][u].y;
          }
        }
      }
      __syncwarp();  // the next group overwrites q
    }
    __syncthreads();
    if (tid < R * 16)
      for (int m = 0; m < window; ++m)
#pragma unroll
        for (int u = 0; u < U; ++u) {
          acc = fmaf(dot_to_float(dots[0][m][u][tid]), s[0][m] * row_scale[m][u][tid], acc);
          if (s[1][m] > 0) acc = fmaf(dot_to_float(dots[1][m][u][tid]), s[1][m] * row_scale[m][u][tid], acc);
        }
    __syncthreads();
  }
  const int row = blockIdx.x * R * 16 + tid;
  if (tid < R * 16 && row < rows) y[row] = acc;
}

// ---- causal grouped-query attention, for fp32 K/V, and for bf16 K/V on cards without bf16 mma ----
// One step of summing many values per lane across a warp: lanes `Distance` apart swap halves of their 2 x Distance values and
// add, so each keeps Distance sums. From 16 down to 1, 32 sums spread over 32 lanes end up as sum i in lane i, with 31
// shuffles instead of 32 x 5. The lanes are added in the same pairs as in warp_sum.
// Distance is a template argument so that every index into acc is a compile-time constant: registers can't be indexed at run time.
template <int Distance, int N>
__device__ __forceinline__ void halve(float (&acc)[N], int lane) {
  const bool upper = lane & Distance;
#pragma unroll
  for (int i = 0; i < Distance; ++i) {
    const float lo = acc[i], hi = acc[i + Distance];
    acc[i] = (upper ? hi : lo) + __shfl_xor_sync(0xFFFFFFFFu, upper ? lo : hi, Distance);
  }
}

// Grid (n, hq / G), block of 4 or 16 warps: one block per (token, G query heads). Token t attends to positions 0..kv.pos[t] of
// its own sequence, found through its page table (kv_layout.h). Query heads that share a KV head are computed in
// pairs (G = 2), so a pair reads each row of K and V once. Four at a time (Qwen3-8B has 4 per KV head) would need more registers
// than a 16-warp block may use.
//
// Positions are cut into segments of 32, one warp each. A row of K or V for one head is 128 values = 32 lanes x 4, so a
// warp reads it with one load, and lane i of the warp looks after position i of the segment. For each query head:
//   1. score every position: dot(q, k). Lane i keeps score i.
//   2. softmax within the segment, relative to its own maximum m, so nothing overflows.
//   3. lane i broadcasts its weight and all lanes add weight * (their 4 values of V's row i).
// A segment gives (m, sum of weights, weighted V). Two segments merge after scaling both by exp(their m - larger m).
// Part p of 16 is segments p, p + 16, ...; then the 16 parts merge in order. 16 is fixed, so the order of every addition
// depends only on the token's own position. How many warps compute the parts is free: 16 for a few tokens, so that one block
// has enough loads in flight, and 4 for batches. A 16-warp block fills an SM's registers by itself, and at short contexts
// most of its warps have no segment, which would leave the SM nearly empty.
constexpr int kAttnParts = 16, kHeadDim = 4 * kWarp;
__device__ __forceinline__ float4 fma4(float a, const float4 b, const float4 c) {
  return {fmaf(a, b.x, c.x), fmaf(a, b.y, c.y), fmaf(a, b.z, c.z), fmaf(a, b.w, c.w)};
}
__device__ __forceinline__ float4 scale4(float a, const float4 b) { return {a * b.x, a * b.y, a * b.z, a * b.w}; }
__device__ __forceinline__ float dot4(const float4 a, const float4 b) {
  return fmaf(a.x, b.x, fmaf(a.y, b.y, fmaf(a.z, b.z, a.w * b.w)));
}
// Four consecutive K or V values, stored as fp32 or bf16, as fp32.
__device__ __forceinline__ float4 widen4(const float4 v) { return v; }
__device__ __forceinline__ float4 widen4(const uint2 u) { return {widen_lo(u.x), widen_hi(u.x), widen_lo(u.y), widen_hi(u.y)}; }

template <int G, class T>  // T: float, or uint16_t for bf16 K/V
__global__ void attention_kernel(float* ctx, const float* qkv, int stride, const T* k_pool, const T* v_pool, KvLayout kv,
                                 int page_shift, int hq, int group, float scale) {
  __shared__ float4 part_out[kAttnParts][G][kWarp];
  __shared__ float part_max[kAttnParts][G], part_sum[kAttnParts][G];
  constexpr unsigned kAll = 0xFFFFFFFFu;
  // Rows loaded together, so their trips to memory overlap. bf16 rows are half as long: twice as many fit in the registers, and
  // are needed to ask for as many bytes per trip.
  constexpr int kBatch = sizeof(T) == 2 ? 8 : 4;
  using Row = std::conditional_t<sizeof(T) == 2, uint2, float4>;  // a lane's 4 values of a row
  const int t = blockIdx.x, q0 = blockIdx.y * G, kvh = q0 / group, len = kv.pos[t] + 1;  // query heads q0 .. q0 + G - 1
  const int lane = threadIdx.x % kWarp, warp = threadIdx.x / kWarp, warps = blockDim.x / kWarp;
  const int* pages = kv.pages + kv.page_off[t];
  const float4 zero = {0, 0, 0, 0};
  // Where the row of position p is in a pool ([kv_head][rows][kHeadDim]), for this lane. The next positions follow, kWarp Rows
  // apart, up to the end of the page. A segment only asks twice: an address per row costs more than the arithmetic on the row.
  auto row_at = [&](int p) {
    const int row = (pages[p >> page_shift] << page_shift) + (p & ((1 << page_shift) - 1));
    return (size_t(kvh) * kv.rows + row) * kWarp + lane;
  };

  float4 q[G];
#pragma unroll
  for (int g = 0; g < G; ++g) q[g] = reinterpret_cast<const float4*>(qkv + size_t(t) * stride + size_t(q0 + g) * kHeadDim)[lane];
  for (int p = warp; p < kAttnParts; p += warps) {
    float4 out[G];
    float m[G], sum[G];
#pragma unroll
    for (int g = 0; g < G; ++g) out[g] = zero, m[g] = -INFINITY, sum[g] = 0;
    for (int start = p * kWarp; start < len; start += kAttnParts * kWarp) {
      const int count = min(kWarp, len - start);
      // 32 scores per query head by recursive halving (halve): 31 shuffles, where one sum at a time took 160.
      // Its first step adds the sums of rows i and i + 16, so those rows are loaded together and only 16 sums per head are
      // kept. Holding all 32 took too many registers: a block of 512 threads may use 128 per thread (65,536 per SM).
      // Every loop is unrolled, so that the indices are constants (see halve).
      constexpr int kHalf = kWarp / 2;
      const bool upper = lane & kHalf;
      const size_t lower_at = row_at(start), upper_at = count > kHalf ? row_at(start + kHalf) : lower_at;
      const Row *k = reinterpret_cast<const Row*>(k_pool), *k_lower = k + lower_at, *k_upper = k + upper_at;
      const Row *v = reinterpret_cast<const Row*>(v_pool), *v_lower = v + lower_at, *v_upper = v + upper_at;
      float part[G][kHalf];
#pragma unroll
      for (int i = 0; i < kHalf; i += kBatch / 2) {
        Row lower_rows[kBatch / 2], upper_rows[kBatch / 2];
#pragma unroll
        for (int j = 0; j < kBatch / 2; ++j) {
          lower_rows[j] = i + j < count ? k_lower[(i + j) * kWarp] : Row{};
          upper_rows[j] = i + j + kHalf < count ? k_upper[(i + j) * kWarp] : Row{};
        }
#pragma unroll
        for (int j = 0; j < kBatch / 2; ++j)
#pragma unroll
          for (int g = 0; g < G; ++g) {
            const float lo = dot4(q[g], widen4(lower_rows[j])), hi = dot4(q[g], widen4(upper_rows[j]));
            part[g][i + j] = (upper ? hi : lo) + __shfl_xor_sync(kAll, upper ? lo : hi, kHalf);
          }
      }
      float score[G];  // of position start + lane; -inf (weight 0) past the end
#pragma unroll
      for (int g = 0; g < G; ++g) {
        halve<8>(part[g], lane);
        halve<4>(part[g], lane);
        halve<2>(part[g], lane);
        halve<1>(part[g], lane);
        score[g] = lane < count ? part[g][0] * scale : -INFINITY;
      }
      float seg_max[G], weight[G], seg_sum[G];
      float4 seg[G];
#pragma unroll
      for (int g = 0; g < G; ++g) {
        seg_max[g] = warp_max(score[g]);
        weight[g] = expf(score[g] - seg_max[g]);
        seg_sum[g] = warp_sum(weight[g]);
        seg[g] = zero;
      }
      for (int i = 0; i < count; i += kBatch) {
        const Row* from = (i < kHalf ? v_lower : v_upper) + i % kHalf * kWarp;
        Row rows[kBatch];
#pragma unroll
        for (int j = 0; j < kBatch; ++j) rows[j] = i + j < count ? from[j * kWarp] : Row{};
#pragma unroll
        for (int j = 0; j < kBatch; ++j)
#pragma unroll
          for (int g = 0; g < G; ++g) seg[g] = fma4(__shfl_sync(kAll, weight[g], i + j), widen4(rows[j]), seg[g]);
      }
#pragma unroll
      for (int g = 0; g < G; ++g) {
        const float top = fmaxf(m[g], seg_max[g]), a = expf(m[g] - top), b = expf(seg_max[g] - top);
        out[g] = fma4(a, out[g], scale4(b, seg[g]));
        sum[g] = fmaf(a, sum[g], b * seg_sum[g]);
        m[g] = top;
      }
    }
#pragma unroll
    for (int g = 0; g < G; ++g) {
      part_out[p][g][lane] = out[g];
      if (lane == 0) part_max[p][g] = m[g], part_sum[p][g] = sum[g];
    }
  }
  __syncthreads();

  if (warp >= G) return;  // warp g merges query head g
  const int g = warp;
  float top = -INFINITY, total = 0;
  for (int i = 0; i < kAttnParts; ++i) top = fmaxf(top, part_max[i][g]);
  float4 o = zero;
  for (int i = 0; i < kAttnParts; ++i) {
    const float a = expf(part_max[i][g] - top);  // 0 for a part with no segment
    o = fma4(a, part_out[i][g][lane], o);
    total = fmaf(a, part_sum[i][g], total);
  }
  reinterpret_cast<float4*>(ctx + (size_t(t) * hq + size_t(q0 + g)) * kHeadDim)[lane] = scale4(1.0f / total, o);
}

// ---- causal grouped-query attention over bf16 K/V, on the tensor cores ----
// mma_bf16 multiplies tiles of 16 x 16 by 16 x 8. The 8 are query heads: those of up to 8 neighbouring tokens of a sequence (a run)
// that share a KV head, because they read the same K and V. For a page of 16 positions and such a query tile:
//   1. scores = K [16 positions x d] times q [d x 8], d in pieces of 16.
//   2. weights = exp(score - the largest score so far), 0 for positions after the token's own, rounded to bf16.
//   3. context [d x 8] += V [d x 16 positions] times weights, after scaling what is there down to the new largest score.
// Page p belongs to part p % 16. A part goes through its pages in order, and the 16 parts are added in order, so the order of every
// addition depends only on the token's own position. Pages after it add zeros, so it doesn't matter who shares the tile.
struct QueryTile {  // a lane's share: queries 2j and 2j + 1
  float context[kHeadDim / 16][4] = {};  // for each piece of d, laid out like mma_bf16's c
  float top[2] = {-FLT_MAX, -FLT_MAX};   // largest score; finite, so that a page without any valid position has weights 0
  float sum[2] = {};                     // of the weights
};
// Over the 16 positions, which are in the lanes with the same j (and, for i and i + 8, in the same lane).
__device__ __forceinline__ float column_max(float v) {
  for (int o = 4; o < kWarp; o *= 2) v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, o));
  return v;
}
__device__ __forceinline__ float column_sum(float v) {
  for (int o = 4; o < kWarp; o *= 2) v += __shfl_xor_sync(0xFFFFFFFFu, v, o);
  return v;
}

// Adds one page's positions, first_pos .. first_pos + 15, to `to`. k and v: this lane's data in the page's first tile. q: 8 query
// heads, d in pieces of 16. pos: the positions of the tokens of queries 2j and 2j + 1.
__device__ __forceinline__ void attend_page(QueryTile& to, const uint4* k, const uint4* v, const uint2 (&q)[kHeadDim / 16],
                                            int first_pos, const int (&pos)[2], float scale, int lane) {
  constexpr int D = kHeadDim / 16;
  constexpr unsigned kAll = 0xFFFFFFFFu;
  const int i = lane / 4, j = lane % 4;
  uint4 k_tile[D], v_tile[D];  // all loads first, so that their trips to memory overlap
#pragma unroll
  for (int p = 0; p < D; ++p) k_tile[p] = k[p * kWarp];
#pragma unroll
  for (int p = 0; p < D; ++p) v_tile[p] = v[p * kWarp];
  float score[4] = {};  // [0], [1]: position i, queries 2j and 2j + 1   [2], [3]: position i + 8
#pragma unroll
  for (int p = 0; p < D; ++p) mma_bf16(score, gather_rows(k_tile[p], lane), gather_tokens(q[p], lane));
#pragma unroll
  for (int c = 0; c < 4; ++c) score[c] = first_pos + i + c / 2 * 8 <= pos[c % 2] ? score[c] * scale : -INFINITY;

  float shrink[2];
  uint32_t weight[2];  // of query 2j + e: positions i and i + 8, as bf16
#pragma unroll
  for (int e = 0; e < 2; ++e) {
    const float top = fmaxf(to.top[e], column_max(fmaxf(score[e], score[e + 2])));
    shrink[e] = expf(to.top[e] - top);
    weight[e] = narrow(expf(score[e] - top)) | uint32_t(narrow(expf(score[e + 2] - top))) << 16;
    to.top[e] = top;
    to.sum[e] = fmaf(shrink[e], to.sum[e], column_sum(widen_lo(weight[e]) + widen_hi(weight[e])));
  }
  // The other way round, as mma takes its second factor: lane (i, j) needs query i's weights for positions 2j, 2j + 1 and those + 8.
  // They are in lanes (2j, i / 2) and (2j + 1, i / 2).
  const int from = 8 * j + i / 2;
  uint32_t even[2], odd[2];
#pragma unroll
  for (int e = 0; e < 2; ++e) even[e] = __shfl_sync(kAll, weight[e], from), odd[e] = __shfl_sync(kAll, weight[e], from + 4);
  const uint32_t a = i % 2 ? even[1] : even[0], b = i % 2 ? odd[1] : odd[0];
  const uint2 weights = {__byte_perm(a, b, 0x5410), __byte_perm(a, b, 0x7632)};
#pragma unroll
  for (int p = 0; p < D; ++p) {
#pragma unroll
    for (int c = 0; c < 4; ++c) to.context[p][c] *= shrink[c % 2];
    mma_bf16(to.context[p], gather_rows(v_tile[p], lane), gather_tokens(weights, lane));
  }
}

__device__ __forceinline__ void add_part(QueryTile& to, const QueryTile& part) {
  float a[2], b[2];
#pragma unroll
  for (int e = 0; e < 2; ++e) {
    const float top = fmaxf(to.top[e], part.top[e]);
    a[e] = expf(to.top[e] - top), b[e] = expf(part.top[e] - top);
    to.top[e] = top;
    to.sum[e] = fmaf(a[e], to.sum[e], b[e] * part.sum[e]);
  }
#pragma unroll
  for (int p = 0; p < kHeadDim / 16; ++p)
#pragma unroll
    for (int c = 0; c < 4; ++c) to.context[p][c] = fmaf(a[c % 2], to.context[p][c], b[c % 2] * part.context[p][c]);
}

// Grid (runs, KV heads).
//   kSplit = false: each warp of a block takes one query tile and goes through all 16 parts. Block: a warp per tile of a full run.
//   kSplit = true:  for a few single tokens, where one warp would wait too long for memory. 16 warps take one part each of the only
//                   tile, which has room for kSplitHeads query heads, and meet in shared memory.
constexpr int kSplitHeads = 4;
template <bool kSplit>
__global__ void attention_bf16_kernel(float* ctx, const float* qkv, int stride, const uint16_t* k_pool, const uint16_t* v_pool,
                                      KvLayout kv, int page_shift, int hq, int group, float scale) {
  constexpr int D = kHeadDim / 16;
  __shared__ float4 part_context[kSplit ? kAttnParts : 1][D][8 * kSplitHeads / 2];
  __shared__ float2 part_top_sum[kSplit ? kAttnParts : 1][kSplitHeads];
  const int lane = threadIdx.x % kWarp, warp = threadIdx.x / kWarp, i = lane / 4, j = lane % 4, kvh = blockIdx.y;
  const int t0 = kv.run ? kv.run[blockIdx.x] : blockIdx.x, tokens = kv.run ? kv.run[blockIdx.x + 1] - t0 : 1;
  const int queries = tokens * group, q0 = kSplit ? 0 : warp * 8;  // query c is head c % group of token t0 + c / group
  if (q0 >= queries) return;                                       // never in a split block, so its sync below is safe
  auto token = [&](int c) { return t0 + min(c, queries - 1) / group; };
  const int pos[2] = {kv.pos[token(q0 + 2 * j)], kv.pos[token(q0 + 2 * j + 1)]};
  const int num_pages = kv.pos[token(q0 + 7)] / 16 + 1;  // of 16 positions; a run's last token reads the most

  const float* q_row = qkv + size_t(token(q0 + i)) * stride + size_t(kvh * group + (q0 + i) % group) * kHeadDim + 2 * j;
  uint2 q[D];
#pragma unroll
  for (int p = 0; p < D; ++p) {
    const float2 lo = *reinterpret_cast<const float2*>(q_row + p * 16), hi = *reinterpret_cast<const float2*>(q_row + p * 16 + 8);
    q[p] = {narrow(lo.x) | uint32_t(narrow(lo.y)) << 16, narrow(hi.x) | uint32_t(narrow(hi.y)) << 16};
  }
  const int* pages = kv.pages + kv.page_off[t0];
  auto attend_part = [&](QueryTile& to, int part) {
    for (int p = part; p < num_pages; p += kAttnParts) {
      const int sub = page_shift - 4, row = (pages[p >> sub] << page_shift) + (p & ((1 << sub) - 1)) * 16;
      const size_t at = (size_t(kvh) * kv.rows + row) / 16 * D * kWarp + lane;
      const auto *k = reinterpret_cast<const uint4*>(k_pool) + at, *v = reinterpret_cast<const uint4*>(v_pool) + at;
      attend_page(to, k, v, q, p * 16, pos, scale, lane);
    }
  };

  QueryTile total;
  const int parts = min(kAttnParts, num_pages);
  if constexpr (!kSplit) {
    for (int n = 0; n < parts; ++n) {
      QueryTile part;
      attend_part(part, n);
      add_part(total, part);
    }
  } else {
    const bool used = 2 * j < kSplitHeads;
    const int at = i * kSplitHeads / 2 + j;
    if (warp < parts) {
      QueryTile part;
      attend_part(part, warp);
#pragma unroll
      for (int p = 0; p < D; ++p) {
        const float(&c)[4] = part.context[p];
        if (used) part_context[warp][p][at] = {c[0], c[1], c[2], c[3]};
      }
#pragma unroll
      for (int e = 0; e < 2; ++e)
        if (used && i == 0) part_top_sum[warp][2 * j + e] = {part.top[e], part.sum[e]};
    }
    __syncthreads();
    if (warp > 0 || !used) return;
    for (int n = 0; n < parts; ++n) {
      QueryTile part;
#pragma unroll
      for (int p = 0; p < D; ++p) {
        const float4 c = part_context[n][p][at];
        part.context[p][0] = c.x, part.context[p][1] = c.y, part.context[p][2] = c.z, part.context[p][3] = c.w;
      }
#pragma unroll
      for (int e = 0; e < 2; ++e) part.top[e] = part_top_sum[n][2 * j + e].x, part.sum[e] = part_top_sum[n][2 * j + e].y;
      add_part(total, part);
    }
  }
#pragma unroll
  for (int e = 0; e < 2; ++e) {
    const int c = q0 + 2 * j + e;
    if (c >= queries) continue;
    float* out = ctx + (size_t(token(c)) * hq + size_t(kvh * group + c % group)) * kHeadDim + i;
    const float inv = 1.0f / total.sum[e];
#pragma unroll
    for (int p = 0; p < D; ++p) {
      out[p * 16] = total.context[p][e] * inv;
      out[p * 16 + 8] = total.context[p][e + 2] * inv;
    }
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

// grid rows, block 256: out[row] = index of the row's largest value, the lowest index on ties (as cpu::argmax).
__global__ void argmax_kernel(int* out, const float* x, int dim) {
  __shared__ float part_v[kWarp];
  __shared__ int part_i[kWarp];
  const float* row = x + size_t(blockIdx.x) * dim;
  float v = -INFINITY;
  int at = dim;
  auto take = [&](float ov, int oi) { if (ov > v || (ov == v && oi < at)) v = ov, at = oi; };
  auto warp_best = [&] {
    for (int o = kWarp / 2; o > 0; o >>= 1) {
      const float ov = __shfl_xor_sync(0xFFFFFFFFu, v, o);
      const int oi = __shfl_xor_sync(0xFFFFFFFFu, at, o);
      take(ov, oi);
    }
  };
  for (int i = threadIdx.x; i < dim; i += blockDim.x) take(row[i], i);
  warp_best();
  const int lane = threadIdx.x % kWarp, warp = threadIdx.x / kWarp, warps = blockDim.x / kWarp;
  if (lane == 0) part_v[warp] = v, part_i[warp] = at;
  __syncthreads();
  if (warp != 0) return;
  v = lane < warps ? part_v[lane] : -INFINITY;
  at = lane < warps ? part_i[lane] : dim;
  warp_best();
  if (lane == 0) out[blockIdx.x] = at;
}

// grid rows, block 256: out[row] = the row's digest (core/digest.h).
__global__ void digest_kernel(uint64_t* out, const float* x, int dim) {
  __shared__ uint64_t part[256];
  const float* row = x + size_t(blockIdx.x) * dim;
  uint64_t sum = 0;
  for (int i = threadIdx.x; i < dim; i += blockDim.x) sum += digest_term(uint32_t(i), __float_as_uint(row[i]));
  part[threadIdx.x] = sum;
  __syncthreads();
  if (threadIdx.x != 0) return;
  for (unsigned t = 1; t < blockDim.x; ++t) sum += part[t];
  out[blockIdx.x] = sum;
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
  sms_ = unsigned(prop.multiProcessorCount);
  // store_kv chose the layout for the architecture it was compiled for, which can be older than this GPU's.
  cudaFuncAttributes kernel{};
  PLLM_CUDA_CHECK(cudaFuncGetAttributes(&kernel, rope_store_kernel<uint16_t>));
  tiled_kv_ = kernel.ptxVersion >= 80;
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
  rmsnorm_kernel<<<rows, 512>>>(y, const_cast<float*>(x), nullptr, w, dim, eps);  // without dx, x is only read
  PLLM_CUDA_LAUNCHED();
}

void CudaBackend::add_rmsnorm(float* y, float* x, const float* dx, const float* w, int rows, int dim, float eps) {
  rmsnorm_kernel<<<rows, 512>>>(y, x, dx, w, dim, eps);
  PLLM_CUDA_LAUNCHED();
}

// sms: the GPU's cores. A bigger tile or block shares more loads, but a core needs several warps to stay busy.
template <WeightFormat F>
static void launch_int_matmul(float* y, const float* x, const QuantizedRows& q, const void* w, const float* scale, int n, int k,
                              int rows, unsigned sms) {
  auto grid = [&](int tokens, int out_rows) { return dim3(blocks_for(size_t(n), tokens), blocks_for(size_t(rows), out_rows)); };
  const dim3 tiles = grid(16, 32);
  const unsigned warps = tiles.x * tiles.y;
  if (n == 1) int_matmul_one_token_kernel<F><<<blocks_for(size_t(rows), 32), kOneTokenWarps<F> * kWarp>>>(y, x, w, scale, k, rows);
  else if (warps < 5 * sms) int_matmul_kernel<F, 1, 2, 2, 1, 1><<<grid(16, 16), kWarp>>>(y, q, w, scale, n, k, rows);
  else if (n <= 32) int_matmul_kernel<F, 2, 2, 1, 1, 1><<<tiles, kWarp>>>(y, q, w, scale, n, k, rows);
  else if (warps < 20 * sms) int_matmul_kernel<F, 2, 2, 1, 4, 1><<<grid(64, 32), 4 * kWarp>>>(y, q, w, scale, n, k, rows);
  else int_matmul_kernel<F, 2, 2, 1, 4, 2><<<grid(64, 64), 8 * kWarp>>>(y, q, w, scale, n, k, rows);
  PLLM_CUDA_LAUNCHED();
}

void CudaBackend::matmul(float* y, const float* x, const WeightView& w, int n, int k, int rows) {
  if (w.format == WeightFormat::kBf16) {
    const unsigned row_blocks = blocks_for(size_t(rows), 32);
    if (n == 1) matmul_split_kernel<1, 16><<<dim3(1, row_blocks), 16 * kWarp>>>(y, x, w.bf16, n, k, rows);
    else {
      const size_t bytes = size_t(n + 7) / 8 * 8 * size_t(k) * sizeof(uint16_t);  // whole tiles of 8 tokens
      if (xq_.size() < bytes) xq_ = DeviceBuffer<int8_t>(bytes);
      auto* xr = reinterpret_cast<uint16_t*>(xq_.data());
      round_kernel<<<dim3(blocks_for(size_t(k), 256), unsigned(n)), 256>>>(xr, x, k);
      PLLM_CUDA_LAUNCHED();
      const unsigned tiles = blocks_for(size_t(n), 16);  // per 32 rows
      if (tiles == 1 || tiles * row_blocks < 5 * sms_)
        matmul_split_kernel<2, 4><<<dim3(tiles, row_blocks), 4 * kWarp>>>(y, xr, w.bf16, n, k, rows);
      else
        matmul_batch_kernel<<<dim3(blocks_for(size_t(n), 64), blocks_for(size_t(rows), 128)), 8 * kWarp>>>(
            y, reinterpret_cast<const uint2*>(xr), reinterpret_cast<const uint4*>(w.bf16), n, k, rows);
    }
    PLLM_CUDA_LAUNCHED();
    return;
  }
  QuantizedRows q{};
  if (n > 1) {
    const int groups = k / kQuantGroup;
    const size_t all = size_t(n + 7) / 8 * 8 * size_t(groups), values = all * kQuantGroup;  // whole tiles of 8 tokens
    if (xq_.size() < 2 * values) xq_ = DeviceBuffer<int8_t>(2 * values);
    if (xs_.size() < 2 * all) xs_ = DeviceBuffer<float>(2 * all);
    q = {xq_.data(), xq_.data() + values, reinterpret_cast<float2*>(xs_.data())};
    quantize_rows_kernel<<<dim3(blocks_for(size_t(groups), 4), unsigned(n)), 4 * kWarp>>>(q, x, groups);
    PLLM_CUDA_LAUNCHED();
  }
  if (w.format == WeightFormat::kInt8) launch_int_matmul<WeightFormat::kInt8>(y, x, q, w.q, w.scale, n, k, rows, sms_);
  else launch_int_matmul<WeightFormat::kInt4>(y, x, q, w.q4, w.scale, n, k, rows, sms_);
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

template <class T>
void CudaBackend::rope_store(float* qkv, int n, int stride, int hq, int hkv, int d, const float* cos,
                             const float* sin, T* k_pool, T* v_pool, const KvLayout& kv) {
  rope_store_kernel<T><<<dim3(unsigned(n), unsigned(hq + hkv)), unsigned(d / 2)>>>(qkv, stride, hq, hkv, d, cos, sin,
                                                                                    k_pool, v_pool, kv.slot, kv.rows);
  PLLM_CUDA_LAUNCHED();
}

// log2 of the page size, after checking what both attention kernels rely on.
static int check_attention_shape(const KvLayout& kv, int d) {
  const int page_shift = std::countr_zero(unsigned(kv.page_size));
  if (kv.page_size != 1 << page_shift || kv.page_size < 16 || d != kHeadDim) {
    std::fprintf(stderr, "pllm: the CUDA attention kernels need pages of 16, 32, ... tokens and head_dim %d\n", kHeadDim);
    std::abort();
  }
  return page_shift;
}

template <class T>
static void launch_attention(float* ctx, const float* qkv, int stride, const T* k_pool, const T* v_pool, int n, const KvLayout& kv,
                             int hq, int hkv, int d) {
  const int page_shift = check_attention_shape(kv, d), group = hq / hkv;
  const int heads = group % 2 == 0 ? 2 : 1;  // G
  const dim3 grid(static_cast<unsigned>(n), static_cast<unsigned>(hq / heads));
  const unsigned block = (n >= 8 ? 4 : kAttnParts) * kWarp;
  const float scale = 1.0f / sqrtf(float(d));
  if (heads == 2) attention_kernel<2, T><<<grid, block>>>(ctx, qkv, stride, k_pool, v_pool, kv, page_shift, hq, group, scale);
  else attention_kernel<1, T><<<grid, block>>>(ctx, qkv, stride, k_pool, v_pool, kv, page_shift, hq, group, scale);
  PLLM_CUDA_LAUNCHED();
}

void CudaBackend::attention(float* ctx, const float* qkv, int stride, const float* k_pool, const float* v_pool, int n,
                            const KvLayout& kv, int hq, int hkv, int d) {
  launch_attention(ctx, qkv, stride, k_pool, v_pool, n, kv, hq, hkv, d);
}

void CudaBackend::attention(float* ctx, const float* qkv, int stride, const uint16_t* k_pool, const uint16_t* v_pool, int n,
                            const KvLayout& kv, int hq, int hkv, int d) {
  if (!tiled_kv_) return launch_attention(ctx, qkv, stride, k_pool, v_pool, n, kv, hq, hkv, d);
  const int page_shift = check_attention_shape(kv, d), group = hq / hkv;
  const dim3 grid(static_cast<unsigned>(kv.run ? kv.runs : n), static_cast<unsigned>(hkv));
  const float scale = 1.0f / sqrtf(float(d));
  const bool single_tokens = int(grid.x) == n;
  if (single_tokens && group <= kSplitHeads && grid.x * grid.y <= sms_)
    attention_bf16_kernel<true><<<grid, kAttnParts * kWarp>>>(ctx, qkv, stride, k_pool, v_pool, kv, page_shift, hq, group, scale);
  else
    attention_bf16_kernel<false><<<grid, blocks_for(size_t(KvLayout::kMaxRun * group), 8) * kWarp>>>(
        ctx, qkv, stride, k_pool, v_pool, kv, page_shift, hq, group, scale);
  PLLM_CUDA_LAUNCHED();
}

template void CudaBackend::rope_store(float*, int, int, int, int, int, const float*, const float*, float*, float*, const KvLayout&);
template void CudaBackend::rope_store(float*, int, int, int, int, int, const float*, const float*, uint16_t*, uint16_t*,
                                      const KvLayout&);

void CudaBackend::silu_mul(float* act, const float* gate_up, int n, int inter) {
  silu_mul_kernel<<<blocks_for(size_t(n * inter), 256), 256>>>(act, gate_up, n, inter);
  PLLM_CUDA_LAUNCHED();
}

void CudaBackend::add(float* y, const float* x, size_t count) {
  add_kernel<<<blocks_for(count, 256), 256>>>(y, x, count);
  PLLM_CUDA_LAUNCHED();
}

void CudaBackend::argmax(int* out, const float* x, int rows, int dim) {
  if (top_.size() < size_t(rows)) top_ = DeviceBuffer<int>(size_t(rows));
  argmax_kernel<<<rows, 256>>>(top_.data(), x, dim);
  PLLM_CUDA_LAUNCHED();
  cuda::copy_to_host(out, top_.data(), size_t(rows) * sizeof(int));
}

void CudaBackend::digest(uint64_t* out, const float* x, int rows, int dim) {
  if (sums_.size() < size_t(rows)) sums_ = DeviceBuffer<uint64_t>(size_t(rows));
  digest_kernel<<<rows, 256>>>(sums_.data(), x, dim);
  PLLM_CUDA_LAUNCHED();
  cuda::copy_to_host(out, sums_.data(), size_t(rows) * sizeof(uint64_t));
}

}  // namespace pllm
