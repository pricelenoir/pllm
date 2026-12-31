// CPU reference kernels: fp32 math, with bf16, int8 or int4 matrix weights.
#pragma once
#include <cstdint>

#include "core/kv_layout.h"
#include "core/weights.h"
#include "core/thread_pool.h"

namespace pllm::cpu {

// y[t, r] = dot(x[t, :], w[r, :]) for t < n, r < rows.
//   x: [n, k] fp32 activations, w: [rows, k] bf16 weights as interleave_bf16 leaves them,
//   y: [n, rows] fp32. With n == 1 this is a matrix-vector product (decode); n > 1 is a batch of tokens
//   (prefill chunks and/or several requests' decode tokens).
// Each y[t, r] is summed in one fixed order, so it doesn't depend on n or on how rows were split across
// threads (batch invariance).
void matmul(float* y, const float* x, const uint16_t* w, int n, int k, int rows, ThreadPool& pool);
// PyTorch's nn.Linear layout, [rows][k] ([out, in]) -> [rows / 32, rounded up][k][32 rows]. The missing rows of the last 32 are left alone.
void interleave_bf16(const uint16_t* w, int rows, int k, uint16_t* out);
// int8 weights with one fp32 scale per kQuantGroup weights of a row. On the CPU the activations are quantized the
// same way (per token, per group: "W8A8 dynamic") so every dot product runs in int8 with `sdot`; integer sums are
// exact and groups are added in a fixed order, so results are batch-invariant.
// The CPU kernel reads the "blocks4x4" layout: q and scale as produced by interleave_int8, rows % 4 == 0.
void matmul(float* y, const float* x, const int8_t* q, const float* scale, int n, int k, int rows, ThreadPool& pool);
// Row-major (quantize_int8's layout, which CUDA reads) -> blocks4x4: rows in blocks of 4, each 4-column chunk's
// 4 x 4 bytes adjacent; each group's 4 scales adjacent.
void interleave_int8(const int8_t* q, const float* scale, int rows, int k, int8_t* q_out, float* scale_out);
// Its activation quantization, exposed for tests: per-group int8 quantization of n rows of k floats. A group with any
// |x| > kOutlier also gets a second int8 block for the residual (q2, scale2 > 0); other groups get scale2 = 0 and q2
// zero-filled.
// The threshold is 20 where LLM.int8() uses 6: in Qwen3, 6 would mark about half of the qkv and lm_head groups, with no
// gain in accuracy (scripts/activation_outliers.py counts them).
void quantize_rows(const float* x, int n, int k, int8_t* q, float* scale, int8_t* q2, float* scale2);
// The scalar definition of quantize_rows (which is NEON-vectorized where available): tests only.
void quantize_rows_reference(const float* x, int n, int k, int8_t* q, float* scale, int8_t* q2, float* scale2);
// Symmetric round-to-nearest: scale = max|w| / 127 per group, q = round(w / scale). k % kQuantGroup == 0.
// col_scale (optional, k values): quantize w[r, j] * col_scale[j] instead (AWQ).
void quantize_int8(const uint16_t* w, int rows, int k, int8_t* q, float* scale, const float* col_scale = nullptr);

// int4 weights. The CPU runs them through the same W8A8 kernel: weights are unpacked to int8 in registers and dotted
// with the int8 activations, two weight groups (and scales) per activation group.
// The CPU kernel reads the "blocks4x4" layout: q4 and scale as produced by interleave_int4, rows % 4 == 0.
void matmul(float* y, const float* x, const uint8_t* q4, const float* scale, int n, int k, int rows, ThreadPool& pool);
// Row-major (quantize_int4's layout, which CUDA reads) -> blocks4x4: per block of 4 rows and 32-weight group, 4
// vectors of 16 bytes, each holding 4 bytes per row (weights 4m+j low, 16+4m+j high); the group's 4 scales adjacent.
void interleave_int4(const uint8_t* q4, const float* scale, int rows, int k, uint8_t* q4_out, float* scale_out);
// 16 levels q in [-8, 7] per group of kQuant4Group (32), scale chosen by a clipping search for the least squared
// error. k % kQuantGroup == 0. The scale may be negative (the largest-magnitude weight maps to -8).
void quantize_int4(const uint16_t* w, int rows, int k, uint8_t* q4, float* scale, const float* col_scale = nullptr);
void unpack_int4(const uint8_t* q4, int rows, int k, int8_t* out);  // -> rows*k int8 values (tests, references)

float dot(const float* a, const float* b, int k);

// y = w * x / sqrt(mean(x^2) + eps), one row of length dim. y may alias x.
void rmsnorm(float* y, const float* x, const float* w, int dim, float eps);

// Rotary position embedding, rotate-half style, in place on one head of length head_dim.
// cos/sin hold head_dim/2 values for this token's position.
void rope(float* x, const float* cos, const float* sin, int head_dim);

double softmax(float* x, int n);  // in place; returns log(sum exp(x)) of the input (the log-normalizer)
void silu_mul(float* out, const float* gate, const float* up, int n);  // silu(gate) * up
void add(float* y, const float* x, int n);                             // y += x
int argmax(const float* x, int n);

// ---- Model-shaped ops (called through CpuBackend) ----
// qkv rows are [q heads | k heads | v heads], each head d wide, rows `stride` floats apart.

// x[t] = widen(table[tokens[t]]), dim floats per row.
void embed(float* x, const uint16_t* table, const int* tokens, int n, int dim);
// Per-head RMSNorm of the q heads (weight q_norm) and k heads (weight k_norm) of n qkv rows, in place.
void head_rmsnorm(float* qkv, int n, int stride, int hq, int hk, int d, const float* q_norm,
                  const float* k_norm, float eps);
// cos/sin [n, half] for token positions pos[0..n): angle = pos[t] * inv_freq[i].
void rope_angles(float* cos, float* sin, const float* inv_freq, const int* pos, int n, int half);
// RoPE on the q and k heads of n qkv rows, then copy token t's k and v into row kv.slot[t] of one layer's
// paged K/V pool (kv_layout.h). A bf16 pool stores them rounded to nearest-even.
void rope_store(float* qkv, int n, int stride, int hq, int hkv, int d, const float* cos, const float* sin,
                float* k_pool, float* v_pool, const KvLayout& kv);
void rope_store(float* qkv, int n, int stride, int hq, int hkv, int d, const float* cos, const float* sin,
                uint16_t* k_pool, uint16_t* v_pool, const KvLayout& kv);
// Causal grouped-query attention for n tokens, each against its own sequence's positions 0..kv.pos[t]
// in one layer's paged K/V pool (which already holds them). ctx: [n, hq*d]. scratch: >= n*hq*kv.max_len floats.
// A bf16 pool is widened in registers (exact): the same bits as an fp32 pool holding the rounded values.
void attention(float* ctx, const float* qkv, int stride, const float* k_pool, const float* v_pool, int n,
               const KvLayout& kv, int hq, int hkv, int d, float* scratch, ThreadPool& pool);
void attention(float* ctx, const float* qkv, int stride, const uint16_t* k_pool, const uint16_t* v_pool, int n,
               const KvLayout& kv, int hq, int hkv, int d, float* scratch, ThreadPool& pool);

}  // namespace pllm::cpu
