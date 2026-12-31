#include "kernels/cpu/kernels.h"

#include <algorithm>
#include <cassert>
#include <bit>
#include <cmath>
#include <cstring>
#include <vector>
#if defined(__ARM_NEON)
#include <arm_neon.h>
#elif defined(__FMA__)
#include <immintrin.h>
#endif

#include "core/bf16.h"

namespace pllm::cpu {

namespace {
inline float widen(float x) { return x; }
inline float widen(uint16_t b) { return bf16_to_f32(b); }  // `shll #16` on NEON: exact

// ---- dot products of rows ----
// For norms and attention scores. A tile computes RB rows (of K) x NT vectors (queries) at once. Each 16-element step loads every row's
// vectors once into registers and reuses them for all NT, so it needs far fewer loads per fmla than separate dots.
//
// The summation order is written out with GCC/clang vector extensions, so the auto-vectorizer has no say in it: every
// (row, token) dot accumulates element i into 4-wide accumulator (i / 4) % 4, then adds (a0+a1)+(a2+a3), sums
// the 4 lanes as (0+1)+(2+3), and adds the k % 16 tail in order. The order is the same in every tile shape, so a
// token's result doesn't depend on which tile, batch or thread computed it (batch invariance), and fp32 and bf16
// rows holding the same values give bit-identical results. Both properties are tested.
// https://gcc.gnu.org/onlinedocs/gcc/Vector-Extensions.html · https://clang.llvm.org/docs/LanguageExtensions.html#vectors-and-extended-vectors
typedef float f4 __attribute__((vector_size(16)));
typedef uint16_t u16x4 __attribute__((vector_size(8)));
typedef uint32_t u32x4 __attribute__((vector_size(16)));
constexpr int kAcc = 4, kStep = 4 * kAcc;  // accumulators per dot, elements per step

// a * b + c, rounded once. C++ lets each compiler decide whether a * b + c is rounded once or twice, so every fused operation is
// written out and the file is compiled with -ffp-contract=off. Together with doing without the math library, whose results differ
// between systems, this gives the same bits on every CPU.
inline f4 fma4(f4 a, f4 b, f4 c) {
#if defined(__ARM_NEON)
  return vfmaq_f32(c, a, b);
#elif defined(__FMA__)
  return _mm_fmadd_ps(a, b, c);
#else
  for (int i = 0; i < 4; ++i) c[i] = std::fma(a[i], b[i], c[i]);
  return c;
#endif
}
inline f4 all4(float x) { return f4{x, x, x, x}; }

inline f4 load4(const float* p) {
  f4 v;
  std::memcpy(&v, p, sizeof v);  // unaligned 16-byte load (`ldr q`)
  return v;
}
inline f4 load4(const uint16_t* p) {  // 4 bf16 -> 4 fp32: zero-extend and shift left 16 (`ushll`), exact
  u16x4 h;
  std::memcpy(&h, p, sizeof h);
  return std::bit_cast<f4>(__builtin_convertvector(h, u32x4) << 16);
}

// Weight views: how the tile reads row r's 16 weights at column i (one step), and a single weight (the tail).
// The tile's arithmetic never changes; only the load does. Plain views cover fp32 and bf16 K/V.
template <class W>
struct PlainRows {
  const W* p;
  size_t k;
  void load16(size_t r, int i, f4 out[kAcc]) const {
    for (int a = 0; a < kAcc; ++a) out[a] = load4(p + r * k + size_t(i + 4 * a));
  }
  float at(size_t r, int i) const { return widen(p[r * k + size_t(i)]); }
  PlainRows from(size_t r0) const { return {p + r0 * k, k}; }
};

// y[t * ys + r] for r < RB, t < NT; rows of x are xs floats apart; w is a weight view starting at the tile's first row.
template <int RB, int NT, class WV>
inline void tile(float* y, size_t ys, const float* x, size_t xs, const WV& w, int k) {
  f4 acc[RB][NT][kAcc] = {};
  const int ks = k - k % kStep;
  for (int i = 0; i < ks; i += kStep) {
    f4 wv[RB][kAcc];
    for (int r = 0; r < RB; ++r) w.load16(size_t(r), i, wv[r]);
    for (int t = 0; t < NT; ++t)
      for (int a = 0; a < kAcc; ++a) {
        const f4 xv = load4(x + size_t(t) * xs + size_t(i + 4 * a));
        for (int r = 0; r < RB; ++r) acc[r][t][a] = fma4(xv, wv[r][a], acc[r][t][a]);
      }
  }
  for (int r = 0; r < RB; ++r)
    for (int t = 0; t < NT; ++t) {
      const f4 s = (acc[r][t][0] + acc[r][t][1]) + (acc[r][t][2] + acc[r][t][3]);
      float v = (s[0] + s[1]) + (s[2] + s[3]);
      for (int i = ks; i < k; ++i) v = std::fma(x[size_t(t) * xs + size_t(i)], w.at(size_t(r), i), v);
      y[size_t(t) * ys + size_t(r)] = v;
    }
}

}  // namespace

float dot(const float* a, const float* b, int k) {
  float y;
  tile<1, 1>(&y, 1, a, size_t(k), PlainRows<float>{b, size_t(k)}, k);
  return y;
}

// ---- bf16 matmul ----
// One result is added up in sections of kSection columns: each is a chain of fused steps that starts from 0, and the sections are added in
// order. Short chains keep the rounding errors small. A GPU can do several sections or 8 x 8 results at once; a CPU computes many rows at
// once, so the weights of 32 rows are stored side by side. One token then reads its weights from memory strictly in order.
namespace {
constexpr int kSection = 64;
constexpr size_t kSide = 32;  // rows side by side

// 4 V rows x T tokens, of which the first `rows` rows are wanted. All V T sums of a section stay in registers.
template <int V, int T>
void bf16_tile(float* y, size_t ys, const float* x, size_t xs, const uint16_t* w, int k, size_t rows) {
  f4 total[T][V] = {};
  for (int s = 0; s < k; s += kSection) {
    f4 sum[T][V] = {};
    auto column = [&](int c, const auto& x_of) __attribute__((always_inline)) {
      for (int v = 0; v < V; ++v) {
        const f4 wv = load4(w + size_t(c) * kSide + v * 4);
        for (int t = 0; t < T; ++t) sum[t][v] = fma4(x_of(t), wv, sum[t][v]);
      }
    };
    const int end = std::min(s + kSection, k);
    int c = s;
    for (; c + 4 <= end; c += 4) {
      f4 xv[T];  // 4 columns: one load instead of 4
      for (int t = 0; t < T; ++t) xv[t] = load4(x + size_t(t) * xs + size_t(c));
      column(c, [&](int t) { return __builtin_shufflevector(xv[t], xv[t], 0, 0, 0, 0); });
      column(c + 1, [&](int t) { return __builtin_shufflevector(xv[t], xv[t], 1, 1, 1, 1); });
      column(c + 2, [&](int t) { return __builtin_shufflevector(xv[t], xv[t], 2, 2, 2, 2); });
      column(c + 3, [&](int t) { return __builtin_shufflevector(xv[t], xv[t], 3, 3, 3, 3); });
    }
    for (; c < end; ++c) column(c, [&](int t) { return all4(x[size_t(t) * xs + size_t(c)]); });
    for (int t = 0; t < T; ++t)
      for (int v = 0; v < V; ++v) total[t][v] += sum[t][v];
  }
  for (size_t t = 0; t < size_t(T); ++t) std::memcpy(y + t * ys, total[t], std::min(size_t(V) * 4, rows) * sizeof(float));
}
}  // namespace

void interleave_bf16(const uint16_t* w, int rows, int k, uint16_t* out) {
  for (size_t r = 0; r < size_t(rows); ++r)
    for (size_t c = 0; c < size_t(k); ++c) out[(r / kSide * size_t(k) + c) * kSide + r % kSide] = w[r * size_t(k) + c];
}

void matmul(float* y, const float* x, const uint16_t* w, int n, int k, int rows, ThreadPool& pool) {
  // Threads take blocks of kSide rows, ~8 times each: long runs of weights suit the hardware prefetcher, and uneven cores still balance
  // out. A block's weights are read from memory once and then come from the cache for the other tokens.
  const size_t ys = size_t(rows), xs = size_t(k), blocks = (ys + kSide - 1) / kSide;
  pool.parallel_for(blocks, std::max<size_t>(1, blocks / (size_t(pool.threads()) * 8)), [&](size_t b0, size_t b1) {
    for (size_t r0 = b0 * kSide; r0 < std::min(b1 * kSide, ys); r0 += kSide) {
      const size_t left = std::min(kSide, ys - r0);
      // 16 sums under way keep a core's fused steps busy. One token waits for memory anyway.
      auto run = [&]<int V, int T>(int t) {
        for (size_t r = 0; r < left; r += size_t(V) * 4)
          bf16_tile<V, T>(y + size_t(t) * ys + r0 + r, ys, x + size_t(t) * xs, xs, w + r0 * xs + r, k, left - r);
      };
      int t = 0;
      for (; t + 8 <= n; t += 8) run.template operator()<2, 8>(t);
      for (; t + 4 <= n; t += 4) run.template operator()<4, 4>(t);
      for (; t + 2 <= n; t += 2) run.template operator()<8, 2>(t);
      if (t < n) run.template operator()<8, 1>(t);
    }
  });
}

namespace {
// One activation group (64 values) -> int8 block q, scale s, and for outlier groups the residual block q2, scale s2
// (see quantize_rows). This scalar form is the definition; the NEON form below must give the same bits (tested).
inline void quantize_group_scalar(const float* v, int8_t* q, float& s_out, int8_t* q2, float& s2_out) {
  float mx = 0;
  for (int i = 0; i < kQuantGroup; ++i) mx = std::max(mx, std::abs(v[i]));
  const float s = mx / 127.0f, inv = s > 0 ? 1.0f / s : 0.0f;
  for (int i = 0; i < kQuantGroup; ++i) q[i] = int8_t(std::clamp(std::nearbyint(v[i] * inv), -127.0f, 127.0f));
  s_out = s;
  if (!(mx > kOutlier)) {
    std::memset(q2, 0, kQuantGroup);
    s2_out = 0;
    return;
  }
  float r[kQuantGroup], mr = 0;
  for (int i = 0; i < kQuantGroup; ++i) {
    r[i] = std::fma(-float(q[i]), s, v[i]);
    mr = std::max(mr, std::abs(r[i]));
  }
  const float s2 = mr / 127.0f, inv2 = s2 > 0 ? 1.0f / s2 : 0.0f;
  for (int i = 0; i < kQuantGroup; ++i) q2[i] = int8_t(std::clamp(std::nearbyint(r[i] * inv2), -127.0f, 127.0f));
  s2_out = s2;
}

#if defined(__ARM_NEON)
// NEON: 16 vectors per group. Same operations as the scalar definition: max |x| is exact in any order (vmaxnmq, like
// std::max here, ignores a NaN second operand), x * inv is the same IEEE multiply, vcvtnq rounds to nearest-even like
// nearbyint in the default mode, the clamp is the same, and vfmaq is the same fused multiply-add. Speed
// matters here because at n = 1 this runs single-threaded before every matmul.
inline void quantize16(const float32x4_t* v, float inv, int8_t* out) {
  const int32x4_t lo = vdupq_n_s32(-127), hi = vdupq_n_s32(127);
  for (int i = 0; i < 16; i += 4) {
    int32x4_t c[4];
    for (int j = 0; j < 4; ++j) c[j] = vmaxq_s32(lo, vminq_s32(hi, vcvtnq_s32_f32(vmulq_n_f32(v[i + j], inv))));
    const int16x8_t a = vcombine_s16(vmovn_s32(c[0]), vmovn_s32(c[1])), b = vcombine_s16(vmovn_s32(c[2]), vmovn_s32(c[3]));
    vst1q_s8(out + 4 * i, vcombine_s8(vmovn_s16(a), vmovn_s16(b)));
  }
}
inline float max_abs16(const float32x4_t* v) {
  float32x4_t m = vdupq_n_f32(0.0f);
  for (int i = 0; i < 16; ++i) m = vmaxnmq_f32(m, vabsq_f32(v[i]));
  return vmaxnmvq_f32(m);
}
inline void quantize_group(const float* p, int8_t* q, float& s_out, int8_t* q2, float& s2_out) {
  static_assert(kQuantGroup == 64);
  float32x4_t v[16];
  for (int i = 0; i < 16; ++i) v[i] = vld1q_f32(p + 4 * i);
  const float mx = max_abs16(v), s = mx / 127.0f, inv = s > 0 ? 1.0f / s : 0.0f;
  quantize16(v, inv, q);
  s_out = s;
  if (!(mx > kOutlier)) {
    std::memset(q2, 0, kQuantGroup);
    s2_out = 0;
    return;
  }
  for (int i = 0; i < 16; i += 4) {  // residual r = x - q * s, one fused op per value
    const int8x16_t b = vld1q_s8(q + 4 * i);
    const int16x8_t lo = vmovl_s8(vget_low_s8(b)), hi = vmovl_s8(vget_high_s8(b));
    const int32x4_t qi[4] = {vmovl_s16(vget_low_s16(lo)), vmovl_s16(vget_high_s16(lo)), vmovl_s16(vget_low_s16(hi)),
                             vmovl_s16(vget_high_s16(hi))};
    for (int j = 0; j < 4; ++j) v[i + j] = vfmaq_f32(v[i + j], vnegq_f32(vcvtq_f32_s32(qi[j])), vdupq_n_f32(s));
  }
  const float s2 = max_abs16(v) / 127.0f, inv2 = s2 > 0 ? 1.0f / s2 : 0.0f;
  quantize16(v, inv2, q2);
  s2_out = s2;
}
#else
inline void quantize_group(const float* p, int8_t* q, float& s, int8_t* q2, float& s2) { quantize_group_scalar(p, q, s, q2, s2); }
#endif
}  // namespace

void quantize_rows(const float* x, int n, int k, int8_t* q, float* scale, int8_t* q2, float* scale2) {
  // A group holding an outlier (|x| > kOutlier) has a coarse step s, which rounds its ordinary values to ~0. Such
  // groups get a second int8 block for the residual of the first rounding: r = x - q * s (one fma, so exact),
  // quantized with its own scale s2 = max|r| / 127 <= s / 254. Together x ~ s q + s2 q2 to within max|x| / 64,516.
  // Treating outlier groups specially is LLM.int8()'s idea (Dettmers et al. 2022, arXiv:2208.07339), with a different
  // threshold. The largest outliers are "massive activations" (Sun et al. 2024, arXiv:2402.17762), up to |x| = 3,658
  // at down_proj's input. Normal groups: s2 = 0, q2 zero-filled.
  const int groups = k / kQuantGroup;
  for (int t = 0; t < n; ++t)
    for (int g = 0; g < groups; ++g) {
      const size_t at = size_t(t) * size_t(k) + size_t(g * kQuantGroup), gi = size_t(t) * size_t(groups) + size_t(g);
      quantize_group(x + at, q + at, scale[gi], q2 + at, scale2[gi]);
    }
}

void quantize_rows_reference(const float* x, int n, int k, int8_t* q, float* scale, int8_t* q2, float* scale2) {
  const int groups = k / kQuantGroup;
  for (int t = 0; t < n; ++t)
    for (int g = 0; g < groups; ++g) {
      const size_t at = size_t(t) * size_t(k) + size_t(g * kQuantGroup), gi = size_t(t) * size_t(groups) + size_t(g);
      quantize_group_scalar(x + at, q + at, scale[gi], q2 + at, scale2[gi]);
    }
}

namespace {
// One 32-weight int4 group (16 bytes, row-major as quantize_int4 writes it) -> 32 int8. Byte j = weight j (low
// nibble) | weight j+16 (high nibble). Sign extension of a 4-bit field: shift it to the top of the byte, then
// arithmetic-shift back down.
inline int8_t lo4(uint8_t b) { return int8_t(int8_t(uint8_t(b << 4)) >> 4); }
inline int8_t hi4(uint8_t b) { return int8_t(int8_t(b) >> 4); }
inline void unpack32(const uint8_t* p, int8_t* out) {
  for (int j = 0; j < kQuant4Group / 2; ++j) {
    out[j] = lo4(p[j]);
    out[j + kQuant4Group / 2] = hi4(p[j]);
  }
}

// Quantized activations (quantize_rows): token t's group g is the int8 block q[t, g] with scale s[t, g], plus, for
// outlier groups, a residual block q2[t, g] with scale s2[t, g] > 0 (s2 = 0: no second pass).
struct Acts {
  const int8_t* q;
  const float* s;
  const int8_t* q2;
  const float* s2;
  size_t k, groups;
};

// ---- Weight blocks ----
// Both CPU formats store rows in blocks of 4. Within a block, the 4 rows' weights for a 4-column chunk are 16
// adjacent bytes, so one lane-indexed `sdot` (vdotq_laneq_s32: weights x 4 activation bytes broadcast from one lane)
// adds 4 rows' partial dots, one per lane, with no horizontal reduction afterwards. llama.cpp repacks Q4_0/Q8_0 for
// ARM the same way (ggml/src/ggml-cpu/repack.cpp).
// A "subgroup" is the span one weight scale covers: int8 64 weights (= one activation group), int4 32. Block b's
// subgroup u is kSubBytes bytes at blk(b) + u * kSubBytes; its 4 scales (rows 4b..4b+3) are at sc(b) + 4 u.
// unpack_block (below) turns a block back into 4 row-major int8 rows, for the portable path.
struct Int8Blocks {
  static constexpr int kSub = kQuantGroup;
  [[maybe_unused]] static constexpr int kSubBytes = 4 * kSub;  // chunk c of a block: 16 bytes at 16 c
  const int8_t* q;
  const float* scale;
  size_t k;
  const uint8_t* blk(size_t b) const { return reinterpret_cast<const uint8_t*>(q) + b * 4 * k; }
  const float* sc(size_t b) const { return scale + b * (k / kSub) * 4; }
};
// int4: a 32-weight subgroup of a block is 64 bytes = 4 vectors P_m. P_m holds, for each row l, 4 bytes whose low
// nibbles are weights 4m..4m+3 and high nibbles weights 16+4m..16+4m+3 of that subgroup. So one load + 2 shifts give
// two 4-row chunks (m and 4 + m), for every token in the tile.
struct Int4Blocks {
  static constexpr int kSub = kQuant4Group;
  [[maybe_unused]] static constexpr int kSubBytes = 2 * kSub;
  const uint8_t* q;
  const float* scale;
  size_t k;
  const uint8_t* blk(size_t b) const { return q + b * 2 * k; }
  const float* sc(size_t b) const { return scale + b * (k / kSub) * 4; }
};

// Block b's 4 rows back to row-major int8 (row l at out + l k): the inverse of interleave_int8.
[[maybe_unused]] inline void unpack_block(const Int8Blocks& w, size_t b, int8_t* out) {
  const int8_t* p = w.q + b * 4 * w.k;
  for (size_t c = 0; c < w.k / 4; ++c)
    for (size_t l = 0; l < 4; ++l) std::memcpy(out + l * w.k + 4 * c, p + 16 * c + 4 * l, 4);
}

// One int8 output y[t, 4b + l], the plain way, from row l's weights wr (row-major, as unpack_block gives them):
// every kernel path must give exactly these bits (int4's version is the Int4Blocks portable_block).
// Per weight subgroup u, in order: acc = fma(float(d), xs * ws, acc); if s2 > 0: acc = fma(float(d2), xs2 * ws, acc).
float block_row_scalar(const int8_t* wr, const float* sc, int l, const Acts& x, size_t t) {
  constexpr int S = kQuantGroup;
  const int8_t *xq = x.q + t * x.k, *xq2 = x.q2 + t * x.k;
  const float *xs = x.s + t * x.groups, *xs2 = x.s2 + t * x.groups;
  float acc = 0;
  for (size_t u = 0; u < x.k / S; ++u) {
    const size_t g = u * S / kQuantGroup;
    int32_t d1 = 0, d2 = 0;
    for (size_t i = u * S; i < (u + 1) * S; ++i) {  // contiguous, so the compiler vectorizes it
      d1 += int32_t(xq[i]) * wr[i];
      d2 += int32_t(xq2[i]) * wr[i];
    }
    const float ws = sc[4 * u + size_t(l)];
    acc = std::fma(float(d1), xs[g] * ws, acc);
    if (xs2[g] > 0) acc = std::fma(float(d2), xs2[g] * ws, acc);
  }
  return acc;
}

// Portable path (no `sdot`): int8 blocks are unpacked to 4 row-major rows once per block, then dotted contiguously;
// int4 blocks are read in place (unpacking every call cost more than the dot in decode). Same steps, same bits.
[[maybe_unused]] void portable_block(float* y, size_t ys, const Acts& x, const Int8Blocks& w, size_t b, int n) {
  thread_local std::vector<int8_t> rows4;  // this worker's copy of the block, row-major
  rows4.resize(4 * w.k);
  unpack_block(w, b, rows4.data());
  for (int t = 0; t < n; ++t)
    for (int l = 0; l < 4; ++l)
      y[size_t(t) * ys + 4 * b + size_t(l)] = block_row_scalar(rows4.data() + size_t(l) * w.k, w.sc(b), l, x, size_t(t));
}
[[maybe_unused]] void portable_block(float* y, size_t ys, const Acts& x, const Int4Blocks& w, size_t b, int n) {
  const uint8_t* p = w.blk(b);
  const float* sc = w.sc(b);
  for (int t = 0; t < n; ++t) {
    const int8_t *xq = x.q + size_t(t) * x.k, *xq2 = x.q2 + size_t(t) * x.k;
    const float *xs = x.s + size_t(t) * x.groups, *xs2 = x.s2 + size_t(t) * x.groups;
    for (size_t l = 0; l < 4; ++l) {
      float acc = 0;
      for (size_t u = 0; u < w.k / kQuant4Group; ++u) {
        const size_t g = u * kQuant4Group / kQuantGroup, x0 = 32 * u;
        int32_t d1 = 0, d2 = 0;
        for (size_t m = 0; m < 4; ++m)
          for (size_t j = 0; j < 4; ++j) {
            const uint8_t byte = p[u * 64 + 16 * m + 4 * l + j];
            const int32_t lo = lo4(byte), hi = hi4(byte);
            d1 += xq[x0 + 4 * m + j] * lo + xq[x0 + 16 + 4 * m + j] * hi;
            d2 += xq2[x0 + 4 * m + j] * lo + xq2[x0 + 16 + 4 * m + j] * hi;
          }
        const float ws = sc[4 * u + l];
        acc = std::fma(float(d1), xs[g] * ws, acc);
        if (xs2[g] > 0) acc = std::fma(float(d2), xs2[g] * ws, acc);
      }
      y[size_t(t) * ys + 4 * b + l] = acc;
    }
  }
}

#if defined(__ARM_FEATURE_DOTPROD)
// The 4 rows' exact int32 dots of one subgroup (weights at p) with T tokens' int8 activation blocks xr[t] + off:
// lane l of d[t] = row 4b + l with token t. The products are grouped differently from the scalar loop, but integer
// sums are exact, so d is the same.
template <int T>
inline void block_dots(const Int8Blocks&, const uint8_t* p, const int8_t* const* xr, size_t off, int32x4_t* d) {
  for (int t = 0; t < T; ++t) d[t] = vdupq_n_s32(0);
  for (int v = 0; v < 4; ++v) {  // activations 16v..16v+15 = chunks 4v..4v+3, one per lane of xv
    int8x16_t xv[T];
    for (int t = 0; t < T; ++t) xv[t] = vld1q_s8(xr[t] + off + 16 * size_t(v));
    const int8_t* c = reinterpret_cast<const int8_t*>(p) + 64 * v;
    const int8x16_t w0 = vld1q_s8(c), w1 = vld1q_s8(c + 16), w2 = vld1q_s8(c + 32), w3 = vld1q_s8(c + 48);
    for (int t = 0; t < T; ++t) {
      d[t] = vdotq_laneq_s32(d[t], w0, xv[t], 0);
      d[t] = vdotq_laneq_s32(d[t], w1, xv[t], 1);
      d[t] = vdotq_laneq_s32(d[t], w2, xv[t], 2);
      d[t] = vdotq_laneq_s32(d[t], w3, xv[t], 3);
    }
  }
}
template <int M, int T>
inline void int4_step(const uint8_t* p, const int8x16_t* x0, const int8x16_t* x1, int32x4_t* d) {
  const int8x16_t b = vreinterpretq_s8_u8(vld1q_u8(p + 16 * M));
  const int8x16_t lo = vshrq_n_s8(vshlq_n_s8(b, 4), 4), hi = vshrq_n_s8(b, 4);  // chunks M and 4 + M
  for (int t = 0; t < T; ++t) {
    d[t] = vdotq_laneq_s32(d[t], lo, x0[t], M);
    d[t] = vdotq_laneq_s32(d[t], hi, x1[t], M);
  }
}
template <int T>
inline void block_dots(const Int4Blocks&, const uint8_t* p, const int8_t* const* xr, size_t off, int32x4_t* d) {
  int8x16_t x0[T], x1[T];  // activations 0..15 (chunks 0..3) and 16..31 (chunks 4..7) of the subgroup
  for (int t = 0; t < T; ++t) {
    d[t] = vdupq_n_s32(0);
    x0[t] = vld1q_s8(xr[t] + off);
    x1[t] = vld1q_s8(xr[t] + off + 16);
  }
  int4_step<0, T>(p, x0, x1, d);
  int4_step<1, T>(p, x0, x1, d);
  int4_step<2, T>(p, x0, x1, d);
  int4_step<3, T>(p, x0, x1, d);
}

// One block (rows 4b..4b+3) x T tokens (t0..t0+T-1), T <= 4: one float32x4 accumulator per token, lane = row. Per
// subgroup: the 4 rows' dots for all T tokens (each weight load serves T tokens), then per token one convert,
// one multiply (the 4 rows' scales times the token's scale) and one fma, plus the residual pass for tokens whose
// group has one. Per (row, token) exactly block_row_scalar's steps, so the same bits for decode (T = 1), any batch,
// and any position in it.
template <int T, class W>
inline void block_tile(float* y, size_t ys, const Acts& x, const W& w, size_t b, int t0) {
  constexpr int S = W::kSub, per = kQuantGroup / S;  // subgroups per activation group
  const int8_t *xr[T], *xr2[T];
  const float *xs[T], *xs2[T];
  for (int t = 0; t < T; ++t) {
    const size_t tt = size_t(t0 + t);
    xr[t] = x.q + tt * x.k, xr2[t] = x.q2 + tt * x.k;
    xs[t] = x.s + tt * x.groups, xs2[t] = x.s2 + tt * x.groups;
  }
  const uint8_t* blk = w.blk(b);
  const float* sc = w.sc(b);
  float32x4_t acc[T];
  for (int t = 0; t < T; ++t) acc[t] = vdupq_n_f32(0.0f);
  for (size_t g = 0; g < x.groups; ++g) {
    bool two = false;
    for (int t = 0; t < T; ++t) two |= xs2[t][g] > 0;
    for (int h = 0; h < per; ++h) {
      const size_t u = g * per + size_t(h);
      const float32x4_t ws = vld1q_f32(sc + 4 * u);  // the 4 rows' scales
      int32x4_t d[T];
      block_dots<T>(w, blk + u * W::kSubBytes, xr, u * S, d);
      for (int t = 0; t < T; ++t) acc[t] = vfmaq_f32(acc[t], vcvtq_f32_s32(d[t]), vmulq_n_f32(ws, xs[t][g]));
      if (two) {
        block_dots<T>(w, blk + u * W::kSubBytes, xr2, u * S, d);
        for (int t = 0; t < T; ++t)
          if (xs2[t][g] > 0) acc[t] = vfmaq_f32(acc[t], vcvtq_f32_s32(d[t]), vmulq_n_f32(ws, xs2[t][g]));
      }
    }
  }
  for (int t = 0; t < T; ++t) vst1q_f32(y + size_t(t0 + t) * ys + 4 * b, acc[t]);
}
#endif

// y[t, r] for all tokens and rows: threads split the blocks; each block is swept over all tokens 4 at a time, so its
// weights (4k bytes for int8, 2k for int4) stay in L1 while the activations (<= 64 x 3,072 bytes) come from L2.
template <class W>
void block_matmul(float* y, const Acts& x, const W& w, int n, int rows, ThreadPool& pool) {
  const size_t blocks = size_t(rows) / 4, ys = size_t(rows);
  const size_t grain = std::max<size_t>(4, blocks / (size_t(pool.threads()) * 4));
  pool.parallel_for(blocks, grain, [&](size_t b0, size_t b1) {
    for (size_t b = b0; b < b1; ++b) {
#if defined(__ARM_FEATURE_DOTPROD)
      int t = 0;
      for (; t + 4 <= n; t += 4) block_tile<4>(y, ys, x, w, b, t);
      switch (n - t) {
        case 3: block_tile<3>(y, ys, x, w, b, t); break;
        case 2: block_tile<2>(y, ys, x, w, b, t); break;
        case 1: block_tile<1>(y, ys, x, w, b, t); break;
        default: break;
      }
#else
      portable_block(y, ys, x, w, b, n);
#endif
    }
  });
}

// Quantizes the activations (n rows of k) once, then runs every dot product in int8. The buffers
// live per thread and only grow, so after the first few calls this allocates nothing.
template <class W>
void quantized_matmul(float* y, const float* x, const W& w, int n, int k, int rows, ThreadPool& pool) {
  assert(rows % 4 == 0);
  thread_local std::vector<int8_t> xq, xq2;
  thread_local std::vector<float> xs, xs2;
  const size_t groups = size_t(k / kQuantGroup);
  for (auto* b : {&xq, &xq2}) b->resize(std::max(b->size(), size_t(n) * size_t(k)));
  for (auto* b : {&xs, &xs2}) b->resize(std::max(b->size(), size_t(n) * groups));
  // Pointers taken here: inside a parallel lambda, `xq` would name the *worker's* thread_local buffer.
  const Acts a{xq.data(), xs.data(), xq2.data(), xs2.data(), size_t(k), groups};
  int8_t *q = xq.data(), *q2 = xq2.data();
  float *s = xs.data(), *s2 = xs2.data();
  if (n == 1) {
    quantize_rows(x, 1, k, q, s, q2, s2);
  } else {  // batches: tokens in parallel (each token's scales depend only on that token, so no bits change)
    pool.parallel_for(size_t(n), 1, [&](size_t b, size_t e) {
      quantize_rows(x + b * size_t(k), int(e - b), k, q + b * size_t(k), s + b * groups, q2 + b * size_t(k),
                    s2 + b * groups);
    });
  }
  block_matmul(y, a, w, n, rows, pool);
}
}  // namespace

void matmul(float* y, const float* x, const int8_t* q, const float* scale, int n, int k, int rows, ThreadPool& pool) {
  quantized_matmul(y, x, Int8Blocks{q, scale, size_t(k)}, n, k, rows, pool);
}

void matmul(float* y, const float* x, const uint8_t* q4, const float* scale, int n, int k, int rows, ThreadPool& pool) {
  quantized_matmul(y, x, Int4Blocks{q4, scale, size_t(k)}, n, k, rows, pool);
}

void unpack_int4(const uint8_t* q4, int rows, int k, int8_t* out) {
  for (size_t g = 0; g < size_t(rows) * size_t(k) / kQuant4Group; ++g)
    unpack32(q4 + g * kQuant4Group / 2, out + g * kQuant4Group);
}

void interleave_int8(const int8_t* q, const float* scale, int rows, int k, int8_t* q_out, float* scale_out) {
  assert(rows % 4 == 0);
  const size_t K = size_t(k), G = K / kQuantGroup;
  for (size_t r = 0; r < size_t(rows); ++r) {
    const size_t b = r / 4, l = r % 4;
    for (size_t i = 0; i < K; ++i) q_out[b * 4 * K + i / 4 * 16 + l * 4 + i % 4] = q[r * K + i];
    for (size_t g = 0; g < G; ++g) scale_out[(b * G + g) * 4 + l] = scale[r * G + g];
  }
}

void interleave_int4(const uint8_t* q4, const float* scale, int rows, int k, uint8_t* q4_out, float* scale_out) {
  // quantize_int4's byte j of a group holds weights j (low) and j + 16 (high), exactly what lane l of P_{j/4} needs
  // at byte j % 4, so this is a pure byte shuffle.
  assert(rows % 4 == 0);
  const size_t K = size_t(k), U = K / kQuant4Group;
  for (size_t r = 0; r < size_t(rows); ++r) {
    const size_t b = r / 4, l = r % 4;
    for (size_t u = 0; u < U; ++u) {
      const uint8_t* src = q4 + (r * U + u) * 16;
      uint8_t* dst = q4_out + b * 2 * K + u * 64 + l * 4;
      for (size_t j = 0; j < 16; ++j) dst[j / 4 * 16 + j % 4] = src[j];
      scale_out[(b * U + u) * 4 + l] = scale[r * U + u];
    }
  }
}

void quantize_int4(const uint16_t* w, int rows, int k, uint8_t* q4, float* scale, const float* col_scale) {
  // Per group of 32: 16 levels q in [-8, 7] (4-bit two's complement uses them all). As in llama.cpp's Q4_0, the
  // largest-magnitude weight m maps to -8, so s = m / -8 can be negative. Then a clipping search: try s = a * m / -8
  // for a in [0.5, 1] and keep the s with the least squared error. Clipping a rare outlier buys finer steps for the
  // other 31 weights: on WikiText-2 with groups of 64, KL fell from 0.351 to 0.234 vs plain max/7 rounding
  // (scripts/quant_explore.py). Cost: 21 candidate passes over every weight at load time.
  constexpr int G = kQuant4Group, half = G / 2;
  const int groups = k / G;
  for (int r = 0; r < rows; ++r)
    for (int g = 0; g < groups; ++g) {
      const size_t base = size_t(r) * size_t(k) + size_t(g * G);
      float v[G], m = 0;
      for (int i = 0; i < G; ++i) {
        v[i] = bf16_to_f32(w[base + size_t(i)]) * (col_scale ? col_scale[g * G + i] : 1.0f);
        if (std::abs(v[i]) > std::abs(m)) m = v[i];
      }
      float best_s = 0, best_err = INFINITY;
      if (m != 0)
        for (int c = 0; c <= 20; ++c) {
          const float s = std::fma(0.025f, float(c), 0.5f) * m / -8.0f, inv = 1.0f / s;
          float err = 0;
          for (int i = 0; i < G; ++i) {
            const float d = std::fma(-std::clamp(std::nearbyint(v[i] * inv), -8.0f, 7.0f), s, v[i]);
            err = std::fma(d, d, err);
          }
          if (err < best_err) best_err = err, best_s = s;
        }
      scale[size_t(r) * size_t(groups) + size_t(g)] = best_s;
      int8_t q[G];
      for (int i = 0; i < G; ++i)
        q[i] = int8_t(best_s != 0 ? std::clamp(std::nearbyint(v[i] / best_s), -8.0f, 7.0f) : 0.0f);
      uint8_t* out = q4 + base / 2;
      for (int j = 0; j < half; ++j) out[j] = uint8_t((uint8_t(q[j]) & 0x0F) | (uint8_t(q[j + half]) << 4));
    }
}

void quantize_int8(const uint16_t* w, int rows, int k, int8_t* q, float* scale, const float* col_scale) {
  const int groups = k / kQuantGroup;
  for (int r = 0; r < rows; ++r)
    for (int g = 0; g < groups; ++g) {
      const size_t base = size_t(r) * size_t(k) + size_t(g * kQuantGroup);
      float mx = 0;
      for (int i = 0; i < kQuantGroup; ++i) mx = std::max(mx, std::abs((bf16_to_f32(w[base + size_t(i)]) * (col_scale ? col_scale[g * kQuantGroup + i] : 1.0f))));
      const float s = mx / 127.0f;
      scale[size_t(r) * size_t(groups) + size_t(g)] = s;
      for (int i = 0; i < kQuantGroup; ++i) {
        const float v = s > 0 ? std::nearbyint((bf16_to_f32(w[base + size_t(i)]) * (col_scale ? col_scale[g * kQuantGroup + i] : 1.0f)) / s) : 0.0f;
        q[base + size_t(i)] = int8_t(std::clamp(v, -127.0f, 127.0f));
      }
    }
}

void rmsnorm(float* y, const float* x, const float* w, int dim, float eps) {
  // HF Qwen3RMSNorm (modeling_qwen3.py L58-63): x * rsqrt(mean(x^2) + eps) * weight, in fp32.
  float ss = dot(x, x, dim);
  float inv = 1.0f / std::sqrt(ss / float(dim) + eps);
  for (int i = 0; i < dim; ++i) y[i] = w[i] * (x[i] * inv);
}

void rope(float* x, const float* cos, const float* sin, int head_dim) {
  // Rotate-half RoPE (modeling_qwen3.py L132-136, L160): the head is split into two halves
  // x1 = x[0:d/2], x2 = x[d/2:d], and pair (x1[i], x2[i]) is rotated by angle pos * inv_freq[i]:
  //   out1 = x1*cos - x2*sin,  out2 = x2*cos + x1*sin
  // (Not the interleaved (x[2i], x[2i+1]) pairing of the original RoPE paper / Meta's Llama code.)
  int half = head_dim / 2;
  for (int i = 0; i < half; ++i) {
    float x1 = x[i], x2 = x[i + half];
    x[i] = std::fma(x1, cos[i], -(x2 * sin[i]));
    x[i + half] = std::fma(x2, cos[i], x1 * sin[i]);
  }
}

// exp(y) for 4 floats at once (libm's exp is scalar, which is slow over a 152K-entry
// vocabulary). exp(y) = 2^k · 2^f with k = round(y · log2 e), f in [-0.5, 0.5] and 2^f by its degree-6 Taylor
// series: relative error < 2e-7. Below -87 (where 2^k would leave the normal float range) the result is exactly 0,
// like expf's underflow; callers pass y <= 0 (x - max), so it never overflows.
inline f4 exp4(f4 y) {
  typedef int32_t i4 __attribute__((vector_size(16)));
  const f4 lo = f4{} - 87.0f, round = f4{} + 12582912.0f;  // 1.5 · 2^23: (t + round) - round rounds t to an integer
  const i4 under = y < lo;
  y = std::bit_cast<f4>((std::bit_cast<i4>(y) & ~under) | (std::bit_cast<i4>(lo) & under));
  const f4 t = y * 1.44269504f, k = (t + round) - round, f = t - k;
  f4 p = fma4(f, all4(1.5403530e-4f), all4(1.3333558e-3f));
  for (const float c : {9.6181291e-3f, 5.5504109e-2f, 0.24022651f, 0.69314718f, 1.0f}) p = fma4(p, f, all4(c));
  const f4 e = p * std::bit_cast<f4>((__builtin_convertvector(k, i4) + 127) << 23);
  return std::bit_cast<f4>(std::bit_cast<i4>(e) & ~under);
}

// In place. Used by attention (a row of scores per head) and by temperature sampling (152K logits).
double softmax(float* x, int n) {
  const float mx = *std::max_element(x, x + n);  // subtracting the max keeps exp from overflowing
  double total = 0;  // float accumulators per 256-element block, blocks summed in double: ~1e-7 relative error
  f4 acc{};
  int i = 0;
  for (; i + 4 <= n; i += 4) {
    if ((i & 255) == 0) {
      total += double((acc[0] + acc[1]) + (acc[2] + acc[3]));
      acc = f4{};
    }
    const f4 e = exp4(load4(x + i) - mx);
    std::memcpy(x + i, &e, sizeof e);
    acc += e;
  }
  total += double((acc[0] + acc[1]) + (acc[2] + acc[3]));
  for (; i < n; ++i) total += double(x[i] = exp4(all4(x[i] - mx))[0]);
  const float inv = float(1.0 / total);
  for (int j = 0; j < n; ++j) x[j] *= inv;
  return double(mx) + std::log(total);  // log sum exp(x) = max + log sum exp(x - max)
}

void silu_mul(float* out, const float* gate, const float* up, int n) {
  // SwiGLU MLP (modeling_qwen3.py L81): down(silu(gate(x)) * up(x)); silu(g) = g * sigmoid(g).
  // Vectorized with exp4, which only takes y <= 0: with e = exp(-|g|), sigmoid(g) = 1 / (1 + e) for g >= 0 and
  // e / (1 + e) for g < 0, so exp never overflows. With scalar libm exp, this was 9.5% of int8 prefill time.
  int i = 0;
  for (; i + 4 <= n; i += 4) {
    typedef uint32_t u4 __attribute__((vector_size(16)));
    const f4 g = load4(gate + i), abs_g = std::bit_cast<f4>(std::bit_cast<u4>(g) & 0x7fffffffu);
    const f4 e = exp4(f4{} - abs_g), r = 1.0f / (1.0f + e);
    const f4 sig = g >= 0 ? r : e * r;
    const f4 o = g * sig * load4(up + i);
    std::memcpy(out + i, &o, sizeof o);
  }
  for (; i < n; ++i) {
    const float g = gate[i], e = exp4(all4(-std::abs(g)))[0], r = 1.0f / (1.0f + e);
    out[i] = g * (g >= 0 ? r : e * r) * up[i];
  }
}

void add(float* y, const float* x, int n) {
  for (int i = 0; i < n; ++i) y[i] += x[i];
}

int argmax(const float* x, int n) {
  return int(std::max_element(x, x + n) - x);  // first maximum on ties
}

void embed(float* x, const uint16_t* table, const int* tokens, int n, int dim) {
  // HF L373: a lookup, i.e. row tokens[t] of the [V, H] embedding matrix.
  for (int t = 0; t < n; ++t) {
    const size_t row = size_t(tokens[t]), d = size_t(dim);
    for (size_t i = 0; i < d; ++i) x[size_t(t) * d + i] = bf16_to_f32(table[(row / kSide * d + i) * kSide + row % kSide]);
  }
}

void head_rmsnorm(float* qkv, int n, int stride, int hq, int hk, int d, const float* q_norm,
                  const float* k_norm, float eps) {
  // Qwen3-specific (HF L229-230, L244-245): RMSNorm over each head's d values, before RoPE.
  // q heads then k heads are adjacent at the start of each row; v is not normalized.
  for (int t = 0; t < n; ++t) {
    float* row = qkv + size_t(t) * size_t(stride);
    for (int h = 0; h < hq + hk; ++h) rmsnorm(row + h * d, row + h * d, h < hq ? q_norm : k_norm, d, eps);
  }
}

void rope_angles(float* cos, float* sin, const float* inv_freq, const int* pos, int n, int half) {
  for (int t = 0; t < n; ++t)
    for (int i = 0; i < half; ++i) {
      // In fp32 as in HF (L124). The math libraries' double results differ in their last bits at most, which rounding to fp32 hides
      // (tested for every position), while their fp32 results differ visibly.
      const double a = double(float(pos[t]) * inv_freq[i]);
      cos[t * half + i] = float(std::cos(a));
      sin[t * half + i] = float(std::sin(a));
    }
}

namespace {
inline void store_kv(float* dst, const float* src, int n) { std::copy_n(src, n, dst); }
inline void store_kv(uint16_t* dst, const float* src, int n) {
  for (int i = 0; i < n; ++i) dst[i] = f32_to_bf16(src[i]);
}

template <class T>
void rope_store_impl(float* qkv, int n, int stride, int hq, int hkv, int d, const float* cos, const float* sin,
                     T* k_pool, T* v_pool, const KvLayout& kv) {
  const int half = d / 2;
  for (int t = 0; t < n; ++t) {
    float* row = qkv + size_t(t) * size_t(stride);
    for (int h = 0; h < hq + hkv; ++h) rope(row + h * d, cos + t * half, sin + t * half, d);  // HF L249
    // Store this token's (post-RoPE) k and its v in its page slot of the cache (HF L252), head by head.
    for (int h = 0; h < hkv; ++h) {
      const size_t at = (size_t(h) * size_t(kv.rows) + size_t(kv.slot[t])) * size_t(d);
      store_kv(k_pool + at, row + (hq + h) * d, d);
      store_kv(v_pool + at, row + (hq + hkv + h) * d, d);
    }
  }
}
}  // namespace

void rope_store(float* qkv, int n, int stride, int hq, int hkv, int d, const float* cos, const float* sin,
                float* k_pool, float* v_pool, const KvLayout& kv) {
  rope_store_impl(qkv, n, stride, hq, hkv, d, cos, sin, k_pool, v_pool, kv);
}
void rope_store(float* qkv, int n, int stride, int hq, int hkv, int d, const float* cos, const float* sin,
                uint16_t* k_pool, uint16_t* v_pool, const KvLayout& kv) {
  rope_store_impl(qkv, n, stride, hq, hkv, d, cos, sin, k_pool, v_pool, kv);
}

namespace {
// Attention's softmax over one row of raw q.k dots: p = exp(scale * s - max) / sum, in place. It is separate from
// softmax(), which finds the max with a scalar loop, sums in double and returns a log, all slow for a step that runs
// per head and token. Fixed order (lanes, then (0+1)+(2+3)), so every row's result is the same in any batch. The tail
// runs through exp4 too, padded with -inf (exp4 gives exactly 0 there).
inline void attn_softmax(float* row, int len, float scale) {
  const int full = len - len % 4;
  f4 vmax = f4{} - INFINITY;
  for (int i = 0; i < full; i += 4) {
    const f4 v = load4(row + i) * scale;
    std::memcpy(row + i, &v, sizeof v);
    vmax = vmax > v ? vmax : v;
  }
  f4 tail = f4{} - INFINITY;
  for (int i = full; i < len; ++i) tail[i - full] = row[i] * scale;
  vmax = vmax > tail ? vmax : tail;
  const float m = std::max(std::max(vmax[0], vmax[1]), std::max(vmax[2], vmax[3]));
  f4 acc[8] = {};  // 32 chains, position i in chain i % 32: a GPU adds them up with 32 threads
  for (int i = 0; i < full; i += 4) {
    const f4 e = exp4(load4(row + i) - m);
    std::memcpy(row + i, &e, sizeof e);
    acc[i / 4 % 8] += e;
  }
  const f4 et = exp4(tail - m);
  acc[full / 4 % 8] += et;
  for (int i = full; i < len; ++i) row[i] = et[i - full];
  float sum[8];
  for (int i = 0; i < 8; ++i) sum[i] = (acc[i][0] + acc[i][1]) + (acc[i][2] + acc[i][3]);
  const float inv = 1.0f / (((sum[0] + sum[1]) + (sum[2] + sum[3])) + ((sum[4] + sum[5]) + (sum[6] + sum[7])));
  for (int i = 0; i < full; i += 4) {
    const f4 v = load4(row + i) * inv;
    std::memcpy(row + i, &v, sizeof v);
  }
  for (int i = full; i < len; ++i) row[i] *= inv;
}
}  // namespace

namespace {
// Attention's weighted sum of V rows: out_h[j] = sum_p w_h[p] * v[p][j] for NH query heads sharing one KV head,
// w_h = scores row h (L apart). Each output element is kAttnChains fma chains, added up in order; positions p .. p + 63 of a block go to
// chain (p / 64) % 8. That order depends on positions only, so NH, C, the page size and the batch never change the bits. Several
// chains, because with a single one a GPU's threads would have to wait for their loads one after the other.
// Within a block the walk is page by page, and all column passes of a page run while its rows are in L1, with the running sums kept in
// `part` between pages. Running each column pass over the whole sequence instead reads C-column slices of rows far apart, and ran at
// half the speed of the K step.
constexpr int kAttnChains = 8, kAttnBlock = 64, kMaxHeadDim = 256;
template <int NH, int C, class T>
inline void attn_v(float* out, const float* w, size_t L, const T* vh, const KvLayout& kv, int off, int len, int d) {
  const int P = kv.page_size;
  float part[size_t(NH) * kMaxHeadDim];
  assert(d <= kMaxHeadDim);
  std::fill_n(out, NH * d, 0.0f);
  for (int chain = 0; chain < kAttnChains && chain * kAttnBlock < len; ++chain) {
    std::fill_n(part, NH * d, 0.0f);
    for (int p0 = chain * kAttnBlock, m; p0 < len; p0 += m) {
      const T* rows = vh + size_t(kv_row(kv.pages, off, p0, P)) * size_t(d);
      m = std::min({P - p0 % P, kAttnBlock - p0 % kAttnBlock, len - p0});  // up to the end of the page or the block
      for (int jb = 0; jb < d; jb += C) {
        f4 acc[NH][C / 4];  // running sums live in `part` between pages (fp32 either way: same bits)
        for (int h = 0; h < NH; ++h)
          for (int u = 0; u < C / 4; ++u) acc[h][u] = load4(part + h * d + jb + 4 * u);
        const T* vp = rows + jb;
        for (int r = 0; r < m; ++r, vp += d) {
          f4 v[C / 4];
          for (int u = 0; u < C / 4; ++u) v[u] = load4(vp + 4 * u);
          for (int h = 0; h < NH; ++h) {
            const float wp = w[size_t(h) * L + size_t(p0 + r)];
            for (int u = 0; u < C / 4; ++u) acc[h][u] = fma4(all4(wp), v[u], acc[h][u]);
          }
        }
        for (int h = 0; h < NH; ++h) std::memcpy(part + h * d + jb, acc[h], sizeof acc[h]);
      }
      if ((p0 + m) % kAttnBlock == 0) p0 += (kAttnChains - 1) * kAttnBlock;  // the chain's next block
    }
    add(out, part, NH * d);
  }
}

template <class T>  // T: float or uint16_t (bf16) K/V pools
void attention_impl(float* ctx, const float* qkv, int stride, const T* k_pool, const T* v_pool, int n,
                    const KvLayout& kv, int hq, int hkv, int d, float* scratch, ThreadPool& pool) {
  // Scaled dot-product attention, causal, with grouped-query attention (HF L177-199).
  // For token t (position p_t = kv.pos[t] in its own sequence) and query head h:
  //   scores[p] = q_h . k_{kvh}[p] / sqrt(d)   for p in [0, p_t]   (causal: never look ahead)
  //   ctx_h     = sum_p softmax(scores)[p] * v_{kvh}[p]
  // GQA: kvh = h / group. HF's repeat_kv (L165-174) repeats each KV head `group` times
  // consecutively, so with group = 2 query heads 2j and 2j+1 share KV head j.
  // Position p of token t's sequence is physical row kv_row(...) of the pool, and KV head kvh's rows are a contiguous
  // [rows][d] block, so a head's K (or V) is read as one stream.
  //
  // One work item per (token, KV head), handling the query heads that share it 2 at a time, so each K and V row is
  // read once for both. Decode with one request has only 8 items for 6 threads. One item per query head balances
  // better, but then two cores pull the same K/V from DRAM.
  // - scores: the matmul micro-kernel `tile`, with positions as weight rows (16 contiguous rows per page) and the
  //   heads as tokens, so every q.k dot has tile's fixed order;
  // - context: per output element, 8 fma chains over blocks of 64 positions (attn_v).
  // Each (token, head)'s arithmetic is the same whatever else is in the batch.
  assert(d % 32 == 0);
  const int group = hq / hkv, P = kv.page_size;
  const size_t L = size_t(kv.max_len);
  const float scale = 1.0f / std::sqrt(float(d));  // HF L213: head_dim ** -0.5
  pool.parallel_for(size_t(n) * size_t(hkv), 1, [&](size_t b, size_t e) {
    for (size_t i = b; i < e; ++i) {
      const int t = int(i / size_t(hkv)), kvh = int(i % size_t(hkv)), first = kvh * group;
      const int len = kv.pos[t] + 1, off = kv.page_off[t];
      const T* kh = k_pool + size_t(kvh) * size_t(kv.rows) * size_t(d);  // this head's [rows][d] block
      const T* vh = v_pool + size_t(kvh) * size_t(kv.rows) * size_t(d);
      for (int h0 = first; h0 < first + group; h0 += 2) {
        const int nh = std::min(2, first + group - h0);
        const float* q = qkv + size_t(t) * size_t(stride) + size_t(h0 * d);  // nh query heads, d apart
        float* sc = scratch + (size_t(t) * size_t(hq) + size_t(h0)) * L;     // nh rows of scores, L apart
        for (int p0 = 0; p0 < len; p0 += P) {  // one page: up to P contiguous K rows
          const int m = std::min(P, len - p0);
          const PlainRows<T> k{kh + size_t(kv_row(kv.pages, off, p0, P)) * size_t(d), size_t(d)};
          int r = 0;
          for (; r + 2 <= m; r += 2) {
            if (nh == 2) tile<2, 2>(sc + p0 + r, L, q, size_t(d), k.from(size_t(r)), d);
            else tile<2, 1>(sc + p0 + r, L, q, size_t(d), k.from(size_t(r)), d);
          }
          if (r < m) {
            if (nh == 2) tile<1, 2>(sc + p0 + r, L, q, size_t(d), k.from(size_t(r)), d);
            else tile<1, 1>(sc + p0 + r, L, q, size_t(d), k.from(size_t(r)), d);
          }
        }
        for (int h = 0; h < nh; ++h) attn_softmax(sc + size_t(h) * L, len, scale);
        float* out = ctx + size_t(t) * size_t(hq * d) + size_t(h0 * d);
        if (nh == 2) attn_v<2, 32>(out, sc, L, vh, kv, off, len, d);
        else attn_v<1, 32>(out, sc, L, vh, kv, off, len, d);  // odd group sizes only
      }
    }
  });
}
}  // namespace

void attention(float* ctx, const float* qkv, int stride, const float* k_pool, const float* v_pool, int n,
               const KvLayout& kv, int hq, int hkv, int d, float* scratch, ThreadPool& pool) {
  attention_impl(ctx, qkv, stride, k_pool, v_pool, n, kv, hq, hkv, d, scratch, pool);
}
void attention(float* ctx, const float* qkv, int stride, const uint16_t* k_pool, const uint16_t* v_pool, int n,
               const KvLayout& kv, int hq, int hkv, int d, float* scratch, ThreadPool& pool) {
  attention_impl(ctx, qkv, stride, k_pool, v_pool, n, kv, hq, hkv, d, scratch, pool);
}

}  // namespace pllm::cpu
