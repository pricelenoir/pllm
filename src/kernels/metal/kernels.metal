// The Metal kernels. Every result has the same bits as the CPU backend's (kernels/cpu/kernels.cpp), which defines the arithmetic:
// which operations are fused, and in which order sums are added. backend.mm compiles this file when the program starts, without
// fast math, so that +, -, *, /, sqrt and fma are rounded correctly:
// https://developer.apple.com/metal/Metal-Shading-Language-Specification.pdf, "Relative Error in ULPs"
//
// Threads run in groups of 32 that execute together ("SIMD groups"). Each kernel takes one struct of GPU addresses and sizes; the
// structs are repeated in backend.mm.
#include <metal_simdgroup_matrix>
#include <metal_stdlib>
using namespace metal;
#pragma METAL fp contract(off)  // fused operations are written out as fma

constant float kOutlier = 20.0f;  // core/weights.h
constant uint kBlock = 32;        // rows per block of weights
// Small arrays only stay in registers if the loops over them are unrolled, and the compiler doesn't always do that by itself.
#define UNROLL _Pragma("clang loop unroll(full)")

float4 widen(ushort4 b) { return as_type<float4>(uint4(b) << 16); }
float4 widen(float4 v) { return v; }
float widen(ushort b) { return as_type<float>(uint(b) << 16); }
float widen(float v) { return v; }
ushort narrow(float f) {  // f32_to_bf16 in core/bf16.h
  const uint u = as_type<uint>(f);
  if ((u & 0x7fffffffu) > 0x7f800000u) return ushort((u >> 16) | 0x40u);
  return ushort((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

// The CPU's exp4: exp(y) for y <= 0.
template <class F, class I>
F exp_neg(F y) {
  const auto under = y < -87.0f;
  y = select(y, F(-87.0f), under);
  const F t = y * 1.44269504f, k = (t + 12582912.0f) - 12582912.0f, f = t - k;
  F p = fma(f, F(1.5403530e-4f), F(1.3333558e-3f));
  p = fma(p, f, F(9.6181291e-3f));
  p = fma(p, f, F(5.5504109e-2f));
  p = fma(p, f, F(0.24022651f));
  p = fma(p, f, F(0.69314718f));
  p = fma(p, f, F(1.0f));
  return select(p * as_type<F>((I(k) + 127) << 23), F(0.0f), under);
}

// The sum of a dot product's 16 chains, as the CPU's `tile` adds them.
float sum16(float4 a, float4 b, float4 c, float4 d) {
  const float4 s = (a + b) + (c + d);
  return (s.x + s.y) + (s.z + s.w);
}

// ---- quantized activations ----
// The integers are stored in half precision, which holds them exactly and saves the kernels a conversion. Per token: q [groups][64];
// the residuals q2 like it; and the scales s [groups] = (q's, q2's or 0 for no residual).
struct Quantized { device half* q; device half* q2; device float2* s; };
// One activation group by one SIMD group: quantize_group_scalar in kernels/cpu/kernels.cpp. The lane has the two values v, which are
// at i and j in the group.
void quantize_group(float2 v, uint i, uint j, thread const Quantized& to, size_t group, uint lane) {
  device half* q = to.q + group * 64;
  const float mx = simd_max(max(abs(v.x), abs(v.y))), s = mx / 127.0f, inv = s > 0 ? 1.0f / s : 0.0f;
  const float2 rounded = clamp(rint(v * inv), -127.0f, 127.0f);
  q[i] = half(rounded.x);
  q[j] = half(rounded.y);
  float s2 = 0;
  if (mx > kOutlier) {
    v = fma(-rounded, float2(s), v);
    s2 = simd_max(max(abs(v.x), abs(v.y))) / 127.0f;
    const float2 residual = clamp(rint(v * (s2 > 0 ? 1.0f / s2 : 0.0f)), -127.0f, 127.0f);
    q = to.q2 + group * 64;
    q[i] = half(residual.x);
    q[j] = half(residual.y);
  }
  if (lane == 0) to.s[group] = float2(s, s2);
}
struct QuantizeArgs { Quantized to; device const float2* x; uint groups; };
kernel void quantize(constant QuantizeArgs& a [[buffer(0)]], uint2 at [[threadgroup_position_in_grid]],
                     uint lane [[thread_index_in_simdgroup]]) {
  const size_t group = size_t(at.y) * a.groups + at.x;
  const Quantized to = a.to;
  quantize_group(a.x[group * 32 + lane], lane * 2, lane * 2 + 1, to, group, lane);
}

// ---- norms ----
// The sum of 16 chains, one each in the lanes 0 .. 15, in the order of sum16.
float sum_chains(float s) {
  s += simd_shuffle_xor(s, ushort(4));
  s += simd_shuffle_xor(s, ushort(8));
  s += simd_shuffle_xor(s, ushort(1));
  return s + simd_shuffle_xor(s, ushort(2));
}

// A load takes hundreds of cycles, but a thread can have many under way. So loops load a batch of values, then use them.
constant uint kBatch = 8;

// Lane l has the values l (x) and l + 32 (y) of 64. Afterwards it has two neighbours: an even lane l and l + 1, an odd one l + 31 and l + 32.
float2 pair(float x, float y, uint lane) {
  const float2 v(x, y), other = simd_shuffle_xor(v, ushort(1));
  return lane % 2 == 0 ? float2(v.x, other.x) : float2(other.y, v.y);
}

struct NormArgs {
  device float* y; device float* x; device const float* dx; device const float* w;
  Quantized to;  // if to.q is set: y's quantized form too
  uint dim; float eps;
};
// y = x / sqrt(mean(x^2) + eps) * w; first x += dx if there is a dx. One threadgroup per row, with a SIMD group per 256 values: lane l
// has the values l, l + 32, ... of its part. The sum of squares has 16 chains like a dot product, so one SIMD group adds it up, from
// threadgroup memory. dim must be a multiple of 256: checking each load against the row's end would make it wait for the one before.
kernel void rmsnorm(constant NormArgs& a [[buffer(0)]], uint row [[threadgroup_position_in_grid]],
                    uint simd [[simdgroup_index_in_threadgroup]], uint simds [[simdgroups_per_threadgroup]],
                    uint lane [[thread_index_in_simdgroup]], threadgroup float* shared [[threadgroup(0)]]) {
  constexpr uint N = 8;
  const uint at = simd * 32 * N + lane;
  const size_t from = size_t(row) * a.dim + at;
  float v[N], w[N], d[N];
  UNROLL for (uint b = 0; b < N; ++b) v[b] = a.x[from + b * 32], w[b] = a.w[at + b * 32], d[b] = a.dx ? a.dx[from + b * 32] : 0.0f;
  if (a.dx) {
    UNROLL for (uint b = 0; b < N; ++b) v[b] += d[b];
    UNROLL for (uint b = 0; b < N; ++b) a.x[from + b * 32] = v[b];
  }
  UNROLL for (uint b = 0; b < N; ++b) shared[at + b * 32] = v[b];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (simd == 0) {
    float s = 0;
    if (lane < 16)
      for (uint i = lane; i < simds * 32 * N; i += 16) s = fma(shared[i], shared[i], s);
    s = sum_chains(s);
    if (lane == 0) shared[0] = 1.0f / sqrt(s / float(a.dim) + a.eps);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float inv = shared[0];
  UNROLL for (uint b = 0; b < N; ++b) v[b] = w[b] * (v[b] * inv);
  UNROLL for (uint b = 0; b < N; ++b) a.y[from + b * 32] = v[b];
  if (a.to.q) {
    const Quantized to = a.to;
    const uint i = lane / 2 * 2 + lane % 2 * 32;  // where pair()'s first value is in its group
    UNROLL for (uint b = 0; b < N; b += 2) quantize_group(pair(v[b], v[b + 1], lane), i, i + 1, to, (from - lane + b * 32) / 64, lane);
  }
}

// The same for a head of up to 128 values by one SIMD group.
void norm_head(device const float* x, device const float* w, uint d, float eps, uint lane, thread float* v) {
  float wv[4];
  UNROLL for (uint b = 0; b < 4; ++b) {
    const uint at = min(lane + 32 * b, d - 1);
    v[b] = x[at], wv[b] = w[at];
  }
  float s = 0;
  UNROLL for (uint b = 0; b < 4; ++b) {
    const float mine = lane + 32 * b < d ? v[b] : 0.0f, other = simd_shuffle_xor(mine, ushort(16));
    const float first = lane < 16 ? mine : other, second = lane < 16 ? other : mine;
    s = fma(second, second, fma(first, first, s));
  }
  const float inv = 1.0f / sqrt(sum_chains(s) / float(d) + eps);
  UNROLL for (uint b = 0; b < 4; ++b) v[b] = wv[b] * (v[b] * inv);
}
struct HeadNormArgs { device float* qkv; device const float* qn; device const float* kn; uint stride, hq, d; float eps; };
// One SIMD group per head of a token, in place.
kernel void head_rmsnorm(constant HeadNormArgs& a [[buffer(0)]], uint2 at [[threadgroup_position_in_grid]],
                         uint lane [[thread_index_in_simdgroup]]) {
  device float* x = a.qkv + size_t(at.y) * a.stride + at.x * a.d;
  float v[4];
  norm_head(x, at.x < a.hq ? a.qn : a.kn, a.d, a.eps, lane, v);
  UNROLL for (uint b = 0; b < 4; ++b)
    if (lane + 32 * b < a.d) x[lane + 32 * b] = v[b];
}

// Which elements of an 8 x 8 matrix register a lane has: see lane_map.
uint lane_row(uint lane) { return ((lane / 4) & 4) + (lane / 2) % 4; }
uint lane_col(uint lane) { return ((lane / 4) & 2) * 2 + lane % 2 * 2; }  // and the next one

// ---- bf16 matmul ----
struct MatmulArgs {
  device float* y;
  device const float* x;        // bf16 only
  device const uchar* w;        // bf16: [rows / 32][k / 16][32 rows][16 values]; int8/int4: see below
  device const float* scale;    // int8/int4: [rows / 8][scale group][8 rows]
  Quantized x_int;              // int8/int4
  uint n, k, rows;
};
// One result is added up in sections of 64 columns: each is a chain of fused steps that starts from 0, and the sections are added in order
// (kernels/cpu/kernels.cpp). The GPU's 8 x 8 matrix product D + A * B adds column after column with fused steps, so 8 of them in a row do
// a section. Metal doesn't document this order; the backend checks it at start-up with product_order.
struct ProductOrderArgs { device const float* a; device const float* b; device const float* d; device float* out; };
kernel void product_order(constant ProductOrderArgs& p [[buffer(0)]], uint i [[threadgroup_position_in_grid]]) {
  simdgroup_float8x8 a, b, d;
  simdgroup_load(a, p.a + i * 64, 8);
  simdgroup_load(b, p.b + i * 64, 8);
  simdgroup_load(d, p.d + i * 64, 8);
  simdgroup_multiply_accumulate(d, a, b, d);
  simdgroup_store(d, p.out + i * 64, 8);
}
constant uint kSection = 64;

// One token: the matrix product would waste 7 of its 8 columns. P lanes share a row, each with its own section.
kernel void matmul_bf16_1(constant MatmulArgs& a [[buffer(0)]], uint tid [[thread_position_in_grid]],
                          uint lane [[thread_index_in_simdgroup]]) {
  constexpr uint P = 8, N = 2;  // N: steps of 4 columns loaded together
  const uint r = tid / P, part = tid % P, sections = a.k / kSection;
  device const ushort4* w = (device const ushort4*)a.w + (size_t(r / kBlock * kBlock) * (a.k / 16) + r % kBlock) * 4;
  device const float4* x = (device const float4*)a.x;
  float total = 0;
  for (uint first = 0; first < sections; first += P) {
    const uint section = first + part, start = min(section, sections - 1) * (kSection / 4);  // so no load depends on a condition
    float sum = 0;
    UNROLL for (uint from = 0; from < kSection / 4; from += N) {
      float4 xv[N];
      ushort4 wv[N];
      UNROLL for (uint i = 0; i < N; ++i) {
        const uint step = start + from + i;
        xv[i] = x[step], wv[i] = w[step / 4 * kBlock * 4 + step % 4];
      }
      UNROLL for (uint i = 0; i < N; ++i) {
        const float4 v = widen(wv[i]);
        UNROLL for (uint e = 0; e < 4; ++e) sum = fma(xv[i][e], v[e], sum);
      }
    }
    if (section >= sections) sum = 0;
    UNROLL for (ushort i = 0; i < P; ++i) total += simd_shuffle(sum, ushort(lane / P * P + i));  // the sections in order
  }
  if (part == 0 && r < a.rows) a.y[r] = total;
}

// Many tokens: a SIMD group computes 16 rows x 8 T tokens as (rows x columns) * (columns x tokens). A lane then holds two neighbouring
// columns of a row of weights, and one column of two neighbouring tokens (see lane_map).
template <uint T>
kernel void matmul_bf16_n(constant MatmulArgs& a [[buffer(0)]], uint2 tile [[threadgroup_position_in_grid]],
                          uint lane [[thread_index_in_simdgroup]]) {
  constexpr uint R = 2, N = 4;  // blocks of 8 rows; steps of 8 columns loaded together
  const uint line = lane_row(lane), col = lane_col(lane), steps = a.k / 8, r0 = tile.x * 8 * R + line, t0 = tile.y * 8 * T + col;
  device const ushort* w = (device const ushort*)a.w + (size_t(r0 / kBlock * kBlock) * (a.k / 16) + r0 % kBlock) * 16 + col;
  size_t from[T][2];
  UNROLL for (uint t = 0; t < T; ++t)
    UNROLL for (uint e = 0; e < 2; ++e) from[t][e] = size_t(min(t0 + t * 8 + e, a.n - 1)) * a.k + line;
  simdgroup_float8x8 sum[T][R];
  float2 total[T][R];
  UNROLL for (uint t = 0; t < T; ++t)
    UNROLL for (uint r = 0; r < R; ++r) sum[t][r] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f), total[t][r] = 0;
  for (uint s = 0; s < steps; s += N) {
    float2 xv[N][T];
    ushort2 wv[N][R];
    UNROLL for (uint b = 0; b < N; ++b) {
      UNROLL for (uint t = 0; t < T; ++t) xv[b][t] = float2(a.x[from[t][0] + (s + b) * 8], a.x[from[t][1] + (s + b) * 8]);
      UNROLL for (uint r = 0; r < R; ++r) wv[b][r] = *(device const ushort2*)(w + ((s + b) / 2 * kBlock + r * 8) * 16 + (s + b) % 2 * 8);
    }
    UNROLL for (uint b = 0; b < N; ++b) {
      simdgroup_float8x8 xm[T], wm[R];
      UNROLL for (uint t = 0; t < T; ++t) xm[t].thread_elements()[0] = xv[b][t].x, xm[t].thread_elements()[1] = xv[b][t].y;
      UNROLL for (uint r = 0; r < R; ++r) wm[r].thread_elements()[0] = widen(wv[b][r].x), wm[r].thread_elements()[1] = widen(wv[b][r].y);
      UNROLL for (uint t = 0; t < T; ++t)
        UNROLL for (uint r = 0; r < R; ++r) simdgroup_multiply_accumulate(sum[t][r], wm[r], xm[t], sum[t][r]);
    }
    if ((s + N) * 8 % kSection == 0)
      UNROLL for (uint t = 0; t < T; ++t)
        UNROLL for (uint r = 0; r < R; ++r) {
          total[t][r] += float2(sum[t][r].thread_elements()[0], sum[t][r].thread_elements()[1]);
          sum[t][r] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
  }
  UNROLL for (uint t = 0; t < T; ++t)
    UNROLL for (uint r = 0; r < R; ++r)
      UNROLL for (uint e = 0; e < 2; ++e) {
        const uint token = t0 + t * 8 + e, row = r0 + r * 8;
        if (token < a.n && row < a.rows) a.y[size_t(token) * a.rows + row] = total[t][r][e];
      }
}
template [[host_name("matmul_bf16_8")]] kernel void matmul_bf16_n<1>(constant MatmulArgs&, uint2, uint);  // the last number: tokens
template [[host_name("matmul_bf16_16")]] kernel void matmul_bf16_n<2>(constant MatmulArgs&, uint2, uint);

// ---- int8 and int4 matmul ----
// The dot products of integers are exact in fp32 (at most 64 * 128 * 127 < 2^24), so they can be added in any order: here, with the
// GPU's 8 x 8 matrix product, by far its fastest way to multiply. Its operands are registers that a SIMD group holds together, two
// elements per lane. thread_elements() gives a lane its two, so weights go from memory straight into the registers, and the sums
// come straight out. Metal doesn't document which lane has which elements; the backend checks it at start-up with lane_map.
struct LaneMapArgs { device const float* in; device float2* out; };
kernel void lane_map(constant LaneMapArgs& a [[buffer(0)]], uint lane [[thread_index_in_simdgroup]]) {
  simdgroup_float8x8 m;
  simdgroup_load(m, a.in, 8);
  a.out[lane_row(lane) * 4 + lane_col(lane) / 2] = float2(m.thread_elements()[0], m.thread_elements()[1]);
}

// Weights are stored in the order in which the lanes need them: [rows / 8][groups of 64][lane][steps][2]. In the matrix product
// (tokens x columns) * (columns x rows), a lane has the weights of column lane_row for the 2 rows from lane_col on. Step s has the
// columns 8 s .. 8 s + 7 of a group; for int4, a byte has the weights of step s (low bits) and s + 2, both of the same scale group.
// They have an offset that makes them positive: int8 as w + 128, int4 as w + 8. A small integer b in the low bits of a half with the
// right exponent is the number 1024 + b, so no conversion is needed, which would be slow.
half4 from_offset(ushort4 b, half offset) { return as_type<half4>(b | 0x6400) - (1024 + offset); }
template <bool kInt8> constexpr constant uint kScales = kInt8 ? 1 : 2;  // scale groups per group of 64
template <bool kInt8> constexpr constant uint kWords = kInt8 ? 4 : 2;   // uchar4 per lane and group
// The weights of steps 2 i and 2 i + 1 (two each) of a scale group.
template <bool kInt8> half4 weights(thread const uchar4* w, uint scale_group, uint i) {
  if (kInt8) return from_offset(ushort4(w[i]), 128);
  const ushort4 b = ushort4(w[scale_group]);
  return from_offset(i == 0 ? b & 15 : b >> 4, 8);
}

// One token: a SIMD group computes 8 rows. The 8 lanes that have the same rows add up their columns.
template <bool kInt8>
float2 lane_sums(thread const uchar4* w, thread const half* x, uint u) {
  constexpr uint S = 8 / kScales<kInt8>;
  float4 d = 0;
  UNROLL for (uint i = 0; i < S / 2; ++i) {
    const uint at = u * S + i * 2;
    d = fma(float4(weights<kInt8>(w, u, i)), float4(x[at], x[at], x[at + 1], x[at + 1]), d);
  }
  float2 sum = d.xy + d.zw;
  sum += simd_shuffle_xor(sum, ushort(2));  // these bits of the lane's index choose its column
  sum += simd_shuffle_xor(sum, ushort(4));
  return sum + simd_shuffle_xor(sum, ushort(16));
}
// acc plus the N groups from g on, in order.
template <bool kInt8, uint N>
float2 add_groups(float2 acc, constant MatmulArgs& a, device const uchar4* w, device const float* scale, uint column, uint g) {
  constexpr uint U = kScales<kInt8>, W = kWords<kInt8>;
  uchar4 wv[N][W];
  half x[N][8];
  float2 s[N], ws[N][U];
  UNROLL for (uint b = 0; b < N; ++b) {
    UNROLL for (uint i = 0; i < W; ++i) wv[b][i] = w[(g + b) * 32 * W + i];
    UNROLL for (uint i = 0; i < 8; ++i) x[b][i] = a.x_int.q[(g + b) * 64 + i * 8 + column];
    UNROLL for (uint u = 0; u < U; ++u) ws[b][u] = float2(scale[((g + b) * U + u) * 8], scale[((g + b) * U + u) * 8 + 1]);
    s[b] = a.x_int.s[g + b];
  }
  UNROLL for (uint b = 0; b < N; ++b) {
    float2 sum[U];
    UNROLL for (uint u = 0; u < U; ++u) sum[u] = lane_sums<kInt8>(wv[b], x[b], u);
    if (s[b].y > 0) {
      UNROLL for (uint i = 0; i < 8; ++i) x[b][i] = a.x_int.q2[(g + b) * 64 + i * 8 + column];
      UNROLL for (uint u = 0; u < U; ++u)
        acc = fma(lane_sums<kInt8>(wv[b], x[b], u), s[b].y * ws[b][u], fma(sum[u], s[b].x * ws[b][u], acc));
    } else {
      UNROLL for (uint u = 0; u < U; ++u) acc = fma(sum[u], s[b].x * ws[b][u], acc);
    }
  }
  return acc;
}
template <bool kInt8>
kernel void matmul_int_1(constant MatmulArgs& a [[buffer(0)]], uint block [[threadgroup_position_in_grid]],
                         uint lane [[thread_index_in_simdgroup]]) {
  const uint column = lane_row(lane), row = block * 8 + lane_col(lane), groups = a.k / 64;
  device const uchar4* w = (device const uchar4*)a.w + (size_t(block) * groups * 32 + lane) * kWords<kInt8>;
  device const float* scale = a.scale + size_t(block) * groups * kScales<kInt8> * 8 + lane_col(lane);
  float2 acc = 0;
  uint g = 0;
  for (; g + 2 <= groups; g += 2) acc = add_groups<kInt8, 2>(acc, a, w, scale, column, g);
  if (g < groups) acc = add_groups<kInt8, 1>(acc, a, w, scale, column, g);
  if (column == 0)
    UNROLL for (uint e = 0; e < 2; ++e)
      if (row + e < a.rows) a.y[row + e] = acc[e];
}
template [[host_name("matmul_int8_1")]] kernel void matmul_int_1<true>(constant MatmulArgs&, uint, uint);
template [[host_name("matmul_int4_1")]] kernel void matmul_int_1<false>(constant MatmulArgs&, uint, uint);

// The same for matrices with many rows, which keep the GPU busy with fewer threads: a SIMD group computes 16 rows. Above, 8 lanes compute
// the same sums. Here they share the work: they hold the parts of 4 rows' sums, send half of them away and add the other half, twice,
// and each lane goes on with one row (as does the lane 16 further, which has the same).
template <bool kInt8>
float one_row_sum(thread const uchar4 (&w)[2][kWords<kInt8>], thread const half* x, uint u, uint lane) {
  constexpr uint S = 8 / kScales<kInt8>;
  float2 part[2];
  UNROLL for (uint r = 0; r < 2; ++r) {
    float4 d = 0;
    UNROLL for (uint i = 0; i < S / 2; ++i) {
      const uint at = u * S + i * 2;
      d = fma(float4(weights<kInt8>(w[r], u, i)), float4(x[at], x[at], x[at + 1], x[at + 1]), d);
    }
    part[r] = d.xy + d.zw;
  }
  const bool block = lane & 2, row = lane & 4;
  float2 two = part[block];
  two += simd_shuffle_xor(part[!block], ushort(2));
  const float one = two[row] + simd_shuffle_xor(two[!row], ushort(4));
  return one + simd_shuffle_xor(one, ushort(16));
}
template <bool kInt8>
kernel void matmul_int_1_rows(constant MatmulArgs& a [[buffer(0)]], uint tile [[threadgroup_position_in_grid]],
                              uint lane [[thread_index_in_simdgroup]]) {
  constexpr uint U = kScales<kInt8>, W = kWords<kInt8>;
  const uint groups = a.k / 64, column = lane_row(lane), block = tile * 2 + (lane & 2) / 2, row = lane_col(lane) + (lane & 4) / 4;
  device const uchar4* w = (device const uchar4*)a.w + (size_t(tile * 2) * groups * 32 + lane) * W;
  device const float* scale = a.scale + size_t(block) * groups * U * 8 + row;
  float acc = 0;
  for (uint g = 0; g < groups; ++g) {
    uchar4 wv[2][W];
    half x[8];
    float ws[U], sum[U];
    UNROLL for (uint r = 0; r < 2; ++r)
      UNROLL for (uint i = 0; i < W; ++i) wv[r][i] = w[(size_t(r) * groups + g) * 32 * W + i];
    UNROLL for (uint i = 0; i < 8; ++i) x[i] = a.x_int.q[g * 64 + i * 8 + column];
    UNROLL for (uint u = 0; u < U; ++u) ws[u] = scale[(g * U + u) * 8];
    const float2 s = a.x_int.s[g];
    UNROLL for (uint u = 0; u < U; ++u) sum[u] = one_row_sum<kInt8>(wv, x, u, lane);
    if (s.y > 0) {
      UNROLL for (uint i = 0; i < 8; ++i) x[i] = a.x_int.q2[g * 64 + i * 8 + column];
      UNROLL for (uint u = 0; u < U; ++u) acc = fma(one_row_sum<kInt8>(wv, x, u, lane), s.y * ws[u], fma(sum[u], s.x * ws[u], acc));
    } else {
      UNROLL for (uint u = 0; u < U; ++u) acc = fma(sum[u], s.x * ws[u], acc);
    }
  }
  if (lane < 16 && block * 8 + row < a.rows) a.y[block * 8 + row] = acc;
}
template [[host_name("matmul_int8_1_rows")]] kernel void matmul_int_1_rows<true>(constant MatmulArgs&, uint, uint);
template [[host_name("matmul_int4_1_rows")]] kernel void matmul_int_1_rows<false>(constant MatmulArgs&, uint, uint);

// Many tokens: a SIMD group computes 16 rows x 8 T tokens, one scale group after the other. Each lane then adds the scaled sums
// it holds to its results, in the CPU's order.
template <bool kInt8, uint T>
kernel void matmul_int_n(constant MatmulArgs& a [[buffer(0)]], uint2 tile [[threadgroup_position_in_grid]],
                         uint lane [[thread_index_in_simdgroup]]) {
  constexpr uint R = 2, U = kScales<kInt8>, W = kWords<kInt8>, S = 8 / U;
  const uint groups = a.k / 64, block = tile.x * R, token = tile.y * 8 * T + lane_row(lane), column = lane_col(lane);
  device const uchar4* w = (device const uchar4*)a.w + (size_t(block) * groups * 32 + lane) * W;
  device const float* scale = a.scale + size_t(block) * groups * U * 8 + lane_col(lane);
  float2 acc[T][R];
  UNROLL for (uint t = 0; t < T; ++t) UNROLL for (uint r = 0; r < R; ++r) acc[t][r] = 0;
  // One scale group per turn. If a token has a residual there, the next turn does the same with the residuals.
  bool again = false;
  for (uint at = 0; at < groups * U;) {
    const uint g = at / U, u = at % U;
    device const half* q = again ? a.x_int.q2 : a.x_int.q;
    uchar4 wv[R][W];
    float2 ws[R];
    half2 x[T][S];
    float s[T];
    bool more = false, use[T];
    UNROLL for (uint r = 0; r < R; ++r) {
      UNROLL for (uint i = 0; i < W; ++i) wv[r][i] = w[(r * groups + g) * 32 * W + i];
      device const float* v = scale + (r * groups * U + at) * 8;
      ws[r] = float2(v[0], v[1]);
    }
    UNROLL for (uint t = 0; t < T; ++t) {
      const size_t from = size_t(token + t * 8) * groups + g;
      UNROLL for (uint i = 0; i < S; ++i) x[t][i] = *(device const half2*)(q + from * 64 + (u * S + i) * 8 + column);
      const float2 both = a.x_int.s[from];
      s[t] = again ? both.y : both.x;
      more |= both.y > 0;
      use[t] = !again || both.y > 0;
    }
    simdgroup_float8x8 d[T][R];
    UNROLL for (uint t = 0; t < T; ++t) UNROLL for (uint r = 0; r < R; ++r) d[t][r] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    UNROLL for (uint i = 0; i < S; ++i) {
      simdgroup_half8x8 xm[T], wm[R];
      UNROLL for (uint t = 0; t < T; ++t) xm[t].thread_elements()[0] = x[t][i].x, xm[t].thread_elements()[1] = x[t][i].y;
      UNROLL for (uint r = 0; r < R; ++r) {
        const half4 both = weights<kInt8>(wv[r], u, i / 2);
        const half2 v = i % 2 ? both.zw : both.xy;
        wm[r].thread_elements()[0] = v.x, wm[r].thread_elements()[1] = v.y;
      }
      UNROLL for (uint t = 0; t < T; ++t)
        UNROLL for (uint r = 0; r < R; ++r) simdgroup_multiply_accumulate(d[t][r], xm[t], wm[r], d[t][r]);
    }
    UNROLL for (uint t = 0; t < T; ++t)
      UNROLL for (uint r = 0; r < R; ++r) {
        const float2 sum(d[t][r].thread_elements()[0], d[t][r].thread_elements()[1]);
        acc[t][r] = select(acc[t][r], fma(sum, s[t] * ws[r], acc[t][r]), use[t]);
      }
    again = !again && simd_any(more);
    if (!again) ++at;
  }
  UNROLL for (uint t = 0; t < T; ++t)
    UNROLL for (uint r = 0; r < R; ++r)
      UNROLL for (uint e = 0; e < 2; ++e) {
        const uint row = (block + r) * 8 + lane_col(lane) + e;
        if (token + t * 8 < a.n && row < a.rows) a.y[size_t(token + t * 8) * a.rows + row] = acc[t][r][e];
      }
}
#define MATMUL_INT_N(name, kInt8, T) template [[host_name(name)]] kernel void matmul_int_n<kInt8, T>(constant MatmulArgs&, uint2, uint);
MATMUL_INT_N("matmul_int8_8", true, 1)  // the last number of the name: tokens
MATMUL_INT_N("matmul_int8_16", true, 2)
MATMUL_INT_N("matmul_int8_32", true, 4)
MATMUL_INT_N("matmul_int4_8", false, 1)
MATMUL_INT_N("matmul_int4_16", false, 2)
MATMUL_INT_N("matmul_int4_32", false, 4)

// ---- RoPE and the KV cache ----
struct RopeArgs {
  device float* qkv; device const float* cos; device const float* sin; device uchar* k; device uchar* v; device const int* slot;
  uint stride, hq, hkv, d, rows;
};
void store(device float* p, float v) { *p = v; }
void store(device ushort* p, float v) { *p = narrow(v); }
// Rotates x1 and x2, the values i and i + d/2 of head h of token t; at = (i, h, t). K heads and their V heads then go to the cache.
template <class S>  // S: float, or ushort for bf16
void rotate_store(constant RopeArgs& a, uint3 at, float x1, float x2) {
  const uint i = at.x, h = at.y, half_d = a.d / 2;
  device float* row = a.qkv + size_t(at.z) * a.stride;
  device float* x = row + h * a.d;
  const float c = a.cos[at.z * half_d + i], s = a.sin[at.z * half_d + i];
  const float r1 = fma(x1, c, -(x2 * s)), r2 = fma(x2, c, x1 * s);
  x[i] = r1;
  x[i + half_d] = r2;
  if (h < a.hq) return;
  const size_t to = (size_t(h - a.hq) * a.rows + uint(a.slot[at.z])) * a.d + i;
  device const float* v = row + (h + a.hkv) * a.d + i;
  store((device S*)a.k + to, r1);
  store((device S*)a.k + to + half_d, r2);
  store((device S*)a.v + to, v[0]);
  store((device S*)a.v + to + half_d, v[half_d]);
}
template <class S>
kernel void rope_store(constant RopeArgs& a [[buffer(0)]], uint3 at [[thread_position_in_grid]]) {
  device const float* x = a.qkv + size_t(at.z) * a.stride + at.y * a.d + at.x;
  rotate_store<S>(a, at, x[0], x[a.d / 2]);
}
template [[host_name("rope_store_f32")]] kernel void rope_store<float>(constant RopeArgs&, uint3);
template [[host_name("rope_store_bf16")]] kernel void rope_store<ushort>(constant RopeArgs&, uint3);

struct NormRopeArgs { HeadNormArgs norm; RopeArgs rope; };
// head_rmsnorm and rope_store in one launch, for heads of 128 values: a lane has the values lane + 32 b, so it also has both of a pair.
template <class S>
kernel void norm_rope_store(constant NormRopeArgs& a [[buffer(0)]], uint2 at [[threadgroup_position_in_grid]],
                            uint lane [[thread_index_in_simdgroup]]) {
  float v[4];
  norm_head(a.norm.qkv + size_t(at.y) * a.norm.stride + at.x * 128, at.x < a.norm.hq ? a.norm.qn : a.norm.kn, 128, a.norm.eps, lane, v);
  UNROLL for (uint b = 0; b < 2; ++b) rotate_store<S>(a.rope, uint3(lane + 32 * b, at), v[b], v[b + 2]);
}
template [[host_name("norm_rope_store_f32")]] kernel void norm_rope_store<float>(constant NormRopeArgs&, uint2, uint);
template [[host_name("norm_rope_store_bf16")]] kernel void norm_rope_store<ushort>(constant NormRopeArgs&, uint2, uint);

// ---- attention ----
struct AttentionArgs {
  device float* ctx; device const float* qkv; device const uchar* k; device const uchar* v;
  device float2* score;  // [token][KV head][pair of query heads][position][query head of the pair]
  device const int* pos; device const int* page_off; device const int* pages;
  uint stride, hq, hkv, page_size, rows, max_len;
  float scale;
};
constant uint kHeadDim = 128;
// The CPU's attn_v and attn_softmax define these: a context value is kChains chains of fused steps over blocks of kPositions positions.
constant uint kChains = 8, kPositions = 64;
// One threadgroup per token, KV head and pair of query heads that share it (the last pair of an odd number has one head twice), with one
// SIMD group, or with 4 if there are few tokens (8 are slower). S4: the type of 4 stored values, float4 or ushort4 for bf16.
template <class S4>
kernel void attention(constant AttentionArgs& a [[buffer(0)]], uint3 tg [[threadgroup_position_in_grid]],
                      uint simd [[simdgroup_index_in_threadgroup]], uint simds [[simdgroups_per_threadgroup]],
                      uint lane [[thread_index_in_simdgroup]], threadgroup float4* shared [[threadgroup(0)]]) {
  constexpr uint kVecs = kHeadDim / 4;
  const uint kvh = tg.x, t = tg.z, group = a.hq / a.hkv, len = uint(a.pos[t]) + 1, page = a.page_size;
  const uint h0 = kvh * group + tg.y * 2, h1 = min(h0 + 1, (kvh + 1) * group - 1);
  device float2* score = a.score + ((size_t(t) * a.hkv + kvh) * ((group + 1) / 2) + tg.y) * a.max_len;
  device const int* pages = a.pages + a.page_off[t];
  const size_t head = size_t(kvh) * a.rows * kVecs;

  // Scores. A SIMD group takes 8 positions at a time: lane l has the position l / 4 and, with c = l % 4, the chains
  // 4 c .. 4 c + 3 of its dot products with both queries, which stay in registers.
  const uint c = lane % 4;
  float4 q0[8], q1[8];
  device const float4* q = (device const float4*)(a.qkv + size_t(t) * a.stride) + c;
  UNROLL for (uint i = 0; i < 8; ++i) q0[i] = q[h0 * kVecs + i * 4], q1[i] = q[h1 * kVecs + i * 4];
  device const S4* k = (device const S4*)a.k + head + c;
  float2 m = -INFINITY;
  // The next page's number is loaded together with this one's rows, so that no load waits for another.
  int at = pages[min(simd * 8 + lane / 4, len - 1) / page], next;
  for (uint first = simd * 8; first < len; first += simds * 8, at = next) {
    const uint p = min(first + lane / 4, len - 1);
    next = pages[min(p + simds * 8, len - 1) / page];
    device const S4* row = k + (size_t(at) * page + p % page) * kVecs;
    S4 kv[8];
    UNROLL for (uint i = 0; i < 8; ++i) kv[i] = row[i * 4];
    float4 s0 = 0, s1 = 0;
    UNROLL for (uint i = 0; i < 8; ++i) s0 = fma(q0[i], widen(kv[i]), s0), s1 = fma(q1[i], widen(kv[i]), s1);
    s0 += simd_shuffle_xor(s0, ushort(1)), s1 += simd_shuffle_xor(s1, ushort(1));  // (a + b) + (c + d), as in sum16
    s0 += simd_shuffle_xor(s0, ushort(2)), s1 += simd_shuffle_xor(s1, ushort(2));
    const float2 s = float2((s0.x + s0.y) + (s0.z + s0.w), (s1.x + s1.y) + (s1.z + s1.w)) * a.scale;
    m = max(m, s);
    if (c == 0 && first + lane / 4 < len) score[p] = s;
  }
  shared[simd] = float4(simd_max(m.x), simd_max(m.y), 0, 0);
  threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);

  // Softmax: e = exp(score - max), by all threads; the sum of e in 32 chains, one per lane, by the first SIMD group.
  m = shared[0].xy;
  for (uint i = 1; i < simds; ++i) m = max(m, shared[i].xy);
  const uint threads = simds * 32;
  for (uint first = simd * 32 + lane; first < len; first += threads * 4) {
    float2 e[4];
    UNROLL for (uint i = 0; i < 4; ++i) e[i] = first + threads * i < len ? score[first + threads * i] : -INFINITY;
    UNROLL for (uint i = 0; i < 4; ++i)
      if (first + threads * i < len) score[first + threads * i] = exp_neg<float2, int2>(e[i] - m);
  }
  threadgroup_barrier(mem_flags::mem_device);
  float2 sum = 0;
  if (simd == 0) {
    for (uint first = lane; first < len; first += 32 * kBatch) {
      float2 e[kBatch];
      UNROLL for (uint i = 0; i < kBatch; ++i) e[i] = first + 32 * i < len ? score[first + 32 * i] : 0.0f;
      UNROLL for (uint i = 0; i < kBatch; ++i) sum += e[i];
    }
    UNROLL for (ushort bit = 1; bit < 32; bit *= 2) sum += simd_shuffle_xor(sum, bit);
    if (lane == 0) shared[0].xy = 1.0f / sum;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float2 inv = shared[0].xy;

  // Context, for both heads: a lane has 4 of the 128 values. A SIMD group goes through its chains one after the other.
  constexpr uint N = sizeof(S4) == 8 ? 16 : 8;
  device const S4* v = (device const S4*)a.v + head + lane;
  float4 t0 = 0, t1 = 0;
  threadgroup_barrier(mem_flags::mem_threadgroup);  // everyone has read inv
  for (uint chain = simd; chain < kChains; chain += simds) {
    float4 c0 = 0, c1 = 0;
    uint count;
    at = pages[min(chain * kPositions, len - 1) / page];
    for (uint p = chain * kPositions; p < len; p = count, at = next) {
      count = min(min(page - p % page, kPositions - p % kPositions), len - p);  // up to the end of the page or the block
      const uint after = p + count + ((p + count) % kPositions == 0 ? (kChains - 1) * kPositions : 0);  // the chain's next block
      next = pages[min(after, len - 1) / page];
      device const S4* row = v + (size_t(at) * page + p % page) * kVecs;
      uint i = 0;
      for (; i + N <= count; i += N) {
        float2 w[N];
        S4 vv[N];
        UNROLL for (uint b = 0; b < N; ++b) w[b] = score[p + i + b], vv[b] = row[(i + b) * kVecs];
        UNROLL for (uint b = 0; b < N; ++b) {
          const float2 wb = w[b] * inv;
          const float4 x = widen(vv[b]);
          c0 = fma(float4(wb.x), x, c0), c1 = fma(float4(wb.y), x, c1);
        }
      }
      for (; i < count; ++i) {
        const float2 wb = score[p + i] * inv;
        const float4 x = widen(row[i * kVecs]);
        c0 = fma(float4(wb.x), x, c0), c1 = fma(float4(wb.y), x, c1);
      }
      count = after;
    }
    if (simds == 1) t0 += c0, t1 += c1;
    else shared[(chain * 32 + lane) * 2] = c0, shared[(chain * 32 + lane) * 2 + 1] = c1;
  }
  if (simds > 1) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd > 0) return;
    for (uint chain = 0; chain < kChains; ++chain) t0 += shared[(chain * 32 + lane) * 2], t1 += shared[(chain * 32 + lane) * 2 + 1];
  }
  device float4* ctx = (device float4*)a.ctx + size_t(t) * a.hq * kVecs + lane;
  ctx[h0 * kVecs] = t0;
  ctx[h1 * kVecs] = t1;
}
template [[host_name("attention_f32")]] kernel void attention<float4>(constant AttentionArgs&, uint3, uint, uint, uint, threadgroup float4*);
template [[host_name("attention_bf16")]] kernel void attention<ushort4>(constant AttentionArgs&, uint3, uint, uint, uint, threadgroup float4*);

// ---- elementwise ----
struct SiluArgs { device float* out; device const float* gate_up; Quantized to; uint inter; };
// One SIMD group per 64 values of a token.
kernel void silu_mul(constant SiluArgs& a [[buffer(0)]], uint2 at [[threadgroup_position_in_grid]],
                     uint lane [[thread_index_in_simdgroup]]) {
  const uint i = at.x * 32 + lane;
  device const float2* gate = (device const float2*)(a.gate_up + size_t(at.y) * 2 * a.inter);
  const float2 g = gate[i], up = gate[a.inter / 2 + i], e = exp_neg<float2, int2>(-abs(g)), r = 1.0f / (1.0f + e);
  const float2 v = g * select(e * r, r, g >= 0.0f) * up;
  ((device float2*)(a.out + size_t(at.y) * a.inter))[i] = v;
  const Quantized to = a.to;
  if (to.q) quantize_group(v, lane * 2, lane * 2 + 1, to, size_t(at.y) * (a.inter / 64) + at.x, lane);
}

struct AddArgs { device float* y; device const float* x; };
kernel void add(constant AddArgs& a [[buffer(0)]], uint i [[thread_position_in_grid]]) { a.y[i] += a.x[i]; }

struct Top { float value; int at; };
struct ArgmaxArgs { device Top* out; device const float* x; uint dim, part; };
// One SIMD group per part of a row: its largest value, and where that is first.
kernel void argmax(constant ArgmaxArgs& a [[buffer(0)]], uint2 at [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
  device const float* x = a.x + size_t(at.y) * a.dim;
  const uint end = min((at.x + 1) * a.part, a.dim);
  float top = -INFINITY;
  uint top_at = end;
  for (uint first = at.x * a.part + lane; first < end; first += 32 * kBatch) {
    float v[kBatch];
    UNROLL for (uint b = 0; b < kBatch; ++b) v[b] = first + 32 * b < end ? x[first + 32 * b] : -INFINITY;
    UNROLL for (uint b = 0; b < kBatch; ++b)
      if (v[b] > top) top = v[b], top_at = first + 32 * b;
  }
  const float best = simd_max(top);
  const uint best_at = simd_min(top == best ? top_at : end);
  if (lane == 0) a.out[at.y * ((a.dim + a.part - 1) / a.part) + at.x] = {best, int(best_at)};
}

// core/digest.h
inline ulong digest_term(uint index, uint bits) {
  ulong z = (ulong(index) << 32 | bits) + 0x9e3779b97f4a7c15ul;
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ul;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebul;
  return z ^ (z >> 31);
}
struct DigestArgs { device ulong* out; device const uint* x; uint dim, part; };
// One thread per part of a row: the sum of its terms.
kernel void digest(constant DigestArgs& a [[buffer(0)]], uint2 at [[thread_position_in_grid]]) {
  device const uint* x = a.x + size_t(at.y) * a.dim;
  ulong sum = 0;
  for (uint i = at.x * a.part; i < min((at.x + 1) * a.part, a.dim); ++i) sum += digest_term(i, x[i]);
  a.out[at.y * ((a.dim + a.part - 1) / a.part) + at.x] = sum;
}
