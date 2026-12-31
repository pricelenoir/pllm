#include "kernels/metal/backend.h"

#import <Metal/Metal.h>

#include <algorithm>
#include <bit>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <initializer_list>
#include <map>
#include <numeric>
#include <random>
#include <string>

#include "core/bf16.h"
#include "kernels/cpu/kernels.h"

namespace pllm {
namespace {

const char* const kSource =
#include "kernels_metal.inc"  // kernels.metal as a string literal, written by CMake
    ;

[[noreturn]] void fail(const char* what, NSError* error) {
  std::fprintf(stderr, "pllm: Metal: %s: %s\n", what, error ? error.localizedDescription.UTF8String : "failed");
  std::abort();
}

// Addresses for a matmul's quantized activations; 0: not needed.
struct Quantized { uint64_t q = 0, q2 = 0, s = 0; };

// The GPU, the compiled kernels and the queue. One per process, never destroyed: buffers may outlive any other static.
struct Gpu {
  id<MTLDevice> device;
  id<MTLCommandQueue> queue;
  id<MTLLibrary> library;
  std::map<std::string, id<MTLComputePipelineState>> pipelines;
  std::map<uintptr_t, id<MTLBuffer>> buffers;  // by host address
  std::vector<id<MTLBuffer>> retired;          // released while kernels that may use them were still queued
  id<MTLCommandBuffer> commands, last;         // being filled; submitted last
  id<MTLComputeCommandEncoder> encoder;
  int queued = 0;  // kernels in `commands`
  // A kernel whose result may be quantized right away, if an int8 or int4 matmul comes next: it waits until that is known.
  std::function<void(const Quantized&)> held;
  const float* held_result = nullptr;

  void compile() {
    if (library) return;
    MTLCompileOptions* options = [MTLCompileOptions new];
    options.languageVersion = MTLLanguageVersion3_0;
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"  // its replacement, mathMode, needs macOS 15
    options.fastMathEnabled = NO;
#pragma clang diagnostic pop
    NSError* error = nil;
    library = [device newLibraryWithSource:@(kSource) options:options error:&error];
    if (!library) fail("compiling the kernels", error);
    queue = [device newCommandQueue];
    // Now, while the model loads, and not when the first request needs them.
    for (NSString* name in library.functionNames) {
      id<MTLFunction> f = [library newFunctionWithName:name];
      id<MTLComputePipelineState> p = f ? [device newComputePipelineStateWithFunction:f error:&error] : nil;
      if (!p) fail(name.UTF8String, error);
      pipelines[name.UTF8String] = p;
    }
  }
  id<MTLComputePipelineState> pipeline(const char* name) {
    const auto it = pipelines.find(name);
    if (it == pipelines.end()) fail(name, nil);
    return it->second;
  }
  void submit() {
    if (!commands) return;
    [encoder endEncoding];
    [commands commit];
    last = commands;
    commands = nil;
    encoder = nil;
    queued = 0;
  }
  void wait() {
    submit();
    if (last) {
      [last waitUntilCompleted];
      if (last.status == MTLCommandBufferStatusError) fail("running the kernels", last.error);
      last = nil;
    }
    retired.clear();
  }
};

Gpu* gpu() {  // nullptr if there is none that can run the kernels
  static Gpu* const g = [] {
    @autoreleasepool {
      id<MTLDevice> d = MTLCreateSystemDefaultDevice();
      return d && d.hasUnifiedMemory && [d supportsFamily:MTLGPUFamilyMetal3] ? new Gpu{.device = d} : nullptr;
    }
  }();
  return g;
}

// The GPU's address for a host pointer into a buffer. nullptr stays 0.
uint64_t at(const void* p) {
  if (!p) return 0;
  const auto host = reinterpret_cast<uintptr_t>(p);
  auto it = gpu()->buffers.upper_bound(host);
  assert(it != gpu()->buffers.begin());
  --it;
  assert(host - it->first < it->second.length);
  return it->second.gpuAddress + (host - it->first);
}

// Launches the kernel that was held back, if there is one.
void release_held(const Quantized& to = {}) {
  if (!gpu()->held) return;
  const auto kernel = std::exchange(gpu()->held, nullptr);
  gpu()->held_result = nullptr;
  kernel(to);
}
void hold(const float* result, std::function<void(const Quantized&)> kernel) {
  release_held();
  gpu()->held = std::move(kernel);
  gpu()->held_result = result;
}

// Queues one kernel. `grid` counts threads, or threadgroups if `groups`. Kernels run one after the other, each seeing the results of
// those before it. A full command buffer is submitted, so that the GPU starts while the rest of a step is still being queued.
template <class Args>
void launch(const char* name, const Args& args, MTLSize grid, MTLSize group, bool groups = false,
            std::initializer_list<size_t> shared_bytes = {}) {
  release_held();
  @autoreleasepool {
    Gpu& g = *gpu();
    id<MTLComputePipelineState> pipeline = g.pipeline(name);
    if (!g.commands) {
      g.commands = [g.queue commandBuffer];
      g.encoder = [g.commands computeCommandEncoder];
      std::vector<id<MTLResource>> all;  // the kernels get plain addresses, so Metal has to be told what they may touch
      for (auto& [host, buffer] : g.buffers) all.push_back(buffer);
      [g.encoder useResources:all.data() count:all.size() usage:MTLResourceUsageRead | MTLResourceUsageWrite];
    }
    // The more registers a kernel needs, the fewer threads fit in a group. Metal doesn't report too many: it skips the kernel.
    if (group.width > pipeline.maxTotalThreadsPerThreadgroup) fail(name, nil);
    [g.encoder setComputePipelineState:pipeline];
    [g.encoder setBytes:&args length:sizeof args atIndex:0];
    NSUInteger i = 0;
    for (size_t bytes : shared_bytes) [g.encoder setThreadgroupMemoryLength:bytes atIndex:i++];
    if (groups) [g.encoder dispatchThreadgroups:grid threadsPerThreadgroup:group];
    else [g.encoder dispatchThreads:grid threadsPerThreadgroup:group];
    if (++g.queued == 64) g.submit();
  }
}
MTLSize size(size_t x, size_t y = 1, size_t z = 1) { return MTLSizeMake(x, y, z); }

}  // namespace

namespace metal {
bool available() { return gpu() != nullptr; }
void* alloc(size_t bytes) {
  @autoreleasepool {
    Gpu& g = *gpu();
    if (g.commands) g.submit();  // its list of buffers is out of date
    id<MTLBuffer> b = [g.device newBufferWithLength:std::max<size_t>(bytes, 16) options:MTLResourceStorageModeShared];
    if (!b) fail("out of memory", nil);
    g.buffers[reinterpret_cast<uintptr_t>(b.contents)] = b;
    return b.contents;
  }
}
void release(void* p) {
  release_held();
  Gpu& g = *gpu();
  auto it = g.buffers.find(reinterpret_cast<uintptr_t>(p));
  if (g.commands || g.last) g.retired.push_back(it->second);
  g.buffers.erase(it);
}
void wait() {
  release_held();
  @autoreleasepool { gpu()->wait(); }
}
}  // namespace metal

struct LaneMapArgs { uint64_t in, out; };
struct ProductOrderArgs { uint64_t a, b, d, out; };
MetalBackend::MetalBackend() {
  if (!metal::available()) {
    std::fprintf(stderr, "pllm: no Metal GPU found\n");
    std::abort();
  }
  @autoreleasepool {
    gpu()->compile();
    std::fprintf(stderr, "[pllm] Metal device: %s\n", gpu()->device.name.UTF8String);
  }
  // The int8/int4 kernels rely on which lane holds which elements of a matrix register: element i of this matrix is i.
  MetalBuffer<float> in(64), out(64);
  std::iota(in.data(), in.data() + 64, 0.0f);
  launch("lane_map", LaneMapArgs{at(in.data()), at(out.data())}, size(32), size(32));
  metal::wait();
  if (!std::equal(in.data(), in.data() + 64, out.data())) fail("this GPU arranges matrix registers in another way", nil);
  // The bf16 kernels rely on the order in which the matrix product adds: every element is a chain of 8 fused steps.
  const size_t products = 256, n = products * 64;
  MetalBuffer<float> a(n), b(n), d(n), sums(n);
  std::mt19937 rng(1);
  for (auto* v : {&a, &b, &d})
    for (size_t i = 0; i < n; ++i) v->data()[i] = std::ldexp(float(int(rng() >> 8) - (1 << 23)), int(rng() % 12) - 28);
  launch("product_order", ProductOrderArgs{at(a.data()), at(b.data()), at(d.data()), at(sums.data())}, size(products), size(32), true);
  metal::wait();
  for (size_t i = 0; i < n; ++i) {
    const float *row = a.data() + i / 8 * 8, *column = b.data() + i / 64 * 64 + i % 8;
    float sum = d.data()[i];
    for (size_t c = 0; c < 8; ++c) sum = std::fma(row[c], column[c * 8], sum);
    if (sum != sums.data()[i]) fail("this GPU's matrix product adds in another order", nil);
  }
}

// ---- ops. The structs are those of kernels.metal, with GPU addresses for pointers. ----

void MetalBackend::embed(float* x, const uint16_t* table, const int* tokens, int n, int dim) {
  metal::wait();
  for (int t = 0; t < n; ++t) {
    const size_t row = size_t(tokens[t]), d = size_t(dim);
    for (size_t i = 0; i < d; ++i)
      x[size_t(t) * d + i] = bf16_to_f32(table[row / 32 * 32 * d + (i / 16 * 32 + row % 32) * 16 + i % 16]);
  }
}

struct NormArgs { uint64_t y, x, dx, w; Quantized to; uint32_t dim; float eps; };
void MetalBackend::rmsnorm(float* y, const float* x, const float* w, int rows, int dim, float eps) {
  add_rmsnorm(y, const_cast<float*>(x), nullptr, w, rows, dim, eps);  // x is only written if there is something to add
}
void MetalBackend::add_rmsnorm(float* y, float* x, const float* dx, const float* w, int rows, int dim, float eps) {
  if (dim % 256 != 0) fail("rmsnorm: the row length is not a multiple of 256", nil);
  hold(y, [=, args = NormArgs{at(y), at(x), at(dx), at(w), {}, uint32_t(dim), eps}](const Quantized& to) mutable {
    args.to = to;
    launch("rmsnorm", args, size(size_t(rows)), size(size_t(dim) / 8), true, {size_t(dim) * 4});
  });
}

struct HeadNormArgs { uint64_t qkv, qn, kn; uint32_t stride, hq, d; float eps; };
void MetalBackend::head_rmsnorm(float* qkv, int n, int stride, int hq, int hk, int d, const float* qn, const float* kn, float eps) {
  const HeadNormArgs a{at(qkv), at(qn), at(kn), uint32_t(stride), uint32_t(hq), uint32_t(d), eps};
  hold(qkv, [=](const Quantized&) { launch("head_rmsnorm", a, size(size_t(hq + hk), size_t(n)), size(32), true); });
  head_norm_ = {a.qn, a.kn, eps};  // rope_store does it, if that comes next
}

struct QuantizeArgs { Quantized to; uint64_t x; uint32_t groups; };
struct MatmulArgs { uint64_t y, x, w, scale; Quantized x_int; uint32_t n, k, rows; };
// Many tokens: as many of the largest tiles as fit, then the smallest tile that takes the rest. names: the kernels for 8, 16, ... tokens.
static void in_tiles(MatmulArgs a, std::initializer_list<const char*> names) {
  const size_t k = a.k, rows = a.rows, largest = size_t(4) << names.size();
  for (size_t left = a.n; left > 0;) {
    const size_t tile = std::min(std::bit_ceil(std::max<size_t>(left, 8)), largest), now = left < tile ? left : left / tile * tile;
    a.n = uint32_t(now);
    launch(names.begin()[std::countr_zero(tile) - 3], a, size((rows + 15) / 16, (now + tile - 1) / tile), size(32), true);
    a.y += now * rows * 4;
    a.x += now * k * 4;
    a.x_int = {a.x_int.q + now * k * 2, a.x_int.q2 + now * k * 2, a.x_int.s + now * (k / kQuantGroup) * 8};
    left -= now;
  }
}
void MetalBackend::matmul(float* y, const float* x, const WeightView& w, int n, int k, int rows) {
  const size_t tokens = size_t(n);
  MatmulArgs a{at(y), at(x), 0, at(w.scale), {}, uint32_t(n), uint32_t(k), uint32_t(rows)};
  if (w.format == WeightFormat::kBf16) {
    a.w = at(w.bf16);
    if (n == 1) return launch("matmul_bf16_1", a, size(size_t(rows + 31) / 32 * 32 * 8), size(32));  // 8 lanes per row
    return in_tiles(a, {"matmul_bf16_8", "matmul_bf16_16"});
  }
  const size_t groups = size_t(k / kQuantGroup), values = tokens * size_t(k);
  if (q_.size() < values) {  // rounded up to a whole tile of 32 tokens, which the kernels read
    const size_t room = (tokens + 31) / 32 * 32 * size_t(k);
    q_ = MetalBuffer<uint16_t>(room), q2_ = MetalBuffer<uint16_t>(room), s_ = MetalBuffer<float>(2 * room / kQuantGroup);
  }
  a.x_int = {at(q_.data()), at(q2_.data()), at(s_.data())};
  if (gpu()->held_result == x) release_held(a.x_int);
  else launch("quantize", QuantizeArgs{a.x_int, at(x), uint32_t(groups)}, size(groups, tokens), size(32), true);
  const bool int8 = w.format == WeightFormat::kInt8;
  a.w = int8 ? at(w.q) : at(w.q4);
  if (n == 1 && rows >= 4096)  // measured: slower for 1024 rows
    return launch(int8 ? "matmul_int8_1_rows" : "matmul_int4_1_rows", a, size(size_t(rows + 15) / 16), size(32), true);
  if (n == 1) return launch(int8 ? "matmul_int8_1" : "matmul_int4_1", a, size(size_t(rows + 7) / 8), size(32), true);
  if (int8) in_tiles(a, {"matmul_int8_8", "matmul_int8_16", "matmul_int8_32"});
  else in_tiles(a, {"matmul_int4_8", "matmul_int4_16", "matmul_int4_32"});
}

void MetalBackend::rope_angles(float* cos, float* sin, const float* inv_freq, const int* pos, int n, int half) {
  metal::wait();
  cpu::rope_angles(cos, sin, inv_freq, pos, n, half);
}

struct RopeArgs { uint64_t qkv, cos, sin, k, v, slot; uint32_t stride, hq, hkv, d, rows; };
struct NormRopeArgs { HeadNormArgs norm; RopeArgs rope; };
template <class T>
void MetalBackend::rope_store(float* qkv, int n, int stride, int hq, int hkv, int d, const float* cos, const float* sin,
                              T* k_pool, T* v_pool, const KvLayout& kv) {
  const RopeArgs a{at(qkv), at(cos), at(sin), at(k_pool), at(v_pool), at(kv.slot), uint32_t(stride), uint32_t(hq), uint32_t(hkv),
                   uint32_t(d), uint32_t(kv.rows)};
  if (gpu()->held_result == qkv && d == 128) {
    gpu()->held = nullptr;
    gpu()->held_result = nullptr;
    const NormRopeArgs both{{a.qkv, head_norm_.qn, head_norm_.kn, a.stride, a.hq, a.d, head_norm_.eps}, a};
    launch(sizeof(T) == 4 ? "norm_rope_store_f32" : "norm_rope_store_bf16", both, size(size_t(hq + hkv), size_t(n)), size(32), true, {128});
    return;
  }
  launch(sizeof(T) == 4 ? "rope_store_f32" : "rope_store_bf16", a, size(size_t(d / 2), size_t(hq + hkv), size_t(n)), size(32));
}
template void MetalBackend::rope_store(float*, int, int, int, int, int, const float*, const float*, float*, float*, const KvLayout&);
template void MetalBackend::rope_store(float*, int, int, int, int, int, const float*, const float*, uint16_t*, uint16_t*,
                                       const KvLayout&);

struct AttentionArgs {
  uint64_t ctx, qkv, k, v, score, pos, page_off, pages;
  uint32_t stride, hq, hkv, page_size, rows, max_len;
  float scale;
};
template <class T>
void MetalBackend::attention(float* ctx, const float* qkv, int stride, const T* k_pool, const T* v_pool, int n,
                             const KvLayout& kv, int hq, int hkv, int d) {
  assert(d == 128);  // kHeadDim
  const size_t len = size_t(kv.max_len), heads = size_t(hkv), pairs = size_t(hq / hkv + 1) / 2, tokens = size_t(n);
  if (score_.size() < 2 * tokens * heads * pairs * len) score_ = MetalBuffer<float>(2 * tokens * heads * pairs * len);
  const AttentionArgs a{at(ctx), at(qkv), at(k_pool), at(v_pool), at(score_.data()), at(kv.pos), at(kv.page_off), at(kv.pages),
                        uint32_t(stride), uint32_t(hq), uint32_t(hkv), uint32_t(kv.page_size), uint32_t(kv.rows), uint32_t(len),
                        1.0f / std::sqrt(float(d))};
  const bool wide = n <= 8;  // are there too few tokens to keep all cores busy?
  launch(sizeof(T) == 4 ? "attention_f32" : "attention_bf16", a, size(heads, pairs, tokens), size(wide ? 4 * 32 : 32), true, {wide ? 8192ul : 16ul});
}
template void MetalBackend::attention(float*, const float*, int, const float*, const float*, int, const KvLayout&, int, int, int);
template void MetalBackend::attention(float*, const float*, int, const uint16_t*, const uint16_t*, int, const KvLayout&, int, int, int);

struct SiluArgs { uint64_t out, gate_up; Quantized to; uint32_t inter; };
void MetalBackend::silu_mul(float* act, const float* gate_up, int n, int inter) {
  assert(inter % 64 == 0);
  hold(act, [=, args = SiluArgs{at(act), at(gate_up), {}, uint32_t(inter)}](const Quantized& to) mutable {
    args.to = to;
    launch("silu_mul", args, size(size_t(inter / 64), size_t(n)), size(32), true);
  });
}

struct AddArgs { uint64_t y, x; };
void MetalBackend::add(float* y, const float* x, size_t count) { launch("add", AddArgs{at(y), at(x)}, size(count), size(256)); }

struct ArgmaxArgs { uint64_t out, x; uint32_t dim, part; };
struct DigestArgs { uint64_t out, x; uint32_t dim, part; };
void MetalBackend::argmax(int* out, const float* x, int rows, int dim) {
  const size_t part = 4096, parts = (size_t(dim) + part - 1) / part;
  if (top_.size() < size_t(rows) * parts) top_ = MetalBuffer<Top>(size_t(rows) * parts);
  launch("argmax", ArgmaxArgs{at(top_.data()), at(x), uint32_t(dim), uint32_t(part)}, size(parts, size_t(rows)), size(32), true);
  metal::wait();
  for (int r = 0; r < rows; ++r) {
    const Top* top = top_.data() + size_t(r) * parts;
    out[r] = std::max_element(top, top + parts, [](const Top& a, const Top& b) { return a.value < b.value; })->at;  // the first one
  }
}

void MetalBackend::digest(uint64_t* out, const float* x, int rows, int dim) {
  const size_t part = 128, parts = (size_t(dim) + part - 1) / part;
  if (sums_.size() < size_t(rows) * parts) sums_ = MetalBuffer<uint64_t>(size_t(rows) * parts);
  launch("digest", DigestArgs{at(sums_.data()), at(x), uint32_t(dim), uint32_t(part)}, size(parts, size_t(rows)), size(32));
  metal::wait();
  for (int r = 0; r < rows; ++r) {
    const uint64_t* sum = sums_.data() + size_t(r) * parts;
    out[r] = std::accumulate(sum, sum + parts, uint64_t(0));
  }
}

}  // namespace pllm
