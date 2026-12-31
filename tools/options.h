// What pllm's commands share: options, number parsing, choosing a backend.
#pragma once
#include <charconv>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <format>
#include <optional>
#include <print>
#include <string>
#include <string_view>
#include <type_traits>

#include "core/thread_pool.h"
#include "core/weights.h"
#include "kernels/cpu/backend.h"
#if PLLM_CUDA
#include "kernels/cuda/backend.h"
#endif
#if PLLM_METAL
#include "kernels/metal/backend.h"
#endif

// Options every command takes (parse_model_option).
struct ModelOptions {
  std::string model = "models/Qwen3-0.6B";
  pllm::WeightFormat weights = pllm::WeightFormat::kBf16;
  std::optional<pllm::WeightFormat> lm_head;  // --lm-head (default: same as --weights)
  std::optional<pllm::KvFormat> kv;  // --kv (default: default_kv)

  std::string weights_name() const {
    const std::string name(pllm::format_name(weights));
    return lm_head && *lm_head != weights ? std::format("{} (lm_head {})", name, pllm::format_name(*lm_head)) : name;
  }
};

// On a GPU, bf16 K/V is faster and takes half the memory. The CPU computes in fp32 and keeps every bit.
inline pllm::KvFormat default_kv(std::string_view backend) {
  return backend == "cuda" ? pllm::KvFormat::kBf16 : pllm::KvFormat::kFp32;
}

constexpr int kMaxCtx = 1 << 20;  // --ctx: already 240 GB of fp32 K/V for Qwen3-0.6B

inline void bad_option(std::string_view k, const char* v) {  // v: its value, or nullptr if missing
  std::println(stderr, "pllm: bad option: {}{}{} (run pllm with no arguments for help)", k, v ? " " : "", v ? v : "");
}

// False if k isn't one of the ModelOptions or v isn't a valid value. `kv_fp8`: --kv also takes fp8 (roofline only).
inline bool parse_model_option(std::string_view k, const char* v, ModelOptions& m, bool kv_fp8 = false) {
  const auto w = pllm::parse_weight_format(v);
  const auto kv = pllm::parse_kv_format(v);
  if (k == "--model") m.model = v;
  else if (k == "--weights" && w) m.weights = *w;
  else if (k == "--lm-head" && w) m.lm_head = *w;
  else if (k == "--kv" && kv && (kv_fp8 || *kv != pllm::KvFormat::kFp8)) m.kv = *kv;
  else return false;
  return true;
}

// Parses all of v as a number; false if it isn't one ("0,8", "1o0", "").
template <class T>
bool number(const char* v, T& out) {
  const char* end = v + std::strlen(v);
  if constexpr (std::is_floating_point_v<T>) {  // strtod: clang 18's libc++ has no from_chars for floats
    char* stop = nullptr;
    out = T(std::strtod(v, &stop));
    return stop == end && stop != v && std::isfinite(out);
  } else {
    const auto [p, ec] = std::from_chars(v, end, out);
    return ec == std::errc{} && p == end;
  }
}

// Calls fn(backend) with a backend made for the occasion; 2 if this build doesn't have it.
template <class Fn>
int with_backend(std::string_view name, int threads, Fn&& fn) {
  if (name == "cpu") {
    pllm::ThreadPool pool(threads > 0 ? threads : pllm::ThreadPool::default_threads());
    pllm::CpuBackend be(pool);
    return fn(be);
  }
#if PLLM_CUDA
  if (name == "cuda") {
    pllm::CudaBackend be;
    return fn(be);
  }
#endif
#if PLLM_METAL
  if (name == "metal") {
    pllm::MetalBackend be;
    return fn(be);
  }
#endif
  std::println(stderr, "pllm: backend '{}' not available in this build", name);
  return 2;
}
