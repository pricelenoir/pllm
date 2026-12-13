// How a weight matrix is stored. Backend-neutral: the model holds matrices in one of these formats and hands
// backends a WeightView; each backend's matmul dispatches on the format.
//
// Decode reads every weight once per token, so its speed is (memory bandwidth) / (bytes of weights), and storing a
// weight in 8 bits instead of 16 halves the bytes. Each group of 64 consecutive weights in a row shares one fp32 scale:
// w ≈ q · scale with q in [-127, 127], scale = max|w| / 127 over the group (symmetric, round to nearest).
// "Weight-only" quantization (the CUDA backend) keeps activations in fp32 and turns the weights back into floats inside
// the matmul, so only memory traffic changes. The CPU backend quantizes activations too (kernels/cpu/kernels.h).
#pragma once
#include <cstdint>
#include <optional>
#include <string_view>

namespace pllm {

// int4 is the same idea with 4-bit q in [-8, 7], two per byte: half the bytes again.
enum class WeightFormat : uint8_t { kBf16, kInt8, kInt4 };
constexpr int kQuantGroup = 64;   // weights per scale (along a row, i.e. along k) for int8, and per activation group
constexpr int kQuant4Group = 32;  // weights per scale for int4 (with AWQ, 25% lower KL than groups of 64)

constexpr double bytes_per_weight(WeightFormat f) {
  switch (f) {
    case WeightFormat::kBf16: return 2.0;
    case WeightFormat::kInt8: return 1.0 + 4.0 / kQuantGroup;
    case WeightFormat::kInt4: return 0.5 + 4.0 / kQuant4Group;
  }
  return 0;
}
constexpr std::string_view format_name(WeightFormat f) {
  return f == WeightFormat::kBf16 ? "bf16" : f == WeightFormat::kInt8 ? "int8" : "int4";
}
constexpr std::optional<WeightFormat> parse_weight_format(std::string_view s) {
  for (auto f : {WeightFormat::kBf16, WeightFormat::kInt8, WeightFormat::kInt4})
    if (s == format_name(f)) return f;
  return std::nullopt;
}

// How the KV cache stores K and V. fp32 is the default (exact against HF's fp32 golden); bf16
// halves the cache's memory and the KV bytes per decode step, as engines that store K/V in the model's dtype do.
// fp8 exists only in the roofline model (no kernels).
enum class KvFormat : uint8_t { kFp32, kBf16, kFp8 };
constexpr double kv_bytes(KvFormat f) { return f == KvFormat::kFp32 ? 4 : f == KvFormat::kBf16 ? 2 : 1; }
constexpr std::string_view kv_format_name(KvFormat f) {
  return f == KvFormat::kFp32 ? "fp32" : f == KvFormat::kBf16 ? "bf16" : "fp8";
}
constexpr std::optional<KvFormat> parse_kv_format(std::string_view s) {
  for (auto f : {KvFormat::kFp32, KvFormat::kBf16, KvFormat::kFp8})
    if (s == kv_format_name(f)) return f;
  return std::nullopt;
}

// A [rows, k] matrix in backend memory. kBf16: `bf16` is set. kInt8: `q` holds rows*k int8 values and `scale`
// holds rows*(k/kQuantGroup) fp32 scales, row-major (scale of row r, group g at r*(k/64) + g).
// kInt4: `q4` holds rows*k/2 bytes and `scale` rows*(k/kQuant4Group) fp32 scales. Each 32-weight group is 16 bytes: byte
// j holds weight j in its low nibble and weight j+16 in its high nibble (4-bit two's complement), so one 16-byte load
// and one shift pair unpack a group in order.
struct WeightView {
  WeightFormat format = WeightFormat::kBf16;
  const uint16_t* bf16 = nullptr;
  const int8_t* q = nullptr;
  const float* scale = nullptr;
  const uint8_t* q4 = nullptr;
};

}  // namespace pllm
