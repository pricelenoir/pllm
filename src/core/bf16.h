// bfloat16 helpers. A bf16 value is the top 16 bits of an IEEE fp32 (sign, 8-bit exponent, 7-bit mantissa):
// same range as fp32, ~3 significant digits. Widening to fp32 is exact: put the bits back in the high half.
// Weights are stored as raw uint16_t; the M1 has no bf16 arithmetic, so kernels widen in registers.
#pragma once
#include <bit>
#include <cstdint>

namespace pllm {

inline float bf16_to_f32(uint16_t b) { return std::bit_cast<float>(uint32_t(b) << 16); }

// fp32 -> bf16, rounding to nearest with ties to even (as PyTorch's .to(torch.bfloat16)). Adding 0x7fff plus the
// lowest kept bit carries into the kept half exactly when the dropped half is above, or equal to and odd at, the
// midpoint; a carry out of the mantissa bumps the exponent, which is the right answer. NaN stays a (quiet) NaN.
inline uint16_t f32_to_bf16(float f) {
  const uint32_t u = std::bit_cast<uint32_t>(f);
  if ((u & 0x7fffffffu) > 0x7f800000u) return uint16_t((u >> 16) | 0x40u);
  return uint16_t((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

}  // namespace pllm
