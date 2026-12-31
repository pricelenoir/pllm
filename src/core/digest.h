// A 64-bit digest of a row of logits: equal digests mean equal bits, on whatever machine they were computed.
//
//   digest(row) = sum over i of digest_term(i, bits of row[i]), mod 2^64
//
// Integer sums don't depend on the order, so threads and GPUs can add their parts as they like. Each term is a one-to-one mix of
// (index, bits), so a single changed float always changes the digest; several can cancel out only by a 1 in 2^64 accident.
#pragma once
#include <cstdint>

#if defined(__CUDACC__) || defined(__CUDA__)  // nvcc, clang
#define PLLM_HOST_DEVICE __host__ __device__
#else
#define PLLM_HOST_DEVICE
#endif

namespace pllm {

// splitmix64's output function (https://prng.di.unimi.it/splitmix64.c). kernels.metal has a copy.
PLLM_HOST_DEVICE inline uint64_t digest_term(uint32_t index, uint32_t bits) {
  uint64_t z = (uint64_t(index) << 32 | bits) + 0x9e3779b97f4a7c15ULL;
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
  return z ^ (z >> 31);
}

}  // namespace pllm
