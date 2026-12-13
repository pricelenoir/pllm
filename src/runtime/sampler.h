// Next-token sampling.
//   temperature == 0 -> greedy (argmax)
//   temperature > 0  -> softmax(logits / T), then nucleus (top-p) filtering, then a seeded draw
#pragma once
#include <cstdint>
#include <random>
#include <vector>

namespace pllm {

struct SamplerOptions {
  float temperature = 0.0f;
  float top_p = 1.0f;
  uint64_t seed = 0;
};

class Sampler {
 public:
  explicit Sampler(const SamplerOptions& o) : opt_(o), rng_(o.seed) {}
  // May modify `logits` in place (scaled and turned into probabilities).
  int sample(float* logits, int vocab);

 private:
  SamplerOptions opt_;
  std::mt19937_64 rng_;
  std::vector<int> order_;
};

}  // namespace pllm
