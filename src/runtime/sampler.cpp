#include "runtime/sampler.h"

#include <algorithm>
#include <numeric>

#include "kernels/cpu/kernels.h"

namespace pllm {

int Sampler::sample(float* logits, int vocab) {
  if (opt_.temperature <= 0.0f) return cpu::argmax(logits, vocab);
  for (int i = 0; i < vocab; ++i) logits[i] /= opt_.temperature;
  cpu::softmax(logits, vocab);  // logits are now probabilities

  // Nucleus sampling (Holtzman et al. 2019, arXiv:1904.09751): keep the smallest set of most-likely
  // tokens whose total probability reaches top_p. Sort indices by probability, descending; a full
  // sort of 152k is ~5 ms, so first drop tokens far below the max (they can't affect top_p < 1 much).
  order_.resize(size_t(vocab));
  std::iota(order_.begin(), order_.end(), 0);
  // Ties broken by id: std::sort's order for equal keys differs between standard libraries.
  auto by_prob = [&](int a, int b) { return logits[a] > logits[b] || (logits[a] == logits[b] && a < b); };
  int n = vocab;
  if (opt_.top_p < 1.0f) {
    float mx = logits[cpu::argmax(logits, vocab)];
    auto mid = std::partition(order_.begin(), order_.end(), [&](int i) { return logits[i] >= mx * 1e-6f; });
    n = int(mid - order_.begin());
    std::sort(order_.begin(), mid, by_prob);
    float cum = 0;
    for (int k = 0; k < n; ++k) {
      cum += logits[order_[size_t(k)]];
      if (cum >= opt_.top_p) { n = k + 1; break; }
    }
  }
  float total = 0;
  for (int k = 0; k < n; ++k) total += logits[order_[size_t(k)]];
  // A uniform draw in [0, total) from the top 24 bits. mt19937_64 is the same everywhere, but
  // std::uniform_real_distribution is implementation-defined: one seed would give different tokens on macOS and Linux.
  float r = total * float(rng_() >> 40) * 0x1p-24f;
  for (int k = 0; k < n; ++k) {
    r -= logits[order_[size_t(k)]];
    if (r <= 0) return order_[size_t(k)];
  }
  return cpu::argmax(logits, vocab);  // rounding left r just above 0: the last id may have probability ~0
}

}  // namespace pllm
