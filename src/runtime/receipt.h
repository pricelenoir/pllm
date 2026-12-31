// A receipt says how an answer was computed, in enough detail to compute it again: the model and its settings, the prompt and answer
// as token ids, and a digest of the logits each token was picked from. pllm's logits have the same bits on every machine and under
// any load, so whoever has the model can recompute the answer and compare.
//
// The digests need no cryptography: a verifier compares them with those of the logits it computed itself. A receipt that verifies is
// right, no matter who wrote it. It doesn't say who that was, or whether the answer was cut short.
#pragma once
#include <algorithm>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

#include "core/result.h"
#include "core/weights.h"
#include "model/qwen3.h"
#include "runtime/sampler.h"

namespace pllm {

struct Receipt {
  std::string model;    // name of the model's folder
  std::string backend;  // which computed it; for information
  std::string awq;      // name of the AWQ scales file, or empty
  WeightFormat weights = WeightFormat::kBf16, lm_head = WeightFormat::kBf16;
  KvFormat kv = KvFormat::kFp32;
  SamplerOptions sampling;
  std::vector<int> prompt, tokens;
  std::vector<uint64_t> digests;  // one per answer token

  std::string to_json() const;
  // From a receipt, or from an API answer that contains one (a streamed answer, too). Token ids are only checked to be >= 0.
  static Result<Receipt> parse(std::string_view text);
};

struct Verdict {
  int same = 0;       // answer tokens before the first difference
  int token = -1;     // what should have been the next one; equal to the receipt's if only the logits differ
  bool identical = false;
};

// Computes the answer again. The whole answer is read like a prompt: every token's logits come out of a few large passes.
// Precondition: every token id is below the model's vocab.
template <class B>
Verdict verify(Qwen3<B>& model, const Receipt& r) {
  constexpr int kMax = Qwen3<B>::kMaxChunk;
  const int V = model.config().vocab, answer = int(r.tokens.size());
  std::vector<int> input = r.prompt;
  input.insert(input.end(), r.tokens.begin(), r.tokens.end() - 1);
  auto cache = model.make_cache(int(input.size()) + 16, 16, r.kv);
  Sequence seq;
  NullObserver obs;
  const int first = int(r.prompt.size()) - 1;  // the first token whose logits matter
  if (first > 0) model.forward(input.data(), first, seq, cache, nullptr, obs);
  cache.reserve(seq, int(input.size()));

  const bool greedy = r.sampling.temperature <= 0;
  const bool need_logits = !greedy || B::kHostMemory;
  std::vector<float> logits(need_logits ? size_t(kMax) * size_t(V) : 0);
  std::vector<int> top(static_cast<size_t>(kMax));
  std::vector<uint64_t> digest(static_cast<size_t>(kMax));
  Sampler sampler(r.sampling);
  Verdict v;
  for (int off = 0; off < answer; off += kMax) {
    const int n = std::min(kMax, answer - off);
    const Chunk c{&seq, input.data() + first + off, n, true, true};
    model.forward(&c, 1, cache, need_logits ? logits.data() : nullptr, obs, top.data(), digest.data());
    for (int i = 0; i < n; ++i, ++v.same) {
      const size_t at = size_t(off + i), row = size_t(i);
      v.token = greedy ? top[row] : sampler.sample(logits.data() + row * size_t(V), V);
      if (v.token != r.tokens[at] || digest[row] != r.digests[at]) return v;
    }
  }
  v.identical = true;
  return v;
}

}  // namespace pllm
