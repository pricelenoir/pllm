// Accuracy on real text: perplexity, and KL divergence from a reference model.
//
// A language model assigns a probability to each next token. The negative log of the probability it gave the token that
// came next (NLL) is its "surprise". Averaged over a text, exp(mean NLL) is the perplexity (PPL): the model is as
// unsure as a uniform choice among PPL tokens. Lower is better.
//
// PPL only looks at the one true token, so it is a blunt way to compare a quantized model to the original. KL
// divergence compares the two models' whole next-token distributions at every position, and sees damage long before
// it moves PPL or the top choice. llama.cpp reports it for its quantization formats:
// https://github.com/ggml-org/llama.cpp/tree/master/tools/perplexity
#pragma once
#include <algorithm>
#include <cmath>
#include <vector>

#include "kernels/cpu/kernels.h"
#include "model/observer.h"
#include "model/qwen3.h"

namespace pllm::eval {

// Scores one position from logits rows (vocab floats each, host memory). `scratch` holds 2*vocab floats.
// ref == nullptr: only the NLL. Otherwise also KL(P_ref || Q) and whether the top choices agree.
struct Position {
  double nll = 0, kl = 0;
  bool same_top = true;
};
inline Position score(const float* s, const float* ref, int target, int vocab, float* scratch) {
  Position p;
  float* q = scratch;
  std::copy(s, s + vocab, q);
  const double lse_s = cpu::softmax(q, vocab);  // only the log-normalizer is needed from the test model
  p.nll = lse_s - double(s[target]);
  if (!ref) return p;
  // KL(P||Q) = sum_i p_i (log p_i - log q_i) = sum_i p_i (r_i - s_i) + lse(s) - lse(r): logits differences are
  // small and well-conditioned, so this is accurate even when the KL itself is ~1e-4.
  float* pr = scratch + vocab;
  std::copy(ref, ref + vocab, pr);
  const double lse_r = cpu::softmax(pr, vocab);
  double acc = 0;
  for (int i = 0; i < vocab; ++i) acc += double(pr[i]) * double(ref[i] - s[i]);
  p.kl = std::max(0.0, acc + lse_s - lse_r);  // clamp tiny negative rounding error
  p.same_top = cpu::argmax(s, vocab) == cpu::argmax(ref, vocab);
  return p;
}

struct Result {
  std::vector<double> nll, nll_ref, kl;  // per scored position
  int same_top = 0;
  static double mean(const std::vector<double>& v) {
    double t = 0;
    for (double x : v) t += x;
    return v.empty() ? 0 : t / double(v.size());
  }
  static double stderr_of(const std::vector<double>& v) {
    if (v.size() < 2) return 0;
    const double m = mean(v);
    double ss = 0;
    for (double x : v) ss += (x - m) * (x - m);
    return std::sqrt(ss / double(v.size() - 1) / double(v.size()));
  }
  static double quantile(std::vector<double> v, double q) {
    if (v.empty()) return 0;
    std::sort(v.begin(), v.end());
    return v[std::min(v.size() - 1, size_t(q * double(v.size())))];
  }
};

constexpr int kEvalChunk = 64;  // tokens per forward pass here, on every backend

// Runs `tokens` in non-overlapping windows of `ctx` tokens, each from an empty KV cache, and scores the second half
// of every window (each scored token has >= ctx/2 tokens of context; llama.cpp's convention). If `ref` is non-null,
// it runs every chunk too and the KL divergence of `model` from it is measured. ctx must be a multiple of
// 2 * kEvalChunk, so the scored half starts on a chunk boundary and the unscored chunks skip the lm_head entirely.
// `kv` is the test model's KV format; the reference always keeps fp32 K/V.
template <class B>
Result evaluate(Qwen3<B>& model, Qwen3<B>* ref, const std::vector<int>& tokens, int ctx, int windows,
                KvFormat kv = KvFormat::kFp32) {
  constexpr int C = kEvalChunk;
  static_assert(C <= Qwen3<B>::kMaxChunk);
  const int V = model.config().vocab;
  auto cache = model.make_cache(ctx, 16, kv);
  auto ref_cache = ref ? ref->make_cache(ctx) : model.make_cache(C);  // unused without a reference
  std::vector<float> logits(size_t(C) * size_t(V)), ref_logits(ref ? size_t(C) * size_t(V) : 0), scratch(2 * size_t(V));
  NullObserver obs;
  Result r;
  for (int w = 0; w < windows && size_t(w + 1) * size_t(ctx) <= tokens.size(); ++w) {
    const int* tok = tokens.data() + size_t(w) * size_t(ctx);
    Sequence seq, ref_seq;
    cache.reserve(seq, ctx);
    if (ref) ref_cache.reserve(ref_seq, ctx);
    for (int off = 0; off < ctx; off += C) {
      const bool scored = off >= ctx / 2;
      Chunk c{&seq, tok + off, C, false, scored};
      model.forward(&c, 1, cache, logits.data(), obs);
      if (ref) {
        Chunk rc{&ref_seq, tok + off, C, false, scored};
        ref->forward(&rc, 1, ref_cache, ref_logits.data(), obs);
      }
      if (!scored) continue;
      for (int i = 0; i < C; ++i) {
        const int pos = off + i;
        if (pos + 1 >= ctx) break;  // the window's last token has no next token inside the window
        const float* s = logits.data() + size_t(i) * size_t(V);
        const float* rr = ref ? ref_logits.data() + size_t(i) * size_t(V) : nullptr;
        const Position p = score(s, rr, tok[pos + 1], V, scratch.data());
        r.nll.push_back(p.nll);
        if (ref) {
          r.kl.push_back(p.kl);
          r.same_top += p.same_top;
          r.nll_ref.push_back(score(rr, nullptr, tok[pos + 1], V, scratch.data()).nll);
        }
      }
    }
    cache.release(seq);
    if (ref) ref_cache.release(ref_seq);
  }
  return r;
}

}  // namespace pllm::eval
