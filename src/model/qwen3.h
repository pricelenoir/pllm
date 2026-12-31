// Qwen3 dense decoder: fp32 math, bf16 weights, on any backend.
//
// Source of truth: transformers/models/qwen3/modeling_qwen3.py (v5.22.2). "HF Lnnn" below refers to
// line numbers in that file.
//
// Each token id picks a row of the embedding matrix: a vector of H=1024 floats, the "residual stream". Each of the 28
// layers reads the stream, computes an update and adds it back. The update is attention (mix in information from
// earlier tokens), then an MLP (a per-token nonlinearity). At the end, the stream is normalized and dotted with every
// vocabulary embedding to get one score (logit) per possible next token.
//
// This file only sequences the ops; the arithmetic lives in the backend (CpuBackend ->
// src/kernels/cpu/kernels.cpp, CudaBackend -> src/kernels/cuda/backend.cu).
#pragma once
#include <algorithm>
#include <cassert>
#include <cstdint>
#include <string>
#include <optional>
#include <vector>

#include "core/config.h"
#include "core/kv_layout.h"
#include "core/result.h"
#include "core/weights.h"
#include "model/kv_cache.h"
#include "model/observer.h"

namespace pllm {

// One sequence's share of a batched forward call: feed tokens[0..n) at positions seq->len .. seq->len+n-1.
struct Chunk {
  Sequence* seq;
  const int* tokens;  // host memory
  int n;
  bool want_logits;   // produce logits for the chunk's last token
  bool all_logits = false;  // ... or for every token of the chunk (perplexity evaluation)
};

template <class B>
class Qwen3 {
 public:
  static constexpr int kMaxChunk = B::kMaxChunk;  // max tokens per forward call, over all sequences
  template <class T> using Buf = typename B::template Buffer<T>;

  struct LoadOptions {
    WeightFormat weights = WeightFormat::kBf16;  // kInt8/kInt4: quantize every matrix at load time
    std::optional<WeightFormat> lm_head;         // the lm_head's own format (default: same as `weights`)
    std::string awq;                             // AWQ scales file, applied to quantized matrices only
  };
  // Loads config.json and the weights (model.safetensors, or shards via model.safetensors.index.json) from `dir` into
  // the backend's memory. Matrices stay bf16 or are quantized, norms become fp32. The backend must outlive the model.
  static Result<Qwen3> load(const std::string& dir, B& backend, LoadOptions opt = {});

  const Config& config() const { return cfg_; }
  WeightFormat weight_format() const { return format_; }
  WeightFormat lm_head_format() const { return lm_head_format_; }
  B& backend() { return *be_; }
  // kv: how K/V are stored. A backend without bf16 K/V support asserts; callers check B::kBf16Kv.
  KvCache<B> make_cache(int tokens, int page_size = 16, KvFormat kv = KvFormat::kFp32) {
    assert(kv == KvFormat::kFp32 || (kv == KvFormat::kBf16 && B::kBf16Kv));
    return KvCache<B>(*be_, cfg_.layers, cfg_.kv_dim(), tokens, page_size, kv);
  }

  // One forward pass over a batch of sequences: the chunks' tokens (<= kMaxChunk in total)
  // run as one set of rows through every matmul, so the weights are read once for the whole batch.
  // Precondition: every chunk's sequence is reserve()d to len + n, and appears at most once.
  // Appends each chunk's K/V to its sequence and advances seq->len by n. For each chunk with want_logits,
  // in order, writes one row of logits [vocab] to `logits` (host memory); all_logits chunks write n rows.
  // `top` (optional): also writes each row's most likely token. On a GPU, passing it with logits = nullptr leaves the
  // logits on the device: greedy decoding then copies 4 bytes per token back instead of 600 KB.
  // `digest` (optional): also writes each row's digest (core/digest.h).
  template <class Obs>
  void forward(const Chunk* chunks, int count, KvCache<B>& cache, float* logits, Obs& obs, int* top = nullptr,
               uint64_t* digest = nullptr);

  // Single-sequence convenience (tests, simple callers): reserves pages, then runs the tokens in chunks of at most
  // kMaxChunk (any n is fine). If `logits` is non-null, writes the last token's logits [vocab].
  template <class Obs>
  void forward(const int* tokens, int n, Sequence& seq, KvCache<B>& cache, float* logits, Obs& obs) {
    [[maybe_unused]] bool ok = cache.reserve(seq, seq.len + n);
    assert(ok && "KV cache out of pages");
    for (int off = 0; off < n; off += kMaxChunk) {
      const int m = std::min(kMaxChunk, n - off);
      Chunk c{&seq, tokens + off, m, logits != nullptr && off + m == n};
      forward(&c, 1, cache, logits, obs);
    }
  }

 private:
  // A weight matrix in one of the WeightFormats (core/weights.h): bf16 (raw uint16_t bits), or int8 / int4 with group
  // scales, each about half the bytes of the one before. The order of the elements is the backend's (prepare_*).
  // Norm weights are tiny and stay fp32.
  struct Matrix {
    Buf<uint16_t> bf16;
    Buf<int8_t> q;
    Buf<uint8_t> q4;
    Buf<float> scale;
    WeightView view() const {
      if (q4.size()) return {WeightFormat::kInt4, nullptr, nullptr, scale.data(), q4.data()};
      if (q.size()) return {WeightFormat::kInt8, nullptr, q.data(), scale.data()};
      return {WeightFormat::kBf16, bf16.data(), nullptr, nullptr};
    }
  };
  struct Layer {
    Buf<float> attn_norm;       // [H]              input_layernorm
    Matrix wqkv;                // [(nh+2nkv)*d, H] q_proj, k_proj, v_proj rows concatenated
    Buf<float> q_norm, k_norm;  // [d]              per-head RMSNorm weights (Qwen3-specific)
    Matrix wo;                  // [H, nh*d]        o_proj
    Buf<float> ffn_norm;        // [H]              post_attention_layernorm
    Matrix w_gate_up;           // [2I, H]          gate_proj rows, then up_proj rows
    Matrix w_down;              // [H, I]           down_proj
  };

  B* be_ = nullptr;
  Config cfg_;
  WeightFormat format_ = WeightFormat::kBf16, lm_head_format_ = WeightFormat::kBf16;
  bool tied_ = true;      // tie_word_embeddings: the lm_head reuses the embedding matrix (HF L424)
  Matrix embed_;          // [V, H] bf16, for the lookup; also the lm_head when tied and bf16
  Matrix lm_head_;        // untied: lm_head.weight in its format; tied: a quantized copy of embed_ (empty if bf16)
  WeightView lm_head() const {
    return (tied_ && lm_head_format_ == WeightFormat::kBf16 ? embed_ : lm_head_).view();
  }
  Buf<float> final_norm_; // [H]
  std::vector<Layer> layers_;
  Buf<float> inv_freq_;   // [d/2] RoPE inverse frequencies
  // Scratch, sized for kMaxChunk tokens.
  Buf<float> x_, xn_, qkv_, ctx_, tmp_, gate_up_, act_, cos_, sin_, logits_;
  // Per-step batch layout (KvLayout): built on the host (_h), copied to the backend.
  Buf<int> pos_, slot_, page_off_, run_, pages_;
  std::vector<int> tok_h_, pos_h_, slot_h_, off_h_, run_h_, pages_h_, last_h_;
};

// ------------------------------------------------------------------------------------------------
template <class B>
template <class Obs>
void Qwen3<B>::forward(const Chunk* chunks, int count, KvCache<B>& cache, float* logits, Obs& obs, int* top, uint64_t* digest) {
  B& be = *be_;
  const int H = cfg_.hidden, d = cfg_.head_dim, nh = cfg_.heads, nkv = cfg_.kv_heads;
  const int q_dim = cfg_.q_dim(), kv_dim = cfg_.kv_dim(), qkv_dim = q_dim + 2 * kv_dim;
  const int I = cfg_.intermediate, half = d / 2, P = cache.page_size;
  const float eps = cfg_.rms_eps;
  float *x = x_.data(), *xn = xn_.data(), *qkv = qkv_.data(), *ctx = ctx_.data(), *tmp = tmp_.data();

  // ---- Lay out the batch (host): one row per token, all chunks concatenated ----
  // The vectors are members, so after the first few steps this allocates nothing.
  for (auto* v : {&tok_h_, &pos_h_, &slot_h_, &off_h_, &run_h_, &pages_h_, &last_h_}) v->clear();
  int max_len = 0;
  for (int c = 0; c < count; ++c) {
    const Sequence& s = *chunks[c].seq;
    const int off = int(pages_h_.size());
    assert(chunks[c].n >= 1 && int(s.pages.size()) * P >= s.len + chunks[c].n);
    pages_h_.insert(pages_h_.end(), s.pages.begin(), s.pages.end());
    for (int i = 0; i < chunks[c].n; ++i) {
      if (i % KvLayout::kMaxRun == 0) run_h_.push_back(int(tok_h_.size()));
      tok_h_.push_back(chunks[c].tokens[i]);
      pos_h_.push_back(s.len + i);
      off_h_.push_back(off);
      slot_h_.push_back(kv_row(s.pages.data(), 0, s.len + i, P));
    }
    if (chunks[c].all_logits)
      for (int i = chunks[c].n; i > 0; --i) last_h_.push_back(int(tok_h_.size()) - i);
    else if (chunks[c].want_logits)
      last_h_.push_back(int(tok_h_.size()) - 1);
    max_len = std::max(max_len, s.len + chunks[c].n);
  }
  const int n = int(tok_h_.size()), m = int(last_h_.size());
  assert(n >= 1 && n <= kMaxChunk);
  run_h_.push_back(n);
  // Grows rarely: with shared prefix pages the batch's page tables can add up to more than the pool's page count.
  if (pages_.size() < pages_h_.size()) pages_ = be.template zeros<int>(std::max(pages_h_.size(), 2 * pages_.size()));
  be.write(pos_.data(), pos_h_.data(), size_t(n));
  be.write(slot_.data(), slot_h_.data(), size_t(n));
  be.write(page_off_.data(), off_h_.data(), size_t(n));
  be.write(run_.data(), run_h_.data(), run_h_.size());
  be.write(pages_.data(), pages_h_.data(), pages_h_.size());
  const KvLayout kv{pos_.data(), slot_.data(), page_off_.data(), pages_.data(), P, max_len, int(cache.rows_per_layer()),
                    run_.data(), int(run_h_.size()) - 1};

  // Embedding lookup: x[t] = embed[token_t], widened bf16 -> fp32   (HF L373)
  obs.op(Op::kEmbed, -1, [&] { be.embed(x, embed_.bf16.data(), tok_h_.data(), n, H); });
  obs.probe(be, Probe::kEmbed, -1, x, n, H, H);

  // RoPE angles for every token's position, shared by all layers: angle = pos * inv_freq[i] (HF L124).
  be.rope_angles(cos_.data(), sin_.data(), inv_freq_.data(), kv.pos, n, half);

  // Every residual add is followed by a norm, so the two are one op (one GPU launch). Each layer's attention norm
  // therefore runs at the end of the layer before it, and layer 0's here.
  obs.op(Op::kAttnNorm, 0, [&] { be.rmsnorm(xn, x, layers_[0].attn_norm.data(), n, H, eps); });

  for (int l = 0; l < cfg_.layers; ++l) {
    Layer& L = layers_[size_t(l)];

    // ---- Attention block (HF L296-308); xn is input_layernorm(x) ----
    obs.probe(be, Probe::kAttnNorm, l, xn, n, H, H);

    // One fused matmul for q, k, v: qkv[t] = [q (nh*d) | k (nkv*d) | v (nkv*d)]   (HF L244-246)
    obs.op(Op::kQkv, l, [&] { be.matmul(qkv, xn, L.wqkv.view(), n, H, qkv_dim); });
    obs.probe(be, Probe::kQ, l, qkv, n, q_dim, qkv_dim);
    obs.probe(be, Probe::kK, l, qkv + q_dim, n, kv_dim, qkv_dim);
    obs.probe(be, Probe::kV, l, qkv + q_dim + kv_dim, n, kv_dim, qkv_dim);

    // Qwen3-specific: RMSNorm over each head's d values, for q and k, before RoPE (HF L229-230,
    // L244-245). Then rotate q and k by their position (HF L249) and store k, v in their page slots (HF L252).
    obs.op(Op::kQkNormRope, l, [&] {
      be.head_rmsnorm(qkv, n, qkv_dim, nh, nkv, d, L.q_norm.data(), L.k_norm.data(), eps);
      obs.probe(be, Probe::kQNormed, l, qkv, n, q_dim, qkv_dim);
      obs.probe(be, Probe::kKNormed, l, qkv + q_dim, n, kv_dim, qkv_dim);
      if constexpr (B::kBf16Kv)
        if (cache.format == KvFormat::kBf16) {
          be.rope_store(qkv, n, qkv_dim, nh, nkv, d, cos_.data(), sin_.data(), cache.k16_layer(l), cache.v16_layer(l), kv);
          return;
        }
      be.rope_store(qkv, n, qkv_dim, nh, nkv, d, cos_.data(), sin_.data(), cache.k_layer(l), cache.v_layer(l), kv);
    });
    obs.probe(be, Probe::kQRope, l, qkv, n, q_dim, qkv_dim);
    obs.probe(be, Probe::kKRope, l, qkv + q_dim, n, kv_dim, qkv_dim);

    // Causal grouped-query attention: each token over its own sequence's cache, up to itself (HF L177-199).
    obs.op(Op::kAttention, l, [&] {
      if constexpr (B::kBf16Kv)
        if (cache.format == KvFormat::kBf16) {
          be.attention(ctx, qkv, qkv_dim, cache.k16_layer(l), cache.v16_layer(l), n, kv, nh, nkv, d);
          return;
        }
      be.attention(ctx, qkv, qkv_dim, cache.k_layer(l), cache.v_layer(l), n, kv, nh, nkv, d);
    });
    obs.probe(be, Probe::kAttnContext, l, ctx, n, q_dim, q_dim);

    // Output projection (HF L271)
    obs.op(Op::kOProj, l, [&] { be.matmul(tmp, ctx, L.wo.view(), n, q_dim, H); });
    obs.probe(be, Probe::kAttnOut, l, tmp, n, H, H);

    // ---- MLP block (HF L311-314): x = x + down(silu(gate(xn)) * up(xn)) ----
    // The first residual add is here: x = x + o_proj(ctx) (HF L308), then xn = post_attention_layernorm(x).
    obs.op(Op::kFfnNorm, l, [&] { be.add_rmsnorm(xn, x, tmp, L.ffn_norm.data(), n, H, eps); });
    obs.probe(be, Probe::kFfnNorm, l, xn, n, H, H);
    obs.op(Op::kGateUp, l, [&] { be.matmul(gate_up_.data(), xn, L.w_gate_up.view(), n, H, 2 * I); });
    obs.op(Op::kSiluMul, l, [&] { be.silu_mul(act_.data(), gate_up_.data(), n, I); });
    obs.op(Op::kDown, l, [&] { be.matmul(tmp, act_.data(), L.w_down.view(), n, I, H); });
    if (l + 1 < cfg_.layers)
      obs.op(Op::kAttnNorm, l + 1, [&] { be.add_rmsnorm(xn, x, tmp, layers_[size_t(l + 1)].attn_norm.data(), n, H, eps); });
    else
      be.add(x, tmp, size_t(n) * size_t(H));  // the final norm below works on selected rows
    obs.probe(be, Probe::kMlpOut, l, tmp, n, H, H);
    obs.probe(be, Probe::kLayerOut, l, x, n, H, H);
  }
  for (int c = 0; c < count; ++c) chunks[c].seq->len += chunks[c].n;

  // Final norm (HF L415). Usually only each chunk's last token needs logits (to pick its next token), so those m rows
  // are normalized again into tmp, packed together: one lm_head matmul then serves the whole batch.
  obs.op(Op::kFinalNorm, -1, [&] {
    be.rmsnorm(xn, x, final_norm_.data(), n, H, eps);
    for (int i = 0, run; i < m; i += run) {  // neighbouring rows together: a decode batch is one call, not m
      for (run = 1; i + run < m && last_h_[size_t(i + run)] == last_h_[size_t(i)] + run;) ++run;
      be.rmsnorm(tmp + size_t(i) * size_t(H), x + size_t(last_h_[size_t(i)]) * size_t(H), final_norm_.data(), run, H, eps);
    }
  });
  obs.probe(be, Probe::kFinalNorm, -1, xn, n, H, H);
  if (m > 0) {
    // Tied lm_head: logits = xn_last . embed^T, i.e. score every vocab row (HF L424; [V, H] = 311 MB bf16).
    // On the CPU, write straight into the caller's buffer; otherwise compute on the device and copy back.
    float* out = B::kHostMemory ? logits : logits_.data();
    obs.op(Op::kLmHead, -1, [&] { be.matmul(out, tmp, lm_head(), m, H, cfg_.vocab); });
    if (top) be.argmax(top, out, m, cfg_.vocab);
    if (digest) be.digest(digest, out, m, cfg_.vocab);
    if constexpr (!B::kHostMemory)
      if (logits) be.to_host(logits, logits_.data(), size_t(m) * size_t(cfg_.vocab));
  }
}

}  // namespace pllm
