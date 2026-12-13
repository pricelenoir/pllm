// Compile-time hooks into the forward pass.
//
// Qwen3::forward<Observer> calls
//   obs.op(Op, layer, fn): run one op; a tracing observer times it
//   obs.probe(backend, Probe, layer, data, rows, cols, stride): expose an intermediate activation
//     (`data` is backend memory: an observer that reads it must go through backend.to_host())
// NullObserver implements both as nothing-but-fn(), so the normal build has no hooks at all.
// Tests define a capturing observer to compare activations against Hugging Face.
#pragma once
#include <cstdint>

namespace pllm {

enum class Op : uint16_t {
  kEmbed, kAttnNorm, kQkv, kQkNormRope, kAttention, kOProj,
  kFfnNorm, kGateUp, kSiluMul, kDown, kFinalNorm, kLmHead
};

inline const char* op_name(Op op) {
  static const char* names[] = {"embed", "attn_norm", "qkv", "qk_norm_rope", "attention", "o_proj",
                                "ffn_norm", "gate_up", "silu_mul", "down", "final_norm", "lm_head"};
  return names[int(op)];
}

enum class Probe {
  kEmbed,       // [n, H] token embeddings (= hidden state 0)
  kAttnNorm,    // [n, H] input_layernorm output
  kQ, kK, kV,   // [n, nh*d], [n, nkv*d], [n, nkv*d] projections
  kQNormed,     // q after per-head q_norm
  kKNormed,
  kQRope,       // q after RoPE
  kKRope,
  kAttnContext, // [n, nh*d] attention output before o_proj
  kAttnOut,     // [n, H] o_proj output
  kFfnNorm,     // [n, H] post_attention_layernorm output
  kMlpOut,      // [n, H] down_proj output
  kLayerOut,    // [n, H] residual stream after the layer (= hidden state layer+1)
  kFinalNorm,   // [n, H] model.norm output
};

struct NullObserver {
  template <class Fn>
  void op(Op, int /*layer*/, Fn&& fn) { fn(); }
  template <class B>
  void probe(B&, Probe, int /*layer*/, const float*, int /*rows*/, int /*cols*/, int /*stride*/) {}
};

}  // namespace pllm
