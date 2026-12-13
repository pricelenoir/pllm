// Model hyperparameters read from Hugging Face config.json.
#pragma once
#include <string>

#include "core/result.h"

namespace pllm {

struct Config {
  int hidden = 0;        // hidden_size: width of the residual stream (1024 for Qwen3-0.6B)
  int layers = 0;        // num_hidden_layers
  int heads = 0;         // num_attention_heads (query heads)
  int kv_heads = 0;      // num_key_value_heads (< heads => grouped-query attention)
  int head_dim = 0;      // per-head width; Qwen3 sets it explicitly (heads*head_dim != hidden)
  int intermediate = 0;  // MLP width
  int vocab = 0;
  float rope_theta = 10000.f;
  float rms_eps = 1e-6f;
  bool tied = false;     // tie_word_embeddings: lm_head reuses the embedding matrix

  int q_dim() const { return heads * head_dim; }
  int kv_dim() const { return kv_heads * head_dim; }
};

Result<Config> load_config(const std::string& path);

}  // namespace pllm
