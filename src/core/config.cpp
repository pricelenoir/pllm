#include "core/config.h"

#include <format>

#include "core/json.h"

namespace pllm {

constexpr double kMaxSize = 1 << 20;  // far above any real layer count, width or vocabulary

Result<Config> load_config(const std::string& path) {
  auto j = read_file(path).and_then(Json::parse);  // monadic: the first error short-circuits
  if (!j) return fail(path + ": " + j.error());

  Config c;
  std::string bad;
  auto num = [&](const char* key, auto& field, bool required) {
    using T = std::remove_reference_t<decltype(field)>;
    const Json* v = j->find(key);
    const bool ok = v && v->is_number() && (!std::is_integral_v<T> || (v->number() >= 1 && v->number() <= kMaxSize));
    if (ok) field = static_cast<T>(v->number());
    else if (required || (v && !v->is_null())) bad = key;
  };
  num("hidden_size", c.hidden, true);
  num("num_hidden_layers", c.layers, true);
  num("num_attention_heads", c.heads, true);
  num("num_key_value_heads", c.kv_heads, true);
  num("intermediate_size", c.intermediate, true);
  num("vocab_size", c.vocab, true);
  num("rope_theta", c.rope_theta, false);
  // transformers 5 writes {"rope_parameters": {"rope_theta": ..., "rope_type": ...}} instead of top-level keys.
  const Json* rope = j->find("rope_parameters");
  if (const Json* t = rope ? rope->find("rope_theta") : nullptr; t && t->is_number()) c.rope_theta = float(t->number());
  const Json* type = rope ? rope->find("rope_type") : nullptr;
  const Json* scaling = j->find("rope_scaling");
  if ((type && type->is_string() && type->str() != "default") || (scaling && scaling->type() != Json::Type::kNull))
    return fail(path + ": RoPE scaling is not supported (only plain RoPE, as in Qwen3)");
  num("rms_norm_eps", c.rms_eps, false);
  c.head_dim = c.heads ? c.hidden / c.heads : 0;  // HF default when head_dim is absent
  num("head_dim", c.head_dim, false);
  const Json* tie = j->find("tie_word_embeddings");
  c.tied = tie && tie->type() == Json::Type::kBool && tie->boolean();
  if (!bad.empty()) return fail(std::format("{}: {} is missing or not a valid value", path, bad));
  if (c.heads % c.kv_heads != 0) return fail("num_attention_heads must be a multiple of num_key_value_heads");
  if (c.head_dim <= 0 || c.head_dim % 32 != 0)  // the CPU attention kernel sums V in 32-column steps
    return fail(std::format("head_dim must be a multiple of 32 (got {})", c.head_dim));
  return c;
}

}  // namespace pllm
