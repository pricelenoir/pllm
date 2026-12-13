#include "model/qwen3.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <format>
#include <type_traits>
#include <unordered_map>

#include "core/json.h"
#include "core/safetensors.h"
#include "kernels/cpu/backend.h"
#include "core/thread_pool.h"
#include "kernels/cpu/kernels.h"  // quantize_int8/int4 (host-side, any backend)
#if PLLM_CUDA
#include "kernels/cuda/backend.h"
#endif

namespace pllm {
namespace {

// A checkpoint's tensors: one model.safetensors, or the shards listed in model.safetensors.index.json (Qwen3-8B ships
// as 5). Every file stays mapped until loading ends.
struct Checkpoint {
  std::vector<SafeTensors> files;
  std::unordered_map<std::string, size_t> where;  // tensor name -> file (sharded checkpoints only)
  const SafeTensors& file_of(const std::string& name) const {
    auto it = where.find(name);
    return files[it == where.end() ? 0 : it->second];  // a name the index doesn't list fails as "missing tensor"
  }
  auto to_bf16(const std::string& name) const { return file_of(name).to_bf16(name); }
  auto to_f32(const std::string& name) const { return file_of(name).to_f32(name); }
};

Result<Checkpoint> open_checkpoint(const std::string& dir) {
  Checkpoint ck;
  auto index = read_file(dir + "/model.safetensors.index.json");
  if (!index) {  // no index: a single-file checkpoint
    auto st = SafeTensors::open(dir + "/model.safetensors");
    if (!st) return fail(st.error());
    ck.files.push_back(std::move(*st));
    return ck;
  }
  auto j = Json::parse(*index);
  const Json* map = j ? j->find("weight_map") : nullptr;
  if (!map || !map->is_object()) return fail(dir + "/model.safetensors.index.json: no weight_map");
  std::unordered_map<std::string, size_t> file_index;  // shard file name -> position in ck.files
  for (const auto& [name, file] : map->object()) {
    if (!file.is_string()) return fail("model.safetensors.index.json: bad entry for " + name);
    auto [it, added] = file_index.try_emplace(file.str(), ck.files.size());
    if (added) {
      auto st = SafeTensors::open(dir + "/" + file.str());
      if (!st) return fail(st.error());
      ck.files.push_back(std::move(*st));
    }
    ck.where[name] = it->second;
  }
  if (ck.files.empty()) return fail(dir + "/model.safetensors.index.json: empty weight_map");
  return ck;
}

}  // namespace

template <class B>
Result<Qwen3<B>> Qwen3<B>::load(const std::string& dir, B& backend, LoadOptions opt) {
  auto cfg = load_config(dir + "/config.json");
  if (!cfg) return fail(cfg.error());
  auto st = open_checkpoint(dir);
  if (!st) return fail(st.error());

  Qwen3 m;
  m.be_ = &backend;
  m.cfg_ = *cfg;
  m.format_ = opt.weights;
  m.lm_head_format_ = opt.lm_head.value_or(opt.weights);
  m.tied_ = cfg->tied;
  const Config& c = m.cfg_;
  std::string err;  // first failure; later loads are skipped once it is set
  // Quantizing is per row and independent, so it is split across threads (int4's scale search is ~21 passes over
  // every weight: 12 s on one core). Each row's result doesn't depend on the split.
  std::optional<ThreadPool> quant_pool;
  if (opt.weights != WeightFormat::kBf16 || m.lm_head_format_ != WeightFormat::kBf16) quant_pool.emplace(ThreadPool::default_threads());

  // Reads one or more tensors (rows concatenated: used to fuse q/k/v and gate/up into one matrix) into
  // host memory, then hands them to the backend. Matrices stay raw bf16; norm weights are widened to fp32.
  // `want`: the element count the config implies; a mismatched checkpoint fails here instead of reading out of bounds.
  // `div` (optional): divide element i by div[i] (AWQ folds 1/s into the norm that feeds a scaled matrix).
  auto load = [&](std::initializer_list<std::string> names, auto& dst, size_t want, const std::vector<float>& div = {}) {
    using T = typename std::decay_t<decltype(dst)>::value_type;
    std::vector<T> all;
    for (const std::string& name : names) {
      if (!err.empty()) return;
      auto one = [&] {
        if constexpr (std::is_same_v<T, uint16_t>) return st->to_bf16(name);
        else return st->to_f32(name);
      }();
      if (!one) err = one.error();
      else all.insert(all.end(), one->begin(), one->end());
    }
    if (err.empty() && all.size() != want)
      err = std::format("{}: expected {} values, got {}", *names.begin(), want, all.size());
    if (err.empty() && !div.empty()) {  // div has `want` entries, so only after the size check
      if constexpr (std::is_same_v<T, float>)
        for (size_t i = 0; i < all.size(); ++i) all[i] /= div[i];
    }
    if (err.empty()) dst = backend.upload(std::move(all));
  };
  // A [rows, k] matrix: read bf16, then keep it as bf16 or quantize it to int8/int4 on the host.
  // AWQ: `col_scale` multiplies column j before quantizing; `row_scale` multiplies row r's group scales after (exact:
  // group quantization is scale-invariant per row). Empty = none. bf16 matrices are never scaled.
  auto load_matrix = [&](std::initializer_list<std::string> names, Matrix& dst, int rows, int k, WeightFormat format,
                         const std::vector<float>& col_scale = {}, const std::vector<float>& row_scale = {}) {
    std::vector<uint16_t> w;
    for (const std::string& name : names) {
      if (!err.empty()) return;
      auto one = st->to_bf16(name);
      if (!one) err = one.error();
      else w.insert(w.end(), one->begin(), one->end());
    }
    if (!err.empty()) return;
    if (w.size() != size_t(rows) * size_t(k)) {
      err = std::format("{}: expected {}x{} weights, got {}", *names.begin(), rows, k, w.size());
      return;
    }
    if (format == WeightFormat::kBf16) {
      dst.bf16 = backend.upload(std::move(w));
      return;
    }
    if (k % kQuantGroup != 0) {
      err = std::format("{}: k={} is not a multiple of the int8 group size {}", *names.begin(), k, kQuantGroup);
      return;
    }
    const size_t groups = size_t(k / (format == WeightFormat::kInt4 ? kQuant4Group : kQuantGroup));  // per row
    std::vector<float> scale(size_t(rows) * groups);
    auto scale_rows = [&] {  // up_proj's AWQ row scale, on the row-major scales
      if (!row_scale.empty())
        for (size_t i = 0; i < scale.size(); ++i) scale[i] *= row_scale[i / groups];
    };
    if (rows % 4 != 0) {  // the CPU's 4-row weight blocks
      err = std::format("{}: quantized weights need rows % 4 == 0 (got {})", *names.begin(), rows);
      return;
    }
    if (format == WeightFormat::kInt4) {
      std::vector<uint8_t> q4(w.size() / 2);
      quant_pool->parallel_for(size_t(rows), 64, [&](size_t r0, size_t r1) {
        cpu::quantize_int4(w.data() + r0 * size_t(k), int(r1 - r0), k, q4.data() + r0 * size_t(k) / 2, scale.data() + r0 * groups,
                           col_scale.empty() ? nullptr : col_scale.data());
      });
      scale_rows();
      backend.prepare_int4(q4, scale, rows, k);  // the backend's layout (CPU: 4-row blocks)
      dst.q4 = backend.upload(std::move(q4));
      dst.scale = backend.upload(std::move(scale));
      return;
    } else {
      std::vector<int8_t> q(w.size());
      quant_pool->parallel_for(size_t(rows), 64, [&](size_t r0, size_t r1) {
        cpu::quantize_int8(w.data() + r0 * size_t(k), int(r1 - r0), k, q.data() + r0 * size_t(k), scale.data() + r0 * groups,
                           col_scale.empty() ? nullptr : col_scale.data());
      });
      scale_rows();
      backend.prepare_int8(q, scale, rows, k);  // the backend's layout (CPU: 4-row blocks)
      dst.q = backend.upload(std::move(q));
      dst.scale = backend.upload(std::move(scale));
    }
  };

  // AWQ scales: for the layers when they are quantized, for the lm_head when it is.
  std::optional<SafeTensors> awq;
  if (!opt.awq.empty()) {
    if (opt.weights == WeightFormat::kBf16 && m.lm_head_format_ == WeightFormat::kBf16)
      return fail("--awq needs a quantized format (int8 or int4)");
    auto f = SafeTensors::open(opt.awq);
    if (!f) return fail(f.error());
    awq.emplace(std::move(*f));
  }
  auto awq_scale = [&](const std::string& name, int n, bool quantized) -> std::vector<float> {
    if (!awq || !quantized || !err.empty()) return {};
    auto v = awq->to_f32(name);
    if (!v) err = v.error();
    else if (int(v->size()) != n) err = std::format("{}: {} scales, expected {}", name, v->size(), n);
    if (!v || int(v->size()) != n) return {};
    // Renormalize to min(s) = 1. A common factor on s cancels exactly in group quantization (each group's scale
    // absorbs it, for the weights and for the int8 activations), so accuracy is unchanged. But x / s must never grow:
    // the CPU gives activation groups with |x| > kOutlier an extra pass, and the calibration's centered scales (s < 1
    // for many channels) would push more groups over that threshold.
    const float lo = *std::min_element(v->begin(), v->end());
    for (float& x : *v) x /= lo;
    return std::move(*v);
  };
  const bool layers_q = opt.weights != WeightFormat::kBf16, head_q = m.lm_head_format_ != WeightFormat::kBf16;
  load({"model.embed_tokens.weight"}, m.embed_, size_t(c.vocab) * size_t(c.hidden));
  const auto head_s = awq_scale("lm_head.awq_scale", c.hidden, head_q);
  // Tied (0.6B to 4B): the lm_head is the embedding, copied only if quantized. Untied (8B and up): its own matrix.
  if (head_q || !c.tied)
    load_matrix({c.tied ? "model.embed_tokens.weight" : "lm_head.weight"}, m.lm_head_, c.vocab, c.hidden,
                m.lm_head_format_, head_s);
  load({"model.norm.weight"}, m.final_norm_, size_t(c.hidden), head_s);
  m.layers_.resize(size_t(c.layers));
  for (int l = 0; l < c.layers && err.empty(); ++l) {
    const std::string p = "model.layers." + std::to_string(l) + ".";
    Layer& L = m.layers_[size_t(l)];
    const auto attn_s = awq_scale(p + "attn.awq_scale", c.hidden, layers_q);
    const auto mlp_s = awq_scale(p + "mlp.awq_scale", c.hidden, layers_q);
    const auto down_s = awq_scale(p + "down.awq_scale", c.intermediate, layers_q);
    std::vector<float> up_rows;  // down_proj's 1/s goes into up_proj's output rows (gate rows unscaled)
    if (!down_s.empty()) {
      up_rows.assign(size_t(2 * c.intermediate), 1.0f);
      for (int i = 0; i < c.intermediate; ++i) up_rows[size_t(c.intermediate + i)] = 1.0f / down_s[size_t(i)];
    }
    load({p + "input_layernorm.weight"}, L.attn_norm, size_t(c.hidden), attn_s);
    load_matrix({p + "self_attn.q_proj.weight", p + "self_attn.k_proj.weight", p + "self_attn.v_proj.weight"}, L.wqkv,
                c.q_dim() + 2 * c.kv_dim(), c.hidden, opt.weights, attn_s);
    load({p + "self_attn.q_norm.weight"}, L.q_norm, size_t(c.head_dim));
    load({p + "self_attn.k_norm.weight"}, L.k_norm, size_t(c.head_dim));
    load_matrix({p + "self_attn.o_proj.weight"}, L.wo, c.hidden, c.q_dim(), opt.weights);
    load({p + "post_attention_layernorm.weight"}, L.ffn_norm, size_t(c.hidden), mlp_s);
    load_matrix({p + "mlp.gate_proj.weight", p + "mlp.up_proj.weight"}, L.w_gate_up, 2 * c.intermediate, c.hidden, opt.weights,
                mlp_s, up_rows);
    load_matrix({p + "mlp.down_proj.weight"}, L.w_down, c.hidden, c.intermediate, opt.weights, down_s);
  }
  if (!err.empty()) return fail(err);

  // RoPE inverse frequencies, HF L118: inv_freq[i] = 1 / theta^(2i/d), computed in fp32 like torch.
  const int half = c.head_dim / 2;
  std::vector<float> inv_freq(static_cast<size_t>(half));
  for (int i = 0; i < half; ++i) inv_freq[size_t(i)] = 1.0f / std::pow(c.rope_theta, float(2 * i) / float(c.head_dim));
  m.inv_freq_ = backend.upload(std::move(inv_freq));

  // Scratch for up to kMaxChunk tokens.
  const auto T = size_t(kMaxChunk), H = size_t(c.hidden);
  m.x_ = backend.template zeros<float>(T * H);
  m.xn_ = backend.template zeros<float>(T * H);
  m.tmp_ = backend.template zeros<float>(T * H);
  m.qkv_ = backend.template zeros<float>(T * size_t(c.q_dim() + 2 * c.kv_dim()));
  m.ctx_ = backend.template zeros<float>(T * size_t(c.q_dim()));
  m.gate_up_ = backend.template zeros<float>(T * 2 * size_t(c.intermediate));
  m.act_ = backend.template zeros<float>(T * size_t(c.intermediate));
  m.cos_ = backend.template zeros<float>(T * size_t(half));
  m.sin_ = backend.template zeros<float>(T * size_t(half));
  for (auto* b : {&m.pos_, &m.slot_, &m.page_off_}) *b = backend.template zeros<int>(T);
  if (!B::kHostMemory) m.logits_ = backend.template zeros<float>(T * size_t(c.vocab));
  return m;  // the checkpoint's files unmap here; the backend owns its own copies
}

template class Qwen3<CpuBackend>;
#if PLLM_CUDA
template class Qwen3<CudaBackend>;
#endif

}  // namespace pllm
