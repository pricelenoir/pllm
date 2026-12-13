#include "perf/roofline.h"

#include <algorithm>
#include <format>

namespace pllm::perf {

std::vector<Hardware> hardware_presets() {
  return {
      {"m1-pro", 117, 0.6,
       "Apple M1 Pro CPU: 117 GB/s measured practical (bench/membw.cpp; spec 200 GB/s), ~0.6 TFLOP/s fp32 NEON on 6 P-cores"},
      {"rtx4090", 1008, 165.2,
       "NVIDIA Ada Lovelace architecture whitepaper v1.0: 1008 GB/s GDDR6X; 165.2 TFLOP/s dense bf16 tensor, fp32 accumulate"},
      {"h100-sxm", 3350, 989, "NVIDIA H100 Tensor Core GPU datasheet: 3.35 TB/s HBM3; 989 TFLOP/s dense bf16 tensor"},
      {"a100-sxm", 2039, 312, "NVIDIA A100 datasheet (80 GB SXM): 2039 GB/s HBM2e; 312 TFLOP/s dense bf16 tensor"},
  };
}

Result<Hardware> hardware(std::string_view name) {
  for (const auto& h : hardware_presets())
    if (h.name == name) return h;
  std::string names;
  for (const auto& h : hardware_presets()) names += (names.empty() ? "" : ", ") + h.name;
  return fail(std::format("unknown hardware '{}' (known: {}; or pass --bw and --tflops)", name, names));
}

double matrix_params(const Config& c) {
  const double H = c.hidden, q = c.q_dim(), kv = c.kv_dim(), I = c.intermediate;
  const double per_layer = (q + 2 * kv) * H  // q, k, v projections
                           + H * q            // o_proj
                           + 2 * I * H        // gate, up
                           + H * I;           // down
  return per_layer * c.layers + double(c.vocab) * H;  // + lm_head (the embedding lookup reads only B rows)
}

double weight_bytes(const Config& c, const Workload& w) {
  const double head = double(c.vocab) * c.hidden;
  return (matrix_params(c) - head) * bytes_per_weight(w.weights) + head * bytes_per_weight(w.lm_head.value_or(w.weights));
}

namespace {
Bound finish(Bound b, const Hardware& hw, double tokens) {
  b.t_mem_s = b.bytes / (hw.bw_gbs * 1e9);
  b.t_compute_s = b.flops / (hw.tflops * 1e12);
  b.compute_bound = b.t_compute_s > b.t_mem_s;
  b.tok_s = tokens / std::max(b.t_mem_s, b.t_compute_s);
  return b;
}
}  // namespace

Bound decode_bound(const Config& c, const Workload& w, const Hardware& hw) {
  const double B = w.batch, L = w.context, kvb = kv_bytes(w.kv), P = matrix_params(c);
  const double kv_row = double(c.layers) * 2 * c.kv_dim() * kvb;  // K and V of one position, all layers
  Bound b;
  b.bytes = weight_bytes(c, w) + B * L * kv_row + B * kv_row;  // weights + KV read + KV write
  b.flops = 2 * B * P + 4 * B * L * double(c.layers) * c.q_dim();         // matmuls + attention (QK^T, PV)
  return finish(b, hw, B);
}

Bound prefill_bound(const Config& c, const Workload& w, const Hardware& hw) {
  const double T = w.prefill, P = matrix_params(c);
  Bound b;
  b.bytes = weight_bytes(c, w) + T * double(c.layers) * 2 * c.kv_dim() * kv_bytes(w.kv);
  b.flops = 2 * T * P + 2 * T * T * double(c.layers) * c.q_dim();  // causal attention: half of 4·T²·q_dim per layer
  return finish(b, hw, T);
}

double crossover_batch(const Config& c, const Workload& w, const Hardware& hw) {
  // t_mem(B) = (Wb + B·kv) / BW and t_compute(B) = B·f / peak are both linear in B: solve for equality.
  Workload one = w, none = w;
  one.batch = 1;
  none.batch = 0;
  const Bound b0 = decode_bound(c, none, hw), b1 = decode_bound(c, one, hw);
  const double mem0 = b0.t_mem_s, mem_per = b1.t_mem_s - b0.t_mem_s, comp_per = b1.t_compute_s;
  return comp_per > mem_per ? mem0 / (comp_per - mem_per) : 1e9;  // 1e9: never (memory always binds)
}

}  // namespace pllm::perf
