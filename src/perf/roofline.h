// The roofline model: the fastest any engine could run a workload on given hardware (its hardware limit), from
// bytes moved and FLOPs alone. It depends only on config.json, so it applies to any engine.
//
// A computation that moves B bytes and does F floating-point operations can't finish faster than B / bandwidth (the
// memory roof) or F / peak FLOP/s (the compute roof); the larger one binds (Williams, Waterman, Patterson, CACM 2009).
// Decode at batch 1 moves every weight for ~1 multiply-add each, so it is memory-bound by a wide margin; batching
// reuses each weight for B tokens, so compute catches up at some batch size.
#pragma once
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "core/config.h"
#include "core/result.h"
#include "core/weights.h"

namespace pllm::perf {

struct Hardware {
  std::string name;
  double bw_gbs = 0;   // memory bandwidth, GB/s (1e9 bytes/s)
  double tflops = 0;   // peak FLOP/s for the arithmetic the engine uses, in 1e12
  std::string source;  // where the numbers come from
};
Result<Hardware> hardware(std::string_view name);
std::vector<Hardware> hardware_presets();

struct Workload {
  int batch = 1;      // sequences decoding together (one token each per step)
  int context = 512;  // tokens already in each sequence's KV cache
  int prefill = 0;    // prompt tokens (prefill_bound)
  WeightFormat weights = WeightFormat::kBf16;
  std::optional<WeightFormat> lm_head;  // its own format; default: `weights`
  KvFormat kv = KvFormat::kFp32;
};

struct Bound {
  double bytes = 0, flops = 0;
  double t_mem_s = 0, t_compute_s = 0;
  double tok_s = 0;  // tokens per second at the bound (decode: batch / step time; prefill: prompt / time)
  bool compute_bound = false;
};

double matrix_params(const Config& c);  // weights read by one forward pass (all layers + lm_head)
double weight_bytes(const Config& c, const Workload& w);  // their bytes, lm_head in its own format
Bound decode_bound(const Config& c, const Workload& w, const Hardware& hw);
Bound prefill_bound(const Config& c, const Workload& w, const Hardware& hw);
double crossover_batch(const Config& c, const Workload& w, const Hardware& hw);  // decode turns compute-bound

}  // namespace pllm::perf
