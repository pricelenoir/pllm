// The pllm CLI: `pllm run` generates text, `pllm ppl` measures perplexity, `pllm roofline` prints the hardware limit.
// usage() lists the options.
#include <algorithm>
#include <chrono>
#include <atomic>
#include <charconv>
#include <cmath>
#include <csignal>
#include <cstdlib>
#include <cstring>
#include <map>
#include <optional>
#include <fstream>
#include <print>
#include <random>
#include <string>
#include <thread>
#include <type_traits>

#include "core/json.h"  // read_file
#include "kernels/cpu/backend.h"
#include "model/qwen3.h"
#if PLLM_CUDA
#include "kernels/cuda/backend.h"
#endif
#include "perf/roofline.h"
#include "runtime/engine.h"
#include "runtime/eval.h"
#include "runtime/tokenizer.h"
#include "runtime/trace_events.h"
#include "trace/chrome_json.h"
#include "trace/tracer.h"

namespace {

#if PLLM_TRACE
using Tracer = pllm::trace::RingTracer;
#else
using Tracer = pllm::trace::NullTracer;
#endif
using clock_type = std::chrono::steady_clock;

// Options every command takes (parse_model_option).
struct ModelOptions {
  std::string model = "models/Qwen3-0.6B";
  pllm::WeightFormat weights = pllm::WeightFormat::kBf16;
  std::optional<pllm::WeightFormat> lm_head;  // --lm-head (default: same as --weights)
  std::optional<pllm::KvFormat> kv;  // --kv (default: default_kv)

  std::string weights_name() const {
    const std::string name(pllm::format_name(weights));
    return lm_head && *lm_head != weights ? std::format("{} (lm_head {})", name, pllm::format_name(*lm_head)) : name;
  }
};

// On a GPU, bf16 K/V is faster and takes half the memory. The CPU computes in fp32 and keeps every bit.
pllm::KvFormat default_kv(std::string_view backend) {
  return backend == "cuda" ? pllm::KvFormat::kBf16 : pllm::KvFormat::kFp32;
}

constexpr int kMaxCtx = 1 << 20;  // --ctx: already 240 GB of fp32 K/V for Qwen3-0.6B

struct Args : ModelOptions {
  std::string prompt, prompts_file, system_file, trace_path, backend = "cpu", hw;
  std::string out_path;  // --out FILE.jsonl
  double bw = 0, tflops = 0;  // overrides for --hw
  std::string awq;       // --awq FILE
  int max_tokens = 128, threads = 0, ctx = 2048, requests = 0, stagger = 0;
  double rate = 0;       // --rate
  int max_running = 16, only = -1;  // --max-running (vLLM's max_num_seqs), --only I
  float temperature = 0.0f, top_p = 1.0f;
  unsigned long long seed = 0;
  bool chat = false, quiet = false, ignore_eos = false, prefix_cache = true;
};

void usage() {
  std::print(stderr, R"(usage: pllm run (--prompt TEXT | --prompts FILE) [options]
       pllm ppl --tokens FILE.i32 [--ctx 512] [--windows 32] [--weights bf16|int8|int4] [--lm-head bf16|int8|int4] [--awq FILE] [--kv fp32|bf16] [--threads N] [--model DIR] [--backend cpu|cuda] [--ref 0|1]
       pllm roofline [--model DIR] --hw NAME [--batch B] [--context L] [--prefill T] [--weights bf16|int8|int4] [--lm-head bf16|int8|int4] [--kv fp32|bf16|fp8]

  --prompts FILE      one prompt per line; each becomes a request
  --requests N        number of requests (default: 1, or one per line of --prompts; cycles through prompts)
  --stagger STEPS     submit the next request every STEPS engine steps (default 0: all at once)
  --rate R            requests arrive at random times instead, R per second on average (the same times in every run)
  --max-running N=16  requests in flight at once (like vLLM's max_num_seqs); the rest wait
  --only I            run only request I of the job, with the prompt and seed it gets in a full run
  --out FILE.jsonl    write each request's generated token ids: {{"request": i, "prompt_tokens": n, "tokens": [...]}}
  --max-tokens N=128  --chat  --temperature T=0  --top-p P=1  --seed S=0 (request i uses S+i)
  --system-file FILE  system prompt shared by every request (implies --chat); its KV pages are reused
  --no-prefix-cache   recompute shared prefixes instead of reusing their KV pages
  --threads N         CPU threads (default: performance cores)
  --ctx N=2048        KV pool size in tokens, shared by all requests
  --ignore-eos        always generate --max-tokens (benchmarks)
  --quiet             don't print generated text
  --trace FILE.json   write a profile (traced build): every step and op on a timeline, open in https://ui.perfetto.dev
  --weights F         weight format: bf16 | int8 | int4 (quantized at load: int8 in groups of 64, int4 in groups of 32)
  --lm-head F         the lm_head's own format (default: same as --weights)
  --awq FILE          AWQ scales for quantized weights (scripts/awq_calibrate.py)
  --kv fp32|bf16      how the KV cache stores K and V (default: bf16 on cuda, fp32 on cpu)
  --hw NAME           report decode speed as a % of the hardware limit, its roofline (m1-pro, rtx4090, h100-sxm,
                      a100-sxm; --bw GB/s / --tflops T override the preset, e.g. with a measured bandwidth)
  --backend cpu|cuda  (cuda: cuda preset only)
  --model DIR=models/Qwen3-0.6B
)");
}

void bad_option(std::string_view k, const char* v) {  // v: its value, or nullptr if missing
  std::println(stderr, "pllm: bad option: {}{}{} (run pllm with no arguments for help)", k, v ? " " : "", v ? v : "");
}

// False if k isn't one of the ModelOptions or v isn't a valid value. `kv_fp8`: --kv also takes fp8 (roofline only).
bool parse_model_option(std::string_view k, const char* v, ModelOptions& m, bool kv_fp8 = false) {
  const auto w = pllm::parse_weight_format(v);
  const auto kv = pllm::parse_kv_format(v);
  if (k == "--model") m.model = v;
  else if (k == "--weights" && w) m.weights = *w;
  else if (k == "--lm-head" && w) m.lm_head = *w;
  else if (k == "--kv" && kv && (kv_fp8 || *kv != pllm::KvFormat::kFp8)) m.kv = *kv;
  else return false;
  return true;
}

// Parses all of v as a number; false if it isn't one ("0,8", "1o0", "").
template <class T>
bool number(const char* v, T& out) {
  const char* end = v + std::strlen(v);
  if constexpr (std::is_floating_point_v<T>) {  // strtod: clang 18's libc++ has no from_chars for floats
    char* stop = nullptr;
    out = T(std::strtod(v, &stop));
    return stop == end && stop != v && std::isfinite(out);
  } else {
    const auto [p, ec] = std::from_chars(v, end, out);
    return ec == std::errc{} && p == end;
  }
}

// Parses `pllm run`'s options; prints what is wrong and returns false if they are invalid.
bool parse(int argc, char** argv, Args& a) {
  for (int i = 2; i < argc; ++i) {
    std::string_view k = argv[i];
    auto val = [&]() -> const char* { return i + 1 < argc ? argv[++i] : nullptr; };
    const char* v = nullptr;
    bool ok = true;
    if (k == "--chat") a.chat = true;
    else if (k == "--quiet") a.quiet = true;
    else if (k == "--ignore-eos") a.ignore_eos = true;
    else if (k == "--no-prefix-cache") a.prefix_cache = false;
    else if (!(v = val())) return bad_option(k, nullptr), false;
    else if (parse_model_option(k, v, a)) continue;
    else if (k == "--prompt") a.prompt = v;
    else if (k == "--prompts") a.prompts_file = v;
    else if (k == "--system-file") a.system_file = v;
    else if (k == "--trace") a.trace_path = v;
    else if (k == "--backend") a.backend = v;
    else if (k == "--max-tokens") ok = number(v, a.max_tokens);
    else if (k == "--threads") ok = number(v, a.threads) && a.threads >= 0;
    else if (k == "--ctx") ok = number(v, a.ctx);
    else if (k == "--requests") ok = number(v, a.requests);
    else if (k == "--stagger") ok = number(v, a.stagger);
    else if (k == "--rate") ok = number(v, a.rate) && a.rate > 0;
    else if (k == "--max-running") ok = number(v, a.max_running);
    else if (k == "--only") ok = number(v, a.only) && a.only >= 0;
    else if (k == "--out") a.out_path = v;
    else if (k == "--temperature") ok = number(v, a.temperature) && a.temperature >= 0;
    else if (k == "--top-p") ok = number(v, a.top_p) && a.top_p > 0 && a.top_p <= 1;
    else if (k == "--seed") ok = number(v, a.seed);
    else if (k == "--hw") a.hw = v;
    else if (k == "--awq") a.awq = v;
    else if (k == "--bw") ok = number(v, a.bw);
    else if (k == "--tflops") ok = number(v, a.tflops);
    else ok = false;
    if (!ok) return bad_option(k, v), false;
  }
  if (a.ctx > kMaxCtx) return std::println(stderr, "pllm: --ctx can be at most {}", kMaxCtx), false;
  if (a.ctx < 1 || a.max_tokens < 1 || a.requests < 0 || a.stagger < 0 || a.max_running < 1)
    return std::println(stderr, "pllm: --ctx, --max-tokens and --max-running must be at least 1, "
                                "--requests and --stagger at least 0"), false;
  if (a.rate > 0 && a.stagger > 0) return std::println(stderr, "pllm: --rate and --stagger exclude each other"), false;
  if (a.prompt.empty() == a.prompts_file.empty())
    return std::println(stderr, "pllm: need either --prompt TEXT or --prompts FILE"), false;
  return true;
}

std::atomic<bool> g_interrupted{false};

// Everything the run needs that doesn't depend on the backend.
struct Job {
  std::vector<std::string> texts;         // user prompts
  std::vector<std::vector<int>> prompts;  // tokenized, with the chat template if --chat
  pllm::GenerateOptions opt;
  int requests = 1;
};

pllm::Result<pllm::perf::Hardware> resolve_hw(const std::string& name, double bw, double tflops);

// Loads the model into `be`, runs the job, prints stats. One instantiation per backend.
template <class Backend>
int run_model(Backend& be, const Args& a, const pllm::Tokenizer& tok, const Job& job, Tracer& tracer,
              std::string_view backend_desc) {
  auto t0 = clock_type::now();
  auto model = pllm::Qwen3<Backend>::load(a.model, be, {.weights = a.weights, .lm_head = a.lm_head, .awq = a.awq});
  if (!model) {
    std::println(stderr, "pllm: {}", model.error());
    return 1;
  }
  const double load_s = std::chrono::duration<double>(clock_type::now() - t0).count();
  pllm::Engine<Backend, Tracer> engine(
      *model, tracer, {.kv_tokens = a.ctx, .max_running = a.max_running, .prefix_cache = a.prefix_cache, .kv = *a.kv});
  std::FILE* out = nullptr;  // --out: opened before the work, so a bad path doesn't waste the run
  if (!a.out_path.empty() && !(out = std::fopen(a.out_path.c_str(), "w")))
    return std::println(stderr, "pllm: can't write {}", a.out_path), 1;
  const bool stream_text = job.requests == 1 && !a.quiet;
  if (stream_text) {
    std::print("{}{}", job.texts[0], a.chat ? "\n\n" : "");
    std::fflush(stdout);
  }

  // Submit requests (all at once, one every --stagger steps, or at --rate's times) and step the engine until everything
  // finishes.
  // --only I submits just request I, with the prompt and seed it would get in the full job.
  std::vector<int> ids, index;  // engine id and job index of each submitted request
  const int submit_n = a.only >= 0 ? 1 : job.requests;
  std::map<int, std::vector<int>> out_tokens;  // engine id -> generated tokens
  auto on_token = [&](int req, int id) {
    out_tokens[req].push_back(id);
    if (stream_text && !std::ranges::contains(job.opt.stop_ids, id)) {
      std::print("{}", tok.decode(id));  // raw bytes; the terminal reassembles split UTF-8
      std::fflush(stdout);
    }
    return !g_interrupted.load();
  };
  std::vector<double> arrival(size_t(submit_n), 0.0), late;  // seconds since t1; late: how long after it a request was submitted
  if (a.rate > 0) {  // independent users: exponential gaps
    std::mt19937_64 rng(0);
    std::exponential_distribution<double> gap(a.rate);
    for (double t = 0; double& at : arrival) at = t += gap(rng);
  }
  auto t1 = clock_type::now();
  auto elapsed = [&] { return std::chrono::duration<double>(clock_type::now() - t1).count(); };
  for (int step = 0; !g_interrupted; ++step) {
    while (int(ids.size()) < submit_n && step >= int(ids.size()) * a.stagger && elapsed() >= arrival[ids.size()]) {
      late.push_back(a.rate > 0 ? elapsed() - arrival[ids.size()] : 0);
      const int i = a.only >= 0 ? a.only : int(ids.size());
      pllm::GenerateOptions o = job.opt;
      o.sampling.seed = job.opt.sampling.seed + uint64_t(i);
      ids.push_back(engine.submit(job.prompts[size_t(i) % job.prompts.size()], o));
      index.push_back(i);
    }
    if (engine.step(on_token)) continue;
    if (int(ids.size()) == submit_n) break;
    if (a.rate > 0) std::this_thread::sleep_for(std::chrono::duration<double>(arrival[ids.size()] - elapsed()));
  }
  const double wall = elapsed();
  if (stream_text) std::println("");
  else if (!a.quiet)  // several requests: their tokens interleave, so print each answer whole
    for (size_t r = 0; r < ids.size(); ++r) {
      std::string text;
      for (int t : out_tokens[ids[r]])
        if (!std::ranges::contains(job.opt.stop_ids, t)) text += tok.decode(t);
      if (!out_tokens[ids[r]].empty())
        std::println("{}{}{}\n", job.texts[size_t(index[r]) % job.texts.size()], a.chat ? "\n\n" : "", text);
    }

  bool out_failed = false;
  if (out) {
    std::string lines;
    for (size_t r = 0; r < ids.size(); ++r) {
      std::string toks;
      for (int t : out_tokens[ids[r]]) toks += std::format("{}{}", toks.empty() ? "" : ",", t);
      lines += std::format("{{\"request\": {}, \"prompt_tokens\": {}, \"tokens\": [{}]}}\n", index[r],
                           job.prompts[size_t(index[r]) % job.prompts.size()].size(), toks);
    }
    out_failed = std::fwrite(lines.data(), 1, lines.size(), out) != lines.size();
    out_failed |= std::fclose(out) != 0;  // a full disk may only show up here
  }

  int total = 0, served = 0, truncated = 0;
  std::vector<double> ttft, per_token;  // per request: seconds to the first token, then per token
  pllm::GenerateStats first;
  std::string notes;  // what went wrong, printed after the summary
  int rc = 0;
  for (size_t r = 0; r < ids.size(); ++r) {
    auto st = engine.take_stats(ids[r]);
    if (st.bad_token) {
      rc = 1;
      notes += std::format("pllm: request {} rejected: the tokenizer gave ids outside the model's vocabulary of {} "
                           "(are they from the same model?)\n", index[r], model->config().vocab);
      continue;
    }
    if (st.rejected) {
      rc = 1;
      notes += std::format("pllm: request {} rejected: its prompt has {} tokens and the KV pool holds {} (raise --ctx)\n",
                              index[r], st.prompt_tokens, engine.cache().capacity_tokens());
      continue;
    }
    if (st.generated == 0) continue;  // interrupted before its first token
    truncated += st.truncated;
    if (r == 0) first = st;
    ++served;
    total += st.generated;
    ttft.push_back(late[r] + st.prefill_s);
    if (st.generated > 1) per_token.push_back(st.decode_s / (st.generated - 1));
  }
  if (truncated)
    notes += std::format("pllm: {} of {} answers were cut short: prompt + answer filled the KV pool's {} tokens (raise --ctx)\n",
                         truncated, served, engine.cache().capacity_tokens());
  if (out_failed) notes += std::format("pllm: writing {} failed\n", a.out_path), rc = 1;
  if (g_interrupted) notes += "pllm: interrupted, results are incomplete\n", rc = 130;  // 128 + SIGINT, like a shell
  if (served == 0) return std::print(stderr, "{}", notes), rc;
  const auto& k = engine.counters();
  const std::string reuse = a.prefix_cache ? std::format(" | prefix cache: {} tokens reused, hit rate {:.0f}%",
                                                         k.cached_tokens, 100 * k.hit_rate()) : "";
  if (job.requests == 1)
    std::println(stderr,
                 "[pllm] load {:.2f} s | prompt {} tok, prefill {:.3f} s ({:.1f} tok/s) | "
                 "generated {} tok, decode {:.1f} tok/s | {} weights | {}",
                 load_s, first.prompt_tokens, first.prefill_s, first.prefill_tok_s(), first.generated,
                 first.decode_tok_s(), a.weights_name(), backend_desc);
  if (!a.hw.empty() || (a.bw > 0 && a.tflops > 0)) {  // decode as a % of the hardware limit
    const auto hw = resolve_hw(a.hw, a.bw, a.tflops);  // main() already rejected unknown names
    if (job.requests != 1 || first.generated < 2)
      std::println(stderr, "[pllm] --hw: % of the hardware limit is reported for single-request runs (see `pllm roofline` for batches)");
    else {
      // Average context over the decode steps: the prompt plus, on average, half of the generated tokens.
      pllm::perf::Workload w{.batch = 1, .context = first.prompt_tokens + first.generated / 2};
      w.weights = model->weight_format();
      w.lm_head = model->lm_head_format();
      w.kv = *a.kv;
      auto b = pllm::perf::decode_bound(model->config(), w, *hw);
      std::println(stderr, "[pllm] hardware limit on {}: {:.1f} tok/s ({:.2f} GB/token) -> decode at {:.0f}% of it",
                   hw->name, b.tok_s, b.bytes / 1e9, 100 * first.decode_tok_s() / b.tok_s);
    }
  }
  // Every run ends with the engine summary. bench/cpu_bench.sh reads only the first line of single-request runs.
  std::println(stderr,
                 "[pllm] load {:.2f} s | {} requests | generated {} tok in {:.2f} s = {:.1f} tok/s | "
                 "mean TTFT {:.3f} s | {} steps, max {} seqs/step, {} preemptions{} | {}",
                 load_s, served, total, wall, total / wall, pllm::eval::Result::mean(ttft), k.steps, k.max_seqs_per_step, k.preemptions,
                 reuse, backend_desc);
  if (served > 1 && !per_token.empty()) {
    using R = pllm::eval::Result;
    std::println(stderr, "[pllm] half / 95% of the requests: first token within {:.3f} / {:.3f} s, then {:.1f} / {:.1f} ms per token or less",
                 R::quantile(ttft, 0.5), R::quantile(ttft, 0.95), 1e3 * R::quantile(per_token, 0.5), 1e3 * R::quantile(per_token, 0.95));
  }
  std::print(stderr, "{}", notes);
  return rc;
}

// Prompts from --prompt or --prompts FILE (one per non-empty line).
std::vector<std::string> read_prompts(const Args& a) {
  if (a.prompts_file.empty()) return {a.prompt};
  std::ifstream in(a.prompts_file);
  std::vector<std::string> out;
  for (std::string line; std::getline(in, line);) {
    if (line.ends_with('\r')) line.pop_back();  // Windows line ending
    if (!line.empty()) out.push_back(line);
  }
  return out;
}

// --hw NAME with optional --bw/--tflops overrides (or both overrides and no name).
pllm::Result<pllm::perf::Hardware> resolve_hw(const std::string& name, double bw, double tflops) {
  pllm::perf::Hardware hw{.name = "custom", .bw_gbs = bw, .tflops = tflops, .source = "--bw/--tflops"};
  if (!name.empty()) {
    auto preset = pllm::perf::hardware(name);
    if (!preset) return preset;
    hw = *preset;
    if (bw > 0) hw.bw_gbs = bw, hw.source += std::format(" (bandwidth overridden: {} GB/s)", bw);
    if (tflops > 0) hw.tflops = tflops, hw.source += std::format(" (peak overridden: {} TFLOP/s)", tflops);
  }
  if (hw.bw_gbs <= 0 || hw.tflops <= 0) return pllm::fail("need --hw NAME, or both --bw and --tflops");
  return hw;
}

// `pllm roofline`: the hardware limit for a model x hardware x workload. No weights are loaded.
int roofline_main(int argc, char** argv) {
  ModelOptions m;
  std::string hw_name;
  double bw = 0, tflops = 0;
  pllm::perf::Workload w;
  for (int i = 2; i < argc; ++i) {
    std::string_view k = argv[i];
    if (i + 1 >= argc) return bad_option(k, nullptr), 2;
    const char* v = argv[++i];
    bool ok = true;
    if (parse_model_option(k, v, m, /*kv_fp8=*/true)) continue;
    else if (k == "--hw") hw_name = v;
    else if (k == "--bw") ok = number(v, bw);
    else if (k == "--tflops") ok = number(v, tflops);
    else if (k == "--batch") ok = number(v, w.batch) && w.batch >= 1;
    else if (k == "--context") ok = number(v, w.context) && w.context >= 0;
    else if (k == "--prefill") ok = number(v, w.prefill) && w.prefill >= 0;
    else ok = false;
    if (!ok) return bad_option(k, v), 2;
  }
  w.weights = m.weights, w.lm_head = m.lm_head, w.kv = m.kv.value_or(pllm::KvFormat::kFp32);
  auto cfg = pllm::load_config(m.model + "/config.json");
  auto hw = resolve_hw(hw_name, bw, tflops);
  if (!cfg || !hw) {
    std::println(stderr, "pllm: {}", !cfg ? cfg.error() : hw.error());
    return 2;
  }
  const double P = pllm::perf::matrix_params(*cfg);
  const std::string_view kv_name = pllm::kv_format_name(w.kv);
  std::println("model    {}: {:.1f}M matrix weights, {} -> {:.3f} GB read per forward pass; KV cache {}", m.model,
               P / 1e6, m.weights_name(), pllm::perf::weight_bytes(*cfg, w) / 1e9, kv_name);
  std::println("hardware {}: {:g} GB/s, {:g} TFLOP/s  [{}]", hw->name, hw->bw_gbs, hw->tflops, hw->source);
  std::println("\ndecode, context {} tokens (one token per sequence per step):", w.context);
  std::println("  {:>6} {:>12} {:>12} {:>14} {:>16}  {}", "batch", "GB/step", "GFLOP/step", "step time", "tok/s (total)", "bound by");
  for (int b : {1, 2, 4, 8, 16, 32, 64, 128, 256}) {
    auto x = w;
    x.batch = b;
    auto d = pllm::perf::decode_bound(*cfg, x, *hw);
    std::println("  {:>6} {:>12.3f} {:>12.1f} {:>11.3f} ms {:>16.0f}  {}", b, d.bytes / 1e9, d.flops / 1e9,
                 1e3 * std::max(d.t_mem_s, d.t_compute_s), d.tok_s, d.compute_bound ? "compute" : "memory");
  }
  const double cross = pllm::perf::crossover_batch(*cfg, w, *hw);
  if (cross >= 1e9)
    std::println("  compute never binds at this context: each extra sequence adds more KV-cache bytes than FLOPs.");
  else
    std::println("  compute starts to bind above batch ~{:.0f}.", cross);
  if (w.prefill > 0) {
    auto p = pllm::perf::prefill_bound(*cfg, w, *hw);
    std::println("\nprefill of {} tokens: {:.1f} GFLOP, {:.2f} GB -> {:.2f} ms at best = {:.0f} tok/s ({}-bound)",
                 w.prefill, p.flops / 1e9, p.bytes / 1e9, 1e3 * std::max(p.t_mem_s, p.t_compute_s), p.tok_s,
                 p.compute_bound ? "compute" : "memory");
  }
  return 0;
}

// `pllm ppl`: perplexity on a token file and, for a quantized model, KL divergence from bf16.
template <class B>
int ppl_run(B& be, const ModelOptions& m, const std::string& awq, const std::vector<int>& tokens, int ctx, int windows,
            bool with_ref) {
  using Model = pllm::Qwen3<B>;
  auto model = Model::load(m.model, be, {.weights = m.weights, .lm_head = m.lm_head, .awq = awq});
  // bf16 weights, fp32 K/V: loaded when the test model differs from it in either. --ref 0 skips it when both don't fit.
  std::optional<Model> ref;
  if (with_ref && model && (m.weights != pllm::WeightFormat::kBf16 || m.lm_head.value_or(m.weights) != pllm::WeightFormat::kBf16 ||
                *m.kv != pllm::KvFormat::kFp32)) {
    auto r = Model::load(m.model, be);
    if (!r) return std::println(stderr, "pllm: {}", r.error()), 1;
    ref.emplace(std::move(*r));
  }
  if (!model) return std::println(stderr, "pllm: {}", model.error()), 1;
  const int vocab = model->config().vocab;  // ids index the embedding and the logits: reject a wrong file here
  if (auto bad = std::ranges::find_if(tokens, [&](int t) { return t < 0 || t >= vocab; }); bad != tokens.end())
    return std::println(stderr, "pllm ppl: token id {} at position {} is outside the vocabulary (0..{})", *bad,
                        bad - tokens.begin(), vocab - 1), 2;
  windows = std::min(windows, int(tokens.size() / size_t(ctx)));
  const auto t0 = clock_type::now();
  auto r = pllm::eval::evaluate(*model, ref ? &*ref : nullptr, tokens, ctx, windows, *m.kv);
  const double secs = std::chrono::duration<double>(clock_type::now() - t0).count();
  using R = pllm::eval::Result;
  auto ppl = [](const std::vector<double>& nll) { return std::exp(R::mean(nll)); };
  std::println("[pllm] ppl: {} windows x {} tokens, {} scored positions (second half of each window), {:.1f} s", windows,
               ctx, r.nll.size(), secs);
  const std::string name = m.weights_name() + (awq.empty() ? "" : " + AWQ") +
                           (*m.kv == pllm::KvFormat::kFp32 ? "" : " + bf16 KV");
  std::println("  {}  PPL {:.4f} ± {:.4f}", name, ppl(r.nll), ppl(r.nll) * R::stderr_of(r.nll));
  if (ref) {
    std::vector<double> diff(r.nll.size());  // paired: same positions, so the noise of the text cancels
    for (size_t i = 0; i < diff.size(); ++i) diff[i] = r.nll[i] - r.nll_ref[i];
    std::println("  bf16  PPL {:.4f} ± {:.4f}   (reference)", ppl(r.nll_ref), ppl(r.nll_ref) * R::stderr_of(r.nll_ref));
    std::println("  ΔPPL {:+.4f} ({:+.2f}%), mean ΔNLL {:+.5f} ± {:.5f}", ppl(r.nll) - ppl(r.nll_ref),
                 100 * (ppl(r.nll) / ppl(r.nll_ref) - 1), R::mean(diff), R::stderr_of(diff));
    std::println("  KL(bf16 || {}) mean {:.6f} ± {:.6f}, median {:.6f}, p99 {:.5f}, max {:.4f}", name,
                 R::mean(r.kl), R::stderr_of(r.kl), R::quantile(r.kl, 0.5), R::quantile(r.kl, 0.99),
                 R::quantile(r.kl, 1.0));
    std::println("  same top token as bf16: {:.2f}%", 100.0 * r.same_top / double(std::max<size_t>(1, r.kl.size())));
  }
  return 0;
}

int ppl_main(int argc, char** argv) {
  ModelOptions m;
  std::string tokens_path, awq, backend = "cpu";
  int ctx = 512, windows = 32, threads = 0, with_ref = 1;
  for (int i = 2; i < argc; ++i) {
    std::string_view k = argv[i];
    if (i + 1 >= argc) return bad_option(k, nullptr), 2;
    const char* v = argv[++i];
    bool ok = true;
    if (parse_model_option(k, v, m)) continue;
    else if (k == "--ref") ok = number(v, with_ref) && (with_ref == 0 || with_ref == 1);
    else if (k == "--tokens") tokens_path = v;
    else if (k == "--ctx") ok = number(v, ctx);
    else if (k == "--windows") ok = number(v, windows);
    else if (k == "--threads") ok = number(v, threads) && threads >= 0;
    else if (k == "--backend") backend = v;
    else if (k == "--awq") awq = v;
    else ok = false;
    if (!ok) return bad_option(k, v), 2;
  }
  if (!m.kv) m.kv = default_kv(backend);
  constexpr int kChunk = pllm::eval::kEvalChunk;
  if (tokens_path.empty() || ctx <= 0 || ctx % (2 * kChunk) != 0 || windows <= 0) {
    std::println(stderr, "pllm ppl: need --tokens FILE, and --ctx a multiple of {}", 2 * kChunk);
    return 2;
  }
  auto bytes = pllm::read_file(tokens_path);  // raw little-endian int32 ids (scripts/hf_ppl.py writes them)
  if (!bytes) return std::println(stderr, "pllm: {}", bytes.error()), 1;
  std::vector<int> tokens(bytes->size() / sizeof(int32_t));
  std::memcpy(tokens.data(), bytes->data(), tokens.size() * sizeof(int32_t));
  if (tokens.size() < size_t(ctx)) return std::println(stderr, "pllm ppl: fewer tokens than one window"), 2;
  if (backend == "cpu") {
    pllm::ThreadPool pool(threads > 0 ? threads : pllm::ThreadPool::default_threads());
    pllm::CpuBackend be(pool);
    return ppl_run(be, m, awq, tokens, ctx, windows, with_ref != 0);
  }
#if PLLM_CUDA
  if (backend == "cuda") {
    pllm::CudaBackend be;
    return ppl_run(be, m, awq, tokens, ctx, windows, with_ref != 0);
  }
#endif
  std::println(stderr, "pllm: backend '{}' not available in this build", backend);
  return 2;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc >= 2 && std::string_view(argv[1]) == "roofline") return roofline_main(argc, argv);
  if (argc >= 2 && std::string_view(argv[1]) == "ppl") return ppl_main(argc, argv);
  if (argc < 2 || std::string_view(argv[1]) != "run") return usage(), 2;
  Args a;
  if (!parse(argc, argv, a)) return 2;
  if (!PLLM_TRACE && !a.trace_path.empty()) {
    std::println(stderr, "--trace needs the traced build: cmake --preset cpu-traced && cmake --build --preset cpu-traced");
    return 2;
  }
  if (!a.kv) a.kv = default_kv(a.backend);
  if (a.backend != "cpu" && (a.backend != "cuda" || !PLLM_CUDA)) {
    std::println(stderr, "pllm: backend '{}' not available in this build (cuda needs the cuda preset)", a.backend);
    return 2;
  }
  if (!a.hw.empty())
    if (auto hw = resolve_hw(a.hw, a.bw, a.tflops); !hw) return std::println(stderr, "pllm: {}", hw.error()), 2;
  auto tok = pllm::Tokenizer::load(a.model + "/tokenizer.json");
  if (!tok) {
    std::println(stderr, "pllm: {}", tok.error());
    return 1;
  }

  Job job;
  job.texts = read_prompts(a);
  if (job.texts.empty()) {
    std::println(stderr, "pllm: no prompts in {} (empty or unreadable)", a.prompts_file);
    return 2;
  }
  job.requests = a.requests > 0 ? a.requests : int(job.texts.size());
  if (a.only >= job.requests) {
    std::println(stderr, "pllm: --only {} but the job has {} requests", a.only, job.requests);
    return 2;
  }
  std::string system;  // the shared prefix: identical leading tokens in every request's prompt
  if (!a.system_file.empty()) {
    auto text = pllm::read_file(a.system_file);
    if (!text) {
      std::println(stderr, "pllm: {}", text.error());
      return 2;
    }
    while (!text->empty() && (text->back() == '\n' || text->back() == '\r')) text->pop_back();
    system = "<|im_start|>system\n" + *text + "<|im_end|>\n";
    a.chat = true;
  }
  for (const auto& p : job.texts)  // Qwen3 chat template with thinking disabled (tokenizer_config.json, enable_thinking=false)
    job.prompts.push_back(tok->encode(
        a.chat ? system + "<|im_start|>user\n" + p + "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n" : p));
  job.opt.max_tokens = a.max_tokens;
  job.opt.sampling = {a.temperature, a.top_p, a.seed};
  for (const char* s : {"<|im_end|>", "<|endoftext|>"})
    if (int id = tok->token_id(s); id >= 0 && !a.ignore_eos) job.opt.stop_ids.push_back(id);
  std::signal(SIGINT, [](int) {
    g_interrupted = true;
    std::signal(SIGINT, SIG_DFL);  // a second Ctrl-C kills the process
  });

#if PLLM_TRACE
  // The sink runs on the tracer's drain thread; the writer is fed only from there.
  pllm::trace::ChromeJsonWriter writer;
  const bool tracing = !a.trace_path.empty();
  if (tracing && !writer.open(a.trace_path)) return std::println(stderr, "pllm: can't write {}", a.trace_path), 2;
  if (tracing)
    for (const auto& lane : pllm::trace_lanes()) writer.write(lane);
  Tracer tracer([&](const pllm::trace::Event& e) {
    if (!tracing) return;
    if (auto json = pllm::to_chrome_json(e); !json.empty()) writer.write(json);
  });
#else
  Tracer tracer;
#endif

  int rc;
#if PLLM_CUDA
  if (a.backend == "cuda") {
    pllm::CudaBackend be;
    rc = run_model(be, a, *tok, job, tracer, "backend cuda");
  } else
#endif
  {
    pllm::ThreadPool pool(a.threads > 0 ? a.threads : pllm::ThreadPool::default_threads());
    pllm::CpuBackend be(pool);
    rc = run_model(be, a, *tok, job, tracer, std::format("backend cpu, threads {}", pool.threads()));
  }
#if PLLM_TRACE
  tracer.flush_and_stop();
  if (tracing && !writer.close()) {
    std::println(stderr, "pllm: writing {} failed, the trace is incomplete", a.trace_path);
    if (rc == 0) rc = 1;
  } else if (tracing) {
    std::println(stderr, "[pllm] trace -> {} (dropped events: {}). Open it in https://ui.perfetto.dev", a.trace_path,
                 tracer.dropped());
  }
#endif
  return rc;
}
