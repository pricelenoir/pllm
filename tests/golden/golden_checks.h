// Golden checks shared by every backend: pllm's Qwen3 vs Hugging Face fp32 activations (scripts/dump_golden.py).
// test_qwen3_golden.cpp runs them on CpuBackend, test_cuda_golden.cpp on CudaBackend, with the same data.
#pragma once
#include <bit>
#include <algorithm>
#include <cstdint>
#include <map>
#include <memory>
#include <numeric>
#include <random>

#include "kernels/cpu/kernels.h"
#include "model/qwen3.h"
#include "runtime/engine.h"
#include "runtime/receipt.h"
#include "test_util.h"
#include "trace/tracer.h"

namespace pllm::golden {

// The CPU and Metal compute in fp32 like the reference. CUDA rounds every bf16 matmul's activations to bf16 (8 bits of precision).
template <class B> constexpr double kTolHidden = std::string_view(B::kName) != "cuda" ? 1e-4 : 2.5e-2;  // normalized max error, every hidden state
template <class B> constexpr double kTolLogits = std::string_view(B::kName) != "cuda" ? 1e-3 : 0.25;  // absolute, logits

// Observer that records every probe as a dense [rows, cols] host copy, appending across forward calls (a long
// prompt runs as several chunks). The probed pointer is backend memory, so it is copied out with
// backend.to_host() (a memcpy on the CPU, a device-to-host copy on CUDA).
struct CaptureObserver {
  std::map<std::pair<Probe, int>, std::vector<float>> data;
  template <class Fn>
  void op(Op, int, Fn&& fn) { fn(); }
  template <class B>
  void probe(B& be, Probe p, int layer, const float* x, int rows, int cols, int stride) {
    std::vector<float> raw(size_t(rows - 1) * size_t(stride) + size_t(cols));
    be.to_host(raw.data(), x, raw.size());
    auto& v = data[{p, layer}];
    const size_t at = v.size();
    v.resize(at + size_t(rows) * size_t(cols));
    for (int r = 0; r < rows; ++r) std::copy_n(raw.data() + size_t(r) * size_t(stride), cols, v.data() + at + size_t(r) * size_t(cols));
  }
};

inline SafeTensors open_golden(const std::string& name) {
  auto st = SafeTensors::open(test::golden_path(name + ".safetensors"));
  EXPECT_TRUE(st) << st.error();
  return std::move(*st);
}

template <class B>
void check_layer0(Qwen3<B>& model) {
  auto g = open_golden("basic");
  auto tokens = test::golden_i32(g, "tokens");
  auto cache = model.make_cache(256);
  Sequence seq;
  CaptureObserver obs;
  model.forward(tokens.data(), int(tokens.size()), seq, cache, nullptr, obs);
  const std::pair<Probe, const char*> checks[] = {
      {Probe::kAttnNorm, "l0.attn_norm"}, {Probe::kQ, "l0.q"}, {Probe::kK, "l0.k"}, {Probe::kV, "l0.v"},
      {Probe::kQNormed, "l0.q_normed"}, {Probe::kKNormed, "l0.k_normed"}, {Probe::kQRope, "l0.q_rope"},
      {Probe::kKRope, "l0.k_rope"}, {Probe::kAttnContext, "l0.attn_context"}, {Probe::kAttnOut, "l0.attn_out"},
      {Probe::kFfnNorm, "l0.ffn_norm"}, {Probe::kMlpOut, "l0.mlp_out"},
  };
  for (auto [probe, name] : checks) {
    auto ref = test::golden_f32(g, name);
    const auto& ours = obs.data[{probe, 0}];
    ASSERT_EQ(ours.size(), ref.size()) << name;
    auto e = test::compare(ours.data(), ref.data(), ref.size());
    std::printf("  [%s] %-16s max_abs %.3g  ref_max %.3g  normalized %.3g\n", B::kName, name, e.max_abs, e.ref_max, e.normalized());
    EXPECT_LE(e.normalized(), kTolHidden<B>) << name;
  }
}

template <class B>
void check_hidden_and_logits(Qwen3<B>& model, const char* case_name) {
  auto g = open_golden(case_name);
  auto tokens = test::golden_i32(g, "tokens");
  const int T = int(tokens.size()), H = model.config().hidden, L = model.config().layers;
  auto cache = model.make_cache(256);
  Sequence seq;
  CaptureObserver obs;
  std::vector<float> logits(size_t(model.config().vocab));
  model.forward(tokens.data(), T, seq, cache, logits.data(), obs);

  auto hidden = test::golden_f32(g, "hidden");  // [L+1, T, H]
  ASSERT_EQ(hidden.size(), size_t(L + 1) * size_t(T) * size_t(H));
  double worst = 0;
  for (int i = 0; i <= L; ++i) {
    const auto& ours = i == 0 ? obs.data[{Probe::kEmbed, -1}] : obs.data[{Probe::kLayerOut, i - 1}];
    auto e = test::compare(ours.data(), hidden.data() + size_t(i) * size_t(T * H), size_t(T * H));
    worst = std::max(worst, e.normalized());
    if (i % 7 == 0 || i == L || i == 3)
      std::printf("  [%s] hidden[%2d] max_abs %.3g  ref_max %8.1f  normalized %.3g\n", B::kName, i, e.max_abs, e.ref_max, e.normalized());
    EXPECT_LE(e.normalized(), kTolHidden<B>) << "hidden state " << i;
  }
  auto fn = test::golden_f32(g, "final_norm");
  auto efn = test::compare(obs.data[{Probe::kFinalNorm, -1}].data(), fn.data(), fn.size());
  auto ref_logits = test::golden_f32(g, "logits_last");
  auto el = test::compare(logits.data(), ref_logits.data(), ref_logits.size());
  std::printf("  [%s] worst hidden normalized %.3g | final_norm normalized %.3g | logits max_abs %.3g (ref_max %.1f)\n",
              B::kName, worst, efn.normalized(), el.max_abs, el.ref_max);
  EXPECT_LE(efn.normalized(), kTolHidden<B>);
  EXPECT_LE(el.max_abs, kTolLogits<B>);
  EXPECT_EQ(cpu::argmax(logits.data(), int(logits.size())), cpu::argmax(ref_logits.data(), int(ref_logits.size())));
}

// The KV cache path must agree with the batched path: feeding the prompt one token at a time
// (n=1 forwards, like decode) gives the same final logits as one batched prefill. The two sequences share
// one paged pool, and 16-token pages mean the incremental run crosses page boundaries.
template <class B>
void check_incremental_matches_batched(Qwen3<B>& model, const char* case_name) {
  auto g = open_golden(case_name);
  auto tokens = test::golden_i32(g, "tokens");
  const int T = int(tokens.size()), V = model.config().vocab;
  NullObserver obs;
  std::vector<float> batched(static_cast<size_t>(V)), incr(static_cast<size_t>(V));
  auto cache = model.make_cache(512);
  Sequence s1, s2;
  model.forward(tokens.data(), T, s1, cache, batched.data(), obs);
  for (int t = 0; t < T; ++t) model.forward(&tokens[size_t(t)], 1, s2, cache, t == T - 1 ? incr.data() : nullptr, obs);
  EXPECT_EQ(s2.len, T);
  auto e = test::compare(incr.data(), batched.data(), size_t(V));
  std::printf("  [%s] incremental vs batched logits: max_abs %.3g\n", B::kName, e.max_abs);
  EXPECT_LE(e.normalized(), kTolHidden<B>);
}

// Chunk::all_logits: one chunk's logits for every position must equal feeding the tokens one at a time (each with
// want_logits). Returns the worst normalized difference over all rows, which should be 0.
template <class B>
double check_all_logits_match_incremental(Qwen3<B>& model, const char* case_name) {
  auto g = open_golden(case_name);
  auto tokens = test::golden_i32(g, "tokens");
  const int T = std::min<int>(int(tokens.size()), Qwen3<B>::kMaxChunk), V = model.config().vocab;
  NullObserver obs;
  std::vector<float> all(size_t(T) * size_t(V)), one(static_cast<size_t>(V));
  auto cache = model.make_cache(512);
  Sequence s1, s2;
  cache.reserve(s1, T);
  Chunk c{&s1, tokens.data(), T, false, true};
  model.forward(&c, 1, cache, all.data(), obs);
  double worst = 0;
  for (int t = 0; t < T; ++t) {
    model.forward(&tokens[size_t(t)], 1, s2, cache, one.data(), obs);
    worst = std::max(worst, test::compare(all.data() + size_t(t) * size_t(V), one.data(), size_t(V)).normalized());
  }
  std::printf("  [%s] all_logits (%d rows) vs one token at a time: worst normalized %.3g\n", B::kName, T, worst);
  return worst;
}

// Greedy tokens must be HF's. They may part only at a near-tie, where the top two logits are closer than the logit tolerance:
// given HF's tokens up to there, the model's logit for HF's next token is that close to the top. Later tokens then differ too.
template <class B>
void expect_greedy(Qwen3<B>& model, std::vector<int> prompt, const std::vector<int>& got, const std::vector<int>& expected) {
  ASSERT_EQ(got.size(), expected.size());
  const size_t match = size_t(std::ranges::mismatch(got, expected).in1 - got.begin());
  if (match == got.size()) return;
  prompt.insert(prompt.end(), expected.begin(), expected.begin() + std::ptrdiff_t(match));
  std::vector<float> logits(size_t(model.config().vocab));
  auto cache = model.make_cache(int(prompt.size()));
  Sequence seq;
  NullObserver obs;
  model.forward(prompt.data(), int(prompt.size()), seq, cache, logits.data(), obs);
  EXPECT_LE(std::ranges::max(logits) - logits[size_t(expected[match])], kTolLogits<B>)
      << "token " << match << " is " << got[match] << ", HF has " << expected[match];
}

// Greedy generation through the full engine against HF generate().
template <class B>
void check_greedy(Qwen3<B>& model, const char* case_name) {
  auto g = open_golden(case_name);
  auto prompt = test::golden_i32(g, "tokens");
  auto expected = test::golden_i32(g, "greedy");
  trace::NullTracer tracer;
  Engine<B, trace::NullTracer> engine(model, tracer, {.kv_tokens = 512});
  GenerateOptions opt;
  opt.max_tokens = int(expected.size());
  opt.stop_ids = {151643, 151645};
  std::vector<int> got;
  auto st = engine.generate(prompt, opt, [&](int id) { got.push_back(id); return true; });
  expect_greedy(model, prompt, got, expected);
  int match = 0;
  while (match < int(std::min(got.size(), expected.size())) && got[size_t(match)] == expected[size_t(match)]) ++match;
  std::printf("  [%s] %s: %d/%zu greedy tokens match | prefill %.1f tok/s, decode %.1f tok/s\n", B::kName, case_name,
              match, expected.size(), st.prefill_tok_s(), st.decode_tok_s());
}

// ---- Batching ----

// Two sequences in one forward call give the same logits as each sequence alone, to the last bit.
template <class B>
void check_batched_logits_match_single(Qwen3<B>& model) {
  auto ta = test::golden_i32(open_golden("basic"), "tokens"), tb = test::golden_i32(open_golden("chat"), "tokens");
  const size_t V = size_t(model.config().vocab);
  NullObserver obs;
  auto cache = model.make_cache(512);
  Sequence a1, b1, a2, b2;
  std::vector<float> la(V), lb(V), both(2 * V);
  model.forward(ta.data(), int(ta.size()), a1, cache, la.data(), obs);
  model.forward(tb.data(), int(tb.size()), b1, cache, lb.data(), obs);
  ASSERT_TRUE(cache.reserve(a2, int(ta.size())) && cache.reserve(b2, int(tb.size())));
  const Chunk chunks[] = {{&a2, ta.data(), int(ta.size()), true}, {&b2, tb.data(), int(tb.size()), true}};
  model.forward(chunks, 2, cache, both.data(), obs);
  auto ea = test::compare(both.data(), la.data(), V), eb = test::compare(both.data() + V, lb.data(), V);
  std::printf("  [%s] batched vs single logits: max_abs %.3g / %.3g\n", B::kName, ea.max_abs, eb.max_abs);
  EXPECT_EQ(ea.max_abs, 0.0);
  EXPECT_EQ(eb.max_abs, 0.0);
}

// Submits `copies` x {basic, chat} to one engine (the second half `stagger` steps after the first), runs it to
// completion, and checks that all requests of a case get the same tokens, and those against HF's. Returns the counters so the
// caller can assert the scenario happened (batching, mixed steps, preemption).
template <class B>
EngineCounters check_concurrent_greedy(Qwen3<B>& model, EngineOptions eo, int copies, int stagger) {
  const char* cases[] = {"basic", "chat"};
  std::vector<int> prompt[2], expected[2];
  for (int c = 0; c < 2; ++c) {
    auto g = open_golden(cases[c]);
    prompt[c] = test::golden_i32(g, "tokens");
    expected[c] = test::golden_i32(g, "greedy");
  }
  trace::NullTracer tracer;
  Engine<B, trace::NullTracer> engine(model, tracer, eo);
  std::map<int, int> which;  // request id -> case
  std::map<int, std::vector<int>> got;
  auto on_token = [&](int id, int tok) { got[id].push_back(tok); return true; };
  auto submit_half = [&](int half) {
    for (int i = 0; i < copies; ++i) {
      int c = (i + half) % 2;
      GenerateOptions opt;
      opt.max_tokens = int(expected[c].size());
      opt.stop_ids = {151643, 151645};
      which[engine.submit(prompt[c], opt)] = c;
    }
  };
  submit_half(0);
  for (int s = 0; s < stagger; ++s) engine.step(on_token);
  submit_half(1);
  engine.run(on_token);
  EXPECT_EQ(int(which.size()), 2 * copies);
  const std::vector<int>* first[2] = {};
  for (auto [id, c] : which) {
    if (!first[c]) expect_greedy(model, prompt[c], *(first[c] = &got[id]), expected[c]);
    EXPECT_EQ(got[id], *first[c]) << "request " << id << " (" << cases[c] << ")";
  }
  EXPECT_EQ(engine.cache().free_pages(), engine.cache().num_pages);  // every page returned
  const auto& k = engine.counters();
  std::printf("  [%s] %d requests, kv %d tokens, max_running %d: %d steps (%d mixed), max %d seqs/step, %d preemptions\n",
              B::kName, 2 * copies, eo.kv_tokens, eo.max_running, k.steps, k.mixed_steps, k.max_seqs_per_step, k.preemptions);
  return k;
}

// ---- Prefix cache ----

inline int common_prefix(const std::vector<int>& a, const std::vector<int>& b) {
  int n = 0;
  while (n < int(std::min(a.size(), b.size())) && a[size_t(n)] == b[size_t(n)]) ++n;
  return n;
}

// sys_b computed from scratch vs. sys_b whose first pages are sys_a's (the shared system prompt): same logits.
// On the CPU this is bit-exact: K/V rows don't depend on what else was in the batch or how the prompt was chunked.
// To exercise that, the fresh run uses a different chunking (40 + 45) from the shared one (64 + 21).
template <class B>
void check_prefix_shared_logits(Qwen3<B>& model) {
  auto a = test::golden_i32(open_golden("sys_a"), "tokens");
  auto gb = open_golden("sys_b");
  auto b = test::golden_i32(gb, "tokens");
  const int P = 16, shared_pages = common_prefix(a, b) / P, T = int(b.size());
  ASSERT_GE(shared_pages, 2);
  const size_t V = size_t(model.config().vocab);
  NullObserver obs;
  auto cache = model.make_cache(1024);
  Sequence sa, fresh, shared;
  model.forward(a.data(), 64, sa, cache, nullptr, obs);
  model.forward(a.data() + 64, int(a.size()) - 64, sa, cache, nullptr, obs);
  std::vector<float> lf(V), ls(V);
  model.forward(b.data(), 40, fresh, cache, nullptr, obs);
  model.forward(b.data() + 40, T - 40, fresh, cache, lf.data(), obs);
  shared.pages.assign(sa.pages.begin(), sa.pages.begin() + shared_pages);  // map sys_a's pages, compute the rest
  shared.len = shared_pages * P;
  model.forward(b.data() + shared.len, T - shared.len, shared, cache, ls.data(), obs);
  auto e = test::compare(ls.data(), lf.data(), V);
  auto ref = test::golden_f32(gb, "logits_last");
  auto eh = test::compare(ls.data(), ref.data(), V);
  std::printf("  [%s] %d shared pages: shared vs fresh logits max_abs %.3g | vs HF max_abs %.3g\n", B::kName,
              shared_pages, e.max_abs, eh.max_abs);
  EXPECT_EQ(e.max_abs, 0.0);
  EXPECT_LE(eh.max_abs, kTolLogits<B>);
}

struct PrefixRun {
  EngineCounters counters;
  std::vector<GenerateStats> stats;  // per case, in submission order
};

// Runs golden `cases` through one engine and checks every output: against HF's greedy tokens on the CPU, and on the GPU
// against the same request in an engine of its own without a prefix cache (its rounding can turn a near-tie in HF's logits).
// Request i is submitted after i * stagger steps, or (stagger < 0) after the previous request finished.
template <class B>
PrefixRun check_prefix_greedy(Qwen3<B>& model, EngineOptions eo, const std::vector<const char*>& cases, int stagger) {
  std::vector<std::vector<int>> prompt, expected;
  trace::NullTracer tracer;
  for (const char* c : cases) {
    auto g = open_golden(c);
    prompt.push_back(test::golden_i32(g, "tokens"));
    expected.push_back(test::golden_i32(g, "greedy"));
    if constexpr (!B::kHostMemory) {
      GenerateOptions opt;
      opt.max_tokens = int(expected.back().size());
      opt.stop_ids = {151643, 151645};
      expected.back().clear();
      Engine<B, trace::NullTracer> alone(model, tracer, {.kv_tokens = 512, .prefix_cache = false});
      alone.generate(prompt.back(), opt, [&](int id) { expected.back().push_back(id); return true; });
    }
  }
  Engine<B, trace::NullTracer> engine(model, tracer, eo);
  std::vector<int> ids;
  std::map<int, std::vector<int>> got;
  auto on_token = [&](int id, int tok) { got[id].push_back(tok); return true; };
  for (size_t i = 0; i < cases.size(); ++i) {
    if (stagger < 0) engine.run(on_token);
    else if (i > 0) for (int s = 0; s < stagger; ++s) engine.step(on_token);
    GenerateOptions opt;
    opt.max_tokens = int(expected[i].size());
    opt.stop_ids = {151643, 151645};
    ids.push_back(engine.submit(prompt[i], opt));
  }
  engine.run(on_token);
  PrefixRun out{engine.counters(), {}};
  for (size_t i = 0; i < cases.size(); ++i) {
    EXPECT_EQ(got[ids[i]], expected[i]) << "request " << ids[i] << " (" << cases[i] << ")";
    out.stats.push_back(engine.take_stats(ids[i]));
  }
  EXPECT_EQ(engine.cache().free_pages(), engine.cache().num_pages);  // nothing in use (idle cached pages count)
  const auto& k = out.counters;
  std::printf("  [%s] prefix cache %s, stagger %d: cached %ld / prefilled %ld tokens (hit rate %.0f%%), %d preemptions\n",
              B::kName, eo.prefix_cache ? "on" : "off", stagger, k.cached_tokens, k.prefill_tokens,
              100 * k.hit_rate(), k.preemptions);
  return out;
}

// ---- Low precision ----

struct QuantError {
  double hidden_worst, logits_max_abs;
  bool same_argmax;
  int greedy_match, greedy_len;  // free-running: tokens before the first divergence (one near-tie ends it)
  int forced_agree;              // teacher-forced: positions where the model's top token = HF's, given HF's prefix
};

// A quantized model is not exact: report how far it is from HF fp32 (every hidden state, last-token logits) and
// how many greedy tokens agree before the first divergence. The caller asserts bounds.
template <class B>
QuantError measure_quant_error(Qwen3<B>& model, const char* case_name) {
  auto g = open_golden(case_name);
  auto tokens = test::golden_i32(g, "tokens");
  auto expected = test::golden_i32(g, "greedy");
  const int T = int(tokens.size()), H = model.config().hidden, L = model.config().layers;
  auto cache = model.make_cache(256);
  Sequence seq;
  CaptureObserver obs;
  std::vector<float> logits(size_t(model.config().vocab));
  model.forward(tokens.data(), T, seq, cache, logits.data(), obs);
  auto hidden = test::golden_f32(g, "hidden");
  QuantError e{};
  for (int i = 1; i <= L; ++i) {
    auto c = test::compare(obs.data[{Probe::kLayerOut, i - 1}].data(), hidden.data() + size_t(i) * size_t(T * H), size_t(T * H));
    e.hidden_worst = std::max(e.hidden_worst, c.normalized());
  }
  auto ref = test::golden_f32(g, "logits_last");
  e.logits_max_abs = test::compare(logits.data(), ref.data(), ref.size()).max_abs;
  e.same_argmax = cpu::argmax(logits.data(), int(logits.size())) == cpu::argmax(ref.data(), int(ref.size()));
  trace::NullTracer tracer;
  Engine<B, trace::NullTracer> engine(model, tracer, {.kv_tokens = 512});
  GenerateOptions opt;
  opt.max_tokens = int(expected.size());
  opt.stop_ids = {151643, 151645};
  std::vector<int> got;
  engine.generate(tokens, opt, [&](int id) { got.push_back(id); return true; });
  while (e.greedy_match < int(std::min(got.size(), expected.size())) && got[size_t(e.greedy_match)] == expected[size_t(e.greedy_match)])
    ++e.greedy_match;
  e.greedy_len = int(expected.size());
  // Teacher forcing: after the prompt (whose next token was checked above), feed HF's tokens one at a time and
  // compare our top choice for the following position.
  e.forced_agree = e.same_argmax;
  for (size_t i = 0; i + 1 < expected.size(); ++i) {
    model.forward(&expected[i], 1, seq, cache, logits.data(), obs);
    e.forced_agree += cpu::argmax(logits.data(), int(logits.size())) == expected[i + 1];
  }
  std::printf("  [%s] %s %s: worst hidden normalized %.3g | logits max_abs %.3g | teacher-forced top-1 %d/%d | "
              "free-running greedy %d/%d before diverging\n",
              B::kName, format_name(model.weight_format()).data(), case_name, e.hidden_worst, e.logits_max_abs,
              e.forced_agree, e.greedy_len, e.greedy_match, e.greedy_len);
  return e;
}

// ---- Determinism ----

// The target's logits when it runs alone: the prompt's last-token row, then one row per greedy decode step
// ([steps + 1, vocab]). The prompt goes in chunks of 64 (85 tokens -> 64 + 21), each decode token in its own call.
template <class B>
std::vector<float> solo_logits(Qwen3<B>& model, const std::vector<int>& prompt, int steps, KvFormat kv = KvFormat::kFp32) {
  const size_t V = size_t(model.config().vocab);
  NullObserver obs;
  auto cache = model.make_cache(int(prompt.size()) + steps + 16, 16, kv);
  Sequence seq;
  std::vector<float> out(size_t(steps + 1) * V);
  model.forward(prompt.data(), int(prompt.size()), seq, cache, out.data(), obs);
  for (int s = 1; s <= steps; ++s) {
    int tok = cpu::argmax(out.data() + size_t(s - 1) * V, int(V));
    model.forward(&tok, 1, seq, cache, out.data() + size_t(s) * V, obs);
  }
  return out;
}

struct LoadedRun {
  std::vector<float> logits;  // the target's rows, laid out as solo_logits() does
  int forwards = 0, max_batch = 0, target_prompt_chunks = 0;
};

// The same target, sharing every forward pass with `others` sequences (random prompts of 5-60 tokens, greedy
// decoding, retired at 100 tokens, or later so that they outlast a long target prompt). A seeded random scheduler varies the load: each step it shuffles the batch order,
// skips a random quarter of the sequences, and cuts prompts into random chunks of 1-24 tokens, inside the engine's
// 64-token budget. The KV pool is shared, so pages interleave between sequences.
template <class B>
LoadedRun loaded_logits(Qwen3<B>& model, const std::vector<int>& prompt, int steps, uint64_t seed, int others = 15,
                        KvFormat kv = KvFormat::kFp32) {
  const int kRetire = 100 + int(prompt.size()) / 8;
  const int V = model.config().vocab;
  std::mt19937_64 rng(seed);
  auto uni = [&](int lo, int hi) { return std::uniform_int_distribution<int>(lo, hi)(rng); };
  struct Stream {
    std::vector<int> tokens;  // prompt, then generated; tokens[seq.len..] still to be fed
    Sequence seq;
    bool done = false;
  };
  std::vector<Stream> st(size_t(others + 1));
  st[0].tokens = prompt;
  for (size_t i = 1; i < st.size(); ++i)
    for (int j = uni(5, 60); j > 0; --j) st[i].tokens.push_back(uni(0, 151642));  // ordinary (non-special) ids
  auto cache = model.make_cache(int(st.size()) * (kRetire + 32) + int(prompt.size()), 16, kv);
  std::vector<float> logits(size_t(Qwen3<B>::kMaxChunk) * size_t(V));
  std::vector<int> order(st.size());
  std::vector<Chunk> chunks;
  std::vector<size_t> owner;
  NullObserver obs;
  LoadedRun run;
  while (run.logits.size() < size_t(steps + 1) * size_t(V)) {
    std::iota(order.begin(), order.end(), 0);
    std::shuffle(order.begin(), order.end(), rng);
    chunks.clear();
    owner.clear();
    int budget = Qwen3<B>::kMaxChunk;
    for (int i : order) {
      Stream& s = st[size_t(i)];
      const int pending = int(s.tokens.size()) - s.seq.len;
      if (s.done || budget == 0 || uni(0, 3) == 0) continue;
      const int n = std::min({pending, budget, uni(1, 24)});
      if (!cache.reserve(s.seq, s.seq.len + n)) {
        ADD_FAILURE() << "KV pool too small";
        return run;
      }
      run.target_prompt_chunks += i == 0 && s.seq.len < int(prompt.size());
      chunks.push_back({&s.seq, s.tokens.data() + s.seq.len, n, s.seq.len + n == int(s.tokens.size())});
      owner.push_back(size_t(i));
      budget -= n;
    }
    if (chunks.empty()) continue;
    model.forward(chunks.data(), int(chunks.size()), cache, logits.data(), obs);
    ++run.forwards;
    run.max_batch = std::max(run.max_batch, int(chunks.size()));
    int row = 0;
    for (size_t c = 0; c < chunks.size(); ++c) {
      if (!chunks[c].want_logits) continue;
      const float* l = logits.data() + size_t(row++) * size_t(V);
      Stream& s = st[owner[c]];
      s.tokens.push_back(cpu::argmax(l, V));
      if (owner[c] == 0) {
        run.logits.insert(run.logits.end(), l, l + V);
      } else if (int(s.tokens.size()) >= kRetire) {
        cache.release(s.seq);
        s.done = true;
      }
    }
  }
  return run;
}

// The target's 17 logit rows under two random loads must equal its solo rows bit for bit (`==` on
// every float). `prompt_len` > 0 pads the prompt with random ids to that length. The printed fingerprint hashes the solo
// logits' bits: equal fingerprints on two machines mean bit-identical logits there. Expected on every backend: the CUDA kernels also fix their summation order independently of the batch.
template <class B>
void check_deterministic_under_load(Qwen3<B>& model, KvFormat kv = KvFormat::kFp32, int prompt_len = 0) {
  auto prompt = test::golden_i32(open_golden("sys_b"), "tokens");
  std::mt19937_64 rng(11);
  while (int(prompt.size()) < prompt_len) prompt.push_back(int(rng() % 151643));  // ordinary (non-special) ids
  const int steps = 16;
  const size_t V = size_t(model.config().vocab);
  const auto solo = solo_logits(model, prompt, steps, kv);
  uint64_t h = 0xcbf29ce484222325ULL;  // FNV-1a over 32-bit words
  for (float f : solo) h = (h ^ std::bit_cast<uint32_t>(f)) * 0x100000001b3ULL;
  std::printf("  [%s] %s, %zu-token prompt, solo logits fingerprint %016llx\n", B::kName,
              format_name(model.weight_format()).data(), prompt.size(), static_cast<unsigned long long>(h));
  for (uint64_t seed : {1u, 2u}) {
    const auto run = loaded_logits(model, prompt, steps, seed, 15, kv);
    ASSERT_EQ(run.logits.size(), solo.size());
    int differ = 0;
    double worst = 0;
    for (int s = 0; s <= steps; ++s) {
      const auto e = test::compare(run.logits.data() + size_t(s) * V, solo.data() + size_t(s) * V, V);
      differ += e.max_abs != 0;
      worst = std::max(worst, e.max_abs);
    }
    std::printf("  [%s] %s, scheduler seed %d: %d forwards, up to %d seqs each, prompt in %d chunks -> %d/%d rows "
                "differ from solo (max_abs %.3g)\n",
                B::kName, format_name(model.weight_format()).data(), int(seed), run.forwards, run.max_batch,
                run.target_prompt_chunks, differ, steps + 1, worst);
    EXPECT_EQ(differ, 0) << "seed " << seed;
  }
}

// End to end with sampling: 16 sampled requests (distinct seeds) produce the same tokens alone as when they all share
// one engine with staggered arrivals and a KV pool small enough to force preemption.
template <class B>
void check_sampled_outputs_ignore_load(Qwen3<B>& model) {
  std::vector<std::vector<int>> prompts;
  for (const char* c : {"basic", "chat", "sys_a", "sys_b"}) prompts.push_back(test::golden_i32(open_golden(c), "tokens"));
  std::mt19937_64 rng(7);
  while (prompts.size() < 16) {
    std::vector<int> p(size_t(std::uniform_int_distribution<int>(5, 40)(rng)));
    for (int& t : p) t = std::uniform_int_distribution<int>(0, 151642)(rng);
    prompts.push_back(std::move(p));
  }
  auto options = [](size_t i) {
    GenerateOptions o;
    o.max_tokens = 24;
    o.sampling = {.temperature = 1.0f, .top_p = 0.95f, .seed = 1000 + i};
    return o;
  };
  trace::NullTracer tracer;
  std::vector<std::vector<int>> solo(prompts.size());
  for (size_t i = 0; i < prompts.size(); ++i) {
    Engine<B, trace::NullTracer> engine(model, tracer, {.kv_tokens = 256});
    engine.generate(prompts[i], options(i), [&](int t) { solo[i].push_back(t); return true; });
  }
  Engine<B, trace::NullTracer> engine(model, tracer, {.kv_tokens = 480});
  std::map<int, size_t> which;
  std::map<int, std::vector<int>> got;
  auto on_token = [&](int id, int t) { got[id].push_back(t); return true; };
  for (size_t i = 0; i < prompts.size(); ++i) {
    if (i == prompts.size() / 2)
      for (int s = 0; s < 3; ++s) engine.step(on_token);
    which[engine.submit(prompts[i], options(i))] = i;
  }
  engine.run(on_token);
  int same = 0;
  for (auto [id, i] : which) {
    EXPECT_EQ(got[id], solo[i]) << "request " << i;
    same += got[id] == solo[i];
  }
  const auto& k = engine.counters();
  std::printf("  [%s] 16 sampled requests: %d/16 identical to their solo runs | together: %d steps (%d mixed), up to "
              "%d seqs/step, %d preemptions\n",
              B::kName, same, k.steps, k.mixed_steps, k.max_seqs_per_step, k.preemptions);
  EXPECT_GE(k.preemptions, 1);
  EXPECT_GE(k.max_seqs_per_step, 8);
}

// Speculative decoding changes no token: every prompt with and without guesses, greedy and sampled, one at a time and all
// together in a pool that is too small (so requests with guesses are preempted too). The short prompts are repeated, so that
// guesses are made, some right and some wrong.
template <class B>
void check_speculation_changes_nothing(Qwen3<B>& model, KvFormat kv = KvFormat::kFp32) {
  std::vector<std::vector<int>> prompts;
  for (const char* c : {"basic", "chat", "sys_a", "sys_b"}) {
    const auto p = test::golden_i32(open_golden(c), "tokens");
    auto& prompt = prompts.emplace_back(p);
    if (p.size() < 48) prompt.insert(prompt.end(), p.begin(), p.end());
  }
  for (const float temperature : {0.0f, 0.7f}) {
    auto options = [&](size_t i) {
      return GenerateOptions{.max_tokens = 40, .sampling = {.temperature = temperature, .top_p = 0.95f, .seed = 50 + i}, .stop_ids = {}};
    };
    trace::NullTracer tracer;
    std::vector<std::vector<int>> plain(prompts.size());
    EngineCounters alone, together;
    for (size_t i = 0; i < prompts.size(); ++i) {
      std::vector<int> guessed;
      Engine<B, trace::NullTracer> off(model, tracer, {.kv_tokens = 256, .kv = kv});
      off.generate(prompts[i], options(i), [&](int t) { plain[i].push_back(t); return true; });
      Engine<B, trace::NullTracer> on(model, tracer, {.kv_tokens = 256, .kv = kv, .draft = 8});
      on.generate(prompts[i], options(i), [&](int t) { guessed.push_back(t); return true; });
      EXPECT_EQ(guessed, plain[i]) << "prompt " << i << ", temperature " << temperature;
      alone.drafted += on.counters().drafted, alone.accepted += on.counters().accepted;
    }
    Engine<B, trace::NullTracer> engine(model, tracer, {.kv_tokens = 160, .kv = kv, .draft = 8});
    std::map<int, size_t> which;
    std::map<int, std::vector<int>> got;
    for (size_t i = 0; i < prompts.size(); ++i) which[engine.submit(prompts[i], options(i))] = i;
    engine.run([&](int id, int t) { got[id].push_back(t); return true; });
    for (auto [id, i] : which) EXPECT_EQ(got[id], plain[i]) << "prompt " << i << " in a batch, temperature " << temperature;
    together = engine.counters();
    std::printf("  [%s] temperature %.1f: %ld of %ld guesses right alone, %ld of %ld together (%d preemptions)\n", B::kName, temperature,
                alone.accepted, alone.drafted, together.accepted, together.drafted, together.preemptions);
    EXPECT_GT(alone.accepted, 0);
    EXPECT_GT(alone.drafted, alone.accepted);
    EXPECT_GT(together.accepted, 0);
    EXPECT_GE(together.preemptions, 1);
  }
}

// Greedy and sampled answers made together by `maker`, with guesses and a KV pool that is too small, verify on `checker`. A receipt with
// one thing changed doesn't, and the difference is found where it is.
template <class A, class B>
void check_receipts(Qwen3<A>& maker, Qwen3<B>& checker, KvFormat kv = KvFormat::kFp32) {
  trace::NullTracer tracer;
  Engine<A, trace::NullTracer> engine(maker, tracer, {.kv_tokens = 240, .kv = kv, .draft = 4});
  std::map<int, Receipt> made;
  for (const char* c : {"basic", "chat", "sys_a", "sys_b"})
    for (const float temperature : {0.0f, 0.8f}) {
      Receipt r{.model = "", .backend = A::kName, .awq = "", .weights = maker.weight_format(), .lm_head = maker.lm_head_format(), .kv = kv,
                .sampling = {.temperature = temperature, .top_p = 0.9f, .seed = 5}, .prompt = test::golden_i32(open_golden(c), "tokens"),
                .tokens = {}, .digests = {}};
      const int id = engine.submit(r.prompt, {.max_tokens = 40, .sampling = r.sampling, .stop_ids = {}, .digests = true});
      made.emplace(id, std::move(r));
    }
  engine.run([&](int id, int token) { made.at(id).tokens.push_back(token); return true; });
  EXPECT_GE(engine.counters().preemptions, 1);
  EXPECT_GT(engine.counters().accepted, 0);
  for (auto& [id, r] : made) {
    r.digests = engine.take_stats(id).digests;
    const auto read = Receipt::parse(r.to_json());
    ASSERT_TRUE(read) << read.error();
    const Verdict v = verify(checker, *read);
    EXPECT_TRUE(v.identical) << "made on " << A::kName << ", checked on " << B::kName << ": request " << id << " differs at token " << v.same;
    EXPECT_EQ(v.same, 40);
  }

  const Receipt& good = made.begin()->second;  // greedy
  auto first_difference = [&](auto change) {
    Receipt r = good;
    change(r);
    const Verdict v = verify(checker, r);
    EXPECT_FALSE(v.identical);
    return v;
  };
  const Verdict token = first_difference([](Receipt& r) { r.tokens[17] ^= 1; });
  EXPECT_EQ(token.same, 17);
  EXPECT_EQ(token.token, good.tokens[17]);
  const Verdict logits = first_difference([](Receipt& r) { r.digests[23] ^= 1; });
  EXPECT_EQ(logits.same, 23);
  EXPECT_EQ(logits.token, good.tokens[23]);
  EXPECT_EQ(first_difference([](Receipt& r) { r.prompt[0] ^= 1; }).same, 0);
}

}  // namespace pllm::golden
