// Engine tests against HF golden outputs: the tokenizer reproduces the golden prompt ids, and continuous batching
// changes nothing about what each request generates. Single-request greedy generation is checked in
// test_qwen3_golden.cpp; the checks themselves live in golden_checks.h (shared with CUDA).
#include "golden/golden_checks.h"
#include "golden/cpu_model.h"
#include "runtime/tokenizer.h"

namespace pllm {
namespace {

Qwen3<CpuBackend>& model() { return test::cpu_model(); }

TEST(EngineGolden, BatchedLogitsMatchSingle) {
  PLLM_REQUIRE_MODEL();
  golden::check_batched_logits_match_single(model());
}

// Both prompts at once: every step after the first carries both sequences.
TEST(EngineGolden, TwoRequestsTogether) {
  PLLM_REQUIRE_MODEL();
  auto k = golden::check_concurrent_greedy(model(), {.kv_tokens = 512}, 1, 0);
  EXPECT_EQ(k.max_seqs_per_step, 2);
  EXPECT_EQ(k.preemptions, 0);
}

// The second prompt arrives while the first is decoding: its prefill shares steps with the first's decode.
TEST(EngineGolden, StaggeredArrivalMixesPrefillAndDecode) {
  PLLM_REQUIRE_MODEL();
  auto k = golden::check_concurrent_greedy(model(), {.kv_tokens = 512}, 1, 5);
  EXPECT_GE(k.mixed_steps, 1);
}

// 8 requests, at most 3 running: the rest queue and are admitted as others finish.
TEST(EngineGolden, QueueingBeyondMaxRunning) {
  PLLM_REQUIRE_MODEL();
  auto k = golden::check_concurrent_greedy(model(), {.kv_tokens = 1024, .max_running = 3}, 4, 3);
  EXPECT_EQ(k.max_seqs_per_step, 3);
}

// A 5-page (80-token) pool can't hold both requests to the end (they need 3 + 4 pages), so the newer one is
// preempted and recomputed later, and still generates exactly HF's tokens.
TEST(EngineGolden, PreemptionByRecomputeKeepsOutputs) {
  PLLM_REQUIRE_MODEL();
  auto k = golden::check_concurrent_greedy(model(), {.kv_tokens = 80}, 1, 0);
  EXPECT_GE(k.preemptions, 1);
}

// ---- Prefix cache ----

TEST(EngineGolden, PrefixSharedLogitsAreBitIdentical) {
  PLLM_REQUIRE_MODEL();
  golden::check_prefix_shared_logits(model());
}

// sys_b arrives after sys_a finished: its system prompt comes from sys_a's cached pages.
TEST(EngineGolden, PrefixCacheSequentialHit) {
  PLLM_REQUIRE_MODEL();
  auto r = golden::check_prefix_greedy(model(), {.kv_tokens = 1024}, {"sys_a", "sys_b"}, -1);
  const int shared = golden::common_prefix(test::golden_i32(golden::open_golden("sys_a"), "tokens"),
                                           test::golden_i32(golden::open_golden("sys_b"), "tokens"));
  EXPECT_EQ(r.stats[0].cached_tokens, 0);
  EXPECT_EQ(r.stats[1].cached_tokens, shared / 16 * 16);
}

// Submitted together: sys_a's first chunk (64 tokens) fills step 0's budget, so sys_b and the repeat of sys_a are
// admitted in step 1, after sys_a's first 4 pages were committed, and both reuse them. (sys_a's 5th page only
// becomes full during step 1, too late for the repeat; a repeat arriving later gets 5 pages: next test.)
TEST(EngineGolden, PrefixCacheConcurrent) {
  PLLM_REQUIRE_MODEL();
  auto r = golden::check_prefix_greedy(model(), {.kv_tokens = 1024}, {"sys_a", "sys_b", "sys_a"}, 0);
  EXPECT_EQ(r.stats[0].cached_tokens, 0);
  EXPECT_EQ(r.stats[1].cached_tokens, 64);
  EXPECT_EQ(r.stats[2].cached_tokens, 64);
}

// The repeat arrives 3 steps later, while the others decode: it reuses all but the page holding its last token
// ((85 - 1) / 16 = 5 pages), and its short prefill shares steps with their decodes.
TEST(EngineGolden, PrefixCacheStaggeredRepeat) {
  PLLM_REQUIRE_MODEL();
  auto r = golden::check_prefix_greedy(model(), {.kv_tokens = 1024}, {"sys_a", "sys_b", "sys_a"}, 3);
  EXPECT_EQ(r.stats[2].cached_tokens, 80);
  EXPECT_GE(r.counters.mixed_steps, 1);
}

// Off: no reuse, same tokens (both runs reproduce HF exactly, so they agree with each other).
TEST(EngineGolden, PrefixCacheOffMatchesOn) {
  PLLM_REQUIRE_MODEL();
  auto r = golden::check_prefix_greedy(model(), {.kv_tokens = 1024, .prefix_cache = false},
                                       {"sys_a", "sys_b", "sys_a"}, 0);
  EXPECT_EQ(r.counters.cached_tokens, 0);
}

// A 10-page pool can't hold three ~117-token requests: preemptions happen, and a re-admitted request finds pages
// (its own, or the shared system prompt) still cached instead of recomputing everything.
TEST(EngineGolden, PreemptionReusesCachedPages) {
  PLLM_REQUIRE_MODEL();
  auto r = golden::check_prefix_greedy(model(), {.kv_tokens = 160}, {"sys_a", "sys_b", "sys_a"}, 0);
  EXPECT_GE(r.counters.preemptions, 1);
  EXPECT_GT(r.counters.cached_tokens, 144);  // more than the two first-admission hits (64 + 80)
}

// The profile's events agree with what the engine did: steps are properly nested and their token
// counts are plausible, every request that begins ends, ops happen inside steps, tokens per request match
// on_token, preemptions are reported, and the KV counter ends at 0 used. Runs under KV pressure with prefix reuse.
TEST(EngineGolden, TraceEventsAreConsistent) {
  PLLM_REQUIRE_MODEL();
  std::vector<trace::Event> events;  // written on the drain thread, read after flush_and_stop()
  trace::RingTracer tracer([&](const trace::Event& e) { events.push_back(e); });
  std::map<int, std::vector<int>> got;
  int steps = 0;
  {
    Engine<CpuBackend, trace::RingTracer> engine(model(), tracer, {.kv_tokens = 160});  // forces preemptions
    auto a = golden::open_golden("sys_a"), b = golden::open_golden("sys_b");
    GenerateOptions opt;
    opt.max_tokens = 32;
    engine.submit(test::golden_i32(a, "tokens"), opt);
    engine.submit(test::golden_i32(b, "tokens"), opt);
    engine.submit(test::golden_i32(a, "tokens"), opt);
    engine.run([&](int id, int tok) { got[id].push_back(tok); return true; });
    EXPECT_GE(engine.counters().preemptions, 1);
    steps = engine.counters().steps;
  }
  tracer.flush_and_stop();
  ASSERT_EQ(tracer.dropped(), 0u);

  std::map<int, std::vector<int>> traced;  // request -> token ids
  std::map<int, int> open;                 // request -> begin events minus end events
  bool in_step = false;
  int begins = 0, preempts = 0, ops_outside = 0;
  uint32_t last_kv_used = 1;
  for (const auto& e : events) {
    switch (e.kind) {
      case kStepBegin: {
        auto p = e.as<StepPayload>();
        EXPECT_FALSE(in_step);
        EXPECT_EQ(int(p.step), begins++);
        EXPECT_GE(p.n_tokens, p.n_seqs);
        EXPECT_LE(p.n_tokens, uint32_t(Qwen3<CpuBackend>::kMaxChunk));
        in_step = true;
        break;
      }
      case kStepEnd: EXPECT_TRUE(in_step); in_step = false; break;
      case kOpTiming: ops_outside += !in_step; break;
      case kRequestBegin: ++open[int(e.as<RequestPayload>().id)]; break;
      case kRequestEnd: --open[int(e.as<RequestPayload>().id)]; break;
      case kToken: {
        auto t = e.as<TokenPayload>();
        traced[int(t.request)].push_back(t.token);
        break;
      }
      case kPreempt: ++preempts; break;
      case kKvUsage: last_kv_used = e.as<KvPayload>().used; break;
    }
  }
  EXPECT_EQ(begins, steps);
  EXPECT_EQ(ops_outside, 0);
  EXPECT_GE(preempts, 1);
  for (auto [id, n] : open) EXPECT_EQ(n, 0) << "request " << id << " begins/ends unbalanced";
  EXPECT_EQ(last_kv_used, 0u);
  EXPECT_EQ(traced, got);
}

// max_tokens <= 0 asks for nothing: no token, no step.
TEST(EngineGolden, MaxTokensZeroGeneratesNothing) {
  PLLM_REQUIRE_MODEL();
  trace::NullTracer tracer;
  Engine<CpuBackend, trace::NullTracer> engine(model(), tracer, {.kv_tokens = 256});
  GenerateOptions opt;
  opt.max_tokens = 0;
  int calls = 0;
  const auto st = engine.generate(test::golden_i32(golden::open_golden("basic"), "tokens"), opt, [&](int) { return ++calls, true; });
  EXPECT_EQ(calls, 0);
  EXPECT_EQ(st.generated, 0);
  EXPECT_EQ(engine.counters().steps, 0);
}

// A prompt longer than the whole KV pool is rejected, an answer that fills the pool is cut short, and both say so.
TEST(EngineGolden, PoolLimitIsReported) {
  PLLM_REQUIRE_MODEL();
  trace::NullTracer tracer;
  Engine<CpuBackend, trace::NullTracer> engine(model(), tracer, {.kv_tokens = 32});
  GenerateOptions opt;
  opt.max_tokens = 2;
  const int big = engine.submit(std::vector<int>(33, 1), opt), fits = engine.submit({1, 2, 3}, opt);
  opt.max_tokens = 100;
  const int fills = engine.submit({1, 2, 3}, opt);
  engine.run([](int, int) { return true; });
  const auto rejected = engine.take_stats(big), ran = engine.take_stats(fits), cut = engine.take_stats(fills);
  EXPECT_TRUE(rejected.rejected);
  EXPECT_EQ(rejected.generated, 0);
  EXPECT_FALSE(ran.rejected);
  EXPECT_FALSE(ran.truncated);
  EXPECT_EQ(ran.generated, 2);
  EXPECT_TRUE(cut.truncated);
  EXPECT_EQ(cut.generated, 30);  // 3 + 29 tokens fill the 32 rows; the 30th is sampled from the last one
}

// Ids index the embedding table, so one from another model's tokenizer must be refused, not read out of bounds.
TEST(EngineGolden, TokenOutsideVocabularyIsRejected) {
  PLLM_REQUIRE_MODEL();
  trace::NullTracer tracer;
  Engine<CpuBackend, trace::NullTracer> engine(model(), tracer, {.kv_tokens = 32});
  GenerateOptions opt;
  opt.max_tokens = 1;
  const int vocab = model().config().vocab;
  for (int bad : {-1, vocab}) {
    const auto st = engine.generate({1, bad}, opt, [](int) { return true; });
    EXPECT_TRUE(st.rejected && st.bad_token) << bad;
    EXPECT_EQ(st.generated, 0);
  }
  EXPECT_EQ(engine.generate({1, vocab - 1}, opt, [](int) { return true; }).generated, 1);
}

TEST(EngineGolden, TokenizerMatchesGoldenPrompt) {
  PLLM_REQUIRE_MODEL();
  auto tok = Tokenizer::load(test::model_dir() + "/tokenizer.json");
  ASSERT_TRUE(tok) << tok.error();
  auto g = SafeTensors::open(test::golden_path("basic.safetensors"));
  ASSERT_TRUE(g) << g.error();
  EXPECT_EQ(tok->encode("The capital of France is Paris. The capital of Japan is"), test::golden_i32(*g, "tokens"));
}

}  // namespace
}  // namespace pllm
