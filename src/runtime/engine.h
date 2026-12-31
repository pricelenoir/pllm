// The serving loop: continuous batching over a paged KV cache with a prefix cache.
// Each step() is one forward pass that carries one token for every decoding request plus chunks of prompts that
// fill the rest of a budget (kMaxChunk: 64 tokens on the CPU, 256 on a GPU), so the weights (the cost of a step) are read
// once for the whole batch.
// Speculative decoding (EngineOptions::draft): a step may also carry guesses for a request's next tokens and keep the right ones.
// A token's logits don't depend on what shares its forward pass, so the output is the same, bit for bit, with it on or off.
// Traced builds emit a handful of events per step, which make up the profile you open in Perfetto.
#pragma once
#include <algorithm>
#include <cassert>
#include <chrono>
#include <cstdint>
#include <deque>
#include <memory>
#include <unordered_map>
#include <vector>

#include "model/qwen3.h"
#include "runtime/draft.h"
#include "runtime/sampler.h"
#include "runtime/trace_events.h"

namespace pllm {

struct GenerateOptions {
  int max_tokens = 128;
  SamplerOptions sampling;
  std::vector<int> stop_ids;  // e.g. <|im_end|>, <|endoftext|>
  bool digests = false;       // also return GenerateStats::digests
};

struct GenerateStats {
  int prompt_tokens = 0, generated = 0;
  bool rejected = false;  // the prompt is longer than the whole KV pool, or has a bad token: nothing ran
  bool bad_token = false;  // rejected because a prompt token id is outside the model's vocabulary
  bool truncated = false;  // stopped early because prompt + answer filled the whole KV pool
  int cached_tokens = 0;  // prompt tokens served from the prefix cache at first admission (not prefilled)
  std::vector<uint64_t> digests;  // per generated token: the digest of the logits it was picked from (core/digest.h)
  double prefill_s = 0, decode_s = 0;  // submit -> first token (time to first token), first -> last token
  double prefill_tok_s() const { return prefill_s > 0 ? prompt_tokens / prefill_s : 0; }
  // The first generated token comes from the prefill logits, so there are generated-1 decode steps.
  double decode_tok_s() const { return decode_s > 0 ? (generated - 1) / decode_s : 0; }
};

struct EngineOptions {
  int kv_tokens = 8192;  // KV pool capacity in tokens, over all requests
  int max_running = 16;  // requests in flight at once
  int page_size = 16;
  bool prefix_cache = true;  // reuse KV pages of prefixes seen before
  KvFormat kv = KvFormat::kFp32;  // how K/V are stored
  int draft = 0;  // speculative decoding: most guessed tokens per request and step (0 = off)
};

struct EngineCounters {
  int steps = 0, mixed_steps = 0, preemptions = 0, max_seqs_per_step = 0;
  // Every admission (incl. re-admission after preemption): tokens taken from the prefix cache vs. tokens prefilled.
  long cached_tokens = 0, prefill_tokens = 0;
  long drafted = 0, accepted = 0;  // guessed tokens that were run, and those that were right
  double hit_rate() const { return cached_tokens + prefill_tokens ? double(cached_tokens) / double(cached_tokens + prefill_tokens) : 0; }
};

template <class Backend, class Tracer>
class Engine {
 public:
  using Model = Qwen3<Backend>;
  using clock = std::chrono::steady_clock;

  Engine(Model& model, Tracer& tracer, EngineOptions opt = {})
      : model_(model), tracer_(tracer), opt_(opt), cache_(model.make_cache(opt.kv_tokens, opt.page_size, opt.kv)),
        logits_(size_t(Model::kMaxChunk) * size_t(model.config().vocab)), top_(size_t(Model::kMaxChunk)), digest_(size_t(Model::kMaxChunk)) {}

  // Queues a request and returns its id. Nothing runs until step()/run().
  int submit(std::vector<int> prompt, const GenerateOptions& opt) {
    auto r = std::make_unique<Request>(Request{++next_id_, std::move(prompt), 0, opt, Sampler(opt.sampling), {}, 0,
                                               -1, {}, {}, clock::now(), {}, false, false});
    r->prompt_len = int(r->tokens.size());
    const int id = r->id;
    if (r->tokens.empty() || opt.max_tokens <= 0) stats_[id] = {.prompt_tokens = r->prompt_len};  // nothing to do
    else if (r->prompt_len > cache_.capacity_tokens()) stats_[id] = {.prompt_tokens = r->prompt_len, .rejected = true};
    else if (std::ranges::any_of(r->tokens, [V = model_.config().vocab](int t) { return t < 0 || t >= V; }))
      stats_[id] = {.prompt_tokens = r->prompt_len, .rejected = true, .bad_token = true};  // ids index the embedding
    else waiting_.push_back(std::move(r));
    return id;
  }

  // One engine step = one forward pass. on_token(request_id, token) is called for every sampled token
  // (including a final stop token); returning false cancels that request. Returns false when idle.
  template <class OnToken>
  bool step(OnToken&& on_token);

  template <class OnToken>
  void run(OnToken&& on_token) { while (step(on_token)) {} }

  // Single-request convenience (tests): on_token(token) -> bool.
  template <class OnToken>
  GenerateStats generate(const std::vector<int>& prompt, const GenerateOptions& opt, OnToken&& on_token) {
    const int id = submit(prompt, opt);
    run([&](int rid, int tok) { return rid != id || on_token(tok); });
    return take_stats(id);
  }

  bool finished(int id) const { return stats_.contains(id); }  // until its stats are taken
  // Stats of a finished request (then forgotten).
  GenerateStats take_stats(int id) {
    GenerateStats s = std::move(stats_[id]);
    stats_.erase(id);
    return s;
  }
  const EngineCounters& counters() const { return counters_; }
  const KvCache<Backend>& cache() const { return cache_; }

 private:
  struct Request {
    int id;
    std::vector<int> tokens;  // prompt, then generated tokens; tokens[seq.len..] are not in the cache yet
    int prompt_len;
    GenerateOptions opt;
    Sampler sampler;
    Sequence seq;
    int generated;
    int cached;  // tokens matched from the prefix cache at first admission (-1 = not admitted yet)
    std::vector<int> guess;  // this step's pending token and the guesses after it; empty: no guesses
    std::vector<uint64_t> digests;
    clock::time_point t_submit, t_first;
    bool started, done;  // started: admitted at least once (kRequestBegin emitted)
  };

  int pending(const Request& r) const { return int(r.tokens.size()) - r.seq.len; }
  bool decoding(size_t c) const { return owners_[c]->generated > 0 && (chunks_[c].n == 1 || chunks_[c].all_logits); }

  // Schedules up to `budget` of r's pending tokens, preempting the newest running requests if the KV pool is
  // full. Returns false if r itself had to be preempted. A decoding request also gets up to `max_guesses` guesses.
  bool schedule(Request* r, int& budget, int max_guesses);
  int preempt(Request* victim);  // returns the tokens of its chunk that were scheduled this step (0 if none)
  void finish(Request* r, bool truncated);

  Model& model_;
  Tracer& tracer_;
  EngineOptions opt_;
  KvCache<Backend> cache_;
  std::vector<float> logits_;                      // host [kMaxChunk, vocab]
  std::vector<int> top_;                           // host [kMaxChunk]: most likely token of each logits row
  std::vector<uint64_t> digest_;                   // host [kMaxChunk]: digest of each logits row
  std::deque<std::unique_ptr<Request>> waiting_;   // FCFS; preempted requests go back to the front
  std::vector<std::unique_ptr<Request>> running_;  // in submit order: oldest first, newest = preemption victim
  std::vector<Chunk> chunks_;                      // this step's batch ...
  std::vector<Request*> owners_;                   // ... and which request each chunk belongs to
  std::unordered_map<int, GenerateStats> stats_;   // finished requests
  EngineCounters counters_;
  int next_id_ = 0;
};

// ------------------------------------------------------------------------------------------------
template <class B, class T>
template <class OnToken>
bool Engine<B, T>::step(OnToken&& on_token) {
  if (running_.empty() && waiting_.empty()) return false;
  chunks_.clear();
  owners_.clear();
  int budget = Model::kMaxChunk;

  // 1. Running requests, oldest first: decoders (1 pending token) before prompts still prefilling, so a long
  //    prompt never delays anyone's next token by more than one step.
  //    Guesses take what the decoders leave, up to half a step, so that prompts still move.
  int decoders = int(std::ranges::count_if(running_, [&](const auto& r) { return pending(*r) == 1; }));
  int guesses = opt_.draft > 0 ? Model::kMaxChunk / 2 : 0;
  for (int pass = 0; pass < 2; ++pass)
    for (size_t i = 0; i < running_.size() && budget > 0; ++i) {
      Request* r = running_[i].get();
      if ((pending(*r) == 1) != (pass == 0)) continue;
      if (pass == 0) --decoders;
      if (schedule(r, budget, pass == 0 ? std::min({opt_.draft, guesses, budget - 1 - decoders}) : 0) && !r->guess.empty())
        guesses -= int(r->guess.size()) - 1;
    }

  // 2. Admit waiting requests FCFS while there is budget, a free slot, and pages for their first chunk.
  while (budget > 0 && !waiting_.empty() && int(running_.size()) < opt_.max_running) {
    Request* r = waiting_.front().get();
    // Map the longest cached prefix, then pages for the first chunk. If those don't fit, undo the match and stop
    // admitting: admission never preempts.
    if (opt_.prefix_cache) cache_.match(r->seq, r->tokens.data(), int(r->tokens.size()));
    const int n = std::min(pending(*r), budget);
    if (!cache_.can_reserve(r->seq, r->seq.len + n)) {
      cache_.release(r->seq);
      break;
    }
    counters_.cached_tokens += r->seq.len;  // just admitted: all of its cache came from the prefix cache
    if (r->cached < 0) r->cached = r->seq.len;
    cache_.reserve(r->seq, r->seq.len + n);
    running_.push_back(std::move(waiting_.front()));
    waiting_.pop_front();
    if constexpr (T::kEnabled)
      if (!r->started) tracer_.emit(kRequestBegin, RequestPayload{uint32_t(r->id), uint32_t(r->prompt_len)});
    r->started = true;
    chunks_.push_back({&r->seq, r->tokens.data() + r->seq.len, n, r->seq.len + n == int(r->tokens.size())});
    owners_.push_back(r);
    budget -= n;
  }

  // push_back keeps running_ in submit order: victims go newest first, and push_front puts each one ahead of the
  // newer requests preempted before it, so they come back in submit order. "Newest = back()" depends on this.
  assert(std::ranges::is_sorted(running_, {}, [](const std::unique_ptr<Request>& q) { return q->id; }));

  // 3. One forward pass over the whole batch. If every request in it is greedy, the backend picks the tokens.
  const bool greedy = std::ranges::all_of(owners_, [](const Request* r) { return r->opt.sampling.temperature <= 0; });
  if (!chunks_.empty()) {
    int n_tok = 0, n_dec = 0;
    for (size_t c = 0; c < chunks_.size(); ++c) {
      n_tok += chunks_[c].n;
      n_dec += decoding(c);
    }
    const uint32_t kind = n_dec == int(chunks_.size()) ? kDecode : n_dec == 0 ? kPrefill : kMixed;
    const int count = int(chunks_.size());
    float* logits = greedy && !B::kHostMemory ? nullptr : logits_.data();
    int* top = greedy ? top_.data() : nullptr;
    uint64_t* digest = std::ranges::any_of(owners_, [](const Request* r) { return r->opt.digests; }) ? digest_.data() : nullptr;
    if constexpr (T::kEnabled) {
      const StepPayload p{uint32_t(counters_.steps), kind, uint32_t(n_tok), uint32_t(count)};
      tracer_.emit(kStepBegin, p);
      TraceObserver<T> obs{tracer_};
      model_.forward(chunks_.data(), count, cache_, logits, obs, top, digest);
      tracer_.emit(kStepEnd, p);
    } else {
      NullObserver obs;
      model_.forward(chunks_.data(), count, cache_, logits, obs, top, digest);
    }
    counters_.max_seqs_per_step = std::max(counters_.max_seqs_per_step, count);
    counters_.mixed_steps += kind == kMixed;
    for (size_t c = 0; c < chunks_.size(); ++c)
      if (!decoding(c)) counters_.prefill_tokens += chunks_[c].n;
  }

  // 4. Sample a token for every chunk that reached the end of its request's pending tokens. With guesses there is a row of
  //    logits per token, and a row is only valid if all guesses before it were right: go on while the sampled token is the guess.
  const int V = model_.config().vocab;
  int first_row = 0;
  for (size_t c = 0; c < chunks_.size(); ++c) {
    Request* r = owners_[c];
    bool done = false, full = false;
    if (chunks_[c].want_logits) {
      const int rows = chunks_[c].all_logits ? chunks_[c].n : 1;
      int used = 0;
      for (bool right = true; right && !done && !full;) {
        const int row = first_row + used++;
        const int tok = greedy ? top_[size_t(row)] : r->sampler.sample(logits_.data() + size_t(row) * size_t(V), V);
        r->tokens.push_back(tok);
        if (r->opt.digests) r->digests.push_back(digest_[size_t(row)]);
        if (r->generated++ == 0) r->t_first = clock::now();
        if constexpr (T::kEnabled) tracer_.emit(kToken, TokenPayload{uint32_t(counters_.steps), tok, uint32_t(r->id), 0});
        done = std::ranges::contains(r->opt.stop_ids, tok);
        if (!on_token(r->id, tok)) done = true;
        done |= r->generated >= r->opt.max_tokens;
        full = int(r->tokens.size()) > cache_.capacity_tokens();
        right = used < rows && tok == r->guess[size_t(used)];
      }
      first_row += rows;
      r->seq.len -= rows - used;  // forget the K/V after the last valid row: the next step overwrites them
      counters_.drafted += rows - 1;
      counters_.accepted += used - 1;
    }
    // Pages that just became full join the prefix index, so a request admitted next step can already use them.
    if (opt_.prefix_cache) cache_.commit(r->seq, r->tokens.data());
    if (done || full) finish(r, !done);
  }
  std::erase_if(running_, [](const std::unique_ptr<Request>& r) { return r->done; });
  if constexpr (T::kEnabled) {  // after finished requests returned their pages: the pool as the next step sees it
    const int cap = cache_.capacity_tokens();
    const int P = cache_.page_size;
    tracer_.emit(kKvUsage, KvPayload{uint32_t(cap - cache_.free_pages() * P), uint32_t(cap),
                                     uint32_t(cache_.idle_cached_pages() * P), 0});
  }
  ++counters_.steps;
  return true;
}

template <class B, class T>
bool Engine<B, T>::schedule(Request* r, int& budget, int max_guesses) {
  int n = std::min(pending(*r), budget);
  r->guess.clear();
  if (const auto guess = lookup_draft(r->tokens, std::min(max_guesses, r->opt.max_tokens - r->generated - 1));
      !guess.empty() && cache_.can_reserve(r->seq, r->seq.len + 1 + int(guess.size()))) {  // never preempt for a guess
    r->guess.push_back(r->tokens.back());
    r->guess.insert(r->guess.end(), guess.begin(), guess.end());
    n = int(r->guess.size());
  }
  while (!cache_.reserve(r->seq, r->seq.len + n)) {
    Request* victim = running_.back().get();  // newest first
    budget += preempt(victim);
    if (victim == r) return false;
  }
  if (!r->guess.empty()) chunks_.push_back({&r->seq, r->guess.data(), n, true, true});
  else chunks_.push_back({&r->seq, r->tokens.data() + r->seq.len, n, r->seq.len + n == int(r->tokens.size())});
  owners_.push_back(r);
  budget -= n;
  return true;
}

template <class B, class T>
int Engine<B, T>::preempt(Request* victim) {
  // Drop the victim's chunk if it was already scheduled this step, give its pages back, and requeue it at the
  // front: it keeps its tokens and re-prefills prompt + generated tokens when readmitted (recompute).
  int refund = 0;
  for (size_t c = 0; c < owners_.size(); ++c)
    if (owners_[c] == victim) {
      refund = chunks_[c].n;
      chunks_.erase(chunks_.begin() + std::ptrdiff_t(c));
      owners_.erase(owners_.begin() + std::ptrdiff_t(c));
      break;
    }
  cache_.release(victim->seq);
  waiting_.push_front(std::move(running_.back()));
  running_.pop_back();
  ++counters_.preemptions;
  if constexpr (T::kEnabled) tracer_.emit(kPreempt, RequestPayload{uint32_t(victim->id), uint32_t(victim->tokens.size())});
  return refund;
}

template <class B, class T>
void Engine<B, T>::finish(Request* r, bool truncated) {
  const auto now = clock::now();
  GenerateStats& s = stats_[r->id];
  s.prompt_tokens = r->prompt_len;
  s.generated = r->generated;
  s.truncated = truncated;
  s.digests = std::move(r->digests);
  s.cached_tokens = std::max(r->cached, 0);
  s.prefill_s = std::chrono::duration<double>(r->t_first - r->t_submit).count();
  s.decode_s = std::chrono::duration<double>(now - r->t_first).count();
  cache_.release(r->seq);
  r->done = true;
  if constexpr (T::kEnabled) tracer_.emit(kRequestEnd, RequestPayload{uint32_t(r->id), uint32_t(r->generated)});
}

}  // namespace pllm
