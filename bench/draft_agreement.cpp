// How well does a small model guess a big one's answers? Decides whether it is worth using as a draft for speculative decoding.
//   draft_agreement TARGET_DIR TARGET_AWQ DRAFT_DIR DRAFT_AWQ PROMPTS MAX_TOKENS [think]        (AWQ: a file or "-")
// The target (int4) answers every prompt greedily. A guess is only ever kept while everything before it was right, so the draft's
// guesses for an answer are its most likely tokens after each prefix of that answer: one pass over the text finds them all.
// Prints one line per answer with RANK:P for each token: its place in the draft's ranking (0: the draft's guess) and the probability that
// the draft gave its own guess. Then the tokens per pass for a fixed number of guesses.
#include <algorithm>
#include <format>
#include <fstream>
#include <map>
#include <print>
#include <span>
#include <string>
#include <vector>

#include "kernels/cpu/backend.h"
#include "kernels/cpu/kernels.h"
#include "model/qwen3.h"
#include "runtime/engine.h"
#include "runtime/tokenizer.h"

using namespace pllm;
using Model = Qwen3<CpuBackend>;

int main(int argc, char** argv) {
  if (argc < 7) return std::println(stderr, "usage: draft_agreement TARGET AWQ DRAFT AWQ PROMPTS MAX_TOKENS [think]"), 2;
  auto awq = [&](int i) { return std::string(argv[i]) == "-" ? std::string() : std::string(argv[i]); };
  const auto tok = Tokenizer::load(std::string(argv[1]) + "/tokenizer.json");
  if (!tok) return std::println(stderr, "{}", tok.error()), 1;
  const std::string answer = std::string("<|im_end|>\n<|im_start|>assistant\n") + (argc > 7 ? "" : "<think>\n\n</think>\n\n");
  std::vector<std::vector<int>> prompts, answers;
  std::ifstream in(argv[5]);
  for (std::string line; std::getline(in, line);)
    if (!line.empty()) prompts.push_back(tok->encode("<|im_start|>user\n" + line + answer));
  answers.resize(prompts.size());

  ThreadPool pool(ThreadPool::default_threads());
  CpuBackend be(pool);
  {
    auto target = Model::load(argv[1], be, {.weights = WeightFormat::kInt4, .awq = awq(2)});
    if (!target) return std::println(stderr, "{}", target.error()), 1;
    trace::NullTracer tracer;
    Engine<CpuBackend, trace::NullTracer> engine(*target, tracer, {.kv_tokens = 16384, .kv = KvFormat::kBf16});
    GenerateOptions opt{.max_tokens = std::stoi(argv[6]), .stop_ids = {tok->token_id("<|im_end|>"), tok->token_id("<|endoftext|>")}};
    std::map<int, size_t> which;
    for (size_t i = 0; i < prompts.size(); ++i) which[engine.submit(prompts[i], opt)] = i;
    engine.run([&](int id, int t) { answers[which[id]].push_back(t); return true; });
  }
  auto draft = Model::load(argv[3], be, {.weights = WeightFormat::kInt4, .awq = awq(4)});
  if (!draft) return std::println(stderr, "{}", draft.error()), 1;
  const int V = draft->config().vocab;
  std::vector<std::vector<bool>> right(prompts.size());
  long total = 0, hits = 0;
  NullObserver obs;
  std::vector<float> logits(size_t(Model::kMaxChunk) * size_t(V));
  for (size_t i = 0; i < prompts.size(); ++i) {
    std::vector<int> text = prompts[i];
    text.insert(text.end(), answers[i].begin(), answers[i].end());
    auto cache = draft->make_cache(int(text.size()) + 16, 16, KvFormat::kBf16);
    Sequence seq;
    std::string line;
    for (int at = 0; at < int(text.size()); at += Model::kMaxChunk) {
      const int n = std::min(Model::kMaxChunk, int(text.size()) - at);
      cache.reserve(seq, at + n);
      const Chunk c{&seq, text.data() + at, n, true, true};
      draft->forward(&c, 1, cache, logits.data(), obs);
      for (int t = 0; t < n; ++t)
        if (at + t + 1 >= int(prompts[i].size()) && at + t + 1 < int(text.size())) {
          const std::span<float> row(logits.data() + size_t(t) * size_t(V), size_t(V));
          const float score = row[size_t(text[size_t(at + t + 1)])];
          const auto rank = std::ranges::count_if(row, [&](float x) { return x > score; });
          cpu::softmax(row.data(), V);
          line += std::format("{}:{:.3f} ", rank, std::ranges::max(row));
          right[i].push_back(rank == 0);
          ++total, hits += rank == 0;
        }
    }
    std::println("{}", line);
  }
  std::println(stderr, "{} tokens, the draft picks {:.1f}% of them", total, 100.0 * double(hits) / double(total));
  for (int k : {1, 2, 3, 4, 5, 6, 8, 12, 16}) {
    long passes = 0, tokens = 0;
    for (const auto& r : right)
      for (size_t at = 1; at < r.size(); ++passes) {  // the prompt's own pass yields the first token
        size_t good = 0;
        while (good < size_t(k) && at + good < r.size() && r[at + good]) ++good;
        const size_t got = std::min(good + 1, r.size() - at);  // plus the target's own next token
        at += got, tokens += long(got);
      }
    std::println(stderr, "{:2} guesses: {:.2f} tokens per pass", k, double(tokens) / double(passes));
  }
}
