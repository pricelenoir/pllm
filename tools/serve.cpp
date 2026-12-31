#include "serve.h"

#include <algorithm>
#include <atomic>
#include <csignal>
#include <filesystem>
#include <thread>

#include "core/json.h"
#include "model/qwen3.h"
#include "options.h"
#include "runtime/engine.h"
#include "runtime/receipt.h"
#include "runtime/tokenizer.h"
#include "server/http.h"
#include "server/openai.h"
#include "trace/tracer.h"

namespace {

std::atomic<bool> g_stop{false};

// "models/Qwen3-8B/" -> "Qwen3-8B"
std::string last_name(const std::string& path) {
  const auto p = std::filesystem::path(path).lexically_normal();
  return (p.has_filename() ? p : p.parent_path()).filename().string();
}

}  // namespace

int serve_main(int argc, char** argv) {
  ModelOptions m;
  std::string awq, backend = "cpu", host = "127.0.0.1";
  int port = 8000, threads = 0;
  pllm::EngineOptions opt;
  for (int i = 2; i < argc; ++i) {
    std::string_view k = argv[i];
    if (i + 1 >= argc) return bad_option(k, nullptr), 2;
    const char* v = argv[++i];
    bool ok = true;
    if (parse_model_option(k, v, m)) continue;
    else if (k == "--host") host = v;
    else if (k == "--port") ok = number(v, port) && port >= 0 && port < 65536;
    else if (k == "--ctx") ok = number(v, opt.kv_tokens) && opt.kv_tokens >= 1 && opt.kv_tokens <= kMaxCtx;
    else if (k == "--max-running") ok = number(v, opt.max_running) && opt.max_running >= 1;
    else if (k == "--draft") ok = number(v, opt.draft) && opt.draft >= 0;
    else if (k == "--threads") ok = number(v, threads) && threads >= 0;
    else if (k == "--backend") backend = v;
    else if (k == "--awq") awq = v;
    else ok = false;
    if (!ok) return bad_option(k, v), 2;
  }
  opt.kv = m.kv.value_or(default_kv(backend));
  const auto tokenizer = pllm::Tokenizer::load(m.model + "/tokenizer.json");
  if (!tokenizer) return std::println(stderr, "pllm: {}", tokenizer.error()), 1;
  auto server = pllm::HttpServer::listen(host, port);  // before the model, so that a port in use shows at once
  if (!server) return std::println(stderr, "pllm: {}", server.error()), 1;

  return with_backend(backend, threads, [&]<class B>(B& be) {
    auto model = pllm::Qwen3<B>::load(m.model, be, {.weights = m.weights, .lm_head = m.lm_head, .awq = awq});
    if (!model) return std::println(stderr, "pllm: {}", model.error()), 1;
    pllm::trace::NullTracer tracer;
    pllm::Engine<B, pllm::trace::NullTracer> engine(*model, tracer, opt);
    pllm::Inbox inbox;
    pllm::ChatApi api(*tokenizer, inbox,
                      {.model = last_name(m.model), .backend = B::kName, .awq = awq.empty() ? "" : last_name(awq),
                       .weights = model->weight_format(), .lm_head = model->lm_head_format(), .kv = opt.kv},
                      engine.cache().capacity_tokens(), model->config().vocab);
    for (int s : {SIGINT, SIGTERM})
      std::signal(s, [](int sig) {
        g_stop = true;
        std::signal(sig, SIG_DFL);  // a second one kills the process
      });
    std::thread web([&] {
      server->run([&](const pllm::HttpRequest& r, pllm::HttpConnection& c) { api.handle(r, c); }, g_stop);
    });
    std::println(stderr, "[pllm] {} ({} weights) on http://{}:{}/v1", last_name(m.model), m.weights_name(), host, server->port());
    pllm::serve_jobs(engine, inbox, g_stop);
    web.join();
    return 0;
  });
}

int verify_main(int argc, char** argv) {
  std::string path, model_dir, awq, backend = "cpu";
  int threads = 0;
  bool quiet = false;
  for (int i = 2; i < argc; ++i) {
    std::string_view k = argv[i];
    if (!k.starts_with("--") && path.empty()) { path = k; continue; }
    if (k == "--quiet") { quiet = true; continue; }
    if (i + 1 >= argc) return bad_option(k, nullptr), 2;
    const char* v = argv[++i];
    bool ok = true;
    if (k == "--model") model_dir = v;
    else if (k == "--awq") awq = v;
    else if (k == "--backend") backend = v;
    else if (k == "--threads") ok = number(v, threads) && threads >= 0;
    else ok = false;
    if (!ok) return bad_option(k, v), 2;
  }
  if (path.empty()) return std::println(stderr, "pllm verify: which receipt? pllm verify FILE.json"), 2;
  const auto receipt = pllm::read_file(path).and_then([](const std::string& s) { return pllm::Receipt::parse(s); });
  if (!receipt) return std::println(stderr, "pllm verify: {}: {}", path, receipt.error()), 2;
  if (model_dir.empty()) model_dir = "models/" + receipt->model;
  if (last_name(model_dir) != receipt->model)
    std::println(stderr, "[pllm] note: the receipt is for {}, this is {}", receipt->model, last_name(model_dir));
  if (receipt->awq.empty() != awq.empty() || (!awq.empty() && last_name(awq) != receipt->awq))
    return std::println(stderr, "pllm verify: the receipt was made {}", receipt->awq.empty() ? "without --awq" : "with --awq " + receipt->awq), 2;
  const auto tokenizer = pllm::Tokenizer::load(model_dir + "/tokenizer.json");
  if (!tokenizer) return std::println(stderr, "pllm: {}", tokenizer.error()), 2;

  return with_backend(backend, threads, [&]<class B>(B& be) {
    auto model = pllm::Qwen3<B>::load(model_dir, be, {.weights = receipt->weights, .lm_head = receipt->lm_head, .awq = awq});
    if (!model) return std::println(stderr, "pllm: {}", model.error()), 2;
    for (const auto* ids : {&receipt->prompt, &receipt->tokens})
      if (std::ranges::any_of(*ids, [&](int t) { return t >= model->config().vocab; }))
        return std::println(stderr, "pllm verify: the receipt has a token id that {} doesn't know", model_dir), 2;
    // The receipt speaks for these tokens, not for text shown elsewhere: print what was checked.
    if (!quiet) std::println("{}{}\n", tokenizer->decode(receipt->prompt), tokenizer->decode(receipt->tokens));
    const auto v = pllm::verify(*model, *receipt);
    const std::string where = std::format("made on {}, recomputed on {}", receipt->backend, B::kName);
    if (v.identical) {
      std::println("identical: {} tokens and the bits of their logits ({})", v.same, where);
      return 0;
    }
    const int theirs = receipt->tokens[size_t(v.same)];
    if (v.token == theirs)
      std::println("DIFFERENT at token {} of {}: the same token, but its logits have other bits ({})", v.same + 1, receipt->tokens.size(), where);
    else
      std::println("DIFFERENT at token {} of {}: the receipt has {} {}, recomputed {} {} ({})", v.same + 1, receipt->tokens.size(), theirs,
                   pllm::json_quote(tokenizer->decode(theirs)), v.token, pllm::json_quote(tokenizer->decode(v.token)), where);
    return 1;
  });
}
