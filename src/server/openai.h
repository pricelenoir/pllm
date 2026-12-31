// An OpenAI-compatible chat API on top of the engine (https://platform.openai.com/docs/api-reference/chat):
//   POST /v1/chat/completions   an answer, whole or streamed token by token, with a receipt (runtime/receipt.h)
//   GET  /v1/models             the one model
//   GET  /health                "ok"
//
// Threads: the engine runs on the thread that calls serve_jobs(). Every connection has its own thread, which turns a request into a Job,
// hands it over through the Inbox, and sends the tokens as they come. A slow client only holds up its own thread.
#pragma once
#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include "core/json.h"
#include "runtime/engine.h"
#include "runtime/receipt.h"
#include "runtime/tokenizer.h"
#include "server/http.h"

namespace pllm {

// One request on its way through the engine.
struct Job {
  std::vector<int> prompt;
  GenerateOptions opt;
  std::atomic<bool> cancelled{false};  // the client hung up

  std::mutex mutex;  // guards what follows
  std::condition_variable changed;
  std::vector<int> tokens;
  bool done = false;
  GenerateStats stats;  // once done
};

// Jobs waiting for the engine's thread.
class Inbox {
 public:
  void put(std::shared_ptr<Job> job);
  // All jobs that arrived. If there are none and `wait` is set, waits a moment for one.
  std::vector<std::shared_ptr<Job>> take(bool wait);
  void close();  // jobs put from now on end at once, without an answer

 private:
  std::mutex mutex_;
  std::condition_variable arrived_;
  std::vector<std::shared_ptr<Job>> jobs_;
  bool closed_ = false;
};

// Runs jobs until `stop` is set. Jobs that are unfinished then end where they are.
template <class Engine>
void serve_jobs(Engine& engine, Inbox& inbox, const std::atomic<bool>& stop) {
  std::map<int, std::shared_ptr<Job>> running;  // by engine id
  auto finish = [](Job& job, GenerateStats stats) {
    const std::lock_guard lock(job.mutex);
    job.stats = std::move(stats);
    job.done = true;
    job.changed.notify_all();
  };
  while (!stop) {
    for (auto& job : inbox.take(running.empty())) {
      const int id = engine.submit(job->prompt, job->opt);
      running.emplace(id, std::move(job));
    }
    engine.step([&](int id, int token) {
      Job& job = *running.at(id);
      const std::lock_guard lock(job.mutex);
      job.tokens.push_back(token);
      job.changed.notify_all();
      return !job.cancelled;
    });
    for (auto it = running.begin(); it != running.end();) {
      if (!engine.finished(it->first)) { ++it; continue; }
      finish(*it->second, engine.take_stats(it->first));
      it = running.erase(it);
    }
  }
  inbox.close();
  for (auto& job : inbox.take(false)) finish(*job, {.truncated = true});
  for (auto& [id, job] : running) finish(*job, {.truncated = true});
}

struct ChatRequest {
  std::string model;  // empty: not named
  std::string text;   // the prompt, after the chat template
  int max_tokens = 0;  // 0: as many as fit
  SamplerOptions sampling;
  bool stream = false, stream_usage = false;
};
// Reads the body of a chat request. Options that pllm can't honor are an error: ignoring them would give an answer to another question.
Result<ChatRequest> parse_chat_request(std::string_view body);

// Moves the complete characters from the front of `bytes` to the result; a character split between tokens stays for the next call.
// Bytes that can't be UTF-8, and at the `end` incomplete ones, become U+FFFD.
std::string take_utf8(std::string& bytes, bool end);

class ChatApi {
 public:
  // `receipt`: the model and its settings, copied into every answer's receipt.
  ChatApi(const Tokenizer& tokenizer, Inbox& inbox, Receipt receipt, int capacity, int vocab);
  void handle(const HttpRequest& request, HttpConnection& connection);

 private:
  void chat(const std::string& body, HttpConnection& connection);

  const Tokenizer& tokenizer_;
  Inbox& inbox_;
  const Receipt receipt_;
  const int capacity_, vocab_;  // most tokens of prompt + answer; ids below this are valid
  std::vector<int> stop_ids_;
  std::atomic<int> next_id_{0};
};

}  // namespace pllm
